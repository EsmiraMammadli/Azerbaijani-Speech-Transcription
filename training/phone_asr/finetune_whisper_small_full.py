"""Supervised full Whisper Small training and validation with Seq2SeqTrainer."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import jiwer
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    set_seed,
)

from az_common import LANGUAGE, TASK, clean_text, load_manifest, normalize, read_wav16

MODEL_ID = "LocalDoc/azerbaijani-whisper-small"
REVISION = "88c9efdafe6e60e71be0c8c66840db676a255fe8"
BEAMS = 5
PROBES = (
    "model.encoder.embed_positions.weight",
    "model.encoder.layers.0.self_attn.q_proj.weight",
    "model.decoder.layers.0.self_attn.q_proj.weight",
)


class Clips(Dataset):
    def __init__(self, rows, processor, config):
        self.items = []
        for offset in range(0, len(rows), 8):
            chunk = rows[offset:offset + 8]
            waveforms = [read_wav16(row["path"]) for row in chunk]
            features = processor.feature_extractor(
                waveforms, sampling_rate=16000, return_attention_mask=True,
                return_tensors="pt",
            )
            texts = [clean_text(row["text"]) for row in chunk]
            for index, tokens in enumerate(processor.tokenizer(texts).input_ids):
                if tokens[0] != config.decoder_start_token_id:
                    raise ValueError("Whisper decoder start token is missing")
                tokens = tokens[1:]
                if len(tokens) > config.max_target_positions:
                    raise ValueError(f"Transcript exceeds token limit: {chunk[index]['path'].name}")
                self.items.append({
                    "input_features": features.input_features[index],
                    "attention_mask": features.attention_mask[index],
                    "labels": torch.tensor(tokens, dtype=torch.long),
                })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate(items):
    return {
        "input_features": torch.stack([item["input_features"] for item in items]),
        "attention_mask": torch.stack([item["attention_mask"] for item in items]),
        "labels": torch.nn.utils.rnn.pad_sequence(
            [item["labels"] for item in items], batch_first=True, padding_value=-100,
        ),
    }


def compute_metrics(processor, prediction):
    predictions = prediction.predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    labels = np.where(
        prediction.label_ids < 0, processor.tokenizer.pad_token_id, prediction.label_ids,
    )
    refs = [normalize(ref) for ref in processor.batch_decode(labels, skip_special_tokens=True)]
    hyps = [normalize(hyp) for hyp in processor.batch_decode(predictions, skip_special_tokens=True)]
    return {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps)}


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--base-path", type=Path, help="Local copy of the pinned base or a smoke fixture")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()

    if not args.cpu and not torch.cuda.is_available():
        parser.error("CUDA is required unless --cpu is set")
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    set_seed(args.seed)
    train_rows = load_manifest(args.train, args.audio_root)
    val_rows = load_manifest(args.val, args.audio_root)
    if not train_rows or not val_rows:
        raise ValueError("Train and validation must be nonempty")
    for name, rows in (("train", train_rows), ("val", val_rows)):
        if any(row["split"] != name for row in rows):
            raise ValueError(f"Incorrect split in {name} manifest")
    if {row["group"] for row in train_rows} & {row["group"] for row in val_rows}:
        raise ValueError("Train and validation share a call")
    if args.smoke:
        train_rows, val_rows = train_rows[:2], val_rows[:1]

    spec = str(args.base_path) if args.base_path else MODEL_ID
    revision_options = {} if args.base_path else {"revision": REVISION}
    processor = WhisperProcessor.from_pretrained(spec, **revision_options)
    processor.tokenizer.set_prefix_tokens(language=LANGUAGE, task=TASK, predict_timestamps=False)
    model = WhisperForConditionalGeneration.from_pretrained(spec, dtype=torch.float32, **revision_options)
    model.requires_grad_(True)
    model.config.use_cache = False
    generation = model.generation_config
    generation.language = LANGUAGE
    generation.task = TASK
    generation.forced_decoder_ids = None
    generation.return_timestamps = False
    generation.do_sample = False
    generation.num_beams = BEAMS
    generation.max_new_tokens = 12 if args.smoke else 220
    generation.use_cache = True

    args.out.mkdir(parents=True, exist_ok=args.resume_from is not None)
    named = dict(model.named_parameters())
    if any(not param.requires_grad for param in named.values()):
        raise RuntimeError("The model still has frozen parameters")
    parameters = {
        "total": sum(param.numel() for param in named.values()),
        "encoder": sum(param.numel() for param in model.model.encoder.parameters()),
        "decoder": sum(param.numel() for param in model.model.decoder.parameters()),
        "frozen": 0,
    }
    before = {name: named[name].detach().cpu().clone() for name in PROBES}
    metadata = {
        "method": "supervised full fine-tuning",
        "trainer": "transformers.Seq2SeqTrainer",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "seed": args.seed,
        "beams": BEAMS,
        "learning_rate": args.lr,
        "effective_batch": 2 if args.smoke else args.batch * args.accum,
        "max_epochs": args.epochs,
        "train_clips": len(train_rows),
        "val_clips": len(val_rows),
        "train_calls": len({row["group"] for row in train_rows}),
        "val_calls": len({row["group"] for row in val_rows}),
        "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(args.val.read_bytes()).hexdigest(),
        "parameters": parameters,
        "smoke": args.smoke,
        "hardware": "CPU" if args.cpu else torch.cuda.get_device_name(0),
    }
    print(json.dumps(metadata), flush=True)
    write_json(args.out / "run.json", metadata)
    train = Clips(train_rows, processor, model.config)
    val = Clips(val_rows, processor, model.config)
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.out / "checkpoints"),
        per_device_train_batch_size=2 if args.smoke else args.batch,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1 if args.smoke else args.accum,
        gradient_checkpointing=not args.cpu,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=0 if args.smoke else 0.1,
        num_train_epochs=args.epochs,
        max_steps=1 if args.smoke else -1,
        fp16=not args.cpu,
        use_cpu=args.cpu,
        seed=args.seed,
        predict_with_generate=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        logging_steps=1 if args.smoke else 5,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        label_names=["labels"],
        remove_unused_columns=False,
        dataloader_pin_memory=not args.cpu,
        report_to=[],
        disable_tqdm=True,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=val,
        processing_class=processor,
        data_collator=collate,
        compute_metrics=lambda prediction: compute_metrics(processor, prediction),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    optimizer = trainer.create_optimizer()
    optimizer_params = {id(param) for group in optimizer.param_groups for param in group["params"]}
    if optimizer_params != {id(param) for param in named.values()}:
        raise RuntimeError("Optimizer does not cover all model parameters")
    metadata["optimizer_parameter_tensors"] = len(optimizer_params)
    write_json(args.out / "run.json", metadata)
    print(f"Optimizer covers all {len(optimizer_params)} parameter tensors", flush=True)
    trainer.train(resume_from_checkpoint=str(args.resume_from) if args.resume_from else None)
    state = trainer.state
    if state.best_model_checkpoint is None:
        raise RuntimeError("Trainer did not save a validation-selected checkpoint")
    best_step = int(Path(state.best_model_checkpoint).name.rsplit("-", 1)[1])
    val_events = [row for row in state.log_history if "eval_wer" in row]
    best = next(row for row in val_events if row["step"] == best_step)
    weights = dict(trainer.model.named_parameters())
    updates = {
        name: (weights[name].detach().cpu() - snapshot).abs().max().item()
        for name, snapshot in before.items()
    }
    if any(not np.isfinite(delta) or delta <= 0 for delta in updates.values()):
        raise RuntimeError(f"Expected observed weight updates in both halves: {updates}")
    metadata.update(
        best_epoch=best["epoch"], best_step=best_step, steps=state.global_step,
        best_val_wer=best["eval_wer"], best_val_cer=best["eval_cer"],
        validation_history=val_events, weight_update_max_abs=updates,
    )
    model.config.use_cache = True
    model.generation_config.max_new_tokens = 220
    model.to(dtype=torch.float16 if not args.cpu else torch.float32)
    model.save_pretrained(args.out / "merged")
    processor.save_pretrained(args.out / "merged")
    write_json(args.out / "run.json", metadata)
    print("TRAINING_COMPLETE", json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
