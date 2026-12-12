"""Whisper-in LoRA təlimi. Yalnız train və val manifestlərini oxuyur."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import jiwer
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from az_common import (LANGUAGE, MODEL_ID, TASK, load_manifest, model_version, normalize, read_wav16,
                       whisper_generate)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


class Clips(Dataset):
    def __init__(self, rows, tokenizer, start_id: int, max_tokens: int, augment: bool) -> None:
        self.rows = rows
        self.augment = augment
        self.labels = []
        for row, tokens in zip(rows, tokenizer([row["text"] for row in rows]).input_ids, strict=True):
            if not tokens or tokens[0] != start_id or tokens[-1] != tokenizer.eos_token_id:
                raise ValueError(f"{row['audio']}: Whisper-in başlanğıc və ya EOS tokeni tapılmadı.")
            labels = tokens[1:]  # Whisper bu tokeni dekoder girişinə özü əlavə edir.
            if len(labels) > max_tokens:
                raise ValueError(f"{row['audio']}: transkript dekoder limitini keçir ({len(labels)} > {max_tokens}).")
            self.labels.append(labels)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        audio = read_wav16(row["path"])
        if self.augment:
            audio = np.clip(audio * 10 ** (random.uniform(-4, 4) / 20), -1.0, 1.0)
        return audio, self.labels[index], row["text"]


class Collator:
    def __init__(self, extractor) -> None:
        self.extractor = extractor

    def __call__(self, batch):
        audio, token_ids, texts = zip(*batch)
        inputs = self.extractor(list(audio), sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
        labels = torch.full((len(batch), max(map(len, token_ids))), -100, dtype=torch.long)
        for index, tokens in enumerate(token_ids):
            labels[index, :len(tokens)] = torch.tensor(tokens)
        return inputs, labels, texts


@torch.inference_mode()
def validate(model, processor, loader, device, dtype, beams: int) -> dict:
    model.eval()
    refs, hyps = [], []
    for inputs, _, texts in loader:
        hyps.extend(whisper_generate(
            model.get_base_model(), processor, inputs.input_features.to(device, dtype=dtype),
            inputs.attention_mask.to(device), beams,
        ))
        refs.extend(texts)
    refs = [normalize(text) for text in refs]
    hyps = [normalize(text) for text in hyps]
    return {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps)}


def merge_adapter(model_id: str, model_options: dict, adapter_dir: Path, out_dir: Path, processor) -> None:
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration

    base = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=torch.float32, **model_options)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload(safe_merge=True).to(torch.float16)
    merged.save_pretrained(out_dir, safe_serialization=True)
    processor.save_pretrained(out_dir)
    print(f"Birləşdirilmiş model saxlandı: {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("train.csv"))
    parser.add_argument("--val", type=Path, default=Path("val.csv"))
    parser.add_argument("--audio-root", type=Path, help="audio/ qovluğunun üst qovluğu")
    parser.add_argument("--run", required=True, help="models/ qovluğunda yeni təlim adı")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", help="Hugging Face modeli üçün commit SHA və ya versiya")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--val-batch", type=int, default=1)
    parser.add_argument("--beams", type=int, default=5)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--targets", nargs="+", default=["q_proj", "k_proj", "v_proj", "out_proj"])
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=0, help="smoke üçün optimizer addımı limiti")
    parser.add_argument("--val-limit", type=int, default=0, help="smoke üçün val kliplərinin limiti")
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run):
        parser.error("--run hərf və ya rəqəmlə başlamalıdır. '_' və '-' də işlətmək olar.")
    if min(args.epochs, args.batch, args.accum, args.val_batch, args.beams, args.rank, args.alpha, args.patience) < 1:
        parser.error("Epoxa, batch, accum, beam, LoRA ölçüləri və patience müsbət olmalıdır.")
    if min(args.max_steps, args.val_limit, args.warmup) < 0 or not (0 <= args.dropout < 1 and args.lr > 0):
        parser.error("Limitlər və warmup mənfi ola bilməz. LR və dropout dəyərlərini yoxlayın.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA tapılmadı. Colab menyusunda Runtime → Change runtime type → T4 GPU seçin.")

    train_rows = load_manifest(args.train, args.audio_root)
    val_rows = load_manifest(args.val, args.audio_root)
    for split, rows in (("train", train_rows), ("val", val_rows)):
        if not rows or any(row.get("split", split) != split or not normalize(row["text"]) for row in rows):
            raise SystemExit(f"{split}: bölgü boşdur və ya yanlış sətir var. Manifesti yenidən qurun.")
    if {row["group"] for row in train_rows} & {row["group"] for row in val_rows}:
        raise SystemExit("Eyni zəng train və val manifestlərindədir.")
    if args.max_steps:
        train_rows = train_rows[:args.batch * args.accum * args.max_steps]
    if args.val_limit:
        val_rows = val_rows[:args.val_limit]

    out = Path("models") / args.run
    if out.exists():
        raise SystemExit(f"{out} artıq mövcuddur. Bu cəhd üçün yeni --run adı seçin.")
    options = model_version(args.model_id, args.revision)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device
    gpu = device == "cuda"
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16) if gpu else torch.float32
    hardware = torch.cuda.get_device_name(0) if gpu else "CPU"
    print(f"Cihaz: {hardware} | model: {args.model_id} | dəqiqlik: {dtype}", flush=True)

    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    model_id = args.model_id
    processor = WhisperProcessor.from_pretrained(model_id, **options)
    processor.tokenizer.set_prefix_tokens(language=LANGUAGE, task=TASK, predict_timestamps=False)
    base = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=dtype, **options)
    base.config.use_cache = False
    base.generation_config.forced_decoder_ids = None
    start_id = base.config.decoder_start_token_id
    max_tokens = base.config.max_target_positions
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.to(device)
    model = get_peft_model(base, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=args.targets, bias="none",
    ), autocast_adapter_dtype=True)
    model.print_trainable_parameters()

    train = Clips(train_rows, processor.tokenizer, start_id, max_tokens, augment=True)
    val = Clips(val_rows, processor.tokenizer, start_id, max_tokens, augment=False)
    collate = Collator(processor.feature_extractor)
    train_loader = DataLoader(train, batch_size=args.batch, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val, batch_size=args.val_batch, collate_fn=collate)
    print(f"Train: {len(train)} klip | val: {len(val)} klip", flush=True)

    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total = math.ceil(len(train_loader) / args.accum) * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    warmup = min(args.warmup, total)

    def lr_multiplier(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total - step) / max(total - warmup, 1))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=gpu and dtype == torch.float16)
    out.mkdir(parents=True)
    run_info = {
        "model_id": str(Path(model_id).resolve()) if Path(model_id).is_dir() else model_id,
        "revision": options.get("revision"),
        "beams": args.beams,
        "smoke": bool(args.max_steps or args.val_limit),
        "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(args.val.read_bytes()).hexdigest(),
    }
    (out / "run.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    with (out / "log.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        initial = validate(model, processor, val_loader, device, dtype, args.beams)
        log.write(json.dumps({"epoch": 0, **initial}) + "\n")
        print(f"Baza val WER {100 * initial['wer']:.1f}% | CER {100 * initial['cer']:.1f}%", flush=True)
        best, best_epoch, stale, step, updates = math.inf, 0, 0, 0, 0
        start = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            model.train()
            sum_loss = 0.0
            for index, (inputs, labels, _) in enumerate(train_loader):
                block_start = index - index % args.accum
                block_size = min(args.accum, len(train_loader) - block_start)
                with torch.autocast(device_type=device, dtype=dtype, enabled=gpu):
                    loss = model(
                        input_features=inputs.input_features.to(device, dtype=dtype),
                        labels=labels.to(device),
                    ).loss
                loss_value = loss.detach().item()
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"Epoxa {epoch}, batch {index + 1}: loss sonlu deyil.")
                scaler.scale(loss / block_size).backward()
                sum_loss += loss_value
                if index + 1 == block_start + block_size:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.get_scale() >= scale:
                        scheduler.step()
                        updates += 1
                    step += 1
                    if step == 1 or step % 5 == 0:
                        print(f"Epoxa {epoch} | addım {step}/{total} | loss {sum_loss / (index + 1):.3f} | "
                              f"{time.perf_counter() - start:.0f} s", flush=True)
                    if step >= total:
                        break

            result = validate(model, processor, val_loader, device, dtype, args.beams)
            log.write(json.dumps({"epoch": epoch, "train_loss": sum_loss / (index + 1), **result}) + "\n")
            print(f"Epoxa {epoch} | val WER {100 * result['wer']:.1f}% | CER {100 * result['cer']:.1f}%", flush=True)
            if result["wer"] < best:
                best, best_epoch, stale = result["wer"], epoch, 0
                model.save_pretrained(out / "best_adapter")
            else:
                stale += 1
            if step >= total or stale >= args.patience:
                break

    if not updates:
        raise RuntimeError("GPU hesablamalarında daşma səbəbindən LoRA çəkiləri yenilənmədi.")
    print(f"Ən yaxşı val WER {100 * best:.1f}% | baza {100 * initial['wer']:.1f}%", flush=True)
    if best >= initial["wer"]:
        print("Val WER yaxşılaşması ölçülmədi.", flush=True)
    if not args.no_merge:
        del model, base, params, optimizer, scheduler, loss
        if gpu:
            torch.cuda.empty_cache()
        merge_adapter(model_id, options, out / "best_adapter", out / "merged", processor)
    run_info.update({"best_epoch": best_epoch, "best_val_wer": best, "base_val_wer": initial["wer"], "optimizer_updates": updates})
    (out / "run.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    print("Təlim tamamlandı.", flush=True)


if __name__ == "__main__":
    main()
