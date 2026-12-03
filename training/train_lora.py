"""AzSpeech AI: Whisper (azerbaijani-whisper-turbo) üzərində LoRA fine-tuning.

İstifadə (layihə qovluğunda, (.venv-train) aktivkən):
    # 1) Sürətli yoxlama (8 addım, ~2-5 dəq): kodun və VRAM-ın işlədiyini göstərir
    python training\\train_lora.py --train training_data\\train_aug.csv --val training_data\\val.csv --run smoke --max-steps 8 --val-limit 4

    # 2) Əsl təlim
    python training\\train_lora.py --train training_data\\train_aug.csv --val training_data\\val.csv --run lora_v1

Çıxış: models\\<run>\\best_adapter (ən yaxşı val WER), models\\<run>\\merged (tətbiqdə işlədilə bilən tam model), models\\<run>\\log.jsonl
Qiymətləndirmə üçün:  $env:AZSTT_MODEL_ID="models\\<run>\\merged"  sonra  python evaluation\\evaluate.py --split dev
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
import wave
from pathlib import Path

import jiwer
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

import config  # noqa: E402
from normalize_azerbaijani import normalize  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def read_wav16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, f"{path}: 16 kHz mono 16-bit deyil"
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


class SpeechCSV(Dataset):
    def __init__(self, csv_path: str, processor, train: bool, limit: int = 0) -> None:
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            self.rows = list(csv.DictReader(f))
        if limit:
            self.rows = self.rows[:limit]
        self.fe, self.tok, self.train = processor.feature_extractor, processor.tokenizer, train

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        x = read_wav16(ROOT / r["audio"])
        if self.train:                                           # yüngül səs səviyyəsi dəyişməsi (±4 dB)
            x = np.clip(x * 10 ** (random.uniform(-4, 4) / 20), -1.0, 1.0)
        feats = self.fe(x, sampling_rate=16000).input_features[0]
        labels = self.tok(r["text"]).input_ids[:440]
        return {"input_features": feats, "labels": labels, "text": r["text"], "category": r["category"]}


class Collator:
    def __init__(self, processor, decoder_start_id: int) -> None:
        self.pad_id, self.start_id = processor.tokenizer.pad_token_id, decoder_start_id

    def __call__(self, batch: list[dict]) -> dict:
        feats = torch.tensor(np.stack([b["input_features"] for b in batch]), dtype=torch.float32)
        n = max(len(b["labels"]) for b in batch)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        for k, b in enumerate(batch):
            labels[k, :len(b["labels"])] = torch.tensor(b["labels"])
        if (labels[:, 0] == self.start_id).all():                # model özü başa <|startoftranscript|> əlavə edir
            labels = labels[:, 1:]
        return {"input_features": feats, "labels": labels,
                "texts": [b["text"] for b in batch], "cats": [b["category"] for b in batch]}


def generate_text(inner, processor, feats, device, dtype) -> list[str]:
    feats = feats.to(device, dtype=dtype)
    kw = dict(num_beams=1, max_new_tokens=220, use_cache=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        try:
            ids = inner.generate(input_features=feats, language=config.LANGUAGE, task=config.TASK, **kw)
        except (ValueError, KeyError, AttributeError):          # tətbiqdəki ASR ilə eyni ehtiyat yolu
            forced = processor.get_decoder_prompt_ids(language=config.LANGUAGE, task=config.TASK)
            ids = inner.generate(input_features=feats, forced_decoder_ids=forced, **kw)
    return processor.batch_decode(ids, skip_special_tokens=True)


def validate(model, processor, loader, device, dtype) -> dict:
    model.eval()
    inner = model.base_model.model
    refs, hyps, cats = [], [], []
    for b in loader:
        hyps += generate_text(inner, processor, b["input_features"], device, dtype)
        refs += b["texts"]
        cats += b["cats"]
    pairs = [(normalize(r), normalize(h), c) for r, h, c in zip(refs, hyps, cats)]
    pairs = [p for p in pairs if p[0]]
    out = {"wer": jiwer.wer([p[0] for p in pairs], [p[1] for p in pairs]), "by_cat": {}}
    for c in sorted({p[2] for p in pairs}):
        sub = [p for p in pairs if p[2] == c]
        out["by_cat"][c] = round(jiwer.wer([p[0] for p in sub], [p[1] for p in sub]) * 100, 1)
    return out


def merge_adapter(model_id: str, adapter_dir: Path, out_dir: Path, processor) -> None:
    """CPU-da float32 ilə birləşdirir (dəqiqlik üçün), sonra fp16 saxlayır."""
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration
    base = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged = merged.to(torch.float16)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    processor.save_pretrained(str(out_dir))
    print(f"Birləşdirilmiş model saxlandı: {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--run", required=True, help="models\\<run> qovluğu")
    ap.add_argument("--model-id", default=config.MODEL_ID)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8, help="effektiv batch = batch x accum")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", nargs="+", default=["q_proj", "k_proj", "v_proj", "out_proj"])
    ap.add_argument("--patience", type=int, default=2, help="val WER bu qədər epoxa yaxşılaşmasa dayan")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="yalnız sürətli yoxlama üçün")
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA tapılmadı. Bu skript NVIDIA GPU tələb edir.")
    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_scaler = dtype == torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)}, dəqiqlik: {dtype}")

    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    out_dir = ROOT / "models" / a.run
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = WhisperProcessor.from_pretrained(a.model_id)
    processor.tokenizer.set_prefix_tokens(language=config.LANGUAGE, task=config.TASK, predict_timestamps=False)
    base = WhisperForConditionalGeneration.from_pretrained(a.model_id, torch_dtype=dtype)
    base.config.use_cache = False
    start_id = base.config.decoder_start_token_id
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.to(device)

    lcfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=a.targets, bias="none")
    model = get_peft_model(base, lcfg)
    model.print_trainable_parameters()

    if a.max_steps:
        a.accum = 1                         # sürətli yoxlamada hər batch bir addım sayılsın
    train_ds = SpeechCSV(a.train, processor, train=True, limit=a.batch * a.max_steps if a.max_steps else 0)
    val_ds = SpeechCSV(a.val, processor, train=False, limit=a.val_limit)
    col = Collator(processor, start_id)
    train_dl = DataLoader(train_ds, batch_size=a.batch, shuffle=True, collate_fn=col, num_workers=a.workers)
    val_dl = DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=col, num_workers=a.workers)
    print(f"train: {len(train_ds)} nümunə, val: {len(val_ds)} nümunə")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    steps_per_epoch = max(math.ceil(len(train_dl) / a.accum), 1)
    total = a.max_steps or steps_per_epoch * a.epochs
    def lr_lambda(s: int) -> float:
        if s < a.warmup:
            return (s + 1) / a.warmup
        return max(0.0, (total - s) / max(total - a.warmup, 1))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    log = open(out_dir / "log.jsonl", "a", encoding="utf-8")
    best, bad, step, t0 = float("inf"), 0, 0, time.time()
    base_res = validate(model, processor, val_dl, device, dtype)        # LoRA hələ sıfırdır = başlanğıc səviyyə
    print(f"Başlanğıc val WER: {base_res['wer'] * 100:.1f}%  {base_res['by_cat']}")
    log.write(json.dumps({"epoch": 0, "val_wer": base_res["wer"], "by_cat": base_res["by_cat"]}, ensure_ascii=False) + "\n")

    done = False
    for epoch in range(1, a.epochs + 1):
        model.train()
        run_loss, n_loss = 0.0, 0
        for i, b in enumerate(train_dl, 1):
            with torch.autocast("cuda", dtype=dtype):
                loss = model(input_features=b["input_features"].to(device, dtype=dtype), labels=b["labels"].to(device)).loss
            scaler.scale(loss / a.accum).backward()
            run_loss += float(loss); n_loss += 1
            if i % a.accum == 0 or i == len(train_dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step += 1
                if step % 5 == 0:
                    print(f"  epoxa {epoch} addım {step}/{total} loss {run_loss / n_loss:.3f}  lr {sched.get_last_lr()[0]:.2e}  "
                          f"VRAM {torch.cuda.max_memory_allocated() / 1024 ** 3:.1f} GB  {time.time() - t0:.0f} s")
                if a.max_steps and step >= a.max_steps:
                    done = True
                    break
        res = validate(model, processor, val_dl, device, dtype)
        print(f"Epoxa {epoch}: train loss {run_loss / max(n_loss, 1):.3f}  val WER {res['wer'] * 100:.1f}%  {res['by_cat']}")
        log.write(json.dumps({"epoch": epoch, "train_loss": run_loss / max(n_loss, 1), "val_wer": res["wer"],
                              "by_cat": res["by_cat"]}, ensure_ascii=False) + "\n"); log.flush()
        if res["wer"] < best:
            best, bad = res["wer"], 0
            model.save_pretrained(str(out_dir / "best_adapter"))
            print("  -> ən yaxşı nəticə, adapter saxlandı")
        else:
            bad += 1
            if bad >= a.patience:
                print("Val WER yaxşılaşmır, təlim dayandırıldı (early stopping).")
                break
        if done:
            break

    print(f"\nEn yaxşı val WER: {best * 100:.1f}%  (başlanğıc: {base_res['wer'] * 100:.1f}%)")
    if best >= base_res["wer"]:
        print("DİQQƏT: ən yaxşı nəticə başlanğıcdan yaxşı deyil. Bu adapteri tətbiqə qoşmayın.")
    if not a.no_merge and (out_dir / "best_adapter").exists():
        torch.cuda.empty_cache()
        merge_adapter(a.model_id, out_dir / "best_adapter", out_dir / "merged", processor)


if __name__ == "__main__":
    main()
