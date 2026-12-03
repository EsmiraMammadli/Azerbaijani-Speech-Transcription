"""AzSpeech AI: fine-tuning üçün data hazırlığı (yoxlama + 16 kHz-ə çevirmə + speaker-ə görə train/val bölgüsü).

İstifadə (layihə qovluğunda, (.venv) aktivkən):
    python training\\prepare_ft_data.py
    python training\\prepare_ft_data.py --val-fraction 0.12 --exclude-speakers Yusif Fidan Turan Kenan

Giriş:  training_data\\meta_raw.csv   (UTF-8; sütunlar: audio_path,text,category,speaker)
        audio_path layihə qovluğuna nəzərən və ya tam yol ola bilər.
Çıxış:  training_data\\audio_16k\\*.wav, training_data\\train.csv, training_data\\val.csv

Nə yoxlayır:
  - audio var və oxunur, müddət 1-30 saniyə (Whisper pəncərəsi 30 s-dir)
  - mətn boş deyil, "[?]" (anlaşılmayan yer) işarəsi yoxdur
  - dev/test sızması: fayl adı data\\split.txt-də olmamalı; mətnin 6 ardıcıl sözü dev/test referanslarında olmamalı
  - val dəsti yalnız ayrıca danışanlardan ibarət olur (eyni danışan həm train, həm val-a düşmür)
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import unicodedata
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

from normalize_azerbaijani import normalize  # noqa: E402
from src.audio_processing import AudioError, decode_audio  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TD = ROOT / "training_data"
MIN_S, MAX_S = 1.0, 30.0
NGRAM = 6


def write_wav16(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    w = normalize(text).split()
    return {tuple(w[i:i + n]) for i in range(max(len(w) - n + 1, 0))}


def heldout_info() -> tuple[set[str], set[tuple[str, ...]]]:
    """dev/test fayl adları və onların referanslarındakı 6-qramlar."""
    names: set[str] = set()
    grams: set[tuple[str, ...]] = set()
    split = ROOT / "data" / "split.txt"
    if split.exists():
        for line in split.read_text(encoding="utf-8-sig").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                names.add(Path(line.split()[0]).stem)
    for ref in (ROOT / "data" / "ref").glob("*.txt"):
        grams |= ngrams(ref.read_text(encoding="utf-8-sig"))
    return names, grams


def clean_text(t: str) -> str:
    return " ".join(unicodedata.normalize("NFC", t).split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default=str(TD / "meta_raw.csv"))
    ap.add_argument("--val-fraction", type=float, default=0.10, help="val-a düşən real audio müddətinin təxmini payı")
    ap.add_argument("--exclude-speakers", nargs="*", default=[], help="dev/test danışanları: bunların sətirləri training-dən çıxarılır")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    meta = Path(a.meta)
    if not meta.exists():
        raise SystemExit(f"{meta} tapılmadı. Sütunlar: audio_path,text,category,speaker")
    (TD / "audio_16k").mkdir(parents=True, exist_ok=True)

    held_names, held_grams = heldout_info()
    excl = {s.strip().lower() for s in a.exclude_speakers}

    rows: list[dict] = []
    skipped: list[str] = []
    with open(meta, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        need = {"audio_path", "text", "category", "speaker"}
        if not need <= set(reader.fieldnames or []):
            raise SystemExit(f"meta faylında bu sütunlar olmalıdır: {sorted(need)}; tapıldı: {reader.fieldnames}")
        for n, r in enumerate(reader, 2):
            tag = f"sətir {n}"
            p = Path(r["audio_path"].strip())
            p = p if p.is_absolute() else ROOT / p
            text = clean_text(r["text"] or "")
            spk = (r["speaker"] or "").strip() or "naməlum"
            cat = (r["category"] or "").strip() or "digər"
            if not p.is_file():
                skipped.append(f"{tag}: audio tapılmadı ({p})"); continue
            if not text:
                skipped.append(f"{tag}: mətn boşdur"); continue
            if "[?]" in text:
                skipped.append(f"{tag}: mətndə [?] var, əvvəl düzəldin ({p.name})"); continue
            if p.stem in held_names:
                skipped.append(f"{tag}: {p.stem} dev/test fayludur (split.txt)"); continue
            if spk.lower() in excl:
                skipped.append(f"{tag}: danışan {spk} dev/test-dədir"); continue
            if ngrams(text) & held_grams:
                skipped.append(f"{tag}: mətn dev/test referanslarından parça ehtiva edir ({p.name})"); continue
            try:
                audio = decode_audio(p)
            except AudioError as e:
                skipped.append(f"{tag}: audio oxunmadı ({e})"); continue
            if not (MIN_S <= audio.duration_s <= MAX_S):
                skipped.append(f"{tag}: müddət {audio.duration_s:.1f} s (1-30 s olmalıdır; uzunu parçalayın) ({p.name})"); continue
            if float(np.max(np.abs(audio.samples))) < 1e-3:
                skipped.append(f"{tag}: audio səssizdir ({p.name})"); continue
            out = TD / "audio_16k" / f"{len(rows):05d}.wav"
            write_wav16(out, audio.samples)
            rows.append({"audio": str(out.relative_to(ROOT)), "text": text, "category": cat, "speaker": spk,
                         "dur_s": round(audio.duration_s, 2), "synthetic": 0})

    if not rows:
        raise SystemExit("Heç bir yararlı sətir qalmadı.\n" + "\n".join(skipped))

    # ---- danışana görə bölgü
    by_spk: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_spk[r["speaker"]].append(r)
    total = sum(r["dur_s"] for r in rows)
    speakers = sorted(by_spk)
    random.Random(a.seed).shuffle(speakers)
    val_rows: list[dict] = []
    if len(speakers) >= 3:
        for s in speakers:
            if sum(r["dur_s"] for r in val_rows) >= a.val_fraction * total:
                break
            if len(val_rows) and len(speakers) - len({r["speaker"] for r in val_rows}) <= 1:
                break                       # ən azı 1 danışan train-də qalsın
            val_rows += by_spk[s]
    else:
        print("\nDİQQƏT: 3-dən az danışan var. Val dəsti eyni danışanlardan qərar verilir (utterance üzrə); "
              "val nəticəsi real olduğundan yaxşı görünə bilər. Daha çox danışan toplayın.")
        rnd = random.Random(a.seed)
        shuffled = rows[:]
        rnd.shuffle(shuffled)
        for r in shuffled:
            if sum(x["dur_s"] for x in val_rows) >= a.val_fraction * total:
                break
            val_rows.append(r)
    val_ids = {id(r) for r in val_rows}
    train_rows = [r for r in rows if id(r) not in val_ids]

    fields = ["audio", "text", "category", "speaker", "dur_s", "synthetic"]
    for name, data in (("train.csv", train_rows), ("val.csv", val_rows)):
        with open(TD / name, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)

    print(f"\nHazır: {len(rows)} sətir, cəmi {total / 60:.1f} dəqiqə.")
    for name, data in (("train", train_rows), ("val", val_rows)):
        cats = defaultdict(float)
        for r in data:
            cats[r["category"]] += r["dur_s"]
        print(f"  {name}: {len(data)} sətir, {sum(cats.values()) / 60:.1f} dəq, {len({r['speaker'] for r in data})} danışan  "
              + ", ".join(f"{c}={d / 60:.1f}dəq" for c, d in sorted(cats.items())))
    if skipped:
        print(f"\nKeçilən {len(skipped)} sətir:")
        for s in skipped[:60]:
            print("  -", s)
        if len(skipped) > 60:
            print(f"  ... və daha {len(skipped) - 60}")


if __name__ == "__main__":
    main()
