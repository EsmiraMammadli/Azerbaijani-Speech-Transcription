"""AzSpeech AI: təmiz audiodan "telefon keyfiyyətli" nüsxələr yaradır (YALNIZ TRAINING üçün).

İstifadə (layihə qovluğunda, (.venv) aktivkən):
    python training\\simulate_phone.py
    python training\\simulate_phone.py --copies 2 --seed 7

Oxuyur: training_data\\train.csv   (prepare_ft_data.py-nin çıxışı; val.csv-yə TOXUNMUR)
Yazır:  training_data\\audio_phone\\*.wav  və  training_data\\train_aug.csv  (train + telefon nüsxələri)

Hər nüsxə təsadüfi seçilmiş zəncirdən keçir: 300-3400 Hz zolaq -> 8 kHz -> kodek (mu-law, A-law və ya AAC 12 kbps)
-> 16 kHz-ə qayıdış -> təsadüfi səs səviyyəsi və yüngül səs-küy. Mətn dəyişmir.
Bu, əsl telefon datasının əvəzi DEYİL; yalnız onu tamamlayır. Real telefon yazıları dev/test-də qalır.
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TD = ROOT / "training_data"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BAND = "highpass=f=300,lowpass=f=3400,aresample=8000"
CHAINS = {
    "mulaw": (["-c:a", "pcm_mulaw"], ".wav"),
    "alaw": (["-c:a", "pcm_alaw"], ".wav"),
    "aac12k": (["-c:a", "aac", "-b:a", "12k"], ".m4a"),
}


def run_ffmpeg(args: list[str], capture: bool = False) -> bytes:
    ff = shutil.which("ffmpeg")
    if ff is None:
        raise SystemExit("FFmpeg tapılmadı. PowerShell-də: winget install Gyan.FFmpeg  (sonra terminalı yenidən açın)")
    p = subprocess.run([ff, "-nostdin", "-v", "error", "-y", *args], capture_output=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode("utf-8", "ignore")[:300])
    return p.stdout


def degrade(src: Path, chain: str, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    codec_args, ext = CHAINS[chain]
    with tempfile.TemporaryDirectory() as tmp:
        enc = Path(tmp) / f"enc{ext}"
        run_ffmpeg(["-i", str(src), "-af", BAND, "-ac", "1", "-ar", "8000", *codec_args, str(enc)])
        raw = run_ffmpeg(["-i", str(enc), "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"], capture=True)
    x = np.frombuffer(raw, dtype=np.float32).copy()
    if x.size == 0:
        raise RuntimeError("boş çıxış")
    peak = float(np.max(np.abs(x))) or 1.0
    x = x / peak * 10 ** (rng.uniform(-14, -3) / 20)               # telefon yazıları çox vaxt sakit olur
    sig_rms = float(np.sqrt(np.mean(x ** 2))) or 1e-4
    snr_db = rng.uniform(18, 35)
    noise = np_rng.standard_normal(x.size).astype(np.float32)
    noise *= sig_rms / (10 ** (snr_db / 20)) / (float(np.sqrt(np.mean(noise ** 2))) or 1.0)
    return np.clip(x + noise, -1.0, 1.0)


def write_wav16(path: Path, x: np.ndarray) -> None:
    pcm = (x * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(TD / "train.csv"))
    ap.add_argument("--out", default=str(TD / "train_aug.csv"))
    ap.add_argument("--copies", type=int, default=1, help="hər real audiodan neçə telefon nüsxəsi")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rng, np_rng = random.Random(a.seed), np.random.default_rng(a.seed)
    out_dir = TD / "audio_phone"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(a.inp, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = list(reader)

    new_rows, fails = [], 0
    real = [r for r in rows if r.get("synthetic", "0") != "1" and r["category"].lower() != "telefon"]
    for i, r in enumerate(real):
        src = ROOT / r["audio"]
        for k in range(a.copies):
            chain = rng.choice(list(CHAINS))
            out = out_dir / f"{src.stem}_ph{k}.wav"
            try:
                write_wav16(out, degrade(src, chain, rng, np_rng))
            except Exception as e:                      # bir fayl xətalı olsa, qalanları davam etsin
                fails += 1
                print(f"[XƏTA] {src.name}: {e}")
                continue
            new_rows.append({**r, "audio": str(out.relative_to(ROOT)), "category": "telefon_sim", "synthetic": 1})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(real)} audio emal edildi")

    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows + new_rows)
    print(f"\nTamam: {len(rows)} real + {len(new_rows)} telefon nüsxəsi -> {a.out}  (xəta: {fails})")


if __name__ == "__main__":
    main()
