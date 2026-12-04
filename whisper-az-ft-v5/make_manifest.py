"""Sabit test zənglərindən (test_groups.txt) bu layihənin evaluate.py formatında manifest düzəldir.
Audio və mətnləri data/audio, data/ref qovluqlarına kopyalayır (data/ .gitignore-dadır, GitHub-a düşmür).

İstifadə:  python make_manifest.py /yol/all_audios  [--out manifest_phone_test.csv]
Sonra:     python evaluation/evaluate.py --manifest manifest_phone_test.csv --split test --final
"""
import argparse, csv, shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("audio_dir")
ap.add_argument("--out", default="manifest_phone_test.csv")
ap.add_argument("--groups", default=str(Path(__file__).with_name("test_groups.txt")))
a = ap.parse_args()

groups = [l.strip() for l in open(a.groups, encoding="utf-8") if l.strip() and not l.startswith("#")]
src = Path(a.audio_dir)
Path("data/audio").mkdir(parents=True, exist_ok=True)
Path("data/ref").mkdir(parents=True, exist_ok=True)
rows = []
for wav in sorted(src.glob("*.wav")):
    name = wav.stem
    if name.rsplit("__c", 1)[0] not in groups:
        continue
    txt = src / f"{name}.txt"
    if not txt.exists() or txt.read_text(encoding="utf-8-sig").strip().startswith("#TODO"):
        continue            # yoxlanmamış yazıları test-ə qatma
    shutil.copy2(wav, f"data/audio/{name}.wav")
    shutil.copy2(txt, f"data/ref/{name}.txt")
    rows.append([name, "telefon", "test", f"data/audio/{name}.wav", f"data/ref/{name}.txt"])
with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["id", "category", "split", "audio", "ref"]); w.writerows(rows)
print(f"{len(rows)} test yazısı -> {a.out}")
