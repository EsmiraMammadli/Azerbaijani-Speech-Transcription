"""AzSpeech AI: test məlumatlarının yoxlanması və data\\split.txt-in yenilənməsi.

İstifadə (layihə qovluğunda, (.venv) aktivkən):
    python prepare_data.py            # yalnız yoxlayır və split təklifini göstərir (HEÇ NƏ YAZMIR)
    python prepare_data.py --apply    # yeni (split.txt-də olmayan) yazıları split.txt-ə əlavə edir

Yoxladıqları:
  - hər audionun referansı (data\\ref\\<ad>.txt) var və boş deyil
  - referansda doldurucu səslər (eee, əəə, aa, əh, mm, hmm, ııı) və gizli birləşən işarələr yoxdur
  - referans modelin çıxışının (data\\hyp) eyni nüsxəsi deyil (yəni düzəldilib)
  - fayl adı  kateqoriya_NN  formatındadır (məs. sakit_01, mikrofon_03)
split qaydası: mövcud sətirlərə TOXUNULMUR. Yeni yazılar hər kateqoriyada təxminən yarı-yarı dev/test bölünür.
Referansında XƏTA olan yazı split-ə əlavə edilmir (əvvəl düzəldin).
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
import wave
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

import config  # noqa: E402
from normalize_azerbaijani import normalize  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATA = ROOT / "data"
NAME_RE = re.compile(r"^[a-z]+_\d+$")
MIN_WORDS_FOR_EVIDENCE = 300     # evaluate.py ilə eyni hədd
FILLER_RE = re.compile(r"(?<![^\W\d_])(?:[Ee]{2,}|[Əə]{2,}|[Aa]{2,}|[Əə]h|[Hh]?m{2,}|[Hh]m+|ı{2,})(?![^\W\d_])")


def read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8-sig")


def audio_info(p: Path) -> str:
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as w:
                return f"{w.getnframes() / w.getframerate():.0f} s, {w.getframerate()} Hz"
        except Exception:
            return "oxunmadı"
    return p.suffix.lower().lstrip(".")


def read_split(path: Path) -> dict[str, str]:
    items: dict[str, str] = {}
    if not path.exists():
        return items
    for n, line in enumerate(read_text(path).splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2 or parts[1].lower() not in ("dev", "test"):
            raise SystemExit(f"split.txt, sətir {n}: format 'fayl_adı dev|test' olmalıdır, tapıldı: {line!r}")
        items[Path(parts[0]).stem] = parts[1].lower()
    return items


def check_ref(fid: str) -> tuple[list[str], list[str], int]:
    """Qaytarır: (xətalar, xəbərdarlıqlar, söz sayı)."""
    errors, warns = [], []
    ref_path = DATA / "ref" / f"{fid}.txt"
    if not ref_path.exists():
        return ["referans faylı yoxdur"], warns, 0
    text = read_text(ref_path)
    norm = normalize(text)
    words = len(norm.split())
    if not norm:
        return ["referans boşdur"], warns, 0
    fillers = FILLER_RE.findall(text)
    if fillers:
        errors.append(f"doldurucu səslər qalıb ({len(fillers)}): {', '.join(sorted(set(f.lower() for f in fillers)))}")
    nfc = unicodedata.normalize("NFC", text)
    marks = [c for c in nfc if unicodedata.category(c) == "Mn"]
    if marks:
        errors.append(f"gizli birləşən işarələr var ({len(marks)}), məs. U+{ord(marks[0]):04X}: həmin sözləri yenidən yazın")
    hyp_path = DATA / "hyp" / f"{fid}.txt"
    if hyp_path.exists() and normalize(read_text(hyp_path)) == norm:
        warns.append("referans modelin çıxışı ilə eynidir, yəni hələ düzəldilməyib")
    if words < 10:
        warns.append(f"referans çox qısadır ({words} söz)")
    return errors, warns, words


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="yeni yazıları split.txt-ə əlavə et")
    args = ap.parse_args()

    audio_dir, ref_dir = DATA / "audio", DATA / "ref"
    audios = {p.stem: p for p in sorted(audio_dir.iterdir())
              if p.suffix.lower() in config.ALLOWED_EXTENSIONS} if audio_dir.exists() else {}
    refs = {p.stem for p in ref_dir.glob("*.txt")} if ref_dir.exists() else set()
    split_path = DATA / "split.txt"
    split = read_split(split_path)

    if not audios:
        raise SystemExit(f"{audio_dir} içində audio tapılmadı.")

    problems_found = False
    words_of: dict[str, int] = {}
    print(f"Audio faylı: {len(audios)}, referans faylı: {len(refs)}, split.txt-də: {len(split)} yazı\n")
    print("Yazı-yazı yoxlama:")
    for fid, path in audios.items():
        errors, warns, words = check_ref(fid)
        if not NAME_RE.match(fid):
            errors.insert(0, "ad 'kateqoriya_NN' formatında deyil (məs. sakit_01)")
        words_of[fid] = words
        status = "XƏTA" if errors else ("diqqət" if warns else "OK")
        in_split = split.get(fid, "-")
        print(f"  [{status:<5}] {fid:<14} {audio_info(path):<14} {words:>4} söz   split: {in_split}")
        for e in errors:
            print(f"           ✗ {e}")
        for w in warns:
            print(f"           ! {w}")
        problems_found |= bool(errors)

    for fid in sorted(refs - set(audios)):
        print(f"  [diqqət] {fid}: referans var, amma audio yoxdur (split-ə əlavə edilməyəcək)")
    for fid in sorted(set(split) - set(audios)):
        print(f"  [XƏTA ] split.txt-də '{fid}' var, amma audio tapılmadı")
        problems_found = True

    # ---- yeni yazılar üçün bölgü təklifi
    counts = defaultdict(lambda: {"dev": 0, "test": 0})
    for fid, sp in split.items():
        counts[fid.split("_")[0]][sp] += 1
    proposal: dict[str, str] = {}
    for fid in audios:
        if fid in split or not NAME_RE.match(fid):
            continue
        errors, _, _ = check_ref(fid)
        if errors:
            continue
        cat = fid.split("_")[0]
        sp = "dev" if counts[cat]["dev"] <= counts[cat]["test"] else "test"
        counts[cat][sp] += 1
        proposal[fid] = sp

    print("\nsplit.txt-ə əlavə olunacaq YENİ yazılar:" if proposal else "\nsplit.txt-ə əlavə olunacaq yeni yazı yoxdur.")
    for fid, sp in proposal.items():
        print(f"  {fid} {sp}")

    # ---- kateqoriya xülasəsi (mövcud + təklif)
    final = {**split, **proposal}
    cats: dict[str, dict] = defaultdict(lambda: {"dev": 0, "test": 0, "dev_words": 0, "test_words": 0})
    for fid, sp in final.items():
        c = cats[fid.split("_")[0]]
        c[sp] += 1
        c[f"{sp}_words"] += words_of.get(fid, 0)
    print("\nKateqoriya xülasəsi (mövcud split + təklif):")
    print(f"  {'kateqoriya':<12}{'dev yazı':>9}{'dev söz':>9}{'test yazı':>11}{'test söz':>10}")
    for cat, c in sorted(cats.items()):
        flag = ""
        if c["dev_words"] < MIN_WORDS_FOR_EVIDENCE:
            flag = "   ! dev az dəlil verir (<300 söz)"
        if c["test"] == 0:
            flag += "   ! test yazısı yoxdur"
        print(f"  {cat:<12}{c['dev']:>9}{c['dev_words']:>9}{c['test']:>11}{c['test_words']:>10}{flag}")

    if problems_found:
        print("\nXƏTALI yazılar var. Onları düzəldin, sonra skripti yenidən işə salın.")
    if not args.apply:
        print("\nHeç nə yazılmadı. Təklifi split.txt-ə yazmaq üçün:  python prepare_data.py --apply")
        return
    if not proposal:
        print("\nYazılacaq bir şey yoxdur.")
        return
    split_path.parent.mkdir(parents=True, exist_ok=True)
    existing = read_text(split_path) if split_path.exists() else ""
    if existing and not existing.endswith("\n"):
        existing += "\n"
    with split_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(existing)
        for fid, sp in proposal.items():
            f.write(f"{fid} {sp}\n")
    print(f"\n{len(proposal)} yeni sətir {split_path} faylına əlavə edildi. Mövcud sətirlər dəyişdirilmədi.")


if __name__ == "__main__":
    main()
