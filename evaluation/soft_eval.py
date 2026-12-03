"""AzSpeech AI: "sərt" və "yumşaq" ölçmə yan-yana.

SƏRT   = evaluate.py ilə eyni ölçmə (heç nə dəyişməyib).
YUMŞAQ = eyni ölçmə, amma aşağıdakı KİÇİK, ƏVVƏLCƏDƏN YAZILMIŞ qaydalara görə yalnız
         yazı/danışıq norması fərqi olan cütlər (məs. xarabdı ~ xarabdır) səhv sayılmır.

QAYDALAR (bu siyahı DONDURULUB):
  - Siyahını dev və ya test nəticələrinə baxıb genişləndirmə. Əks halda rəqəmi süni yüksəldirsən.
  - Qayda əlavə etsən/dəyişsən RULES_VERSION-u artır və BÜTÜN köhnə run-ları yenidən ölç.
  - Eyni qaydalar həm referansa, həm hipotezə, həm də bütün run-lara (öz model, Scribe, ...) tətbiq olunur.
  - --show N yalnız qaydaların fərqli mənalı sözləri səhvən birləşdirmədiyini YOXLAMAQ üçündür.

İstifadə (layihə qovluğunda, (.venv) aktivkən):
    python evaluation\\soft_eval.py --from-hyp results\\<qovluq>\\hyp_off
    python evaluation\\soft_eval.py --from-hyp results\\<qovluq>\\hyp_off --show 20
    python evaluation\\soft_eval.py --from-hyp results\\<qovluq>\\hyp_off --split test --final   # yalnız yekun ölçmədə
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jiwer  # noqa: E402

from evaluate import hyps_from_folder, load_manifest, read_text  # noqa: E402
from normalize_azerbaijani import normalize  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------- DONDURULMUŞ QAYDALAR
RULES_VERSION = 1

# Qayda 1: danışıq "-dı/-di/-du/-dü" ~ yazı "-dır/-dir/-dur/-dür" (xarabdı ~ xarabdır, nədi ~ nədir).
_COPULA = re.compile(r"^(.{2,}d[ıiuü])r$")

# Qayda 2: danışıq gələcək "-acam/-əcəm" ~ yazı "-acağam/-əcəyəm" (gedəcəm ~ gedəcəyəm, çıxacam ~ çıxacağam).
_FUT_BACK = re.compile(r"^(.+a)cağam$")
_FUT_FRONT = re.compile(r"^(.+ə)cəyəm$")


def canon(word: str) -> str:
    m = _COPULA.match(word)
    if m:
        return m.group(1)
    m = _FUT_BACK.match(word)
    if m:
        return m.group(1) + "cam"
    m = _FUT_FRONT.match(word)
    if m:
        return m.group(1) + "cəm"
    return word


def soft(text: str) -> str:
    return " ".join(canon(w) for w in text.split())


# ---------------------------------------------------------------- hesablama
def counts(pairs: list[tuple[str, str]]) -> dict:
    refs = [r for r, _ in pairs]
    hyps = [h for _, h in pairs]
    w = jiwer.process_words(refs, hyps)
    n_ref = w.hits + w.substitutions + w.deletions
    errors = w.substitutions + w.deletions + w.insertions
    return {"n_ref": n_ref, "errors": errors, "wer": w.wer}


def forgiven_pairs(ref: str, hyp: str) -> list[tuple[str, str]]:
    """Sərt ölçmədə əvəzlənmə sayılan, amma yumşaq qaydaya görə eyni olan cütlər."""
    out = jiwer.process_words([ref], [hyp])
    rw, hw = ref.split(), hyp.split()
    pairs = []
    for ch in out.alignments[0]:
        if ch.type != "substitute":
            continue
        rs = rw[ch.ref_start_idx:ch.ref_end_idx]
        hs = hw[ch.hyp_start_idx:ch.hyp_end_idx]
        for a, b in zip(rs, hs):
            if a != b and canon(a) == canon(b):
                pairs.append((a, b))
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description="Sərt və yumşaq ölçmə yan-yana")
    ap.add_argument("--from-hyp", required=True, metavar="QOVLUQ", help="hipotez .txt faylları olan qovluq")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--final", action="store_true", help="test dəstini ölçməyə icazə (yalnız yekun ölçmə üçün)")
    ap.add_argument("--show", type=int, default=0, metavar="N", help="yumşaq qaydaya görə bağışlanan cütlərdən N nümunə göstər (qaydaları yoxlamaq üçün)")
    args = ap.parse_args()

    if args.split in ("test", "all") and not args.final:
        raise SystemExit("test dəsti yalnız yekun ölçmə üçündür. Həqiqətən yekun ölçmədirsə --final əlavə edin.")

    folder = Path(args.from_hyp)
    if not folder.is_absolute() and not folder.exists():
        folder = ROOT / folder
    entries = [e for e in load_manifest(None) if args.split == "all" or e["split"] == args.split]
    hyps = hyps_from_folder(entries, folder)

    rows = []
    missing = []
    for e in entries:
        h = hyps.get(e["id"])
        if h is None or not Path(e["ref"]).exists():
            missing.append(e["id"])
            continue
        ref, hyp = normalize(read_text(Path(e["ref"]))), normalize(h["text"])
        if not ref:
            missing.append(e["id"])
            continue
        rows.append({"id": e["id"], "category": e["category"], "ref": ref, "hyp": hyp,
                     "ref_s": soft(ref), "hyp_s": soft(hyp)})

    if not rows:
        raise SystemExit("Ölçülə bilən fayl yoxdur.")

    print(f"Dəst: {args.split}, {len(rows)} fayl. Qaydalar: versiya {RULES_VERSION} (dondurulub)")
    head = f"{'Kateqoriya':<12}{'Söz':>6}{'Sərt %':>9}{'Yumşaq %':>10}{'Fərq':>7}{'Bağışlanan':>12}"
    print("\n" + head)
    print("-" * len(head))

    summary = []
    cats = sorted({r["category"] for r in rows})
    for cat in cats + ["ÜMUMİ"]:
        grp = rows if cat == "ÜMUMİ" else [r for r in rows if r["category"] == cat]
        strict = counts([(r["ref"], r["hyp"]) for r in grp])
        softc = counts([(r["ref_s"], r["hyp_s"]) for r in grp])
        acc_strict = (1 - strict["wer"]) * 100
        acc_soft = (1 - softc["wer"]) * 100
        forgiven = strict["errors"] - softc["errors"]
        summary.append((cat, strict["n_ref"], acc_strict, acc_soft, forgiven))
        print(f"{cat:<12}{strict['n_ref']:>6}{acc_strict:>9.1f}{acc_soft:>10.1f}{acc_soft - acc_strict:>+7.1f}{forgiven:>12}")

    print("\nSərt = evaluate.py ilə eyni. Yumşaq = yazı/danışıq norması fərqləri (qayda 1: -dı~-dır, qayda 2: -acam~-acağam) səhv sayılmır.")
    print("'Bağışlanan' = yumşaq qaydaya görə azalan xəta sayı. Hesabatda HƏR İKİ rəqəmi göstər, əsas rəqəm sərt olsun.")
    if missing:
        print("Ölçməyə düşməyənlər: " + ", ".join(missing))

    if args.show:
        shown = 0
        print(f"\nBağışlanan cütlər (nümunə, qaydaları yoxlamaq üçün; referans -> hipotez):")
        seen = set()
        for r in rows:
            for a, b in forgiven_pairs(r["ref"], r["hyp"]):
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                print(f"  {r['id']}: {a} -> {b}")
                shown += 1
                if shown >= args.show:
                    break
            if shown >= args.show:
                break
        if shown == 0:
            print("  (heç bir cüt bağışlanmayıb)")

    out_dir = ROOT / "results" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_soft_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary_soft.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "ref_words", "strict_accuracy_pct", "soft_accuracy_pct", "forgiven_errors", "rules_version", "source"])
        for cat, n, a1, a2, fg in summary:
            w.writerow([cat, n, f"{a1:.1f}", f"{a2:.1f}", fg, RULES_VERSION, str(folder)])
    print(f"\nNəticə faylı: {out_dir / 'summary_soft.csv'}")


if __name__ == "__main__":
    main()
