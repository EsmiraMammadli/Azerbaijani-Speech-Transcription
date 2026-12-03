"""AzSpeech AI: xəta analizi (Phase 4).

Hər yazı üçün referans (data/ref) ilə modelin çıxışını (results/<qovluq>/hyp_<rejim>)
söz səviyyəsində üzləşdirir və səhvləri növlərə ayırır.

İstifadə (layihə qovluğunda, (.venv) aktivkən):
    python evaluation\\error_analysis.py                  # ən son *_dev nəticə qovluğu, rejim off
    python evaluation\\error_analysis.py --mode on
    python evaluation\\error_analysis.py --results-dir results\\20261022_090857_dev

Nəticə: terminala xülasə + results\\<qovluq>\\error_analysis_<rejim>.txt və errors_<rejim>.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jiwer  # noqa: E402

from normalize_azerbaijani import normalize  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATA = ROOT / "data"
_DIAC = str.maketrans({"ə": "e", "ı": "i", "ö": "o", "ü": "u", "ş": "s", "ç": "c", "ğ": "g"})


def read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8-sig")


def strip_diac(w: str) -> str:
    return w.translate(_DIAC)


def common_prefix_len(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def classify_sub(ref_w: str, hyp_w: str) -> str:
    """Əvəzlənmiş söz cütünü bir növə aid edir (yuxarıdan aşağı ilk uyğun)."""
    if any(c.isdigit() for c in ref_w + hyp_w):
        return "rəqəm"
    if strip_diac(ref_w) == strip_diac(hyp_w):
        return "yalnız diakritik fərqi"
    p = common_prefix_len(ref_w, hyp_w)
    if p >= 3 and p >= 0.6 * min(len(ref_w), len(hyp_w)):
        return "şəkilçi/forma fərqi (eyni kök)"
    return "tamam fərqli söz (ad, xarici söz, səhv eşitmə)"


def latest_dev_dir() -> Path:
    dirs = sorted(d for d in (ROOT / "results").glob("*_dev") if (d / "per_file.csv").exists())
    if not dirs:
        raise SystemExit("results\\ içində *_dev qovluğu tapılmadı. Əvvəl evaluate.py işə salın.")
    return dirs[-1]


def analyze_file(file_id: str, ref_raw: str, hyp_raw: str):
    ref, hyp = normalize(ref_raw), normalize(hyp_raw)
    out = jiwer.process_words(ref, hyp)
    rw, hw = ref.split(), hyp.split()
    rows, longest_del, tail_del = [], 0, 0
    chunks = out.alignments[0]
    for ch in chunks:
        if ch.type == "substitute":
            for i in range(ch.ref_end_idx - ch.ref_start_idx):
                r, h = rw[ch.ref_start_idx + i], hw[ch.hyp_start_idx + i]
                rows.append((file_id, "əvəzlənmə", classify_sub(r, h), r, h, ch.ref_start_idx + i))
        elif ch.type == "delete":
            run = ch.ref_end_idx - ch.ref_start_idx
            longest_del = max(longest_del, run)
            if ch.ref_end_idx == len(rw):
                tail_del = run
            for i in range(run):
                rows.append((file_id, "buraxılma", "", rw[ch.ref_start_idx + i], "", ch.ref_start_idx + i))
        elif ch.type == "insert":
            for i in range(ch.hyp_end_idx - ch.hyp_start_idx):
                rows.append((file_id, "artıq söz", "", "", hw[ch.hyp_start_idx + i], ch.ref_start_idx))
    stats = dict(id=file_id, n_ref=len(rw), S=out.substitutions, D=out.deletions, I=out.insertions,
                 wer=out.wer * 100, longest_del=longest_del, tail_del=tail_del)
    return rows, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir")
    ap.add_argument("--mode", default="off", choices=["off", "on", "auto"])
    args = ap.parse_args()

    rdir = Path(args.results_dir) if args.results_dir else latest_dev_dir()
    if not rdir.is_absolute():
        rdir = ROOT / rdir
    hyp_dir = rdir / f"hyp_{args.mode}"
    if not hyp_dir.exists():
        raise SystemExit(f"{hyp_dir} yoxdur. Mövcud: {[p.name for p in rdir.glob('hyp_*')]}")

    all_rows, all_stats, missing = [], [], []
    for hp in sorted(hyp_dir.glob("*.txt")):
        rp = DATA / "ref" / hp.name
        if not rp.exists():
            missing.append(hp.stem)
            continue
        rows, stats = analyze_file(hp.stem, read_text(rp), read_text(hp))
        all_rows += rows
        all_stats.append(stats)
    if not all_stats:
        raise SystemExit("Heç bir yazı üçün həm referans, həm nəticə tapılmadı.")

    n_ref = sum(s["n_ref"] for s in all_stats)
    S = sum(s["S"] for s in all_stats); D = sum(s["D"] for s in all_stats); I = sum(s["I"] for s in all_stats)
    lines: list[str] = []
    P = lines.append
    P(f"Xəta analizi | nəticə qovluğu: {rdir.name} | rejim: {args.mode} | yazı: {len(all_stats)} | referans sözü: {n_ref}")
    P(f"Ümumi WER (cəmlənmiş): {100*(S+D+I)/n_ref:.1f}%   [əvəzlənmə {S}, buraxılma {D}, artıq söz {I}]")
    P("")
    P("Hər yazı üzrə:")
    P(f"{'yazı':<14}{'söz':>5}{'WER%':>7}{'əvəz':>6}{'burax':>7}{'artıq':>7}  ən uzun buraxılmış hissə / sondakı buraxılma")
    for s in all_stats:
        flag = "  <-- sonu itmiş ola bilər" if s["tail_del"] >= 8 else ""
        P(f"{s['id']:<14}{s['n_ref']:>5}{s['wer']:>7.1f}{s['S']:>6}{s['D']:>7}{s['I']:>7}  {s['longest_del']} söz / {s['tail_del']} söz{flag}")
    P("")
    P("Səhv növləri (bütün xətaların payı):")
    kinds = Counter()
    for _, kind, sub, *_ in all_rows:
        kinds[sub if kind == "əvəzlənmə" else kind] += 1
    total_err = sum(kinds.values())
    for k, v in kinds.most_common():
        P(f"  {v:>4}  {100*v/total_err:>5.1f}%  {k}")
    P("")
    for title, kind in (("Ən çox təkrarlanan əvəzlənmələr (referans -> model)", "əvəzlənmə"),):
        c = Counter((r, h) for _, k, _, r, h, _ in all_rows if k == kind)
        P(title + ":")
        for (r, h), v in c.most_common(15):
            P(f"  {v}x  {r}  ->  {h}")
    P("")
    P("Əvəzlənmə nümunələri növlər üzrə (hər növdən 12-yə qədər):")
    for kind in ["yalnız diakritik fərqi", "şəkilçi/forma fərqi (eyni kök)", "rəqəm",
                 "tamam fərqli söz (ad, xarici söz, səhv eşitmə)"]:
        ex = [(r, h) for _, k, sub, r, h, _ in all_rows if k == "əvəzlənmə" and sub == kind]
        P(f"  [{kind}]  cəmi {len(ex)}")
        for r, h in ex[:12]:
            P(f"      {r}  ->  {h}")
    P("")
    dels = Counter(r for _, k, _, r, _, _ in all_rows if k == "buraxılma")
    ins = Counter(h for _, k, _, _, h, _ in all_rows if k == "artıq söz")
    P("Ən çox buraxılan sözlər: " + ", ".join(f"{w}({n})" for w, n in dels.most_common(12)))
    P("Ən çox artıq əlavə olunan sözlər: " + ", ".join(f"{w}({n})" for w, n in ins.most_common(12)))
    if missing:
        P("")
        P("Referansı olmayan yazılar (analiz edilmədi): " + ", ".join(missing))

    text = "\n".join(lines)
    print(text)
    (rdir / f"error_analysis_{args.mode}.txt").write_text(text, encoding="utf-8")
    with (rdir / f"errors_{args.mode}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "tip", "alt_növ", "referans_sözü", "model_sözü", "referansda_mövqe"])
        w.writerows(all_rows)
    print(f"\nFayllar: {rdir}\\error_analysis_{args.mode}.txt və errors_{args.mode}.csv")


if __name__ == "__main__":
    main()
