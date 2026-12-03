"""AzSpeech AI: audionun SONUNDAKI sözlərin itib-itmədiyini ölçür (final-word recall).

İstifadə (layihə qovluğunda, (.venv) aktivkən):
    python evaluation\\tail_check.py --results-dir results\\20261026_094104_dev
    python evaluation\\tail_check.py --results-dir results\\20261026_094104_dev --k 3

Hər fayl üçün referansın son K sözünün neçəsinin modelin çıxışının son hissəsində olduğuna baxır.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from normalize_azerbaijani import normalize  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATA = ROOT / "data"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--mode", default="off")
    ap.add_argument("--k", type=int, default=2, help="sonuncu neçə söz yoxlansın")
    a = ap.parse_args()

    hyp_dir = Path(a.results_dir) / f"hyp_{a.mode}"
    if not hyp_dir.exists():
        raise SystemExit(f"{hyp_dir} tapılmadı (bu qovluqda hyp_{a.mode} yoxdur).")

    total = found = 0
    lost: list[str] = []
    for hp in sorted(hyp_dir.glob("*.txt")):
        rp = DATA / "ref" / hp.name
        if not rp.exists():
            continue
        ref = normalize(rp.read_text(encoding="utf-8-sig")).split()
        hyp = normalize(hp.read_text(encoding="utf-8-sig")).split()
        if len(ref) < a.k + 2:
            continue
        tail_ref = ref[-a.k:]
        tail_hyp = set(hyp[-(a.k + 3):])          # çıxışın sonuna bir az boşluq veririk
        hit = sum(w in tail_hyp for w in tail_ref)
        total += a.k
        found += hit
        if hit < a.k:
            lost.append(f"{hp.stem:14s} ref sonu: {' '.join(tail_ref):28s} | model sonu: {' '.join(hyp[-(a.k + 1):])}")

    print(f"Son {a.k} sözün tapılma faizi: {found}/{total} = {100 * found / max(total, 1):.1f}%")
    print(f"Sonu səhv olan fayllar: {len(lost)}")
    for line in lost:
        print("  " + line)


if __name__ == "__main__":
    main()
