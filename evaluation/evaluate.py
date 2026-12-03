"""AzSpeech AI: qiymətləndirmə (Phase 3). WER, CER, söz dəqiqliyi və RTF kateqoriya üzrə.

İstifadə (layihə qovluğunda, (.venv) aktivkən):

  # 1) Modeli işlədib dev dəstini ölç (rejim: səs-küy azaltma deaktiv)
  python evaluation\\evaluate.py

  # 2) Xam vs təmizlənmiş müqayisə (eyni dev dəstində)
  python evaluation\\evaluate.py --modes off on

  # 3) Modeli işlətmədən, artıq yaranmış data\\hyp mətnlərini ölç (sürətli, RTF olmur)
  python evaluation\\evaluate.py --from-hyp data\\hyp

  # 4) YEKUN test ölçməsi. Yalnız Phase 5-in sonunda, bir dəfə.
  python evaluation\\evaluate.py --split test --final

Giriş: data\\split.txt ("fayl_adı dev|test" sətirləri), data\\ref\\*.txt, data\\audio\\*.
Kateqoriya fayl adının ilk hissəsindən oxunur (telefon_05 -> telefon).
Alternativ: --manifest fayl.csv (sütunlar: id,category,split,audio,ref).

Hesablama: WER və CER kateqoriya daxilində cəmlənmiş xəta sayından hesablanır
(bütün sözlərdə cəmi xəta / cəmi referans sözü), faylların WER-lərinin ortası DEYİL.
Söz dəqiqliyi = (1 - WER) x 100. WER 100%-dən yuxarı ola bilər, onda dəqiqlik mənfi
çıxır və olduğu kimi göstərilir.
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import jiwer  # noqa: E402

import config  # noqa: E402
from normalize_azerbaijani import count_unclear, normalize  # noqa: E402

DATA = ROOT / "data"
TARGET_ACCURACY = 85.0
MIN_WORDS_FOR_EVIDENCE = 300     # bundan az referans sözü olan nəticə az dəlildir

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ------------------------------------------------------------------ giriş faylları
def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise SystemExit(f"{path} UTF-8 deyil. Notepad-də 'Save As' -> Encoding: UTF-8 seçib yenidən saxlayın.")


def find_audio(file_id: str) -> Path | None:
    audio_dir = DATA / "audio"
    if not audio_dir.exists():
        return None
    for p in sorted(audio_dir.iterdir()):
        if p.stem == file_id and p.suffix.lower() in config.ALLOWED_EXTENSIONS:
            return p
    return None


def category_of(file_id: str) -> str:
    return file_id.split("_")[0]


def read_split_file(path: Path) -> dict[str, str]:
    items: dict[str, str] = {}
    for n, line in enumerate(read_text(path).splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2 or parts[1].lower() not in ("dev", "test"):
            raise SystemExit(f"{path.name}, sətir {n}: format 'fayl_adı dev' və ya 'fayl_adı test' olmalıdır, tapıldı: {line!r}")
        name = Path(parts[0]).stem
        if name in items:
            raise SystemExit(f"{path.name}: {name!r} iki dəfə yazılıb.")
        items[name] = parts[1].lower()
    return items


def load_manifest(manifest_csv: str | None) -> list[dict]:
    entries: list[dict] = []
    if manifest_csv:
        with open(manifest_csv, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                fid = row["id"].strip()
                split = row["split"].strip().lower()
                if split not in ("dev", "test"):
                    raise SystemExit(f"Manifest: {fid!r} üçün split 'dev' və ya 'test' olmalıdır, tapıldı: {split!r}")
                entries.append({
                    "id": fid,
                    "category": (row.get("category") or "").strip() or category_of(fid),
                    "split": split,
                    "audio": ROOT / row["audio"] if row.get("audio") else find_audio(fid),
                    "ref": ROOT / row["ref"] if row.get("ref") else DATA / "ref" / f"{fid}.txt",
                })
        return entries

    split_file = DATA / "split.txt"
    if not split_file.exists():
        raise SystemExit(f"{split_file} tapılmadı. Phase 1.5-in 6-cı addımına görə hər sətirdə 'fayl_adı dev|test' yazın.")
    for fid, split in read_split_file(split_file).items():
        entries.append({"id": fid, "category": category_of(fid), "split": split,
                        "audio": find_audio(fid), "ref": DATA / "ref" / f"{fid}.txt"})
    return entries


# ------------------------------------------------------------------ hipotezlərin alınması
def hyps_from_folder(entries: list[dict], folder: Path) -> dict[str, dict]:
    out = {}
    for e in entries:
        p = folder / f"{e['id']}.txt"
        if p.exists():
            out[e["id"]] = {"text": read_text(p), "dur": None, "proc": None, "warn": ""}
    return out


def hyps_from_model(entries: list[dict], mode: str, save_dir: Path) -> dict[str, dict]:
    from src.transcription_pipeline import get_asr, transcribe_azerbaijani   # ağır import yalnız burada

    get_asr().load()
    save_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for e in entries:
        if e["audio"] is None or not Path(e["audio"]).exists():
            print(f"[XƏTA] {e['id']}: audio tapılmadı (data\\audio)")
            continue
        try:
            r = transcribe_azerbaijani(str(e["audio"]), mode)
        except Exception as ex:   # bir fayl xətalı olsa, qalanları davam etsin
            print(f"[XƏTA] {e['id']}: {ex}")
            continue
        (save_dir / f"{e['id']}.txt").write_text(r.text, encoding="utf-8")
        out[e["id"]] = {"text": r.text, "dur": r.audio_duration_s, "proc": r.processing_time_s,
                        "warn": r.warnings[0] if r.warnings else ""}
        print(f"[OK] {mode}: {e['id']}  {r.audio_duration_s:.0f} s, RTF {r.real_time_factor:.2f}"
              + (f"  ⚠ {r.warnings[0]}" if r.warnings else ""))
    return out


# ------------------------------------------------------------------ hesablama
def score(pairs: list[tuple[str, str]]) -> dict:
    """pairs: [(normallaşmış_referans, normallaşmış_hipotez), ...]. Xətalar cəmlənir."""
    refs = [r for r, _ in pairs]
    hyps = [h for _, h in pairs]
    w = jiwer.process_words(refs, hyps)
    c = jiwer.process_characters(refs, hyps)
    return {"n_ref": w.hits + w.substitutions + w.deletions, "wer": w.wer, "cer": c.cer,
            "S": w.substitutions, "D": w.deletions, "I": w.insertions}


def evaluate_mode(entries: list[dict], hyps: dict[str, dict]) -> tuple[list[dict], list[str]]:
    rows, problems = [], []
    for e in entries:
        h = hyps.get(e["id"])
        if h is None:
            problems.append(f"{e['id']}: hipotez yoxdur, ölçməyə daxil edilmədi")
            continue
        if not Path(e["ref"]).exists():
            problems.append(f"{e['id']}: referans faylı yoxdur ({e['ref']}), ölçməyə daxil edilmədi")
            continue
        ref_raw = read_text(Path(e["ref"]))
        ref, hyp = normalize(ref_raw), normalize(h["text"])
        if not ref:
            problems.append(f"{e['id']}: referans boşdur, ölçməyə daxil edilmədi")
            continue
        s = score([(ref, hyp)])
        rows.append({**e, **s, "ref_n": ref, "hyp_n": hyp, "dur": h["dur"], "proc": h["proc"],
                     "unclear": count_unclear(ref_raw), "same": ref == hyp, "warn": h["warn"]})
    return rows, problems


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    cats = sorted({r["category"] for r in rows})
    for cat in cats + ["ÜMUMİ"]:
        grp = rows if cat == "ÜMUMİ" else [r for r in rows if r["category"] == cat]
        if not grp:
            continue
        s = score([(r["ref_n"], r["hyp_n"]) for r in grp])
        have_time = all(r["dur"] for r in grp)
        dur = sum(r["dur"] for r in grp) if have_time else None
        rtf = sum(r["proc"] for r in grp) / dur if have_time and dur else None
        out.append({"category": cat, "n": len(grp), "dur_min": dur / 60 if dur else None, "rtf": rtf,
                    "accuracy": (1 - s["wer"]) * 100, **s})
    return out


def note_for(s: dict) -> str:
    notes = []
    if s["category"] != "ÜMUMİ":
        notes.append("hədəfə çatır" if s["accuracy"] >= TARGET_ACCURACY else "hədəfə çatmır")
    if s["n_ref"] < MIN_WORDS_FOR_EVIDENCE:
        notes.append(f"az dəlil (<{MIN_WORDS_FOR_EVIDENCE} söz)")
    if s["wer"] > 1:
        notes.append("WER>100%")
    return "; ".join(notes)


def print_table(summary: list[dict], title: str) -> None:
    print(f"\n=== {title} ===")
    head = f"{'Kateqoriya':<12}{'Yazı':>5}{'Müddət dəq':>12}{'Söz':>6}{'WER %':>8}{'CER %':>8}{'Dəqiqlik %':>12}{'RTF':>7}  Qeyd"
    print(head)
    print("-" * len(head))
    for s in summary:
        dur = f"{s['dur_min']:.1f}" if s["dur_min"] is not None else "—"
        rtf = f"{s['rtf']:.2f}" if s["rtf"] is not None else "—"
        print(f"{s['category']:<12}{s['n']:>5}{dur:>12}{s['n_ref']:>6}{s['wer'] * 100:>8.1f}{s['cer'] * 100:>8.1f}"
              f"{s['accuracy']:>12.1f}{rtf:>7}  {note_for(s)}")


def print_comparison(all_summaries: dict[str, list[dict]]) -> None:
    modes = list(all_summaries)
    cats = [s["category"] for s in all_summaries[modes[0]]]
    print("\n=== Rejimlərin müqayisəsi (söz dəqiqliyi %, eyni yazılarda) ===")
    print(f"{'Kateqoriya':<12}" + "".join(f"{m:>10}" for m in modes))
    for cat in cats:
        vals = []
        for m in modes:
            s = next((x for x in all_summaries[m] if x["category"] == cat), None)
            vals.append(f"{s['accuracy']:>10.1f}" if s else f"{'—':>10}")
        print(f"{cat:<12}" + "".join(vals))
    print("Rejimlər: off = səs-küy azaltma deaktiv, on = aktiv, auto = avtomatik.")


def write_csvs(out_dir: Path, all_rows: dict[str, list[dict]], all_summaries: dict[str, list[dict]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_file.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "id", "category", "split", "ref_words", "substitutions", "deletions", "insertions",
                    "wer_pct", "cer_pct", "accuracy_pct", "audio_s", "rtf", "unclear_marks", "ref_equals_hyp"])
        for mode, rows in all_rows.items():
            for r in rows:
                rtf = r["proc"] / r["dur"] if r["dur"] else ""
                w.writerow([mode, r["id"], r["category"], r["split"], r["n_ref"], r["S"], r["D"], r["I"],
                            f"{r['wer'] * 100:.1f}", f"{r['cer'] * 100:.1f}", f"{(1 - r['wer']) * 100:.1f}",
                            f"{r['dur']:.1f}" if r["dur"] else "", f"{rtf:.3f}" if rtf != "" else "",
                            r["unclear"], r["same"]])
    with open(out_dir / "summary.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "category", "files", "minutes", "ref_words", "wer_pct", "cer_pct", "accuracy_pct", "rtf"])
        for mode, summ in all_summaries.items():
            for s in summ:
                w.writerow([mode, s["category"], s["n"], f"{s['dur_min']:.2f}" if s["dur_min"] is not None else "",
                            s["n_ref"], f"{s['wer'] * 100:.1f}", f"{s['cer'] * 100:.1f}",
                            f"{s['accuracy']:.1f}", f"{s['rtf']:.3f}" if s["rtf"] is not None else ""])


# ------------------------------------------------------------------ əsas
def main() -> None:
    ap = argparse.ArgumentParser(description="AzSpeech AI qiymətləndirmə")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--final", action="store_true", help="test dəstini ölçməyə icazə (yalnız yekun ölçmə üçün)")
    ap.add_argument("--modes", nargs="+", choices=["off", "on", "auto"], default=["off"],
                    help="səs-küy azaltma rejimləri (modeli işlədəndə)")
    ap.add_argument("--from-hyp", metavar="QOVLUQ", help="modeli işlətmə, bu qovluqdakı hazır .txt nəticələri ölç")
    ap.add_argument("--manifest", metavar="CSV", help="split.txt əvəzinə CSV manifest")
    args = ap.parse_args()

    if args.split in ("test", "all") and not args.final:
        raise SystemExit("test dəsti yalnız yekun ölçmə üçündür (Phase 5-in sonu, bir dəfə). "
                         "Parametr seçərkən --split dev işlədin. Həqiqətən yekun ölçmədirsə --final əlavə edin.")

    entries = [e for e in load_manifest(args.manifest) if args.split == "all" or e["split"] == args.split]
    if not entries:
        raise SystemExit(f"'{args.split}' dəstində heç bir fayl yoxdur. data\\split.txt faylını yoxlayın.")
    print(f"Dəst: {args.split}, {len(entries)} fayl: " + ", ".join(e["id"] for e in entries))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "results" / f"{stamp}_{args.split}"
    all_rows: dict[str, list[dict]] = {}
    all_summaries: dict[str, list[dict]] = {}
    all_problems: list[str] = []

    if args.from_hyp:
        folder = Path(args.from_hyp)
        if not folder.is_absolute() and not folder.exists():
            folder = ROOT / folder
        runs = {"hazır": hyps_from_folder(entries, folder)}
    else:
        runs = {mode: hyps_from_model(entries, mode, out_dir / f"hyp_{mode}") for mode in args.modes}

    for label, hyps in runs.items():
        rows, problems = evaluate_mode(entries, hyps)
        all_problems += [f"[{label}] {p}" for p in problems]
        if not rows:
            continue
        all_rows[label] = rows
        all_summaries[label] = summarize(rows)
        print_table(all_summaries[label], f"Nəticə, rejim: {label}")

    if len(all_summaries) > 1:
        print_comparison(all_summaries)

    suspicious = sorted({r["id"] for rows in all_rows.values() for r in rows if r["same"]})
    if suspicious:
        print("\n⚠ Bu fayllarda referans modelin çıxışı ilə eynidir (WER 0): " + ", ".join(suspicious))
        print("  Referans hələ düzəldilməyib ola bilər. Düzəldilməmiş referansla ölçmə nəticəni saxta yaxşı göstərir.")
    unclear = sum(r["unclear"] for rows in list(all_rows.values())[:1] for r in rows)
    if unclear:
        print(f"\nQeyd: referanslarda {unclear} ədəd [?] var. Bu yerlər ölçmədən çıxarılır, "
              "modelin orada yazdığı sözlər isə artıq söz (insertion) sayılır.")
    if all_problems:
        print("\nProblemlər:")
        for p in all_problems:
            print("  - " + p)
    if all_rows:
        print("\nQeydlər: WER kateqoriya daxilində cəmlənmiş xətalardan hesablanır. Kiçik dəstdə fərqlər təsadüf ola bilər.")
        if not args.from_hyp:
            print("RTF: ilk fayl modelin 'istiləşməsi' səbəbindən bir az şişirdilmiş ola bilər.")
        write_csvs(out_dir, all_rows, all_summaries)
        print(f"Nəticə faylları: {out_dir}")
    else:
        print("\nÖlçülə bilən fayl yoxdur.")


if __name__ == "__main__":
    main()
