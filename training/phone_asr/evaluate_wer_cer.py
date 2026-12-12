"""Testdə baza və LoRA modelini eyni kliplərdə WER/CER ilə müqayisə edir."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import jiwer
import numpy as np

from az_common import (load_lexicon, load_lexicon_variants, load_manifest, model_version, normalize,
                       read_wav16, term_matcher, whisper_generate)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def transcribe_model(spec: str, revision: str | None, rows: list[dict], beams: int, batch: int) -> list[str]:
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    options = model_version(spec, revision)
    print(f"  Model yüklənir: {spec} ({device})", flush=True)
    processor = WhisperProcessor.from_pretrained(spec, **options)
    model = WhisperForConditionalGeneration.from_pretrained(spec, dtype=dtype, **options).to(device).eval()
    model.generation_config.forced_decoder_ids = None
    hyps = []
    start = time.perf_counter()
    with torch.inference_mode():
        for index in range(0, len(rows), batch):
            audio = [read_wav16(row["path"]) for row in rows[index:index + batch]]
            inputs = processor.feature_extractor(
                audio, sampling_rate=16000, return_attention_mask=True, return_tensors="pt",
            )
            hyps.extend(whisper_generate(
                model, processor, inputs.input_features.to(device, dtype=dtype), inputs.attention_mask.to(device), beams,
            ))
            print(f"    {len(hyps)}/{len(rows)} klip ({time.perf_counter() - start:.0f} s)", end="\r", flush=True)
    print()
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return hyps


def read_hyp_dir(folder: Path, rows: list[dict]) -> list[str]:
    hypotheses = []
    for row in rows:
        path = folder / f"{Path(row['audio']).stem}.txt"
        if not path.is_file():
            raise SystemExit(f"{path} tapılmadı. Hər test klipi üçün eyni adlı .txt faylı lazımdır.")
        hypotheses.append(path.read_text(encoding="utf-8-sig"))
    return hypotheses


def cache_key(spec: str, revision: str | None, audio: list[dict], beams: int, batch: int) -> dict:
    local = Path(spec)
    files = {}
    if local.is_dir():
        for path in sorted(local.glob("*")):
            if path.is_file():
                info = path.stat()
                files[path.name] = [info.st_size, info.st_mtime_ns]
    return {"model": str(local.resolve()) if local.is_dir() else spec,
            **model_version(spec, revision), "files": files, "beams": beams, "batch": batch, "audio": audio}


def clip_stats(ref: str, hyp: str) -> dict:
    words = jiwer.process_words(ref, hyp)
    characters = jiwer.process_characters(ref, hyp)
    return {
        "w_err": words.substitutions + words.deletions + words.insertions,
        "w_n": words.hits + words.substitutions + words.deletions,
        "w_sub": words.substitutions, "w_del": words.deletions, "w_ins": words.insertions,
        "c_err": characters.substitutions + characters.deletions + characters.insertions,
        "c_n": characters.hits + characters.substitutions + characters.deletions,
    }


def interval(samples: np.ndarray) -> list[float] | None:
    return np.percentile(samples, [2.5, 97.5]).tolist() if len(samples) else None


def pct(rate: float) -> str:
    return f"{100 * rate:.1f}%"


def format_interval(bounds: list[float] | None, delta: bool = False) -> str:
    if bounds is None:
        return "—"
    if delta:
        return f"{100 * bounds[0]:+.1f} … {100 * bounds[1]:+.1f} pp"
    return f"{pct(bounds[0])} … {pct(bounds[1])}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=Path("test.csv"))
    parser.add_argument("--audio-root", type=Path)
    parser.add_argument("--run-dir", type=Path, help="finetune_whisper.py-nin models/<run> qovluğu")
    parser.add_argument("--system", action="append", default=[], metavar="AD=MODEL|hyp:QOVLUQ",
                        help="birinci sistem baza sayılır. --run-dir veriləndə əlavə sistem kimi işləyir.")
    parser.add_argument("--lexicon", type=Path)
    parser.add_argument("--beams", type=int, help="defolt: təlim run.json-dan və ya 5")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--no-numwords", action="store_true")
    parser.add_argument("--boots", type=int, default=5000)
    parser.add_argument("--limit", type=int, default=0, help="ilk N kliplə texniki yoxlama")
    parser.add_argument("--out", type=Path, default=Path("eval_out"))
    parser.add_argument("--reuse-hyp", action="store_true", help="eyni model, audio və parametrlə tam keş varsa istifadə et")
    args = parser.parse_args()
    systems = []
    run_beams = 5
    if args.run_dir:
        run = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
        merged = args.run_dir / "merged"
        if not (merged / "config.json").is_file() or not run.get("best_epoch"):
            parser.error(f"{args.run_dir}: tamamlanmış təlim və birləşdirilmiş model tapılmadı.")
        systems.extend([("base", run["model_id"], run["revision"]), ("finetuned", str(merged), None)])
        run_beams = run["beams"]
    beams = args.beams if args.beams is not None else run_beams
    if min(beams, args.batch, args.boots) < 1 or args.limit < 0:
        parser.error("Beam, batch və bootstrap təkrarları müsbət, limit isə sıfır və ya müsbət olmalıdır.")
    for entry in args.system:
        name, _, spec = entry.partition("=")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or not spec.strip():
            parser.error(f"Yanlış --system: {entry}. AD=MODEL və ya AD=hyp:QOVLUQ gözlənilir.")
        systems.append((name, spec.strip(), None))
    if not systems or len({name for name, _, _ in systems}) != len(systems):
        parser.error("--run-dir və ya fərqli adları olan --system dəyərləri verin.")

    has_models = any(not spec.startswith("hyp:") for _, spec, _ in systems)
    rows = load_manifest(args.test, args.audio_root, require_audio=has_models)
    if args.limit:
        rows = rows[:args.limit]
    if not rows or any(row.get("split", "test") != "test" for row in rows):
        raise SystemExit("Test manifesti boşdur və ya başqa bölgüyə məxsus klip var.")
    normalize_numbers = not args.no_numwords
    refs = [normalize(row["text"], normalize_numbers) for row in rows]
    if not all(refs):
        raise SystemExit("Test manifestində boş normallaşdırılmış referans var. Dataset-i yenidən qurun.")
    group_names = sorted({row["group"] for row in rows})
    group_index = {group: i for i, group in enumerate(group_names)}
    clip_groups = [group_index[row["group"]] for row in rows]
    num_groups = len(group_names)
    # Hər replikada bütün klipləri ilə birgə eyni zənglər bütün sistemlər üçün seçilir.
    indices = (np.random.default_rng(0).integers(0, num_groups, size=(args.boots, num_groups))
               if num_groups > 1 else np.empty((0, 1), dtype=int))
    word_count = sum(len(ref.split()) for ref in refs)
    print(f"Test: {len(rows)} klip | {num_groups} zəng | {word_count} söz", flush=True)

    count_terms = None
    if args.lexicon:
        terms = load_lexicon(args.lexicon, normalize_numbers)
        aliases = load_lexicon_variants(args.lexicon, normalize_numbers)
        count_terms = term_matcher(terms, aliases)
    audio = [{"clip": row["audio"], "sha256": hashlib.sha256(row["path"].read_bytes()).hexdigest()}
             for row in rows] if has_models else []
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    samples = {}
    for name, spec, revision in systems:
        print(f"\n[{name}]", flush=True)
        hyp_dir = out / f"hyp_{name}"
        metadata = out / f"cache_{name}.json"
        if spec.startswith("hyp:"):
            hyps = read_hyp_dir(Path(spec[4:]), rows)
            metadata.unlink(missing_ok=True)
        else:
            key = cache_key(spec, revision, audio, beams, args.batch)
            if args.reuse_hyp and metadata.is_file() and json.loads(metadata.read_text(encoding="utf-8")) == key and all(
                (hyp_dir / f"{Path(row['audio']).stem}.txt").is_file() for row in rows
            ):
                print("  Keşdəki transkriptlər istifadə olundu.", flush=True)
                hyps = read_hyp_dir(hyp_dir, rows)
            else:
                metadata.unlink(missing_ok=True)
                hyps = transcribe_model(spec, revision, rows, beams, args.batch)

        if len(hyps) != len(rows):
            raise RuntimeError(f"{name}: alınan transkript sayı test kliplərinin sayına bərabər deyil.")
        hyp_dir.mkdir(exist_ok=True)
        for row, hyp in zip(rows, hyps, strict=True):
            (hyp_dir / f"{Path(row['audio']).stem}.txt").write_text(hyp, encoding="utf-8")
        if not spec.startswith("hyp:"):
            metadata.write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")

        normalized = [normalize(hyp, normalize_numbers) for hyp in hyps]
        stats = [clip_stats(ref, hyp) for ref, hyp in zip(refs, normalized, strict=True)]
        with (out / f"clips_{name}.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["clip", "group", "ref", "hyp", "words", "word_errors", "wer_%", "sub", "del", "ins", "cer_%"])
            for row, ref, hyp, stat in zip(rows, refs, normalized, stats, strict=True):
                writer.writerow([Path(row["audio"]).stem, row["group"], ref, hyp, stat["w_n"], stat["w_err"],
                                 round(100 * stat["w_err"] / stat["w_n"], 2),
                                 stat["w_sub"], stat["w_del"], stat["w_ins"], round(100 * stat["c_err"] / stat["c_n"], 2)])

        result = {"sub": sum(s["w_sub"] for s in stats), "dele": sum(s["w_del"] for s in stats),
                  "ins": sum(s["w_ins"] for s in stats), "ref_words": word_count,
                  "empty_outputs": sum(not text for text in normalized)}
        summary[name] = result
        samples[name] = {}
        for metric, unit in (("wer", "w"), ("cer", "c")):
            errors = np.bincount(clip_groups, weights=[stat[f"{unit}_err"] for stat in stats])
            totals = np.bincount(clip_groups, weights=[stat[f"{unit}_n"] for stat in stats])
            result[metric] = float(errors.sum() / totals.sum())
            bootstrap = errors[indices].sum(axis=1) / totals[indices].sum(axis=1)
            samples[name][metric] = bootstrap
            result[f"{metric}_ci"] = interval(bootstrap)
            result[f"per_call_{metric}"] = {group: float(errors[i] / totals[i]) for i, group in enumerate(group_names)}
        result["too_long"] = [
            Path(row["audio"]).stem for row, ref, hyp in zip(rows, refs, normalized, strict=True)
            if len(hyp.split()) > 2 * len(ref.split()) + 5
        ]
        if count_terms is not None:
            reference_count, hit_count = Counter(), Counter()
            for ref, hyp in zip(refs, normalized, strict=True):
                expected = count_terms(ref)
                reference_count.update(expected)
                hit_count.update(expected & count_terms(hyp))
            result["terms_total"] = reference_count.total()
            result["terms_hit"] = hit_count.total()
            result["terms_recall"] = hit_count.total() / reference_count.total() if reference_count else None
            result["terms_missed_top"] = (reference_count - hit_count).most_common(10)

    base = systems[0][0]
    for name, _, _ in systems[1:]:
        comparisons = {}
        for metric in ("wer", "cer"):
            comparisons[f"delta_{metric}"] = summary[name][metric] - summary[base][metric]
            comparisons[f"delta_{metric}_ci"] = interval(samples[name][metric] - samples[base][metric])
        comparisons["delta_ci"] = comparisons["delta_wer_ci"]  # əvvəlki JSON istehlakçıları üçün
        summary[name]["vs_base"] = comparisons

    report = ["# WER və CER hesabatı", "",
              f"**{len(rows)} klip · {num_groups} zəng · {word_count} söz**",
              f"Beam {beams}. Durğu işarələri çıxarılıb, hərflər kiçildilib. "
              f"Rəqəmlərin sözə çevrilməsi {'aktivdir' if normalize_numbers else 'sönülüdür'}. CER boşluqları da sayır.",
              f"95% aralıqlar zəng üzrə {args.boots} bootstrap təkrarından hesablanır. "
              "Zəng sayı az olanda aralıqları ehtiyatla şərh edin.", "",
              "| Sistem | WER | 95% aralıq | CER | 95% aralıq | Əvəz / Silmə / Əlavə | Boş çıxış |",
              "|---|---|---|---|---|---|---|"]
    for name, _, _ in systems:
        result = summary[name]
        report.append(f"| {name} | {pct(result['wer'])} | {format_interval(result['wer_ci'])} | "
                      f"{pct(result['cer'])} | {format_interval(result['cer_ci'])} | "
                      f"{result['sub']} / {result['dele']} / {result['ins']} | {result['empty_outputs']} |")
    if len(systems) > 1:
        report.extend(["", f"## `{base}` ilə cüt müqayisə", "",
                       "| Sistem | WER fərqi | 95% aralıq | CER fərqi | 95% aralıq |",
                       "|---|---|---|---|---|"])
        for name, _, _ in systems[1:]:
            diff = summary[name]["vs_base"]
            report.append(f"| {name} | {100 * diff['delta_wer']:+.1f} pp | "
                          f"{format_interval(diff['delta_wer_ci'], delta=True)} | {100 * diff['delta_cer']:+.1f} pp | "
                          f"{format_interval(diff['delta_cer_ci'], delta=True)} |")
        report.extend(["", "Mənfi fərq daha az səhv deməkdir. Aralıq 0-ı əhatə edirsə, bu testdə fərq qeyri-müəyyəndir."])
    if count_terms is not None:
        report.extend(["", "## Domen terminlərinin tapılma faizi", "",
                       "| Sistem | Tapılan / cəmi | Faiz | Ən çox buraxılanlar |", "|---|---|---|---|"])
        for name, _, _ in systems:
            result = summary[name]
            recall = "—" if result["terms_recall"] is None else pct(result["terms_recall"])
            missed = ", ".join(f"{term} ({count})" for term, count in result["terms_missed_top"][:6])
            report.append(f"| {name} | {result['terms_hit']} / {result['terms_total']} | {recall} | {missed} |")
    report.extend(["", "## Zəng üzrə WER", "",
                   "| Zəng | " + " | ".join(name for name, _, _ in systems) + " |",
                   "|---|" + "---|" * len(systems)])
    for group in group_names:
        report.append(f"| {group} | " + " | ".join(pct(summary[name]["per_call_wer"][group]) for name, _, _ in systems) + " |")
    report.append("")

    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "evaluation.json").write_text(json.dumps({
        "test_sha256": hashlib.sha256(args.test.read_bytes()).hexdigest(),
        "systems": systems, "beams": beams, "batch": args.batch, "numwords": normalize_numbers,
        "bootstrap_unit": "call", "bootstrap_repeats": args.boots, "limit": args.limit,
        "clips": len(rows), "calls": num_groups,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Hazır: {out / 'report.md'} və {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
