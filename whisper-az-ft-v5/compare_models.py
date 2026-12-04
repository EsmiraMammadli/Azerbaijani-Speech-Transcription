"""
Bir neçə STT modelini EYNİ test yazılarında və EYNİ metrikdə müqayisə edir (Colab, GPU).

İstifadə:
    !python compare_models.py all_audios
    !python compare_models.py all_audios --models openai/whisper-large-v3 whisper-az-ft

Whisper-dan kənar modellər (AYRI Colab sessiyasında işlədin, aşağıya bax):
    !pip install -q omnilingual-asr        # fairseq2 gətirir, torch-u dəyişə bilər -> Whisper hissəsini pozmasın deyə ayrı sessiya
    !python compare_models.py all_audios --out model_comparison_nonwhisper.csv --models omniASR_CTC_300M omniASR_CTC_1B whisper-az-ft
    !python compare_models.py all_audios --out model_comparison_mms.csv --models nijatzeynalov/wav2vec2-large-mms-1b-azerbaijani-common_voice15.0
    # (facebook/wav2vec2-xls-r-300m kimi fine-tune olunmamış baza modellər mətn çıxarmaz; yalnız ASR üçün fine-tune olunmuş model adı verin)
Model adı "omniASR_" ilə başlayırsa Omnilingual ASR, HF-də Whisper deyilsə (wav2vec2/MMS, CTC) CTC yolu seçilir.
Eyni test yazıları və eyni metrik: nəticələr bir-biri ilə birbaşa müqayisə olunur (CTC modelləri durğu/böyük hərf yazmır, normallaşdırma bunu bərabərləşdirir).
Lisenziya: nijatzeynalov MMS modeli CC-BY-NC-4.0 (qeyri-kommersiya), yalnız müqayisə üçün.

Test yazıları fine_tune_v2.py ilə eynidir (test_groups.txt və ya defolt test zəngləri, yalnız yoxlanmış yazılar).
Beləcə "hazır Whisper" ilə "fine-tune olunmuş model" arasında dürüst müqayisə alırsınız.

Domen metriki üçün domain_terms.lex faylı lazımdır (Drive-da freight_asr qovluğunda və ya cari qovluqda).
Nəticə: ekranda cədvəl və model_comparison.csv (Drive qoşulubsa ora da kopyalanır).
"""
import argparse
import csv
import gc
import os
import shutil
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("audio_dir", nargs="?", default="all_audios")
ap.add_argument("--out", default="model_comparison.csv", help="nəticə CSV adı (üzərinə yazılmasın deyə dəyişin)")
ap.add_argument("--models", nargs="+", default=[
    "openai/whisper-large-v3",              # hazır Whisper
    "BuzzASR/azerbaijani",                  # large-v3 əsaslı, AZ üçün fine-tune
    "LocalDoc/azerbaijani-whisper-small",   # fine-tune-dan əvvəlki baza
    "whisper-az-ft",                        # sizin fine-tune olunmuş modeliniz (/content/whisper-az-ft)
])
ap.add_argument("--beams", type=int, default=1, help="beam search (məs. 5); yalnız Whisper modelləri")
ap.add_argument("--prompt", default="", help="domen sözləri ilə Whisper prompt (məs. 'paputu, 4 göz, prosta, karobka, reys')")
ARGS = ap.parse_args()

# fine_tune_v2.py-dəki eyni funksiyaları (normallaşdırma, WER, CER, rəqəm metriki, data yükləmə) təkrar istifadə edirik
sys.argv = ["fine_tune_v2.py", ARGS.audio_dir]
sys.path.insert(0, os.getcwd())
try:
    import fine_tune_v3 as ft  # noqa: E402  (--auto-test və init_test_groups yalnız v3-dədir)
except ImportError:
    import fine_tune_v2 as ft  # noqa: E402
if not hasattr(ft, "init_test_groups"):
    sys.exit("fine_tune_v3.py (və ya yeni fine_tune_v2.py) /content-də yoxdur. Drive-dan kopyalayın.")

ANTI_LOOP = {"no_repeat_ngram_size": 6, "max_new_tokens": 436}
DRIVE_DIR = ft.DRIVE_DIR


def _hf_pipe(name, **kw):
    import torch
    from transformers import pipeline
    try:
        return pipeline("automatic-speech-recognition", model=name, dtype=torch.float16, device=0, **kw)
    except TypeError:
        return pipeline("automatic-speech-recognition", model=name, torch_dtype=torch.float16, device=0, **kw)


def _write_wav(path, audio):
    import wave
    import numpy as np
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())


def make_runner(name):
    """Modelə uyğun 'audio (16 kHz float32) -> mətn' funksiyası qaytarır."""
    if name.startswith("omniASR_"):
        import tempfile
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
        from omnilingual_asr.models.wav2vec2_llama.lang_ids import supported_langs
        langs = list(supported_langs)
        lang = next((l for l in ("azj_Latn", "aze_Latn") if l in langs), None) or \
            next((l for l in langs if l.startswith("az")), None)
        print(f"  Omnilingual dil kodu: {lang}")
        pipe = ASRInferencePipeline(model_card=name)
        tmp = tempfile.mkdtemp()

        def run(audio):
            p = os.path.join(tmp, "x.wav")
            _write_wav(p, audio)
            try:
                return pipe.transcribe([p], lang=[lang], batch_size=1)[0]
            except TypeError:
                return pipe.transcribe([p], batch_size=1)[0]
        return run, lambda: shutil.rmtree(tmp, ignore_errors=True)

    from transformers import AutoConfig
    try:
        mtype = AutoConfig.from_pretrained(name).model_type
    except Exception:
        mtype = "whisper"   # lokal qovluq (whisper-az-ft) və s.
    if mtype == "whisper":
        asr = _hf_pipe(name, chunk_length_s=30)
        extra = {"num_beams": ARGS.beams} if ARGS.beams > 1 else {}
        if ARGS.prompt:
            try:
                _pid = asr.tokenizer.get_prompt_ids(ARGS.prompt, return_tensors="pt").to(asr.device)
                extra["prompt_ids"] = _pid
                extra["max_new_tokens"] = 440 - int(_pid.shape[-1]) - 8   # prompt + yeni tokenlər 448-dən çox olmasın
            except Exception as e:
                print("  prompt dəstəklənmir:", e)

        def run(audio):
            try:
                res = asr(audio, generate_kwargs={"language": "azerbaijani", "task": "transcribe", **ANTI_LOOP, **extra})
            except Exception:
                res = asr(audio, generate_kwargs={**ANTI_LOOP, **extra})
            return res["text"]
        return run, lambda: None

    # wav2vec2 / MMS / XLS-R (CTC): generate_kwargs yoxdur
    asr = _hf_pipe(name)
    if name.lower().endswith("/mms-1b-all"):
        # çoxdilli MMS: Azərbaycan adapteri lazımdır (kod: azj-script_latin)
        try:
            asr.tokenizer.set_target_lang("azj-script_latin")
            asr.model.load_adapter("azj-script_latin")
        except Exception as e:
            print(f"  XƏBƏRDARLIQ: Azərbaycan adapteri yüklənmədi ({e}); nəticə etibarsız ola bilər.")

    def run(audio):
        return asr({"raw": audio, "sampling_rate": 16000})["text"]
    return run, lambda: None


def main():
    import torch

    if not torch.cuda.is_available():
        sys.exit("GPU yoxdur. Runtime -> Change runtime type -> T4 GPU seçin.")

    ft.init_test_groups()
    ft.init_lexicon()
    items = ft.collect()
    _, test, _ = ft.split(items)
    print(f"\nTest: {len(test)} yazı, {sum(len(ft.normalize(t['text']).split()) for t in test)} söz\n")

    refs = [t["text"] for t in test]
    summary, rows = [], []
    for name in ARGS.models:
        print(f"=== {name} ===")
        try:
            run, cleanup = make_runner(name)
        except Exception as e:
            print(f"  YÜKLƏNMƏDİ: {type(e).__name__}: {e}\n")
            continue
        t0 = time.time()
        hyps = []
        for t in test:
            try:
                hyp = run(t["audio"]).strip()
            except Exception as e:
                hyp = f"[XƏTA: {e}]"
            hyps.append(hyp)
            rows.append([name, t["name"], t["text"], hyp])
        secs = time.time() - t0
        n_err = sum(h.startswith("[XƏTA") for h in hyps)
        if n_err:
            print(f"  DİQQƏT: {n_err}/{len(hyps)} yazıda xəta oldu, nəticə etibarsızdır. İlk xəta: {next(h for h in hyps if h.startswith('[XƏTA'))}")
        w, c, n = ft.wer(refs, hyps), ft.cer(refs, hyps), ft.num_acc(refs, hyps)
        d, d_hit, d_tot = ft.domain_acc(refs, hyps)
        summary.append((name, w, c, n, d, d_hit, d_tot, secs / len(test)))
        dom_txt = f"  domen {d_hit}/{d_tot} ({d:.0f}%)" if d_tot else ""
        print(f"  WER {w:.1f}%  CER {c:.1f}%  rəqəm {n:.0f}%{dom_txt}  ({secs / len(test):.1f} san./yazı)\n")
        cleanup()
        del run
        gc.collect()
        torch.cuda.empty_cache()

    with open(ARGS.out, "w", newline="", encoding="utf-8-sig") as fh:
        w_ = csv.writer(fh)
        w_.writerow(["model", "fayl", "doğru_mətn", "nəticə"])
        w_.writerows(rows)
    if os.path.isdir(DRIVE_DIR):
        shutil.copy2(ARGS.out, os.path.join(DRIVE_DIR, os.path.basename(ARGS.out)))

    print("=" * 70)
    print(f"{'model':40s} {'WER':>6s} {'CER':>6s} {'rəqəm':>6s} {'domen':>12s} {'san/yazı':>9s}")
    for name, w, c, n, d, d_hit, d_tot, s in sorted(summary, key=lambda x: x[1]):
        dom = f"{d_hit}/{d_tot} {d:.0f}%" if d_tot else "-"
        print(f"{name[-40:]:40s} {w:5.1f}% {c:5.1f}% {n:5.0f}% {dom:>12s} {s:8.1f}")
    print(f"\nTest: {len(test)} yazı. Nəticə: {ARGS.out}")


if __name__ == "__main__":
    main()
