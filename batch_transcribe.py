"""Qovluqdakı bütün audioları çevirir və redaktə üçün referans şablonları yaradır.

İstifadə (layihə qovluğunda, (.venv) aktivkən):
    python batch_transcribe.py

Qovluq quruluşu (özü yaradılır):
    data/audio/   ← bura audio fayllarınızı qoyun (.wav .mp3 .m4a .ogg .flac .webm)
    data/hyp/     ← modelin çıxışı (hər dəfə yenilənir)
    data/ref/     ← SİZİN düzəltdiyiniz düzgün mətn (şablon bir dəfə modelin çıxışı ilə doldurulur,
                    sonra üzərinə YAZILMIR; siz onu redaktə edirsiniz)
"""
from __future__ import annotations

from pathlib import Path

import config
from src.utils import setup_logging

DATA = Path("data")
AUDIO, HYP, REF = DATA / "audio", DATA / "hyp", DATA / "ref"


def main() -> None:
    setup_logging()
    for d in (AUDIO, HYP, REF):
        d.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in AUDIO.iterdir() if p.suffix.lower() in config.ALLOWED_EXTENSIONS)
    if not files:
        print(f"'{AUDIO}' qovluğunda audio tapılmadı. Faylları bura kopyalayın və yenidən işə salın.")
        return

    # Ağır import yalnız audio olduqda (model yüklənməsi bir neçə saniyə çəkir)
    from src.transcription_pipeline import get_asr, transcribe_azerbaijani

    get_asr().load()
    print(f"{len(files)} fayl tapıldı.\n")
    total_audio = total_proc = 0.0
    for f in files:
        try:
            r = transcribe_azerbaijani(str(f), "off")
        except Exception as e:  # bir fayl xətalı olsa, qalanları davam etsin
            print(f"[XƏTA] {f.name}: {e}")
            continue
        (HYP / f"{f.stem}.txt").write_text(r.text, encoding="utf-8")
        ref_path = REF / f"{f.stem}.txt"
        if not ref_path.exists():
            ref_path.write_text(r.text, encoding="utf-8")   # redaktə üçün başlanğıc nöqtə
        total_audio += r.audio_duration_s
        total_proc += r.processing_time_s
        flag = "  ⚠ " + r.warnings[0] if r.warnings else ""
        print(f"[OK] {f.name}: {r.audio_duration_s:.0f} s, RTF {r.real_time_factor:.2f}{flag}")

    if total_audio:
        print(f"\nCəmi audio: {total_audio / 60:.1f} dəq, emal: {total_proc / 60:.1f} dəq.")
        print(f"İndi {REF} qovluğundakı .txt fayllarını audionu dinləyərək düzəldin.")


if __name__ == "__main__":
    main()
