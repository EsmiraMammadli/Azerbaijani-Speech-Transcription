"""AzSpeech AI: training audiosu üçün ilkin mətn (draft) yaradır və təsdiqlənmiş mətnlərdən meta_raw.csv qurur.

Fayl adı qaydası (hər audio):   danışan__kateqoriya__nn.uzantı      məs.  aysel__telefon__01.m4a   fuad__mikrofon__03.wav
Kateqoriyalar: telefon, mikrofon, sakit, kuylu, danisiq, resmi   (danışan adında "__" olmasın)
Audiolar bura qoyulur:  training_data\\raw_audio\\   (data\\audio-ya YOX! Orada qalanlar dev/test üçündür.)

İstifadə (layihə qovluğunda, əsas (.venv) aktivkən; model və silero-vad orada qurulub):
  1) Draft:   python training\\draft_transcripts.py
       - 28 saniyədən uzun yazılar nitq fasilələrində 25 s-ə qədər parçalara bölünür (training_data\\clips)
       - hər parça üçün modelin ilkin mətni training_data\\raw_text\\<ad>.txt faylına yazılır, birinci sətir: #TODO
  2) SİZ hər parçanı dinləyib mətni düzəldirsiniz (VS Code-da .txt, audionu VLC-də açın).
       Mətn dəqiq deyiləni əks etdirməlidir. Başa düşmədiyiniz yeri uydurmayın: həmin parçanı silin.
       Bitirdikdən sonra "#TODO" sətrini SİLİN. (#TODO qalan fayllar training-ə düşmür.)
  3) Qur:     python training\\draft_transcripts.py --build
       -> training_data\\meta_raw.csv   (sonra prepare_ft_data.py)
"""
from __future__ import annotations

import argparse
import csv
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TD = ROOT / "training_data"
RAW, CLIPS, TEXT = TD / "raw_audio", TD / "clips", TD / "raw_text"
SPLIT_ABOVE_S, CLIP_MAX_S, CLIP_GAP_S = 28.0, 25.0, 2.0
CATS = set(config.RECORDING_CATEGORIES) | {"telefon"}


def parse(stem: str) -> tuple[str, str]:
    parts = stem.split("__")
    if len(parts) < 3 or not parts[0] or parts[1] not in CATS:
        raise ValueError(f"'{stem}': ad 'danışan__kateqoriya__nn' formatında olmalıdır, kateqoriya: {sorted(CATS)}")
    return parts[0], parts[1]


def write_wav16(path: Path, x) -> None:
    import numpy as np
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(config.TARGET_SR)
        w.writeframes(pcm.tobytes())


def draft() -> None:
    from src.asr_model import group_segments
    from src.audio_processing import AudioError, load_audio
    from src.transcription_pipeline import get_asr
    from src.vad import detect_speech

    files = sorted(p for p in RAW.glob("*") if p.suffix.lower() in config.ALLOWED_EXTENSIONS) if RAW.exists() else []
    if not files:
        raise SystemExit(f"{RAW} boşdur. Audioları 'danışan__kateqoriya__nn.uzantı' adı ilə bura qoyun.")
    CLIPS.mkdir(parents=True, exist_ok=True)
    TEXT.mkdir(parents=True, exist_ok=True)
    asr = get_asr()
    asr.load()
    made = 0
    for f in files:
        try:
            parse(f.stem)
            audio = load_audio(str(f))
        except (ValueError, AudioError) as e:
            print(f"[KEÇİLDİ] {e}")
            continue
        sr = audio.sample_rate
        if audio.duration_s <= SPLIT_ABOVE_S:
            pieces = [(f.stem, audio.samples)]
        else:
            groups = group_segments(detect_speech(audio.samples, sr), sr, CLIP_MAX_S, CLIP_GAP_S)
            pieces = [(f"{f.stem}__c{k:02d}", audio.samples[s:e]) for k, (s, e) in enumerate(groups, 1)]
        for stem, x in pieces:
            txt = TEXT / f"{stem}.txt"
            if txt.exists():
                continue                                    # artıq düzəltdiyiniz mətnin üstünə YAZILMIR
            if len(pieces) > 1 or f.suffix.lower() != ".wav":
                write_wav16(CLIPS / f"{stem}.wav", x)
            text = asr.transcribe(x, None).text
            txt.write_text("#TODO\n" + text + "\n", encoding="utf-8")
            made += 1
            print(f"[OK] {stem}  ({len(x) / sr:.1f} s)")
    print(f"\n{made} draft yaradıldı: {TEXT}\nİndi hər birini dinləyib düzəldin, sonra '#TODO' sətrini silin.")


def audio_for(stem: str) -> Path | None:
    c = CLIPS / f"{stem}.wav"
    if c.exists():
        return c
    for p in RAW.glob(f"{stem}.*"):
        if p.suffix.lower() in config.ALLOWED_EXTENSIONS:
            return p
    return None


def build() -> None:
    rows, todo, bad = [], [], []
    for t in sorted(TEXT.glob("*.txt")):
        raw = t.read_text(encoding="utf-8-sig")
        if raw.lstrip().startswith("#TODO"):
            todo.append(t.stem)
            continue
        text = " ".join(raw.split())
        try:
            spk, cat = parse(t.stem)
        except ValueError as e:
            bad.append(str(e)); continue
        a = audio_for(t.stem)
        if a is None or not text:
            bad.append(f"{t.stem}: audio tapılmadı və ya mətn boşdur"); continue
        rows.append({"audio_path": str(a.relative_to(ROOT)), "text": text, "category": cat, "speaker": spk})
    TD.mkdir(exist_ok=True)
    with open(TD / "meta_raw.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["audio_path", "text", "category", "speaker"])
        w.writeheader()
        w.writerows(rows)
    print(f"meta_raw.csv: {len(rows)} təsdiqlənmiş sətir. Hələ #TODO qalan: {len(todo)}")
    for x in todo[:20]:
        print("  #TODO:", x)
    for x in bad:
        print("  XƏTA:", x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    draft() if not ap.parse_args().build else build()
