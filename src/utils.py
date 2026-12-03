from __future__ import annotations

import logging
import shutil
import tempfile
import time
import wave
from pathlib import Path

import numpy as np


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def write_transcript_txt(text: str) -> str:
    """Mətni UTF-8 .txt faylına yazır və yolunu qaytarır (yükləmə düyməsi üçün)."""
    out_dir = Path(tempfile.mkdtemp(prefix="azspeech_"))
    path = out_dir / f"transcript_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    path.write_text(text, encoding="utf-8")
    return str(path)


def save_wav(samples: np.ndarray, sr: int) -> str:
    """float32 mono massivi 16-bit WAV-a yazır (dinləmə/yükləmə üçün). Zirvə 1.0-dan çoxdursa, kəsilməsin deyə aşağı salınır."""
    x = samples
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 0.99:
        x = x * (0.95 / peak)
    pcm = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2")
    out_dir = Path(tempfile.mkdtemp(prefix="azspeech_"))
    path = out_dir / "temizlenmis.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return str(path)


def write_transcript_txt_to(text: str, path: str | None = None) -> str:
    """Redaktə olunmuş mətni yazır. path verilibsə eyni faylın üzərinə yazır (yeni qovluq yaratmır)."""
    if path is None:
        out_dir = Path(tempfile.mkdtemp(prefix="azspeech_"))
        path = str(out_dir / f"transcript_{time.strftime('%Y%m%d_%H%M%S')}.txt")
    Path(path).write_text(text, encoding="utf-8")
    return path


def cleanup_old_temp(max_age_s: int = 3600) -> int:
    """%TEMP%-dəki köhnə azspeech_* qovluqlarını (mətn və təmizlənmiş audio) silir. Qaytarır: silinənlərin sayı."""
    removed = 0
    now = time.time()
    for p in Path(tempfile.gettempdir()).glob("azspeech_*"):
        try:
            if p.is_dir() and now - p.stat().st_mtime > max_age_s:
                shutil.rmtree(p, ignore_errors=True)
                removed += 1
        except OSError:
            pass
    return removed
