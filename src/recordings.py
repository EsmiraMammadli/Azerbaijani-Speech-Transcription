"""Mikrofonla yazılmış səsi test dəsti üçün data\\audio və data\\ref qovluqlarına saxlayır.

YALNIZ istifadəçi «Test dəstinə saxla» xanasını işarələyəndə çağırılır.
Fayl adı: <kateqoriya>_<NN>  (məs. mikrofon_01). Mövcud fayllar heç vaxt əvəzlənmir.
data\\ref\\<ad>.txt şablonu modelin mətni ilə doldurulur: onu audionu dinləyərək MÜTLƏQ düzəldin.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import config


class SaveError(Exception):
    """İstifadəçiyə göstərilə bilən saxlama xətası."""


def _next_id(category: str, audio_dir: Path, ref_dir: Path) -> str:
    pattern = re.compile(rf"^{re.escape(category)}_(\d+)$")
    used = [0]
    for folder in (audio_dir, ref_dir):
        if folder.exists():
            for p in folder.iterdir():
                m = pattern.match(p.stem)
                if m:
                    used.append(int(m.group(1)))
    return f"{category}_{max(used) + 1:02d}"


def save_for_evaluation(audio_path: str, text: str, category: str) -> str:
    """Audionu və referans şablonunu saxlayır. Qaytarır: yeni yazının adı (məs. 'mikrofon_03')."""
    if not config.ALLOW_SAVE_RECORDINGS:
        raise SaveError("Saxlama funksiyası söndürülüb.")
    if category not in config.RECORDING_CATEGORIES:
        raise SaveError(f"Naməlum kateqoriya: {category!r}.")
    src = Path(audio_path)
    if not src.is_file():
        raise SaveError("Yazılmış audio faylı tapılmadı.")

    audio_dir = config.DATA_DIR / "audio"
    ref_dir = config.DATA_DIR / "ref"
    audio_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    rec_id = _next_id(category, audio_dir, ref_dir)
    suffix = src.suffix.lower() or ".wav"
    shutil.copy2(src, audio_dir / f"{rec_id}{suffix}")
    ref_path = ref_dir / f"{rec_id}.txt"
    if not ref_path.exists():
        ref_path.write_text(text, encoding="utf-8")
    return rec_id
