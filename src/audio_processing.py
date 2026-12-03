"""Audio yoxlama, dekodlaşdırma, mono-ya çevirmə və 16 kHz-ə resample."""
from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import config

logger = logging.getLogger(__name__)


class AudioError(Exception):
    """İstifadəçiyə göstərilə bilən audio xətası."""


@dataclass(frozen=True)
class PreparedAudio:
    samples: np.ndarray   # float32, mono, TARGET_SR
    sample_rate: int
    duration_s: float


def _find_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise AudioError(
            "FFmpeg tapılmadı. PowerShell-də 'winget install Gyan.FFmpeg' yazın, "
            "sonra terminalı bağlayıb yenidən açın."
        )
    return path


def validate_file(path: str | None) -> Path:
    if not path:
        raise AudioError("Audio seçilməyib. Fayl yükləyin və ya səs yazın.")
    p = Path(path)
    if not p.is_file():
        raise AudioError("Audio faylı tapılmadı.")
    if p.suffix.lower() not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(e.lstrip(".") for e in config.ALLOWED_EXTENSIONS))
        raise AudioError(f"Dəstəklənməyən format ('{p.suffix}'). Dəstəklənənlər: {allowed}.")
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb == 0:
        raise AudioError("Audio faylı boşdur.")
    if size_mb > config.MAX_UPLOAD_MB:
        raise AudioError(f"Fayl çox böyükdür ({size_mb:.0f} MB). Limit: {config.MAX_UPLOAD_MB:.0f} MB.")
    return p


def decode_audio(path: Path) -> PreparedAudio:
    """FFmpeg ilə istənilən formatı → float32 mono 16 kHz massivinə çevirir.

    Kanal çevirmə və resample FFmpeg-in öz daxilində edilir (tək addım, bütün formatlar üçün eyni yol).
    """
    ffmpeg = _find_ffmpeg()
    cmd = [
        ffmpeg, "-nostdin", "-v", "error",
        "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(config.TARGET_SR),
        "-f", "f32le", "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=config.DECODE_TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired as e:
        raise AudioError("Audionun dekodlaşdırılması çox uzun çəkdi.") from e
    if proc.returncode != 0:
        logger.warning("ffmpeg returncode=%s", proc.returncode)
        raise AudioError("Audio oxunmadı: fayl zədəlidir və ya format tanınmır.")

    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if samples.size == 0:
        raise AudioError("Audio boşdur (səs məlumatı tapılmadı).")
    return PreparedAudio(samples, config.TARGET_SR, samples.size / config.TARGET_SR)


def check_duration_and_level(audio: PreparedAudio) -> None:
    if audio.duration_s < config.MIN_DURATION_S:
        raise AudioError("Audio çox qısadır.")
    if audio.duration_s > config.MAX_DURATION_S:
        raise AudioError(f"Audio çox uzundur (limit: {config.MAX_DURATION_S / 60:.0f} dəqiqə).")
    if float(np.max(np.abs(audio.samples))) < 1e-4:
        raise AudioError("Audio praktiki olaraq səssizdir (mikrofon səviyyəsini yoxlayın).")


def load_audio(path: str | None) -> PreparedAudio:
    """Tam hazırlıq zənciri: yoxla → dekod et → müddət/səviyyə yoxlaması."""
    p = validate_file(path)
    audio = decode_audio(p)
    check_duration_and_level(audio)
    logger.info("Audio hazırdır: %.1f s", audio.duration_s)
    return audio
