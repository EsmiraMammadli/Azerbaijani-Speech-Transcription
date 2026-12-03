"""Silero VAD ilə nitq aşkarlanması."""
from __future__ import annotations

import logging

import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

import config
from src.audio_processing import AudioError

logger = logging.getLogger(__name__)
_MODEL = None


def load_vad():
    global _MODEL
    if _MODEL is None:
        try:
            _MODEL = load_silero_vad()
        except Exception as e:
            raise AudioError(f"Nitq aşkarlama modeli yüklənmədi ({type(e).__name__}).") from e
    return _MODEL


def detect_speech(samples: np.ndarray, sr: int) -> list[tuple[int, int]]:
    """Nitq parçalarını nümunə (sample) indeksləri ilə qaytarır: [(başlanğıc, son), ...]."""
    model = load_vad()
    wav = torch.from_numpy(np.clip(samples, -1.0, 1.0).astype(np.float32))
    try:
        ts = get_speech_timestamps(
            wav, model,
            sampling_rate=sr,
            threshold=config.VAD_THRESHOLD,
            min_speech_duration_ms=config.VAD_MIN_SPEECH_MS,
            min_silence_duration_ms=config.VAD_MIN_SILENCE_MS,
            speech_pad_ms=config.VAD_SPEECH_PAD_MS,
            max_speech_duration_s=config.CHUNK_MAX_S,
        )
    except Exception as e:
        raise AudioError(f"Nitq aşkarlama xətası ({type(e).__name__}).") from e
    return [(int(t["start"]), int(t["end"])) for t in ts]
