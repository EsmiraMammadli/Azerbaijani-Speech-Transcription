"""Hər iki giriş yolu (yükləmə + mikrofon) bu eyni funksiyadan keçir.

Axın: yoxla/dekod et → VAD → keyfiyyət ölçüsü → (qərar) səs-küy azaltma → ASR → nəticə.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace

import numpy as np

import config
from src.asr_model import AzerbaijaniASR
from src.audio_processing import AudioError, load_audio
from src.noise_reduction import assess_quality, decide_noise_reduction, denoise
from src.utils import save_wav
from src.vad import detect_speech

logger = logging.getLogger(__name__)

VALID_MODES = ("auto", "on", "off")
_ASR: AzerbaijaniASR | None = None


def get_asr(model_id: str | None = None) -> AzerbaijaniASR:
    global _ASR
    selected = model_id or config.MODEL_ID
    if _ASR is None or _ASR.model_id != selected:
        _ASR = AzerbaijaniASR(selected)
    return _ASR


def boost_quiet_audio(samples: np.ndarray) -> tuple[np.ndarray, float]:
    """Çox sakit yazıda səsi qaldırır. Heç vaxt azaltmır. Qaytarır: (yeni massiv, tətbiq olunan gain dB).

    Zirvə kimi tək klik/partlayış yox, mütləq dəyərlərin 99,9-cu faizi götürülür.
    """
    ref = float(np.percentile(np.abs(samples), 99.9))
    if ref < 1e-4:
        return samples, 0.0
    gain = min(config.NORMALIZE_TARGET_PEAK / ref, 10 ** (config.NORMALIZE_MAX_GAIN_DB / 20))
    if gain <= 1.05:                      # artıq kifayət qədər yüksəkdir
        return samples, 0.0
    boosted = np.clip(samples * gain, -1.0, 1.0).astype(np.float32)
    return boosted, float(20 * np.log10(gain))


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    audio_duration_s: float
    speech_duration_s: float          # VAD-ın nitq saydığı müddət
    processing_time_s: float          # VAD + təmizləmə + tanıma (modelin yüklənməsi daxil deyil)
    real_time_factor: float           # emal vaxtı / audio müddəti
    model_id: str
    device: str
    noise_reduction_mode: str
    noise_reduction_applied: bool
    noise_reduction_note: str
    snr_db_estimate: float | None     # kobud təxmin; dəqiqlik göstəricisi DEYİL
    cleaned_audio_path: str | None
    warnings: tuple[str, ...] = ()
    level_gain_db: float = 0.0        # səviyyə normallaşdırması tətbiq olunubsa, neçə dB qaldırılıb


def transcribe_azerbaijani(audio_path: str | None, noise_reduction_mode: str = config.DEFAULT_NOISE_MODE, *,
                            model_id: str | None = None) -> TranscriptionResult:
    """audio_path: fayl yolu (yüklənmiş və ya mikrofonla yazılmış). noise_reduction_mode: 'auto' | 'on' | 'off'."""
    if noise_reduction_mode not in VALID_MODES:
        raise ValueError(f"Naməlum rejim: {noise_reduction_mode!r}")

    
    audio = load_audio(audio_path)
    if config.NORMALIZE_RMS_DB:
        rms = float(np.sqrt(np.mean(audio.samples ** 2)))
        if rms > 1e-5:
            gain = min(10 ** (config.NORMALIZE_RMS_DB / 20) / rms, 10 ** (config.NORMALIZE_MAX_GAIN_DB / 20))
            if gain > 1.05:
                audio = replace(audio, samples=np.clip(audio.samples * gain, -1.0, 1.0).astype(np.float32))
    gain_db = 0.0
    if config.NORMALIZE_LEVEL:
        boosted, gain_db = boost_quiet_audio(audio.samples)
        if gain_db > 0:
            audio = replace(audio, samples=boosted)
    asr = get_asr(model_id)
    asr.load()                      # model yüklənməsi emal vaxtına daxil edilməsin

    t0 = time.perf_counter()
    segments = detect_speech(audio.samples, audio.sample_rate)
    if not segments:
        raise AudioError("Nitq aşkar edilmədi. Daha aydın və ya daha yüksək səslə cəhd edin.")

    quality = assess_quality(audio.samples, audio.sample_rate, segments)
    apply_nr, note = decide_noise_reduction(noise_reduction_mode, quality)

    samples, cleaned_path = audio.samples, None
    if apply_nr:
        try:
            samples = denoise(audio.samples, audio.sample_rate, segments)
            cleaned_path = save_wav(samples, audio.sample_rate)
        except Exception as e:      # təmizləmə uğursuz olsa, xam audio ilə davam et və bildir
            logger.exception("Səs-küy azaltma xətası")
            samples, apply_nr = audio.samples, False
            note = f"Təmizləmə uğursuz oldu ({type(e).__name__}), xam audio ilə davam edildi"

    asr_result = asr.transcribe(samples, segments if config.VAD_ENABLED else None)
    elapsed = time.perf_counter() - t0

    warnings = []
    if asr_result.repetition_chunks:
        warnings.append(f"{asr_result.repetition_chunks} parçada təkrarlanma problemi qaldı: mətnin həmin hissəsi etibarsız ola bilər.")

    logger.info("Tamamlandı: audio=%.1fs, nitq=%.1fs, emal=%.1fs, təmizləmə=%s, simvol=%d",
                audio.duration_s, quality.speech_s, elapsed, apply_nr, len(asr_result.text))
    return TranscriptionResult(
        text=asr_result.text,
        audio_duration_s=audio.duration_s,
        speech_duration_s=quality.speech_s,
        processing_time_s=elapsed,
        real_time_factor=elapsed / audio.duration_s,
        model_id=asr.model_id,
        device=asr.device,
        noise_reduction_mode=noise_reduction_mode,
        noise_reduction_applied=apply_nr,
        noise_reduction_note=note,
        snr_db_estimate=quality.snr_db,
        cleaned_audio_path=cleaned_path,
        warnings=tuple(warnings),
        level_gain_db=gain_db,
    )
