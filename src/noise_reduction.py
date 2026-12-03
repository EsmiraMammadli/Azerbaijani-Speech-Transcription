"""Audio keyfiyyətinin qiymətləndirilməsi və səs-küyün azaldılması (noisereduce, spektral qapı).

Bu modul torch-dan asılı deyil. Nitq hissələri (segments) vad.py-dən gəlir.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

import config

logger = logging.getLogger(__name__)
Segments = list[tuple[int, int]]


@dataclass(frozen=True)
class QualityReport:
    duration_s: float
    speech_s: float
    speech_ratio: float
    peak: float
    clipped_pct: float
    noise_floor_db: float | None   # sakit hissələrin səviyyəsi (dBFS)
    speech_level_db: float | None  # nitq hissələrinin səviyyəsi (dBFS)
    snr_db: float | None           # TƏXMİNİ siqnal/səs-küy nisbəti; ölçülə bilmirsə None


def _db(power: float) -> float:
    return 10.0 * float(np.log10(power + 1e-12))


def _speech_mask(n: int, segments: Segments) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for s, e in segments:
        m[max(0, s):min(n, e)] = True
    return m


def _noise_mask(n: int, segments: Segments, sr: int) -> np.ndarray:
    """Nitq kənarlarından NOISE_GUARD_S qədər uzaq olan hissələr."""
    guard = int(config.NOISE_GUARD_S * sr)
    m = np.ones(n, dtype=bool)
    for s, e in segments:
        m[max(0, s - guard):min(n, e + guard)] = False
    return m


def assess_quality(samples: np.ndarray, sr: int, segments: Segments) -> QualityReport:
    """Səviyyə, kəsilmə və təxmini SNR.

    SNR üsulu: VAD nitq saydığı hissələrin gücü (nitq + səs-küy) ilə sakit hissələrin gücü (yalnız səs-küy)
    müqayisə edilir, nitq gücü = ümumi güc − səs-küy gücü. Səs-küyün stasionar olduğunu fərz edir və VAD-ın
    səhvlərinə həssasdır, ona görə yalnız KOBUD göstəricidir. Kifayət qədər sakit hissə yoxdursa, None qaytarılır.
    """
    n = len(samples)
    sp = _speech_mask(n, segments)
    nz = _noise_mask(n, segments, sr)
    speech_s = float(sp.sum()) / sr
    peak = float(np.max(np.abs(samples))) if n else 0.0
    clipped = float((np.abs(samples) >= 0.99).mean() * 100) if n else 0.0

    noise_floor = speech_level = snr = None
    if speech_s > 0 and float(nz.sum()) / sr >= config.MIN_NOISE_S:
        p_noise = float(np.mean(samples[nz] ** 2))
        p_total = float(np.mean(samples[sp] ** 2))
        noise_floor, speech_level = _db(p_noise), _db(p_total)
        p_speech = max(p_total - p_noise, 1e-12)
        snr = max(_db(p_speech) - _db(p_noise), 0.0)
    return QualityReport(n / sr, speech_s, speech_s / (n / sr) if n else 0.0, peak, clipped,
                         noise_floor, speech_level, snr)


def decide_noise_reduction(mode: str, q: QualityReport) -> tuple[bool, str]:
    """(tətbiq_edilsin_mi, səbəb). Auto qaydası:

    1) Səs-küy ölçülə bilmirsə (sakit hissə yoxdur) → tətbiq ETMƏ. Səbəb: səs-küyün xarakteri naməlumdur,
       səhv təmizləmə nitqi zədələyə bilər; Whisper isə orta səs-küyə qarşı artıq nisbətən davamlıdır.
    2) Təxmini SNR < AUTO_SNR_DB → tətbiq et; əks halda etmə (təmiz audioda artefakt riski faydadan çoxdur).
    AUTO_SNR_DB müvəqqətidir və Phase 5-də öz yazılarınızda xam/təmiz WER müqayisəsi ilə yoxlanacaq.
    """
    if mode == "on":
        return True, "İstifadəçi seçimi: aktiv"
    if mode == "off":
        return False, "İstifadəçi seçimi: deaktiv"
    if q.snr_db is None:
        return False, "Auto: səs-küyü ölçmək üçün kifayət qədər fasilə yoxdur, təmizləmə tətbiq olunmadı"
    if q.snr_db < config.AUTO_SNR_DB:
        return True, f"Auto: təxmini SNR {q.snr_db:.0f} dB < {config.AUTO_SNR_DB:.0f} dB, təmizləmə tətbiq olundu"
    return False, f"Auto: təxmini SNR {q.snr_db:.0f} dB ≥ {config.AUTO_SNR_DB:.0f} dB, təmizləmə lazım görülmədi"


def denoise(samples: np.ndarray, sr: int, segments: Segments) -> np.ndarray:
    """Spektral qapı ilə səs-küyü azaldır. Uzunluq dəyişmir (zaman sıxlığı saxlanır).

    Kifayət qədər sakit hissə varsa, səs-küy profili ondan öyrənilir (stasionar rejim); əks halda
    qeyri-stasionar rejim istifadə olunur. NR_PROP_DECREASE nə qədər yüksəkdirsə, səs-küy o qədər azalır,
    amma samitlər (s, ş, ç) və zəif nitq zədələnə bilər.
    """
    import noisereduce as nr   # gec import: istifadə olunmayanda yüklənmir

    nz = _noise_mask(len(samples), segments, sr)
    common = dict(sr=sr, prop_decrease=config.NR_PROP_DECREASE, n_fft=config.NR_N_FFT)
    if float(nz.sum()) / sr >= config.MIN_NOISE_S:
        out = nr.reduce_noise(y=samples, y_noise=samples[nz], stationary=True, **common)
    else:
        out = nr.reduce_noise(y=samples, stationary=False, **common)
    out = np.asarray(out, dtype=np.float32)
    if out.shape != samples.shape or not np.all(np.isfinite(out)):
        raise RuntimeError("Səs-küy azaltma etibarsız nəticə verdi.")
    return out
