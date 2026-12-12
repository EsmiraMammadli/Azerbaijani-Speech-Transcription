"""Layihənin bütün tənzimləmələri bir yerdə. Dəyişiklik lazım olsa, yalnız bu fayla toxunun."""
from __future__ import annotations

import os
from pathlib import Path

APP_TITLE = "AzSpeech AI — Azərbaycan Dilində Səsdən Mətnə"

# ---------------------------------------------------------------- Model
# CPU-da işləyirsinizsə: PowerShell-də  $env:AZSTT_MODEL_ID="LocalDoc/azerbaijani-whisper-small"
MODEL_ID: str = os.environ.get("AZSTT_MODEL_ID", "LocalDoc/azerbaijani-whisper-turbo")
MODEL_CHOICES = {"Əsas model": MODEL_ID}
for label, variable in (
    ("Esmira · Whisper Small Full", "AZSTT_SMALL_MODEL"),
    ("Esmira · Whisper Turbo LoRA", "AZSTT_TURBO_MODEL"),
):
    model_path = os.getenv(variable, "").strip()
    if model_path and model_path not in MODEL_CHOICES.values():
        MODEL_CHOICES[label] = model_path

LANGUAGE: str = "az"          # Whisper dil kodu: Azərbaycan dili
TASK: str = "transcribe"      # "translate" DEYİL — mətn dilini dəyişmirik
NUM_BEAMS: int = 5            # 5 = beam search (təkrarlanma qoruyucusu ilə). 1 = daha sürətli. Phase 5-də ölçüb qərar verəcəyik.

# ---------------------------------------------------------------- Audio
TARGET_SR: int = 16_000       # Whisper 16 kHz mono gözləyir
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".flac", ".webm"}
MAX_UPLOAD_MB: float = 100.0
MIN_DURATION_S: float = 0.5
MAX_DURATION_S: float = 60 * 60
DECODE_TIMEOUT_S: int = 300

# ---------------------------------------------------------------- Uzun audio
CHUNK_MAX_S: float = 28.0     # Whisper pəncərəsi 30 s-dir; bir az boşluq saxlayırıq
CHUNK_SEARCH_S: float = 5.0   # kəsimi pəncərənin son 5 saniyəsində ən sakit yerə qoyuruq
SILENCE_RMS: float = 0.002    # çox kobud "tam səssiz parça" qoruyucusu (Phase 2-də VAD əvəz edəcək)

# ---------------------------------------------------------------- Nitq aşkarlanması (Silero VAD)
# Təcrübə üçün PowerShell-də:  $env:AZSTT_VAD="0"  (söndür)  və ya  $env:AZSTT_VAD_THRESHOLD="0.35"
VAD_ENABLED: bool = os.environ.get("AZSTT_VAD", "1") == "1"   # True: ASR yalnız nitq olan hissələri çevirir; False: köhnə "sakit yerdə böl" üsulu
VAD_THRESHOLD: float = float(os.environ.get("AZSTT_VAD_THRESHOLD", "0.5"))
VAD_MIN_SPEECH_MS: int = 250
VAD_MIN_SILENCE_MS: int = 300
VAD_SPEECH_PAD_MS: int = 200   # söz kənarları kəsilməsin deyə hər nitq parçasına əlavə
VAD_MAX_GAP_S: float = 2.0     # bundan uzun fasilə varsa, yeni parça başlayır

# ---------------------------------------------------------------- Səs-küyün azaldılması
DEFAULT_NOISE_MODE: str = "off"   # "auto" | "on" | "off". Phase 5-də ölçməyə əsasən yenidən qərar veriləcək.
NR_PROP_DECREASE: float = 0.6     # 0..1: səs-küyün nə qədər azaldılması. 1.0 = maksimum (nitqi zədələmək riski artır)
NR_N_FFT: int = 512               # 16 kHz-də 32 ms pəncərə; samitlərin (s, ş, ç) qorunması üçün qısa
NOISE_GUARD_S: float = 0.15       # nitq kənarından bu qədər uzaq olan sakit hissələr "səs-küy nümunəsi" sayılır
MIN_NOISE_S: float = 0.5          # səs-küyü ölçmək/öyrənmək üçün lazım olan minimum sakit müddət
AUTO_SNR_DB: float = 20.0         # MÜVƏQQƏTİ eşik (Auto rejimi). Phase 5-də dev dəstində yoxlanacaq.

# ---------------------------------------------------------------- Səviyyə normallaşdırması (TƏCRÜBİ, defolt söndürülüb)
# Çox sakit mikrofon yazılarında səsi qaldırır (heç vaxt azaltmır). Faydası ölçülməlidir:
# PowerShell-də  $env:AZSTT_NORMALIZE="1"  yazıb evaluate.py işlədin, "0" ilə müqayisə edin.
NORMALIZE_LEVEL: bool = os.environ.get("AZSTT_NORMALIZE", "0") == "1"
NORMALIZE_TARGET_PEAK: float = 0.9       # hədəf zirvə (1.0 = maksimum)
NORMALIZE_RMS_DB: float = float(os.environ.get("AZSTT_RMS_DB", "0"))   # 0 = söndürülü
NORMALIZE_MAX_GAIN_DB: float = 20.0      # ən çox neçə dB qaldırıla bilər (səs-küyü şişirməmək üçün)

# ---------------------------------------------------------------- Mikrofon yazılarının test dəsti üçün saxlanması
# True: «Səs yaz» tabında «Test dəstinə saxla» seçimi görünür (YALNIZ istifadəçi işarələyəndə saxlayır).
# Proqramı həmkarlara verməzdən əvvəl söndürün:  $env:AZSTT_ALLOW_SAVE="0"  və ya aşağıda False yazın.
ALLOW_SAVE_RECORDINGS: bool = os.environ.get("AZSTT_ALLOW_SAVE", "0" if os.getenv("SPACE_ID") else "1") == "1"
DATA_DIR: Path = Path(__file__).resolve().parent / "data"
RECORDING_CATEGORIES: list[str] = ["mikrofon", "sakit", "kuylu", "danisiq", "resmi"]
DEFAULT_RECORDING_CATEGORY: str = "mikrofon"

# --- Təcrübə: lüğət (prompt) ilə ad və yer adlarının tanınmasına kömək (defoltda SÖNÜLÜDÜR) ---
PROMPT_FILE: str = os.environ.get("AZSTT_PROMPT_FILE", "")
PROMPT_MAX_WORDS: int = int(os.environ.get("AZSTT_PROMPT_MAX_WORDS", "60"))