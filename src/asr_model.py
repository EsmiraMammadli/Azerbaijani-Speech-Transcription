"""Azərbaycan dili ASR modeli (Hugging Face Transformers, birbaşa)."""
from __future__ import annotations

import logging
import re
import zlib
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

import config

logger = logging.getLogger(__name__)


class ASRError(Exception):
    """İstifadəçiyə göstərilə bilən model xətası."""


@dataclass(frozen=True)
class ASRResult:
    text: str
    repetition_chunks: int   # neçə parçada təkrarlanma problemi bütün cəhdlərdən sonra da qaldı


def compression_ratio(text: str) -> float:
    b = text.encode("utf-8")
    return len(b) / len(zlib.compress(b)) if b else 1.0


def is_repetitive(text: str) -> bool:
    """Whisper-in məlum 'təkrarlanma dövrəsi' (məs. 'qədər, qədər, qədər...') problemini aşkar edir.

    İki yoxlama: (1) sıxılma əmsalı > 2.4 (OpenAI Whisper-in öz heuristikası), (2) eyni söz ardıcıl 5+ dəfə.
    Bu heuristikadır, mükəmməl deyil; eşiklər qiymətləndirmə mərhələsində yoxlanacaq.
    """
    if len(text) < 40:
        return False
    if compression_ratio(text) > 2.4:
        return True
    words = re.findall(r"\w+", text.lower())
    run = 1
    for a, b in zip(words, words[1:]):
        run = run + 1 if a == b else 1
        if run >= 5:
            return True
    return False


def split_at_silence(samples: np.ndarray, sr: int, max_len_s: float, search_s: float) -> list[np.ndarray]:
    """Uzun audionu ≤ max_len_s parçalara bölür; kəsimi hər pəncərənin sonundakı ən sakit 20 ms-ə qoyur.

    Sözü ortadan kəsməmək üçündür. Phase 2-də Silero VAD bunu əvəz edəcək.
    """
    max_len = int(max_len_s * sr)
    search = int(search_s * sr)
    frame = int(0.02 * sr)
    chunks: list[np.ndarray] = []
    start = 0
    while len(samples) - start > max_len:
        end = start + max_len
        lo = end - search
        region = samples[lo:end]
        usable = (len(region) // frame) * frame
        frames = region[:usable].reshape(-1, frame)
        rms = np.sqrt((frames ** 2).mean(axis=1))
        cut = lo + int(np.argmin(rms)) * frame + frame // 2
        chunks.append(samples[start:cut])
        start = cut
    chunks.append(samples[start:])
    return chunks


def group_segments(segments: list[tuple[int, int]], sr: int, max_len_s: float, max_gap_s: float) -> list[tuple[int, int]]:
    """Yaxın nitq parçalarını ≤ max_len_s uzunluğunda ASR parçalarına birləşdirir.

    Fasilə max_gap_s-dən uzundursa və ya parça max_len_s-i aşırsa, yeni parça başlayır.
    Uzun səssizliklər ASR-a verilmir (halüsinasiyanın qarşısını almaq üçün).
    """
    if not segments:
        return []
    max_len, max_gap = int(max_len_s * sr), int(max_gap_s * sr)
    groups: list[tuple[int, int]] = []
    cur_s, cur_e = segments[0]
    for s, e in segments[1:]:
        if (e - cur_s) <= max_len and (s - cur_e) <= max_gap:
            cur_e = e
        else:
            groups.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    groups.append((cur_s, cur_e))
    return groups


class AzerbaijaniASR:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._processor = None
        self._model = None
        self._use_legacy_prompt = False
        self._prompt_text: str | None = None
        self._prompt_ids = None

    def _get_prompt(self):
        """Lüğət faylından prompt hazırlayır (yalnız config.PROMPT_FILE verilibsə). Qaytarır: (mətn, ids) və ya (None, None)."""
        if not config.PROMPT_FILE:
            return None, None
        if self._prompt_ids is None:
            path = Path(config.PROMPT_FILE)
            if not path.is_absolute():
                path = Path(config.__file__).resolve().parent / path
            if not path.exists():
                raise ASRError(f"Lüğət faylı tapılmadı: {path}")
            words = [w.strip() for w in path.read_text(encoding="utf-8-sig").splitlines()
                     if w.strip() and not w.strip().startswith("#")]
            self._prompt_text = ", ".join(words[: config.PROMPT_MAX_WORDS])
            self._prompt_ids = self._processor.get_prompt_ids(self._prompt_text, return_tensors="pt").to(self.device)
            logger.info("Lüğət prompt-u aktivdir (%d söz).", min(len(words), config.PROMPT_MAX_WORDS))
        return self._prompt_text, self._prompt_ids

    def load(self) -> None:
        if self._model is not None:
            return
        logger.info("Model yüklənir: %s (cihaz: %s)", self.model_id, self.device)
        try:
            processor = WhisperProcessor.from_pretrained(self.model_id)
            model = WhisperForConditionalGeneration.from_pretrained(self.model_id)
            model.eval()
            if self.device == "cuda":
                model = model.half()
            model.to(self.device)
        except (torch.cuda.OutOfMemoryError, MemoryError) as e:
            raise ASRError("Modeli yükləmək üçün yaddaş çatmır. Daha kiçik model seçin (azerbaijani-whisper-small).") from e
        except Exception as e:  # şəbəkə, disk, uyğunsuz versiya və s.
            raise ASRError(f"Model yüklənmədi ({type(e).__name__}). İnternet bağlantısını və disk yerini yoxlayın.") from e
        self._processor, self._model = processor, model
        logger.info("Model hazırdır.")

    def _generate_text(self, feats, **gen_kwargs) -> str:
        try:
            with torch.inference_mode():
                if not self._use_legacy_prompt:
                    try:
                        ids = self._model.generate(feats, language=config.LANGUAGE, task=config.TASK, **gen_kwargs)
                    except (ValueError, KeyError, AttributeError) as e:
                        # Bəzi fine-tune repolarında generation_config-də dil cədvəli olmur.
                        logger.warning("language= qəbul edilmədi (%s); decoder prompt üsuluna keçilir.", type(e).__name__)
                        self._use_legacy_prompt = True
                if self._use_legacy_prompt:
                    forced = self._processor.get_decoder_prompt_ids(language=config.LANGUAGE, task=config.TASK)
                    ids = self._model.generate(feats, forced_decoder_ids=forced, **gen_kwargs)
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise ASRError("GPU yaddaşı çatmadı. Daha kiçik model seçin və ya CPU-dan istifadə edin.") from e
        except Exception as e:
            raise ASRError(f"Tanıma zamanı xəta ({type(e).__name__}).") from e
        return self._processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def _attempts(self):
        """Təkrarlanma aşkar olunsa, ardıcıl olaraq daha mühafizəkar parametrlər sınanır."""
        yield {"num_beams": config.NUM_BEAMS}
        if config.NUM_BEAMS != 1:
            yield {"num_beams": 1}
        yield {"num_beams": 1, "no_repeat_ngram_size": 4}

    def _transcribe_chunk(self, chunk: np.ndarray) -> tuple[str, bool]:
        """Qaytarır: (mətn, təkrarlanma_qaldı_mı)."""
        inputs = self._processor(chunk, sampling_rate=config.TARGET_SR, return_tensors="pt")
        feats = inputs.input_features.to(self.device, dtype=self.dtype)
        best_text, best_ratio = "", float("inf")
        prompt_text, prompt_ids = self._get_prompt()
        for kw in self._attempts():
            if prompt_ids is not None:
                kw = {**kw, "prompt_ids": prompt_ids}
            text = self._generate_text(feats, **kw)
            if prompt_text and text.startswith(prompt_text):   # təhlükəsizlik: prompt çıxışa düşübsə kəs
                text = text[len(prompt_text):].strip()
            if not is_repetitive(text):
                return text, False
            ratio = compression_ratio(text)
            if ratio < best_ratio:
                best_text, best_ratio = text, ratio
            logger.warning("Təkrarlanma aşkar edildi, başqa parametrlərlə yenidən cəhd: %s", kw)
        return best_text, True

    def transcribe(self, samples: np.ndarray, segments: list[tuple[int, int]] | None = None) -> ASRResult:
        """segments verilibsə (VAD), yalnız nitq hissələri çevrilir; verilməyibsə köhnə üsul (sakit yerdə bölmə)."""
        self.load()
        if segments is None:
            chunks = [
                c for c in split_at_silence(samples, config.TARGET_SR, config.CHUNK_MAX_S, config.CHUNK_SEARCH_S)
                if float(np.sqrt(np.mean(c ** 2))) >= config.SILENCE_RMS   # kobud qoruyucu
            ]
        else:
            chunks = []
            for s0, e0 in group_segments(segments, config.TARGET_SR, config.CHUNK_MAX_S, config.VAD_MAX_GAP_S):
                # təhlükəsizlik: heç bir parça Whisper-in 30 s pəncərəsini aşmasın
                chunks.extend(split_at_silence(samples[s0:e0], config.TARGET_SR, config.CHUNK_MAX_S, config.CHUNK_SEARCH_S))
        parts: list[str] = []
        bad = 0
        for chunk in chunks:
            text, still_bad = self._transcribe_chunk(chunk)
            bad += int(still_bad)
            parts.append(text)
        return ASRResult(" ".join(p for p in parts if p).strip(), bad)
