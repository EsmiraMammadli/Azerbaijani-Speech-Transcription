"""Ortaq köməkçi funksiyalar: mətn normallaşdırması, manifest oxuma, wav oxuma, domen lüğəti.

Normallaşdırma qaydası layihədəki evaluation/normalize_azerbaijani.py ilə EYNİDİR
(NFC, I->ı / İ->i, kiçik hərf, durğu -> boşluq, rəqəmlər -> Azərbaycan sözləri),
ona görə yeni nəticələr jurnal.md-dəki köhnə ölçmələrlə müqayisə oluna bilər.
"""
from __future__ import annotations

import csv
import re
import unicodedata
import wave
from collections import Counter
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- normallaşdırma
_TURKIC_LOWER = {"I": "ı", "İ": "i"}
_UNCLEAR = re.compile(r"\[\?\]")
_ONES = ["", "bir", "iki", "üç", "dörd", "beş", "altı", "yeddi", "səkkiz", "doqquz"]
_TENS = ["", "on", "iyirmi", "otuz", "qırx", "əlli", "altmış", "yetmiş", "səksən", "doxsan"]
_STANDALONE_INT = re.compile(r"(?<![\w.,/:\-])(\d{1,9})(?![\w/:\-])(?![.,]\d)")


def _below_1000(n: int) -> list[str]:
    out: list[str] = []
    h, r = divmod(n, 100)
    if h:
        out += ([_ONES[h]] if h > 1 else []) + ["yüz"]
    t, o = divmod(r, 10)
    if t:
        out.append(_TENS[t])
    if o:
        out.append(_ONES[o])
    return out


def number_to_words_az(n: int) -> str:
    if n == 0:
        return "sıfır"
    out: list[str] = []
    mil, r = divmod(n, 1_000_000)
    th, r = divmod(r, 1000)
    if mil:
        out += _below_1000(mil) + ["milyon"]
    if th:
        out += ([] if th == 1 else _below_1000(th)) + ["min"]
    out += _below_1000(r)
    return " ".join(out)


def normalize(text: str, numwords: bool = True) -> str:
    """WER/CER üçün mətni eyni formaya salır. HƏM referansa, HƏM modelin çıxışına tətbiq olunur."""
    text = unicodedata.normalize("NFC", text)
    if numwords:
        text = _STANDALONE_INT.sub(lambda m: number_to_words_az(int(m.group(1))), text)
    text = "".join(_TURKIC_LOWER.get(ch, ch) for ch in text).lower()
    text = _UNCLEAR.sub(" ", text)
    kept = [ch if unicodedata.category(ch)[0] in ("L", "N", "M") else " " for ch in text]
    return " ".join("".join(kept).split())


def clean_text(t: str) -> str:
    """Təlim mətni üçün yüngül təmizlik: NFC + boşluqların təkləşdirilməsi (durğu qalır)."""
    return " ".join(unicodedata.normalize("NFC", t).split())


# ---------------------------------------------------------------- audio / manifest
def read_wav16(path: Path) -> np.ndarray:
    """16 kHz mono 16-bit wav -> float32 [-1, 1]. Başqa formatdırsa aydın xəta verir."""
    with wave.open(str(path), "rb") as w:
        if not (w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2):
            raise ValueError(f"{path}: 16 kHz mono 16-bit deyil "
                             f"({w.getframerate()} Hz, {w.getnchannels()} kanal, {8 * w.getsampwidth()} bit)")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def load_manifest(csv_path: str | Path, audio_root: str | Path | None = None, *, require_audio: bool = True) -> list[dict]:
    """Manifest CSV-ni oxuyur. 'audio' sütunu audio_root-a nisbətən yazılıb
    (audio_root verilməyibsə: CSV-nin yerləşdiyi qovluq). Hər sətrə 'path' (tam yol) əlavə olunur."""
    csv_path = Path(csv_path)
    root = Path(audio_root) if audio_root else csv_path.resolve().parent
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    seen: set[str] = set()
    for r in rows:
        p = Path(r["audio"])
        if p.stem in seen or not r.get("group"):
            raise ValueError(f"{csv_path}: təkrar klip adı və ya boş group: {p.name}.")
        seen.add(p.stem)
        r["path"] = p if p.is_absolute() else root / p
        if require_audio and not r["path"].is_file():
            raise FileNotFoundError(f"Audio tapılmadı: {r['path']}\n"
                                    f"--audio-root ilə audio/ qovluğunun yerləşdiyi qovluğu göstərin.")
    return rows


# ---------------------------------------------------------------- domen lüğəti (domain_terms.lex)
def load_lexicon(path: str | Path, numwords: bool = True) -> list[str]:
    """domain_terms.lex -> normallaşdırılmış əsas terminlər siyahısı.

    Format:  əsas_yazılış: variant1, variant2   (# ilə başlayan sətirlər şərhdir).
    Yalnız əsas yazılış istifadə olunur; variantlar (korobka, karopka ...) modelin yazılış fərqinin
    cəzalandırılmaması üçün ayrıca xəritələnir (bax: canonicalizer)."""
    terms: list[str] = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        main = normalize(line.split(":", 1)[0], numwords)
        if main:
            terms.append(main)
    return terms


def load_lexicon_variants(path: str | Path, numwords: bool = True) -> dict[str, str]:
    """variant -> əsas yazılış (normallaşdırılmış)."""
    m: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        head, tail = line.split(":", 1)
        main = normalize(head, numwords)
        for v in tail.split(","):
            v = normalize(v, numwords)
            if v and main:
                m[v] = main
    return m


def term_matcher(terms: list[str], variants: dict[str, str]):
    # Uzun ifadə bir dəfə sayılır. Məsələn, "ford tranzit" daxilindəki "tranzit" ayrıca sayılmır.
    names = {**variants, **{term: term for term in terms}}
    choices = "|".join(re.escape(term) for term in sorted(names, key=lambda term: (-len(term), term)))
    # Bu əlavə qayda lüğətdəki əsas və alternativ formalara ümumi şəkilçiləri tətbiq edir.
    suffix = r"(?:lar|lər)?(?:larımız|lərimiz|ları|ləri|ımız|imiz|umuz|ümüz|ınız|iniz|unuz|ünüz|sı|si|su|sü|ım|im|um|üm|ın|in|un|ün|ı|i|u|ü)?"
    case = r"(?:nın|nin|nun|nün|ndan|ndən|dan|dən|nı|ni|nu|nü|nda|ndə|da|də|na|nə|ya|yə|a|ə|la|lə|dır|dir|dur|dür)?"
    pattern = re.compile(rf"(?<!\S)({choices}){suffix}{case}(?!\S)") if choices else None

    def count(text: str) -> Counter:
        return Counter(names[match[1]] for match in pattern.finditer(text)) if pattern else Counter()

    return count


MODEL_ID = "LocalDoc/azerbaijani-whisper-turbo"
MODEL_REVISION = "88bbcb59a5a37b4f73a394e431028691ab436b8a"
LANGUAGE = "az"
TASK = "transcribe"


def model_version(model_id: str, revision: str | None = None) -> dict[str, str]:
    revision = revision or (MODEL_REVISION if model_id == MODEL_ID else None)
    return {"revision": revision} if revision else {}


def whisper_generate(model, processor, features, attention_mask, beams: int) -> list[str]:
    # Dil, tapşırıq və dekod parametrləri baza və LoRA üçün eynidir.
    ids = model.generate(
        input_features=features,
        attention_mask=attention_mask,
        language=LANGUAGE,
        task=TASK,
        return_timestamps=False,
        do_sample=False,
        num_beams=beams,
        max_new_tokens=220,
        use_cache=True,
    )
    return processor.batch_decode(ids, skip_special_tokens=True)
