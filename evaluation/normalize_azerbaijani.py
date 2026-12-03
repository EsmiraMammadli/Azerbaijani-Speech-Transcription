"""Qiymətləndirmə üçün mətn normallaşdırması (Phase 3).

Eyni qayda HƏM referansa, HƏM modelin çıxışına tətbiq olunur:
  1. Unicode NFC (hərf + ayrıca nöqtə/işarə kimi yazılmış formalar tək simvola çevrilir)
  2. Türk/Azərbaycan kiçik hərf xəritəsi:  I -> ı,  İ -> i   (Python-un .lower() bunu səhv edir)
  3. [?] (anlaşılmayan yer) işarəsi silinir
  4. Durğu işarələri və simvollar boşluğa çevrilir; hərf və rəqəmlər qalır
  5. Boşluqlar təkləşdirilir

Diakritiklər QORUNUR: ə, ğ, ı, ö, ş, ü, ç öz yerində qalır, e ilə ə bərabərləşdirilmir.
Rəqəmlər çevrilmir: "40" ilə "qırx" fərqli söz sayılır (məlum məhdudiyyət, Phase 4-də ölçüləcək).
"""
from __future__ import annotations

import os
import re
import unicodedata

_TURKIC_LOWER = {"I": "ı", "İ": "i"}
_UNCLEAR = re.compile(r"\[\?\]")

# --- İstəyə bağlı: təklikdə yazılmış rəqəmləri Azərbaycan sözlərinə çevirmək ---
# Aktiv etmək üçün:  $env:AZSTT_EVAL_NUMWORDS="1"   (defolt: sönülü, yəni "6" ilə "altı" fərqli sözdür)
# Həm referansa, həm də modelin çıxışına eyni qayda tətbiq olunur. Sıra sayları ("3-cü") və tarix/telefon
# formatları çevrilmir; yalnız ayrıca duran tam ədədlər (0 - 999 999 999) çevrilir.
_ONES = ["", "bir", "iki", "üç", "dörd", "beş", "altı", "yeddi", "səkkiz", "doqquz"]
_TENS = ["", "on", "iyirmi", "otuz", "qırx", "əlli", "altmış", "yetmiş", "səksən", "doxsan"]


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
    """0 - 999 999 999 arası tam ədədi Azərbaycan dilində sözlərlə yazır (məs. 2026 -> iki min iyirmi altı)."""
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


_STANDALONE_INT = re.compile(r"(?<![\w.,/:\-])(\d{1,9})(?![\w/:\-])(?![.,]\d)")

def _digits_to_words(text: str) -> str:
    return _STANDALONE_INT.sub(lambda m: number_to_words_az(int(m.group(1))), text)


def count_unclear(text: str) -> int:
    """Referansda neçə [?] (anlaşılmayan yer) işarəsi var."""
    return len(_UNCLEAR.findall(text))


def normalize(text: str, numbers_as_words: bool | None = None) -> str:
    if numbers_as_words is None:
        numbers_as_words = os.environ.get("AZSTT_EVAL_NUMWORDS", "1") == "1"
    text = unicodedata.normalize("NFC", text)
    if numbers_as_words:
        text = _digits_to_words(text)
    text = "".join(_TURKIC_LOWER.get(ch, ch) for ch in text)
    text = text.lower()
    text = _UNCLEAR.sub(" ", text)
    kept = []
    for ch in text:
        # L = hərf, N = rəqəm, M = birləşdirici işarə. Qalan hər şey (durğu, simvol, boşluq) -> boşluq
        kept.append(ch if unicodedata.category(ch)[0] in ("L", "N", "M") else " ")
    return " ".join("".join(kept).split())
