"""Normallaşdırma və WER hesablaması testləri. İşə salmaq: pytest -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evaluation"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate import score  # noqa: E402
from normalize_azerbaijani import count_unclear, normalize  # noqa: E402


def test_dotted_and_dotless_i():
    assert normalize("İstanbul") == "istanbul"
    assert normalize("ISIQ") == "ısıq"


def test_azerbaijani_letters_preserved():
    assert normalize("ƏĞIÖŞÜÇ") == "əğıöşüç"
    assert normalize("e") != normalize("ə")


def test_punctuation_removed():
    assert normalize("Hə, al! (Keçir)... Hı?") == "hə al keçir hı"


def test_unclear_marker_removed_and_counted():
    assert normalize("bu [?] var") == "bu var"
    assert count_unclear("bu [?] var [?]") == 2


def test_digits_kept():
    assert normalize("40 manat, saat 4, 92A", numbers_as_words=False) == "40 manat saat 4 92a"

def test_numbers_as_words_with_trailing_punct():
    assert normalize("saat 4, 5.", numbers_as_words=True) == "saat dörd beş"


def test_nfc_equivalence():
    assert normalize("ü") == normalize("ü")


def test_idempotent():
    s = "Sumqayıta, İSTİ hava! 12 manat [?]"
    assert normalize(normalize(s)) == normalize(s)


def test_wer_known_value():
    # ref 4 söz, hip: 1 əvəzlənmə + 1 buraxılma -> WER 0.5
    r = score([("a b c d", "a x c")])
    assert (r["S"], r["D"], r["I"], r["n_ref"]) == (1, 1, 0, 4)
    assert r["wer"] == 0.5


def test_wer_over_100_percent_not_hidden():
    r = score([("a", "x y z")])
    assert r["wer"] > 1


def test_empty_hypothesis_is_all_deletions():
    r = score([("a b c", "")])
    assert r["wer"] == 1.0 and r["D"] == 3


def test_errors_are_pooled_not_averaged():
    # uzun fayl mükəmməl, qısa fayl tam səhv: cəmlənmiş WER = 2/12, orta WER = 0.5 olardı
    r = score([("a b c d e f g h i j", "a b c d e f g h i j"), ("x y", "p q")])
    assert abs(r["wer"] - 2 / 12) < 1e-9
