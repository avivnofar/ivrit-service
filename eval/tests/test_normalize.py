"""Text fixtures only. No audio in this repo, ever."""

import pytest

from normalize import normalize_hebrew


@pytest.mark.parametrize("raw, expected", [
    # niqqud
    ("בְּרֵאשִׁית בָּרָא אֱלֹהִים", "בראשית ברא אלהים"),
    ("שָׁלוֹם", "שלום"),
    # cantillation and sof pasuq
    ("הָ֣אָ֔רֶץ׃", "הארץ"),
    # presentation forms decompose and lose their points
    ("אַב", "אב"),          # אַ (FB2E) + ב
    ("ﬠורב", "עורב"),      # wide ayin
    # punctuation becomes a word break
    ("שלום, עולם!", "שלום עולם"),
    ("עורב – מתוך ויקיפדיה", "עורב מתוך ויקיפדיה"),
    ("בית־ספר", "בית ספר"),     # maqaf
    ("בית-ספר", "בית ספר"),
    # geresh, gershayim and quotes stay inside the word
    ('צה"ל', "צהל"),
    ("צה״ל", "צהל"),
    ("צ'יפס", "ציפס"),
    ("ג׳ירפה", "גירפה"),
    ("“ציטוט”", "ציטוט"),
    # invisible bidi marks
    ("‏שלום‎", "שלום"),
    ("‫שלום‬ עולם", "שלום עולם"),
    # whitespace
    ("  שלום \t\n עולם  ", "שלום עולם"),
    # Latin lowercased, digits kept, symbols become spaces
    ("NanoClaw ו-ivrit.ai", "nanoclaw ו ivrit ai"),
    ("50₪ ו-20%", "50 ו 20"),
    ("1+1=2", "1 1 2"),
    # words inside brackets are kept (Whisper's normalizer would drop them)
    ("(הערה) [סוגריים]", "הערה סוגריים"),
    ("", ""),
    ("?!.,", ""),
])
def test_normalize(raw, expected):
    assert normalize_hebrew(raw) == expected


def test_idempotent():
    s = 'בְּרֵאשִׁית, צה"ל — בית־ספר!'
    assert normalize_hebrew(normalize_hebrew(s)) == normalize_hebrew(s)


def test_niqqud_does_not_count_as_error():
    assert normalize_hebrew("הַיֶּלֶד הָלַךְ") == normalize_hebrew("הילד הלך")


def test_final_letters_are_not_folded():
    # ם and מ are different letters; a wrong final form is a real error.
    assert normalize_hebrew("שלום") != normalize_hebrew("שלומ")
