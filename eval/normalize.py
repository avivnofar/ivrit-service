"""Hebrew text normalization applied to reference and hypothesis before scoring.

Kept separate from the scoring code so the rules are easy to read, test and
change. Both sides of a comparison must go through the same function.
"""

import re
import unicodedata

# Quote-like marks that sit *inside* Hebrew words: geresh/gershayim and their
# ASCII and typographic stand-ins (צ'יפס, צה"ל, ג׳ירפה). They are deleted, not
# turned into spaces, so the word stays one token.
_IN_WORD_MARKS = {
    "׳",  # ׳ HEBREW PUNCTUATION GERESH
    "״",  # ״ HEBREW PUNCTUATION GERSHAYIM
    "'", '"', "`",
    "‘", "’", "“", "”",  # ‘ ’ “ ”
}

_WHITESPACE = re.compile(r"\s+")


def normalize_hebrew(text: str) -> str:
    """Return ``text`` ready for WER/CER scoring.

    - strips niqqud and cantillation (every combining mark, Unicode category M);
      Hebrew presentation forms such as U+FB2E (אַ) decompose first, so they
      lose their points too
    - deletes geresh, gershayim and quote marks (they join the word they sit in)
    - turns every other punctuation character into a space; this includes the
      maqaf (־), paseq (׀), sof pasuq (׃) and ASCII hyphens, so "בית־ספר" scores
      as two words, the same as "בית ספר"
    - removes invisible format characters (RLM/LRM, bidi embeddings, ZWJ)
    - lowercases (only affects Latin letters)
    - collapses whitespace and trims

    Digits, Latin letters and symbols such as ₪ and + are kept. "%" is Unicode
    punctuation, so it goes, and so does the dot in "3.5" (-> "3 5"). Numbers
    written as digits versus words ("3" / "שלוש") are *not* unified.
    """
    text = unicodedata.normalize("NFKD", text)
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("M") or cat == "Cf" or ch in _IN_WORD_MARKS:
            continue
        out.append(" " if cat.startswith("P") else ch)
    text = unicodedata.normalize("NFC", "".join(out)).lower()
    return _WHITESPACE.sub(" ", text).strip()
