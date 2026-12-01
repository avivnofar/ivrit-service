"""Text fixtures only."""

import pytest

from run_eval import Row, edit_distance, score, summarize


@pytest.mark.parametrize("ref, hyp, d", [
    ([], [], 0),
    ([], ["a"], 1),
    (["a"], [], 1),
    (["a", "b", "c"], ["a", "b", "c"], 0),
    (["a", "b", "c"], ["a", "x", "c"], 1),        # substitution
    (["a", "b", "c"], ["a", "c"], 1),             # deletion
    (["a", "b", "c"], ["a", "b", "x", "c"], 1),   # insertion
    (list("kitten"), list("sitting"), 3),
])
def test_edit_distance(ref, hyp, d):
    assert edit_distance(ref, hyp) == d


def test_score_perfect_after_normalization():
    r = score("שָׁלוֹם, עוֹלָם!", "שלום עולם", Row("a"))
    assert (r.wer, r.cer) == (0.0, 0.0)


def test_score_one_substitution():
    r = score("הילד הלך לבית הספר", "הילד הלך לבית הסופר", Row("a"))
    assert (r.ref_words, r.word_errors) == (4, 1)
    assert r.wer == 0.25
    # one inserted character over 18 reference characters (spaces count)
    assert (r.ref_chars, r.char_errors) == (18, 1)
    assert r.cer == pytest.approx(1 / 18)


def test_score_empty_reference():
    assert score("", "", Row("a")).wer == 0.0
    r = score("", "משהו", Row("a"))
    assert r.wer is None and r.word_errors == 1


def test_summary_is_corpus_level_and_skips_failures():
    a = score("א ב ג ד ה ו ז ח ט י", "א ב ג ד ה ו ז ח ט י", Row("long"))  # 0/10
    a.audio_s, a.processing_s = 60.0, 90.0
    b = score("א ב", "א ג", Row("short"))                                  # 1/2
    b.audio_s, b.processing_s = 5.0, 8.0
    failed = Row("bad", status="error", error="HTTP 415: invalid_audio", ref_words=99)
    s = summarize([a, b, failed])
    assert (s["files"], s["ok"], s["failed"]) == (3, 2, 1)
    assert s["wer"] == pytest.approx(1 / 12)  # not mean(0, 0.5) = 0.25
    assert (s["audio_s"], s["processing_s"]) == (65.0, 98.0)


def test_summary_with_no_successful_files_is_not_zero():
    s = summarize([Row("bad", status="error")])
    assert s["wer"] is None and s["cer"] is None
