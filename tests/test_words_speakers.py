"""Word timestamps, multichannel preprocessing, speaker by channel, SRT.

All audio is synthetic: sine tones on chosen channels of a 6-channel WAV.
The model is stubbed; channel decoding, dynaudnorm and RMS labelling are real.
"""

from __future__ import annotations

import io
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app import audio
from app.audio import InvalidChannels, parse_channels, segment_speaker, to_srt, word_speaker
from app.config import Settings
from app.engine import Options, WhisperEngine
from conftest import FakeEngine, make_wav, wait_ready

RATE = 48000
FREQ = {1: 1000.0, 2: 300.0, 3: 450.0, 6: 600.0}


def db(x: float) -> float:
    return 20 * np.log10(x)


def multichannel_wav(spans: list[tuple[int, float, float, float]], seconds: float, channels: int = 6) -> bytes:
    """spans: (channel 1-based, start s, end s, amplitude). Tones per channel from FREQ."""
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    data = np.random.default_rng(0).normal(0, 1e-5, (channels, n))
    for ch, a, b, amp in spans:
        m = (t >= a) & (t < b)
        data[ch - 1, m] += amp * np.sin(2 * np.pi * FREQ.get(ch, 700.0) * t[m])
    pcm = (np.clip(data, -1, 1) * 32767).astype("<i2").T.tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)
    return buf.getvalue()


# 0-2 s ch2 alone; 2-4 s ch3 4 dB over ch2; 4-5 s ch6 2 dB over ch3 (overlap);
# 6-14 s ch6 alone at -50 dBFS. ch1 is loud throughout but never requested.
SPANS = [
    (1, 0, 14, 0.5),
    (2, 0, 2, 0.3),
    (3, 2, 4, 0.3), (2, 2, 4, 0.3 * 10 ** (-4 / 20)),
    (6, 4, 5, 0.2), (3, 4, 5, 0.2 * 10 ** (-2 / 20)),
    (6, 6, 14, 0.003),
]


@pytest.fixture(scope="module")
def podcast(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("audio") / "podcast.wav"
    path.write_bytes(multichannel_wav(SPANS, 14))
    return path


@pytest.fixture(scope="module")
def prepared(podcast):
    return audio.prepare(podcast, (2, 3, 6))


def rms(x: np.ndarray, a: float, b: float) -> float:
    seg = x[int(a * audio.SAMPLE_RATE):int(b * audio.SAMPLE_RATE)]
    return float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))


def tone_power(x: np.ndarray, freq: float) -> float:
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / audio.SAMPLE_RATE)
    return float(spec[np.abs(freqs - freq) < 5].sum())


# --- preprocessing --------------------------------------------------------------

def test_prepare_shapes(prepared):
    assert prepared.audio.dtype == np.float32
    assert abs(len(prepared.audio) - 14 * audio.SAMPLE_RATE) <= audio.FRAME
    assert prepared.energy.shape == (3, 1400)
    assert prepared.labels == ["ch2", "ch3", "ch6"]


def test_mix_uses_only_requested_channels(prepared):
    x = prepared.audio[: 2 * audio.SAMPLE_RATE]
    assert tone_power(x, 1000.0) < tone_power(x, 300.0) * 1e-4  # ch1 is not in the mix


def test_dynaudnorm_lifts_the_quiet_speaker(podcast, prepared):
    raw = audio.prepare(podcast, (2, 3, 6), normalize="anull")  # same path, no normalisation
    gap_raw = db(rms(raw.audio, 0, 2)) - db(rms(raw.audio, 9, 13))
    gap_norm = db(rms(prepared.audio, 0, 2)) - db(rms(prepared.audio, 9, 13))
    assert gap_raw > 35  # -10.5 vs -53 dBFS
    assert gap_norm < 15
    assert np.max(np.abs(prepared.audio)) <= 1.0


def test_dynaudnorm_uses_t8_values():
    assert audio.DYNAUDNORM == "dynaudnorm=f=500:g=11:p=0.95:m=100"


def test_unknown_channel_is_rejected(podcast):
    with pytest.raises(InvalidChannels, match="6 channel"):
        audio.prepare(podcast, (2, 7))


def test_mono_file_single_channel(tmp_path):
    path = tmp_path / "mono.wav"
    path.write_bytes(make_wav(1.0))
    p = audio.prepare(path, (1,))
    assert word_speaker(p, 0.2, 0.5) == "ch1"
    with pytest.raises(InvalidChannels):
        audio.prepare(path, (2,))


# --- speaker by channel -------------------------------------------------------------

@pytest.mark.parametrize("start,end,label", [
    (0.2, 1.8, "ch2"),      # alone
    (2.2, 3.8, "ch3"),      # 4 dB over ch2
    (4.2, 4.8, "overlap"),  # within 3 dB
    (7.0, 7.4, "ch6"),      # quiet, but alone
])
def test_word_speaker(prepared, start, end, label):
    assert word_speaker(prepared, start, end) == label


def test_word_speaker_zero_length_word_uses_one_frame(prepared):
    assert word_speaker(prepared, 1.0, 1.0) == "ch2"


def test_word_speaker_past_end_clamps(prepared):
    assert word_speaker(prepared, 20.0, 21.0) == "ch6"


def test_segment_speaker_majority_and_ties():
    assert segment_speaker(["ch2", "ch3", "ch2", "overlap"]) == "ch2"
    assert segment_speaker(["ch3", "ch2", "ch2", "ch3"]) == "ch3"  # tie: first reached
    assert segment_speaker([None, None]) is None
    assert segment_speaker([]) is None


@pytest.mark.parametrize("raw,expected", [("2,3,6", (2, 3, 6)), (" 2 , 6 ", (2, 6)), ("1", (1,))])
def test_parse_channels(raw, expected):
    assert parse_channels(raw) == expected


@pytest.mark.parametrize("raw", ["0", "2,2", "a", "2,,3", "-1", "2;3", ""])
def test_parse_channels_rejects(raw):
    with pytest.raises(ValueError):
        parse_channels(raw)


# --- SRT ------------------------------------------------------------------------------

def test_srt_format():
    segs = [
        {"start": 0.0, "end": 1.5, "text": "שלום", "speaker": "ch2"},
        {"start": 1.5, "end": 2.0, "text": ""},
        {"start": 3661.25, "end": 3662.0, "text": "מה  שלומך\nהיום", "speaker": "overlap"},
        {"start": 3662.0, "end": 3663.0, "text": "בלי דובר"},
    ]
    assert to_srt(segs) == (
        "1\n00:00:00,000 --> 00:00:01,500\n[ch2] שלום\n\n"
        "2\n01:01:01,250 --> 01:01:02,000\n[overlap] מה שלומך היום\n\n"
        "3\n01:01:02,000 --> 01:01:03,000\nבלי דובר\n"
    )


# --- engine (model stubbed) -------------------------------------------------------------

class StubModel:
    """Returns fixed segments with words; records what transcribe was given."""

    def __init__(self):
        self.calls = []

    def transcribe(self, audio_input, **kwargs):
        self.calls.append((audio_input, kwargs))
        w = lambda s, e, t: SimpleNamespace(start=s, end=e, word=t, probability=0.91234)
        words = kwargs["word_timestamps"]
        segs = [
            SimpleNamespace(start=0.0, end=4.0, text=" אחת שתיים שלוש",
                            words=[w(0.2, 0.9, " אחת"), w(1.0, 1.8, " שתיים"), w(2.2, 3.8, " שלוש")] if words else None),
            SimpleNamespace(start=4.0, end=8.0, text=" ארבע חמש",
                            words=[w(4.2, 4.8, " ארבע"), w(6.5, 7.5, " חמש")] if words else None),
        ]
        return iter(segs), SimpleNamespace(duration=14.0)


@pytest.fixture
def engine(tmp_path):
    e = WhisperEngine(Settings(log_dir=tmp_path))
    e._model = StubModel()
    return e


def opts(**kw):
    return Options("he", 5, True, None, **kw)


def test_engine_default_is_unchanged(engine, podcast):
    out = engine.transcribe(podcast, opts())
    audio_input, kwargs = engine._model.calls[-1]
    assert audio_input == str(podcast)
    assert kwargs["word_timestamps"] is False
    assert out["segments"][0] == {"start": 0.0, "end": 4.0, "text": "אחת שתיים שלוש"}


def test_engine_word_timestamps(engine, podcast):
    out = engine.transcribe(podcast, opts(word_timestamps=True))
    seg = out["segments"][0]
    assert set(seg) == {"start", "end", "text", "words"}
    assert seg["words"][0] == {"start": 0.2, "end": 0.9, "word": "אחת", "probability": 0.912}
    assert engine._model.calls[-1][0] == str(podcast)  # no preprocessing without channels


def test_engine_channels_labels_words_and_segments(engine, podcast):
    out = engine.transcribe(podcast, opts(word_timestamps=True, channels=(2, 3, 6)))
    audio_input, kwargs = engine._model.calls[-1]
    assert isinstance(audio_input, np.ndarray) and audio_input.dtype == np.float32
    assert kwargs["word_timestamps"] is True
    s1, s2 = out["segments"]
    assert [w["speaker"] for w in s1["words"]] == ["ch2", "ch2", "ch3"]
    assert s1["speaker"] == "ch2"
    assert [w["speaker"] for w in s2["words"]] == ["overlap", "ch6"]
    assert s2["speaker"] == "overlap"  # tie, first reached


def test_engine_channels_without_word_output(engine, podcast):
    out = engine.transcribe(podcast, opts(channels=(2, 3, 6)))
    assert engine._model.calls[-1][1]["word_timestamps"] is True  # needed for labels
    assert set(out["segments"][0]) == {"start", "end", "text", "speaker"}


def test_engine_bad_channel(engine, podcast):
    with pytest.raises(InvalidChannels):
        engine.transcribe(podcast, opts(channels=(9,)))
    assert engine._model.calls == []


# --- API ---------------------------------------------------------------------------------

WAV_1S = make_wav(1.0)


def post(client, **fields):
    return client.post("/transcribe", files={"file": ("a.wav", WAV_1S, "audio/wav")}, data=fields)


def test_api_defaults_off(client):
    post(client)
    o = client.engine.calls[-1]
    assert (o.word_timestamps, o.channels) == (False, None)


def test_api_passes_words_and_channels(client):
    r = post(client, word_timestamps="true", channels="2, 3,6")
    assert r.status_code == 200, r.text
    o = client.engine.calls[-1]
    assert (o.word_timestamps, o.channels) == (True, (2, 3, 6))
    assert "srt" not in r.json()


def test_api_empty_channels_means_off(client):
    post(client, channels="")
    assert client.engine.calls[-1].channels is None


@pytest.mark.parametrize("fields,code", [
    ({"channels": "0"}, "invalid_channels"),
    ({"channels": "2,x"}, "invalid_channels"),
    ({"word_timestamps": "maybe"}, "invalid_request"),
    ({"srt": "maybe"}, "invalid_request"),
])
def test_api_invalid(client, fields, code):
    r = post(client, **fields)
    assert r.status_code == 422
    assert r.json()["error"] == code
    assert client.engine.calls == []


def test_api_srt(client):
    r = post(client, srt="true")
    assert r.status_code == 200
    assert r.json()["srt"].startswith("1\n00:00:00,000 --> 00:00:01,000\n")


class ChannelRejectingEngine(FakeEngine):
    def transcribe(self, path, options):
        raise InvalidChannels("file has 1 channel(s); requested [3]")


def test_api_channel_not_in_file_is_422(make_client):
    c, _, _ = make_client(ChannelRejectingEngine())
    wait_ready(c)
    r = post(c, channels="3")
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_channels"
    assert "1 channel" in r.json()["detail"]
