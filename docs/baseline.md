# Baseline: WER and CER of the service as shipped

First measured accuracy of `main` @ `bb6b444`, run 2026-12-01 with
`eval/run_eval.py` against the service on 127.0.0.1. Nothing was tuned.

## Result

```text
files: 167  ok: 167  failed: 0
WER: 21.29%  (601 errors / 2823 reference words)
CER: 11.57%  (1823 errors / 15759 reference chars)
audio: 1511.04 s  processing: 4563.8 s
processing / audio: 3.02x
```

Corpus-level rates (total edits / total reference words or characters), as
`run_eval.py` defines them.

## What ran

- **Service:** `main` @ `bb6b444`, started as in the Dockerfile
  (`uvicorn app.main:create_app --factory --workers 1`) but directly in a
  Python 3.14.10 venv, not in the image. faster-whisper 1.2.1, CTranslate2 4.9.1.
- **Model:** `ivrit-ai/whisper-large-v3-turbo-ct2` @
  `72ad623a37947395efcc3933132353790e5a12f5`, `COMPUTE_TYPE=int8` (loads as
  `int8_float32` on this CPU), `CPU_THREADS=0`.
- **Decoding:** service defaults: `language=he`, `beam_size=5`,
  `vad_filter=true`, no hotwords.
- **Hardware:** Oracle Cloud VM, **Arm Neoverse-N1, 2 cores visible**,
  cgroup cap 1.5 CPU and 4 GiB. Other agent containers share the same 2 cores,
  so the timings are not from an idle machine.
- **Client:** `eval/run_eval.py --resume`, one file at a time.

## Dataset and subset

The brief's first choice, `ivrit-ai/eval-d1` (revision `7899b0427df2`), is
gated: it needs the ivrit.ai License to be accepted with a checkbox on a
Hugging Face account, and its files return 401 without one. So, as the brief
says, this baseline uses the fallback:

- **Dataset:** `google/fleurs`, config `he_il`, split `test`
- **Revision:** `70bb2e84b976b7e960aa89f1c648e09c59f894dd`
- **License:** CC BY 4.0
- **Files:** `data/he_il/test.tsv` and `data/he_il/audio/test.tar.gz`
  (sha256 `f09f2335973d7ff5469c0e88fc37b528e66ec2ff2af5346438daacb3fbd84a53`)
- **Full split:** 792 recordings of 347 sentences, 123.0 minutes
- **Reference text:** the `raw_transcription` column (3rd in the TSV),
  normalized by `eval/normalize.py`

**Subset rule (deterministic):** sort the 792 rows by
`sha256(file name)`, keep the first recording of each sentence id, stop
once the total reaches 25 minutes. Result: **167 recordings, 167 different
sentences, 1511.0 s = 25.18 minutes** of audio.

Notes on the subset:

- Every row of the he_il test split is labelled MALE, so the subset is too. I
  did not check whether the labels are right.
- One recording, `5056734897370955044` (sentence 1974), is 0.84 s long in
  FLEURS itself but its reference is a whole sentence. It scores 100% WER. It
  stays in, per the rule; without it WER is 21.04% and CER 11.26%.

Audio and manifest stay outside the repo. Rebuild the manifest with:

```python
import csv, hashlib
rows = list(csv.reader(open("test.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE))
rows.sort(key=lambda r: hashlib.sha256(r[1].encode()).hexdigest())
seen, sel, total = set(), [], 0.0
for r in rows:
    if r[0] in seen:
        continue
    seen.add(r[0]); sel.append(r); total += int(r[5]) / 16000
    if total >= 25 * 60:
        break
with open("manifest.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["audio_path", "reference_text"])
    w.writerows([f"audio/{r[1]}", r[2]] for r in sel)
```

<details><summary>The 167 FLEURS file ids in the subset (`&lt;id&gt;.wav`), in run order</summary>

```text
1825231251315814481 3267293553124454901 14084216550246875859
8639341642091668722 8477322149845985730 15389355567831567202
9882296549860200214 15895414148349638118 7913448261542785396
15992318982873520093 12865929532887352091 7723987328832982429
11412142412381281855 17562120368297921742 1752079472088383675
12019586015774085586 17545957858627277804 5904907176764029270
18291349890117349166 5056734897370955044 12758750200296686683
4325190247732163591 4190226935603703886 838864343441292617
14100747669537807524 11984434273244661719 13584319801451565517
4621840870354467786 13782547426842122818 4600619609092480735
12010375412324118246 2414977713285495405 7473062683910628534
6212640720280709545 16421114489183652170 15059412152971708790
3187396485011382477 9654388647026378351 5790674406721399370
12839277547901490382 6196492547426735867 17977212741754698469
17167364164350097546 2360658388181844369 4677335928352915
16403801482831355729 9820397420785835550 15325133389011962110
10573557091529397830 6546517111437617912 3781407519544336184
102772611047274998 12670349978739832720 16746569958697254944
6310851759183136958 3859318937167018375 14379569790704174161
3293916253527557419 6727535227487407219 8803885229398908609
1467441046171459902 14417711859370835383 4239376441045314500
6977850617608600585 1398936206005087514 9906031507016983636
7220901400489669549 6682836572802223990 5439590505738209009
16959021777950414304 9768676858635362852 15440993504150702562
14499034024519646219 12296757357528132667 5515850014263809074
3105307215979761623 10527083781363523307 14245740898789534412
1232838452575659627 10072864448619362839 292762740585221028
18388432421038365321 461956400888680732 3471313510990959749
11218913600946265333 8879531117843766353 3745638736212203570
7975975959704903424 10134852631230695304 3916788000864021273
6457361672708840513 1828348126740160384 15261591593939756460
15826498716795262467 9779923481430508155 11904253951210866719
6737471300044588226 10084140871285206364 6388256301679122745
4517844366475620192 12890547490073560208 12920707565469808761
1451165072797025383 15183158283356967532 11988306597403706395
4896836908679664197 13153440397656749934 12417936699823742969
1341942902607128697 8162479462472335678 418127212713285378
1350826441917093375 2294405282867555319 877485761542230138
6586149398476897836 15331612683969783035 3308856717849765187
17094305295227949694 12952154743528659681 6413359253296060137
4139006748747288580 6280519902338658127 13518209440213262082
14614647569731607369 1071817449427799096 16473915741881200993
17041029659392314430 4848975138898370237 11089017973699285510
10744260442384711132 8193119912657260640 1803155917495283910
9562271198906985578 15326679477862451102 8847368506816861438
15443384694759316031 11820054623908755150 15829726637738138381
13607936325573370935 14404375325070134017 5715002913907859535
13769277993402400810 4232200015686490270 16048281977742897081
7135388436747476599 13557899465202629504 17171468810841175967
13701706937244368169 8139398818360073401 12656459249986063319
7151673752467324945 3182284832674191542 10038716172933916115
1427225464792498559 1100366397166414472 13007223986933300059
10411778062797696632 4416510037029296109 3598140641113031108
5353416627521676303 15627130382982267556 2874102260202993477
1550527893477099483 11086736344915854194 1307637785513701847
13309232283142589039 349286455314685593
```

</details>

## Speed

3.02 s of processing per second of audio overall, but that ratio comes from
short clips. The median clip is 7.9 s long and took 26.8 s. Each clip costs
at least about 23 s whatever its length (2.6 s → 23.2 s, 25.5 s → 37.9 s), because
Whisper encodes a full 30-second window whatever the audio inside it. Long
recordings come out much better: PR #1 measured 1.83x on a 103 s clip on the
same VM. **Do not use 3.02x to plan for hour-long files.** The 0.84 s clip took
0.05 s because VAD found no speech and nothing was decoded.

## Compared with ivrit.ai's leaderboard

ivrit.ai publishes this model on FLEURS in their
[hebrew-transcription-leaderboard](https://huggingface.co/spaces/ivrit-ai/hebrew-transcription-leaderboard)
(space revision `f47659bb12240450db4845c92e03b8447279753a`, 2026-11-30).
The pinned revision `72ad623a` only changes the README on top of
`a2cec1d397` ("New version: 2025.05.13"), so the row that matches is
`ivrit-ai/whisper-large-v3-turbo-ct2-20250513`:

```text
                                                        WER     CER
leaderboard, full test split (792 files), benchmark.csv 18.1%   -
leaderboard predictions, same 167 files, their scoring  20.8%   -
leaderboard predictions, same 167 files, our scoring    20.7%   11.3%
this service, 167 files, our scoring                    21.3%   11.6%
```

The per-file leaderboard predictions are in the space at
`results/accuracy/ivrit-ai-whisper-large-v3-turbo-ct2-20250403/ivrit-ai-whisper-large-v3-turbo-20250513/fleurs.csv`.
Its `model` column is `/root/asr-training/large-v3-turbo-20250513/ct2`.
`benchmark.csv` is corpus WER: recomputing it from that file gives
0.1814.

What the rows show:

- **Subset vs full split:** our 167 files are harder than the full 792. The
  same leaderboard predictions score 18.1% on all 792 and 20.8% on these 167.
  Compare 21.3% with 20.8%, not with 18.1%.
- **Normalization:** small. The leaderboard uses ivrit-ai's
  `HebrewTextNormalizer` and jiwer, and its references are FLEURS's
  `transcription` column, which has the punctuation already removed.
  `eval/normalize.py` with `raw_transcription` scores the same predictions
  0.1 points lower (20.7% vs 20.8%). The normalizer was aligned with
  ivrit-ai's `evaluate_model.py` in PR #3, except that it does not remove
  text inside brackets.
- **The remaining +0.6 points (20.7% → 21.3%)** come from how we decode, and I
  did not separate the causes. Two differences: ivrit-ai's engine
  (`asr-training` @ `69709f31`, `engines/faster_whisper_engine.py:16`) calls
  `model.transcribe(audio, language="he")` with faster-whisper's defaults
  (beam 5, **no VAD**) and the default compute type (presumably float16 on
  GPU), while this service runs **int8 on CPU with VAD on**.
  [Where the 0.6 points go](#where-the-06-points-go) separates them.

## Where the 0.6 points go

Two variants, run 2026-12-01 on the same 167 files with the same
service, model, hardware and scoring as the baseline. Each changes one
thing:

- **a. VAD off:** `int8`, requests sent with `vad_filter=false`
  (`run_eval.py --vad-filter false`). Everything else is the default.
- **b. float32:** service started with `COMPUTE_TYPE=float32`, VAD on
  (default). **Stopped at 126 of 167 files.** By then variant a had
  answered the question, and b could not be deployed anyway (see below).

```text
all 167 files                     WER     CER     processing/audio
baseline (int8, VAD on)           21.29%  11.57%  3.02x
a. int8, VAD off                  20.72%  11.30%  3.06x
ivrit.ai predictions, our scoring 20.7%   11.3%   -
```

b only covers 126 files, so all four are compared on those same 126
(1174 s of audio):

```text
126 files done by b               WER     CER     processing/audio  median per file
baseline (int8, VAD on)           20.79%  11.54%  2.90x             26.8 s
a. int8, VAD off                  20.65%  11.60%  2.96x             27.3 s
b. float32, VAD on                21.30%  11.71%  6.02x             56.1 s
ivrit.ai predictions, our scoring 20.74%  11.51%  -                 -
```

**VAD closes the gap; float32 does not.**

- Turning VAD off brings WER from 21.29% to 20.72%, the same as ivrit.ai's
  own predictions scored our way (20.7%), and CER to 11.30% (theirs 11.3%).
- The transcripts themselves move towards ivrit.ai's. After normalization,
  134 of 167 transcripts are word-for-word identical to the leaderboard's
  with VAD off, against 101 with VAD on. This is the stronger evidence: the
  WER change alone is 16 word errors out of 2823, spread over many files (25
  better, 17 worse), too few to separate from noise by itself.
- float32 makes no difference to accuracy on the 126 files it finished
  (21.30% vs 20.79% for the baseline, 11 more word errors). It agrees with
  the leaderboard on 83 of 126 transcripts, against 79 for the baseline and
  103 for VAD off. The remaining differences from the leaderboard (33 files
  with VAD off) are probably int8/CPU against ivrit.ai's GPU setup. I did not
  test that.
- Most of the 0.6 points come from the 41 files that b did not reach. On the
  126 files the four rows sit within 0.7 points of each other. This
  measurement is no finer than about half a point.

**Speed cost.**

- **VAD off:** +1.2% in total processing on these clips (4563.8 s →
  4616.9 s), median per file 26.8 s → 27.3 s. That is the expected cost on
  short, fully spoken clips. VAD only saves time where there is silence to
  skip. The one near-silent file here (0.84 s, `5056734897370955044`) went
  from 0.05 s with VAD to 22.4 s without it, and the transcript is empty
  either way.
- **float32:** about 2.1 times slower than int8 (6.02x against 2.90x on the
  same 126 files). The service also holds about 3.6 GiB resident (VmHWM 3.64
  GiB) against about 1.5 GiB for int8, which is over the 3 GB cap planned for
  the server container. It cannot be deployed as configured.

**Recommendation (not applied in this PR):** make `vad_filter=false` the
default. First, test it on real long recordings (the podcast audio in T5).
VAD is there to skip long silences and non-speech in long recordings. That
saves processing time, and it can stop Whisper from inventing text over
silence. FLEURS clips are short and fully spoken, so this test cannot show
either effect. If VAD helps on long recordings, an alternative is to keep it
on and tune its parameters (`min_silence_duration_ms`, `speech_pad_ms`). Its
cost on FLEURS is probably speech cut at segment edges, though I did not check
that file by file. Keep `COMPUTE_TYPE=int8`.

Per-file results for both variants, and the paired comparison, stay outside
the repo, like the baseline's.

## Long recordings

FLEURS clips are short and fully spoken, so the comparison above cannot show
what VAD is for. This section tests it on one synthetic long recording with a
known reference. Run 2026-12-02 on `main` @ `5ea48b2`, same service, model,
hardware and scoring as the baseline (int8, `beam_size=5`, `language=he`). The
whole file goes in one request, once per setting.

**The recording** (`eval/make_longform.py`, seed `20261202`):

- 124 FLEURS he_il test clips, one per sentence, none from the baseline's 167
  sentences: 1200.6 s of speech.
- 123 gaps between them, 429.8 s in all: 107 short silences (0.5–4 s), 10
  long silences (8–15 s), one 60 s block of silence, and 5 stretches of pink
  noise at −40 dBFS RMS (3–10 s).
- 1630.4 s (27:10) in total, 16 kHz mono FLAC. The reference is the clips'
  `raw_transcription`, in order.

**How the output is scored:**

- WER and CER over the whole file, as `run_eval.py` computes them.
- **Dropped speech:** the reference and output words are aligned (minimum
  edit distance). A sentence counts as dropped when under 20% of its words
  are matched, and as partial at 20–50%.
- **Hallucinations:** an output segment counts as "in a gap" when over half
  its duration falls inside gaps. It is a hallucination when under half of its
  words appear in the neighbouring reference sentences. Otherwise it is real
  speech whose timestamps stretch into the gap ("drift").

### Finding: quiet speech in a long request is dropped whole

The first pair ran on the clips at their FLEURS levels. FLEURS he_il test
recordings range from −75 to −8 dBFS RMS, and 37 of the 124 clips are below
−45 dBFS.

```text
FLEURS levels           WER     CER     processing/audio  sentences lost
VAD on                  40.32%  34.27%  0.78x             37 (+1 scoring artifact, #25 below)
VAD off                 39.96%  33.14%  1.16x             36 (+1 partial)
```

- **Every lost sentence is a quiet one.** With VAD on, all 37 clips below
  −45 dBFS were lost. With VAD off, 36 were lost and one at −51.5 dBFS came
  through partly. No clip at −37.5 dBFS or above was lost to level. The file
  has no clips between −45 and −37.5 dBFS, so the threshold lies somewhere in
  that range. These measurements cannot place it more precisely.
- **The model hears these clips on their own.** The baseline has 58 clips
  that are this quiet, sent one per request, and they were transcribed. In
  one long request they produce no text at all, with VAD on or off. So
  turning VAD off does not fix it. The cause is not VAD.
- **This is the risk for raw podcast audio.** A guest on a quiet microphone
  after a loud host can vanish from the transcript, with no error and no
  gap in the text to show it.
- 30% of the full FLEURS he_il test set (238 of 792 recordings) is
  below −45 dBFS.

I could not tell whether the model ignores quiet audio as such, or carries
context forward from the loud speech and skips what follows. Sending
`condition_on_previous_text=false` would separate the two. The service does
not expose that option (the request takes `language`, `beam_size`,
`vad_filter` and `hotwords` only), so it was not tested, and the service was
not changed for it.

### Normalized: VAD on against VAD off

The second pair ran on the same layout with every clip brought to −20 dBFS
RMS (`--clip-dbfs -20`, gain −11.7 to +44.4 dB, peaks capped at −1 dBFS, no
clipped samples). The noise gaps stay at −40 dBFS.

```text
clips at -20 dBFS       WER     CER     processing/audio  dropped  in-gap words (hallucinated)
VAD on                  17.31%  8.20%   1.04x (1687.7 s)  0        0 (0)
VAD off                 16.60%  7.86%   1.29x (2100.3 s)  0        77 (7)
```

- **Accuracy is about the same.** VAD off is ahead by 16 word errors out of
  2247, the same size as on FLEURS and too few to separate from noise.
  Neither setting drops a sentence. Sentence #25 shows as "dropped" with VAD
  on, but the model moved the words of a party's name to after the rest of
  the sentence, so the alignment missed it. Sentence #32 is partial (42%) with
  VAD on.
- **VAD on saves about 20% of the processing time** (1688 s against 2100 s).
  Gaps are 26% of the file. VAD on was still slower than real time (1.04x) on
  this shared machine.
- **Hallucinations: only with VAD off, and only in the 60 s silence.** Two
  segments, 7 words, parliamentary phrases of thanks with nothing to do with
  the neighbouring sentences: "אדוני
  היושב-ראש, תודה." (1385.8–1386.3 s) and "תודה רבה לכם." (1415.8–1445.7 s).
  Nothing in the short or long silences, and nothing in the noise. On the
  FLEURS-level file, VAD off also made one up in the same block: "אדוני
  היושב-ראש, חבריי חברי הכנסת, אני רוצה להודות את זה." (1424.0–1449.5 s, 11
  words).
- **Timestamps drift into gaps only with VAD off.** Five segments of real
  speech (70 words) end well into the following long silence or noise, with
  over half their duration in the gap, for example "אירופה היא יבשת קטנה
  יחסית אך עם מדינות עצמאיות רבות." (604.6–618.2 s, 68% in noise). The text is
  correct. Only the time range is wrong, which matters for subtitles or
  jumping to a quote. With VAD on there are none.

**Recommendation (not applied in this PR):** keep `vad_filter=true` as the
default (`VAD_FILTER_DEFAULT`, PR #7). This replaces the recommendation above
to turn it off. On long recordings VAD costs no measurable accuracy, saves
about a fifth of the processing time on this file, and removes both the hallucinations over
long silence and the timestamp drift. I tested no other VAD parameters, and
nothing here points to a better middle ground.

**More important than VAD: bring the audio to an even level before
transcribing** (a per-segment gain such as ffmpeg `dynaudnorm`; one-pass
`loudnorm` does not help, see the next section). On this file it took WER from 40% to 17% and recovered
all 37 lost sentences, far more than either VAD setting changes. Whether the
service should do this itself, and whether real podcast audio has the same
problem at the same levels, are open questions. T5's recordings are the place
to check.

Raw responses and the per-sentence analysis stay outside the repo.

```sh
python eval/make_longform.py --tsv test.tsv --audio-dir audio/test --out-dir longform            # FLEURS levels
python eval/make_longform.py --tsv test.tsv --audio-dir audio/test --out-dir longform-lvl --clip-dbfs -20
curl -F file=@longform-lvl/longform.flac -F vad_filter=true  http://127.0.0.1:8000/transcribe
curl -F file=@longform-lvl/longform.flac -F vad_filter=false http://127.0.0.1:8000/transcribe
```

## Quiet speech in long recordings: fixes

Four ways to recover the 37 quiet sentences lost from the FLEURS-level
recording above. Run 2026-12-02 on `main` @ `da51258`: the same file (seed
`20261202`, no `--clip-dbfs`), reference and scoring, turbo int8, `beam_size=5`,
`language=he`, VAD on. One request per variant except chunking.

### Why the quiet sentences vanish

faster-whisper 1.2.1 computes the log-mel features over the whole request at
once (`transcribe.py:916`, after VAD has joined the speech) and clamps every
cell to at most 80 dB below the loudest cell in the whole request
(`feature_extractor.py:227`, `max(log_spec, log_spec.max() - 8.0)`). A clip
40 dB quieter than its neighbours sits almost entirely on that floor:

```text
share of a sentence's mel cells on the floor   37 quiet clips (<-45 dBFS)   87 others
whole file, as sent                            89.6%                         27.8%
the same sentence on its own                    2.3%                         18.1%
```

So the model gets near-constant input where the quiet speech is. That
explains why VAD off did not help, and why the same clips transcribe fine one
per request. The figures are medians over each group. VAD makes it worse
on this file: it removed 12:18 of audio against 8:50 on the normalized file,
so it also cut about 3.5 minutes of quiet speech before the model saw it.

### Results

```text
variant                          WER     CER     processing/audio  quiet recovered  dropped  partial  in-gap words (halluc.)
FLEURS levels, VAD on (T6)       40.32%  34.27%  0.78x             0/37             38       0        0 (0)
FLEURS levels, VAD off (T6)      39.96%  33.14%  1.16x             0/37             36       1        89 (11)
1 dynaudnorm                     17.58%   8.01%  1.10x             37/37            1        0        4 (0)
2 loudnorm (control)             39.70%  33.57%  0.93x             1/37             36       0        8 (0)
3 chunking, 27 requests          38.36%  31.16%  0.95x             5/37             32       2        0 (0)
4 condition_on_previous_text=F   40.59%  34.39%  0.64x             0/37             38       1        8 (0)
clips at -20 dBFS, VAD on (T6)   17.31%   8.20%  1.04x             all              1        1        0 (0)
```

"Quiet recovered" counts the 37 clips below −45 dBFS that are neither dropped
(<20% of words matched) nor partial (20–50%). The one "dropped" sentence in
the dynaudnorm and −20 dBFS rows is #25, the reordering artifact described
above. Processing is the service's `processing_s` (for chunking, the sum over
27 requests; wall time was 1561 s), except variant 4, which ran in-process
without HTTP.

1. **ffmpeg `dynaudnorm=f=500:g=11:p=0.95:m=100`** on the whole file, then
   one request. Recovers all 37 sentences and lands within 0.3 WER points of
   the per-clip normalized file, with no hallucinations. Every quiet clip
   ends up above −45 dBFS (median −21.7). The filter takes 1.5 s on the
   27-minute file. Transcription is 6% slower than the normalized file and
   40% slower than the original, because there is now speech to decode where
   there was none. The defaults are not enough: `g=31` (a 15.5 s window)
   with `m=10` (at most +20 dB) still left 78% of the quiet clips' mel cells
   on the floor, and `g=31:m=100` 49%. A window of 5.5 s and up to +40 dB is
   what it takes when a quiet speaker follows a loud one. The cost: it also
   lifts the −40 dBFS noise gaps to about −16 dBFS, as loud as speech. With
   VAD on this produced no hallucination (one segment of real speech drifted
   into a noise gap). VAD off on boosted noise was not tested.
2. **ffmpeg `loudnorm=I=-24:LRA=7:TP=-2`, one pass.** No help, as expected.
   The quiet clips stay where they were relative to the loud ones (median
   −60.4 dBFS after, against −26.0 for the rest). It also takes 31 s,
   because it upsamples to 192 kHz internally.
3. **Chunking at silences.** ffmpeg `silencedetect=noise=-60dB:d=0.3` on the
   audio itself; from each chunk start, cut in the middle of the longest
   silence between +30 s and +90 s. 27 chunks of 30–87 s, no cut inside a
   sentence. Recovers 5 of 37. Every chunk still holds at least one loud
   sentence, so the floor is still set by it (median 84% of quiet cells on
   the floor). It would only help where a quiet speaker talks alone for a
   whole chunk. No hallucinations in gaps. It adds a splitter, 27 requests
   and timestamp offsets.
4. **`condition_on_previous_text=False`**, faster-whisper called directly
   (same model directory and revision, int8, `cpu_threads=0`, VAD on). No
   help. This answers the open question in the previous section: the model
   is not carrying context forward from the loud speech and skipping what
   follows. It is not seeing the quiet speech. This was 19% faster than the
   service's VAD-on run, but that run went through HTTP and the service's
   ivrit wrapper, so the speed is not a like-for-like comparison.

**Recommendation (not applied in this PR):** run `dynaudnorm` with the
parameters above on every upload before transcribing, as the service's
default, and keep `vad_filter=true` (it keeps the boosted noise from turning
into text). The cost is one ffmpeg pass (about 0.1% of the transcription
time) and a binary in the image. On level-matched audio it should change
little (not tested: the next check is to run it on the −20 dBFS file and
confirm WER stays near 17.3%). Leave out loudnorm, chunking and
`condition_on_previous_text` for this problem. Whether real podcast audio
shows the same gap is still for T5. The earlier suggestion in this document
to use `loudnorm` is wrong for this case.

Raw responses, the analysis and the scripts that made them stay outside the
repo.

```sh
ffmpeg -i longform.flac -af dynaudnorm=f=500:g=11:p=0.95:m=100 -ar 16000 -ac 1 dyn.flac
ffmpeg -i longform.flac -af loudnorm=I=-24:LRA=7:TP=-2 -ar 16000 -ac 1 loud.flac
curl -F file=@dyn.flac -F language=he http://127.0.0.1:8000/transcribe
```

## Reproduce

```sh
MODELS_DIR=/path/to/models LOG_DIR=/tmp/logs \
  uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
python -u eval/run_eval.py manifest.csv --url http://127.0.0.1:8000 --out results.csv --resume
# variant a: same service, VAD off per request
python -u eval/run_eval.py manifest.csv --url http://127.0.0.1:8000 --out results-vadoff.csv --resume --vad-filter false
# variant b: restart the service with COMPUTE_TYPE=float32, then run with --out results-fp32.csv
```

If the run dies, run the same command again: `--resume` picks up where it
stopped. This run was done that way: a first attempt died at 139/167 with
nothing saved, before rows were written one at a time.
