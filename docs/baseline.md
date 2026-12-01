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
