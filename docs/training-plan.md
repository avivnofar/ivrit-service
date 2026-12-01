# Training plan: fine-tuning whisper-large-v3-turbo on a free GPU notebook

A report, not a run. Nothing here has been trained, timed or measured. Every
statement is marked as one of:

- **[source]** read in the files listed at the end, at the SHAs given there
- **[estimate]** my arithmetic or judgement; check it in the first hour of a real run
- **[public]** platform limits as publicly documented; not checked here

Source repo: [ivrit-ai/asr-training](https://github.com/ivrit-ai/asr-training)
at commit `69709f31f28d2b99460661548e94b4408feaa80d` (2026-11-30, MIT).

## Recommendation

Use ivrit-ai's own `train-whisper.py`, starting from
`ivrit-ai/whisper-large-v3-turbo` (the Hebrew model this service already runs,
in its transformers form), with **its LoRA path (`--use_qlora`)** on a single
16 GB T4. Merge the adapter with `merge-lora-whisper.py`, convert to
CTranslate2 at float16, and let the service quantize to int8 at load time as it
does today. Score before and after with `eval/run_eval.py` on the same
held-out manifest.

Why LoRA rather than full fine-tuning: the script unchanged cannot do full
fine-tuning of turbo on 16 GB [estimate, below], while its LoRA path fits with
room to spare. Full fine-tuning is possible with a two-line code change, and is
what ivrit-ai themselves did on 8×A40 [source]; it is the step up if LoRA does
not move WER enough.

## 1. The recipe [source]

`train-whisper.py` (Hugging Face `Seq2SeqTrainer`) supports both modes:

- **Full fine-tuning** is the default: the whole model is loaded and trained
  (L420-423).
- **`--use_qlora`** loads the base model in **8-bit** (bitsandbytes
  `load_in_8bit`, L416-419 — despite the name, not 4-bit) and adds LoRA with a
  **hard-coded** config: `r=64, lora_alpha=1, use_rslora=True`,
  targets `q_proj k_proj v_proj out_proj fc1 fc2`, dropout 0.05 (L165-181).
  There are no CLI flags for LoRA rank, alpha or targets. peft's
  `prepare_model_for_kbit_training` turns gradient checkpointing on by
  default, so this path gets it implicitly.

Flags that matter on a notebook (defaults in brackets):

```text
--model_name                  [openai/whisper-large-v2]  set it explicitly
--output_model_name           required; also the output directory
--skip_push_to_hub            push to --hf_org_name [ivrit-ai] is ON by default
--train_datasets / --eval_datasets   "name[:split]", Hub id or save_to_disk dir
--mixed_precision             [none = fp32]  bf16 | fp16 | tf32
--attn_implementation         [none]  sdpa
--per_device_train_batch_size [16]
--gradient_accumulation_steps [2]
--learning_rate               [1e-5]
--lr_scheduler_type           [constant_with_warmup]
--warmup_steps                [500]  overrides --warmup_ratio
--num_train_epochs [10] / --max_steps [-1]
--save_steps [500]  --max_checkpoints_to_keep  --resume_from_checkpoint
--predict_wer                 off: eval is loss only (cheap)
--include_timestamps_prob [0.5]  --include_prev_text_prob [0.5]
```

There is **no flag for gradient checkpointing or an 8-bit optimizer** in the
full fine-tuning path (neither is set in `Seq2SeqTrainingArguments`,
L438-484). Precision is fp32 unless `--mixed_precision` is passed, so the
script does **not** assume bf16 — important because T4 and P100 have no bf16.

Dependencies: only `transformers==4.48.1` is pinned; `peft`, `accelerate`,
`bitsandbytes` and `torch` are not (`requirements.txt`). On a fresh notebook,
pin versions from around the transformers release (early 2025) if imports
break [estimate].

What ivrit-ai did for the released turbo model, from its model card at HF
commit `f33172a8`: full fine-tune of `openai/whisper-large-v3-turbo`, ~4,700 h
of Knesset audio for 3 epochs, then ~500 h of mixed crowd/recital/filtered
Knesset data for 2 epochs; bf16, LR 1e-5 with linear decay, 800 warmup steps,
batch 32, 8×A40, ~55 h; the release is a weighted average of the two
best checkpoints (`merge-checkpoints-whisper.py`). The card states two
different dataset mixing ratios; treat those numbers as approximate.

## 2. Full fine-tuning or LoRA, and memory [estimate]

Turbo: ~809M parameters, 32 encoder layers and 4 decoder layers, d_model 1280,
128 mel bins, 1,500 encoder positions for 30 s (config at HF `f33172a8`)
[source]. The encoder is ~630M of the parameters and almost all the compute.

**Full fine-tuning, script unchanged, fp16 AMP:** weights + gradients + Adam
state ≈ 16 bytes × 809M ≈ **12.9 GB**, plus ~1.6 GB of fp16 weight copies,
plus activations (~2 GB per 30-s sample with SDPA, much more without). **Does
not fit a 16 GB T4 or P100 at any batch size.**

**Full fine-tuning with a code change** — add `gradient_checkpointing=True`
and `optim="adamw_bnb_8bit"` to `Seq2SeqTrainingArguments`, run with
`--mixed_precision fp16 --attn_implementation sdpa`: ≈ 8 GB of weight,
gradient and optimizer state, ~1.6 GB casts, ~0.3 GB per sample →
**per-device batch 4 fits, maybe 8**; use gradient accumulation 4–8 for an
effective batch of ~32. Tight; start at 4.

**LoRA (`--use_qlora`):** 8-bit base ≈ 0.8 GB, ~0.3 GB of upcast
non-linear parameters, ~56M trainable LoRA parameters (~7%) with their Adam
state ≈ 0.9 GB, activations ~0.2–0.4 GB per sample with checkpointing →
**~3–5 GB at batch 8; batch 16 likely fits**.

Caveats on the LoRA path:

- `lora_alpha=1` with rsLoRA at r=64 scales updates by 1/8, much smaller than
  usual setups, so the default LR of 1e-5 will probably barely move the
  adapter. Expect to need ~1e-4 to 5e-4. Untested judgement; sweep it on a
  small subset first.
- bitsandbytes int8 matmuls are slower than fp16, so LoRA is not much faster
  per sample than full fine-tuning; its gain is memory.
- bitsandbytes on P100 (sm_60), and recent PyTorch wheels on sm_60, were not
  checked. **Prefer T4.**

**Kaggle 2×T4:** with DDP each GPU holds a full replica, so there is no memory
gain, only ~1.8× throughput. The repo ships no DeepSpeed/FSDP config [source].

## 3. Time per hour of audio [estimate]

Every sample is padded to 30 s before the encoder, so cost scales with the
**number of samples**, not seconds of audio. A 5-s clip costs as much as a 30-s
slice.

Rough per-sample cost on one T4 with fp16: **~1–2 s** for full fine-tuning
(8-bit Adam + checkpointing), **~1.5–4 s** for the 8-bit LoRA path. That gives,
per **epoch** over **one hour** of audio:

```text
                          30-s slices (120 samples)   5-s clips (720 samples)
full FT, 1×T4             ~2–4 min                    ~12–24 min
LoRA 8-bit, 1×T4          ~3–8 min                    ~18–48 min
Kaggle 2×T4 (DDP)         divide by ~1.8
```

Example: 50 h as 30-s slices, 3 epochs = 18,000 samples ≈ 5–10 T4-hours
(full FT). That fits a Kaggle week but not one session, so checkpoints must
survive between sessions (below). Eval with `--predict_wer` generates up to 448
tokens per sample and is expensive; keep it to `--max_eval_set_size 200` or
leave it off and score afterwards with `eval/run_eval.py`.

Disk: preprocessed mel features are ~1.5 MB per 30-s sample before padding
compression, so 6,000 samples ≈ 9 GB.

## 4. Data format [source]

A Hugging Face dataset (Hub id, or a local `save_to_disk` directory) with:

- `audio` — `datasets.Audio`, cast to **16 kHz** by the script
  (`preprocess/preperator.py` L410)
- `transcript` — string. **The column must be named `transcript`**; public sets
  using `text` or `sentence` need `rename_column`
  (`preperator.py` L106-121)

Optional:

- `has_timestamps` (bool) — then `transcript` already contains Whisper
  timestamp tokens inline, e.g. `<|0.00|>שלום<|1.20|>`, at 0.02-s resolution,
  0–30 s
- `has_prev` (bool) + `prev_transcript` (string) — previous text, fed as the
  `<|startofprev|>` prompt and masked out of the loss

Limits: **each sample at most 30 s** (longer audio is silently truncated
while the text stays whole, which corrupts the label) and labels over 448
tokens are dropped (`preperator.py` L23, L131-134).

`create_dataset.py` builds this from a folder of recordings with stable-ts
JSON transcripts: it cuts 30-s slices at segment boundaries, writes inline
timestamps and the previous slice's text. For a small set of short clips with
plain text, an `audio` + `transcript` dataset is enough. ivrit-ai train with
timestamps on part of the samples; training on plain text only may weaken
timestamp prediction, which faster-whisper relies on to segment long audio
[estimate]. Check segment timestamps in `/transcribe` output after any
fine-tune.

## 5. From trained model to this service

1. **LoRA only — merge:**
   `python merge-lora-whisper.py --base_model_name ivrit-ai/whisper-large-v3-turbo --lora_model_name <adapter_dir> --output_dir merged`
   It loads the base unquantized in fp16 and applies peft `merge_and_unload`,
   so the 8-bit base used in training does not end up in the result
   (`merge-lora-whisper.py` L24-34) [source].
   Full fine-tuning skips this step; optionally average the best checkpoints
   with `merge-checkpoints-whisper.py --checkpoints c1 c2 --output merged`.
2. **Convert to CTranslate2** — the command `generate_model_formats.py` runs
   (L54-61) [source]:
   ```sh
   ct2-transformers-converter --model merged --output_dir merged-ct2 \
     --copy_files tokenizer.json preprocessor_config.json \
     --quantization float16 --force
   ```
   Running the script itself also needs `pip install GitPython` (it does
   `import git`; not in `requirements.txt`) [source].
3. **int8 for this service.** Two options:
   - **Recommended:** keep the float16 conversion. The service already loads
     `ivrit-ai/whisper-large-v3-turbo-ct2`, a ~1.6 GB float16-sized file, with
     `COMPUTE_TYPE=int8`, and CTranslate2 quantizes at load time (on this CPU
     it reports `int8_float32`). Same path, same service config, and the same
     file still runs fp16 on a GPU.
   - Or `--quantization int8` at conversion: about half the file size and a
     faster load, but fp16 precision is gone for good. The service still
     passes `compute_type=int8`.
4. **Serve it.** Either push `merged-ct2` to a (private) Hugging Face repo and
   set `MODEL_ID` and `MODEL_REVISION` to it for `model-fetch`, or copy the
   directory onto the models volume and set `MODEL_PATH`
   (`app/config.py`). A private repo would also need the fetch step to
   authenticate, which v1 does not do.
5. **Score it.** Run `eval/run_eval.py` against the old and the new model on
   the **same held-out manifest**, never on training audio. Ship only if WER
   drops and processing time does not grow.

## 6. Free notebook limits [public]

- **Kaggle:** ~30 GPU-hours a week, sessions up to 12 h, 2×T4 (16 GB each) or
  1×P100 (16 GB), ~29 GB RAM, ~20 GB persisted in `/kaggle/working`. Internet
  needs a phone-verified account.
- **Colab free:** usually one T4, ~12 GB RAM, sessions up to ~12 h but often
  cut earlier, idle disconnect, no guaranteed GPU. Local disk is wiped.

On both, save checkpoints to persistent storage (Kaggle output, Drive or a
private HF repo) and resume with `--resume_from_checkpoint`. `--save_only_model`
saves space but loses optimizer state on resume.

## 7. Open questions before a run

- What data: how many hours, of what kind of speech, with what transcripts, and
  who owns the recordings? Nothing should be trained on recordings whose
  speakers have not agreed to it.
- Target: what WER on our own held-out set would justify swapping the model?
- Whether `ivrit-ai/whisper-large-v3-turbo` (HF `f33172a8`) is the exact source
  of the CT2 model the service runs (HF `72ad623a`). The CT2 card describes
  older training data; I did not compare weights.

## Files read

`ivrit-ai/asr-training` @ `69709f31f28d2b99460661548e94b4408feaa80d`
(blob SHA from the GitHub trees API):

```text
path                                blob SHA                                  bytes
README.md                           3e0ab88f1d908ae981519b9a0ee836a33b9f0c85   4585
train-whisper.py                    1c594fa8776f1125071dbb44e862481c140ee728  22605
merge-lora-whisper.py               2ccd2d172425a6a9b19c492cb4e8f7b73246b80b   2067
merge-checkpoints-whisper.py        e9ef1a4ba30ea012a5ab09b51b67f830f00f3ec6   4130
generate_model_formats.py           816c33c937076fb5daa3bb3b14afe58abed015c7   7675
requirements.txt                    7545c477a029190cb6d9e8f66ef85eea754a361a    581
requirements.dev.txt                65876d0e38f63ca082104785418889293b625fd7     42
pyproject.toml                      4fa57da010ffcd074ea7f6576c848ca52be05db9    238
create_dataset.py (skimmed)         0601beb86408cb3be38a0c2f82698d84419def35  36359
preprocess/preperator.py            6987f8d9d16d5e90c4a401ce90b6b4e7437ba99b  23074
preprocess/augmentation.py          291c4510822397e0d44cd26739a7e8c6c10e1e1f   1445
preprocess/utils.py                 4bf3bfc2f967c13c7c9d762d1c0723ab75c098c6    897
evaluate_model.py                   57fde5daa551c3d0d342d1c9cc5a8cae65adb44f  22194
engines/faster_whisper_engine.py    ad5db5d1f87109448394b7a20a302634788d5bcc   1958
```

Hugging Face (repo commit SHA):

```text
ivrit-ai/whisper-large-v3-turbo       f33172a8c3c6efbc040a7200e00835257cac0447  README.md, config.json
ivrit-ai/whisper-large-v3-turbo-ct2   72ad623a37947395efcc3933132353790e5a12f5  README.md, config.json
```

`evaluate_model.py` is also where `eval/normalize.py` takes its rules from.
