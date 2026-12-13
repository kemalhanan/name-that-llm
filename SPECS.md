# Name That LLM: specification

What the code in this repository must do and keep doing: the task's inputs and outputs, the files
that pass between the pipelines, the submitted model, the submission notebook's time budget, and the
rules that decide whether a change is accepted.

- [README.md](README.md) tells the story: the approach, the leaderboard history and the commands.
- [AGENTS.md](AGENTS.md) says how to work in the repository.
- [references/](references/) holds the dated design notes. The live plan is
  [2026-12-02-top10-zero-budget-plan.md](references/2026-12-02-top10-zero-budget-plan.md).

Written on 2026-12-12 against commit `e95da76` on `glm-likelihood-features`. Every number below was
read from the code, `reports/` or the stored out-of-fold files on that day. When a change breaks a
contract in this file, update the file in the same commit.

## 1. The task

| | |
|---|---|
| Competition | Kaggle code competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) |
| Question | Which of 18 LLMs wrote a passage |
| Metric | Balanced accuracy: the mean of the 18 per-label recalls |
| Submission | A notebook that runs offline on Kaggle (GPU T4 ×2, no internet, at most 9 h) and writes `submission.parquet` |
| Hidden test | About 4,000 passages, all from prompts that are not in `train.csv`. Its class mix differs between the public and the private board |
| Limits | 5 submissions a day, 2 final picks |
| Dates | Entries close 6 January 2027. Final submissions are due 13 January 2027 (the Timeline page says the 13th, the metadata the 14th: plan for the 13th) |
| Rules that bind the code | Free, public external data and pretrained models are allowed. A top-10 finisher licenses the winning code under an OSI-approved licence (rule 2.5.a.1); pretrained models under an incompatible licence are exempt (2.5.a.3) |

Sources: [competition-approaches.md](references/competition-approaches.md), sections 2 and 32 of the
plan.

Every logit or probability matrix in the project has 18 columns in this order: the labels sorted, as
`LinearSVC.classes_` returns them.

```
 0 claude-fable-5           1 claude-opus-4-6          2 claude-opus-4-8
 3 claude-opus-5            4 claude-sonnet-5          5 gemini-3.1-pro-preview
 6 gemini-3.6-flash         7 gemini-3.7-flash         8 gemini-3.8-flash
 9 glm-5.3                 10 glm-5.3-flash           11 gpt-5.5
12 gpt-5.6-luna            13 gpt-5.6-sol             14 gpt-5.6-terra
15 gpt-6-astra             16 kimi-k3                 17 qwen3.8-max
```

The submission notebook asserts the order: each LoRA and ModernBERT `meta.json` must list `labels`
exactly so, and CHEN Han's experts are reordered by their own `labels` array.

## 2. Data

### 2.1 Competition files

In `data/raw/`, never committed.

| File | Columns | Rows |
|---|---|---|
| `train.csv` | `id`, `prompt_id` (`p000` to `p149`), `text`, `model` (the label) | 2,699: 150 prompts × 18 models, less one `claude-fable-5` passage |
| `test.csv` | `id`, `text` | 3 visible rows; the hidden-test rerun swaps in the full test |
| `sample_submission.parquet` | `id`, `model` | one row per test id |

- **Read `id` as a string** (`dtype={'id': str}`). Ids are 12 hex characters; in `train.csv` 9 are
  all digits and 15 look like `123e456`. pandas keeps a file's ids as text only because most of them
  hold letters, so a file or slice whose ids all look numeric comes back as numbers. The GLM and
  expert stages name their passages `test:<row>` for this reason.
- `train.csv` passages are 36 to 274 words long (mean 115), at most 384 tokens for the GLM models.

### 2.2 Folds

- Folds are `GroupKFold(n_splits=5).split(train, y, train.prompt_id)` on `train.csv` in file order,
  without shuffling. Each holds 30 prompts: 540, 540, 540, 540 and 539 passages.
- Every full training run has exactly these folds, recorded in the `fold` column of its
  `oof_logits.parquet`. On 2026-12-12 all 25 such files in `data/interim/` matched this split row
  for row: the 4B, 8B, 14B, Mistral-7B, Llama-3.1-8B and Qwen2.5-7B LoRAs, the step-3 and stage-2
  runs, and the ModernBERT runs. The smoke runs score a 216-row subset with folds of their own.
- A new run must reproduce that column. If an sklearn upgrade changes `GroupKFold`'s assignment,
  stop and pin the folds before comparing anything.
- CHEN Han's experts (Q8 and WeMM4) share five prompt-pure folds of their own, and these are
  not ours: each of our folds overlaps two or three of his. Every passage is still out-of-fold for
  every member. Calibrate each of his passages with the state of the fold that held it out
  (`native_blend.calibrate_oof`), and take group means over all passages of a group, whatever
  their folds (plan section 31).
- The GLM head, every temperature and every blend weight are fitted on four of our folds and
  scored on the fifth.

### 2.3 External training data

| Source | What it holds | Used by |
|---|---|---|
| Open Pool, `crtproduction/name-that-llm-open-pool` | The community's pool of passages per label. `match_weight` reweights a label's rows so their typography and length match `train.csv` | the SVM's sample (drawn inside the notebook), every LoRA's own draw, ModernBERT v17 |
| `markbarney/ntl-matched-passages-five-models-1k` | Clean passages for five labels: Vertex gemini-3.7-flash, kimi-k3 (high reasoning), glm-5.3, glm-5.3-flash, qwen3.8-max | ModernBERT v17 and `llama8b-full32` (each passage twice) |
| `muhammadkemalhanan/ntl-step3-pool-samples` | `pool_A` (Open Pool v12, by `match_weight`) and `pool_B` (v18 + new Claude and Kimi sets, uniform), about 100,000 passages each (100,011 and 101,401) | `4b-step3a` to `4b-step3d` |
| `muhammadkemalhanan/ntl-step4-pool` and `ntl-step4-pool-mw` | 206,188 passages, at most 13,000 per label, the cap filled uniformly or by `match_weight`. CC BY-SA 4.0 | `14b-step4`; ModernBERT step 4 and `gemma4-12b-step4` (mw) |

Every new pool follows the rules of `step3_pool.py` and `step4_pool.py`:

- No passage written for one of the 150 `train.csv` prompts (coiland1's answers to them are
  dropped).
- kimi-k3 rows only where `gen_reasoning == "high"`.
- No text that any row flagged `flag_kb_proxy_after_ruling` holds: 22,941 rows made through Kaggle's
  Benchmarks proxy after staff's ruling of 28 and 29 October (forum topic 752084).
- One row per text, a cap per label, and the counts in `reports/<pool>_counts.json`.
- The licence of each source is recorded (newauth_cg CC0, kimi_reasoning CC BY 4.0, mb2k CC BY-SA 4.0).

The Open Pool on Kaggle keeps growing: 211,369 rows in our local v12 copy, 245,586 on 5 December,
348,023 on 9 December. A notebook attaches the version that is current when it is committed, so the
SVM's 2,000-per-label sample changes with every new commit.

Since V22 the notebook also keeps the post-ruling proxy texts out of the SVM's sample
(`--drop-after-ruling`): 22,941 of the 348,023 rows. Drawn without the filter from that pool, the
sample holds 2,156 of them among its 36,000 passages; with it, none, and still 2,000 a label. The
14B and ModernBERT v17 keep the draws they were trained on: section 22 of the plan chose not to
retrain anything for this alone.

### 2.4 What git does not track

`data/` (raw, external, interim, processed, remote), `models/*.joblib`, `gui/passages.js` and
`references/2026-12-03-top10-analysis/`. Competition text never goes into git; `gui3d/data.js` holds
aggregate numbers only.

## 3. The submitted model: V18 (public 0.705)

V18 has the best public score, and every candidate is judged against it.

### 3.1 Members

| Member | What it is | Alone, out-of-fold balanced accuracy | Weight | Temperature |
|---|---|---|---|---|
| SVM | TF-IDF character 1-5-grams (`char_wb`, case kept, at most 300,000) and word 1-2-grams (lower-cased), plus 29 punctuation and style features (standardised, weight 0.2), then `LinearSVC(C=0.5, class_weight='balanced')`. Trained inside the notebook on `train.csv` and 2,000 Open Pool passages per label drawn by `match_weight` (seed 0) | 0.4523 | 0.1176 | ×3.5298 (multiplies the scores) |
| Qwen3-14B LoRA, `lora_out_14b_full` | First 24 of 40 layers, split over both T4s. 6 adapters: the fit on all of `train.csv` and the 5 fold fits | 0.6298 | 0.3275 | ÷1.6615 |
| ModernBERT-large v17, `modernbert_out` | The whole 28-layer encoder, mean-pooled at layers 7, 14, 21 and 28; the 5 fold models | 0.6157 | 0.14 | ÷1.0797 |
| Q8: CHEN Han's Qwen3-Embedding-8B expert | His 5 fold states. A plain head mixed with a centred head over prompt groups, by his calibration (`native_q8.calibrate`) | 0.6516 (plain head, his folds) | 0.4203 | ÷1.0259 |
| WeMM4: CHEN Han's WeMM-Embedding-4B expert | The same layout. Folds 0-2 run on `cuda:0`, folds 3-4 on `cuda:1` | 0.6213 (plain head, his folds) | 0.2254 | ÷1.0411 |
| GLM-5.3 likelihood stage | PB-115 features under GLM-5.3 and GLM-5.3-Flash. Head `hybrid_rbf_svc`: a calibrated 3-way RBF-SVC (`C=1.0`) and an 18-class logistic regression (`C=0.02`) | | 1.25 (3-way) and 0.35 (18-class) | |

Settings at blend level: TF-IDF prompt groups, used only by the experts' centred heads; centring
the blend within groups off (`centre` 0.0); one model per passage within a group off (`assign`
False); Sinkhorn balancing off (strength 0.0).

Sources: `reports/tier1_style_svm.json` (SVM), each run's `meta.json` (14B, ModernBERT), CHEN Han's
`oof_reference.npz` in `data/external/` (experts), the V18 notebook (weights and temperatures).

### 3.2 How the notebook combines them

`ls` is log-softmax over the 18 labels, `z` a member's raw logits.

```
logp = 0.1176 · ls(3.5298 · svm_scores)
     + 0.3275 · ls(mean over 6 adapters of ls(z_14B / 1.6615))
     + 0.14   · mean over 5 folds of ls(z_ModernBERT / 1.0797)
logp = ls(logp)                                           -> submission.parquet written
logp = ls(logp + 0.4203 · ls(mean over folds of Q8 / 1.0259))      -> rewritten
logp = ls(logp + 0.2254 · ls(mean over folds of WeMM4 / 1.0411))   -> rewritten
on the 30% of passages with the highest P(glm-5.3) + P(glm-5.3-flash), as many as time allows:
    logp = ls(logp + 1.25 · LLR_3way + 0.35 · log P_18class)        -> rewritten
prediction = argmax(logp)
```

- `LLR_3way` is `log P(c | x) − log prior(c)` for c in {not GLM, glm-5.3, glm-5.3-flash}, with the
  priors of `train.csv`. The "not GLM" value goes to all 16 other labels, so it keeps their odds
  against each other.
- `Q8` and `WeMM4` stand for each fold's calibrated log-probabilities (`native_q8.calibrate`), and
  `P_18class` for the 18-class logistic regression's probabilities.
- Rows without finite features get no update, from an expert or from the GLM stage.
- The GLM head is fitted on lumibee's PB-115 features of all 2,699 `train.csv` passages; the
  notebook stops if more than 1% of them are missing.

### 3.3 Rebuilding V18

The README does not record V18's command. This one, checked on 2026-12-12, rebuilds
[kaggle_submission_v18_cal_14b_mbert18_q8_wemm4_tfidfgroup_pb115hybrid.ipynb](notebooks/kaggle_submission_v18_cal_14b_mbert18_q8_wemm4_tfidfgroup_pb115hybrid.ipynb)
cell for cell, except three cells whose source changed after that notebook was built (see 3.4):

```bash
uv run python -m name_that_llm.kaggle_notebook --path notebooks/<new name>.ipynb \
  --lora lora_out_14b_full=0.3275 --lora-temp lora_out_14b_full=1.6615 \
  --t-svm 3.5298 --w-svm 0.1176 \
  --modernbert-w 0.14 --modernbert-temp 1.0797 \
  --groups --no-group-embed --centre-f 0.0 --no-assign \
  --native-w 0.4203 --native-temp 1.0259 --wemm-w 0.2254 --wemm-temp 1.0411 \
  --glm-cover 0.3 --glm-weight 1.25 --glm-c 1.0 --glm-c18 0.02 \
  --glm-mode hybrid_rbf_svc --glm-w18 0.35 \
  --glm-prefix user-turn --glm-features pb115 --balance 0.0 --svm-check
```

- Write to a new path: the committed notebook is the record of what ran.
- Add `--push-dir <dir>` to write the notebook into a pulled kernel (`kaggle kernels pull <id> -p
  <dir> -m`) and add its GLM, expert and ModernBERT inputs to `kernel-metadata.json`. The LoRA
  output and its base model must already be in that metadata.
- The builder's defaults are older submissions' settings, not V18's (`--native-w 2.0`,
  `--centre-f 0.5`, `--assign`, `--balance 0.3`, `--glm-weight 2.0`). Pass every flag above.

### 3.4 Where the repository and the scored V18 differ

- **Prompt groups.** V18 was built with `GROUP_EMBED = True`, but its dense-group cell raised
  `NameError` (no `import sys`), and the notebook fell back to TF-IDF groups. Commit `997649d` fixed
  the import, so the older V18 notebook (`..._qgroup_...`) would now run dense groups. The TF-IDF
  build above is what V18 ran. Dense groups have never been scored on their own: V19 and V21 each
  changed a member at the same time.
- **The SVM's sample.** It comes from whatever Open Pool version is attached, so V18 rebuilt today
  trains a slightly different SVM.
- **Code changed since.** `lora.py`'s `LoRALinear` (10 December: the same fp16 numbers except a
  rare last bit), the ModernBERT base lookup, which now prefers answer-ai's model over another
  ModernBERT-large config that an attached dataset can hold, and the Q8 expert's fold time
  (`fold_s` 900 to 1,050 s, 12 December; see 4.4).

The TF-IDF build ran as a Kaggle commit on 9 December (`ntl-v18-tfidf-groups`, version 1): 120 of
120 replayed passages kept their top label for both the 14B (mean logit gap 0.0031) and ModernBERT
(0.0016), and the SVM fold-0 check gave 0.3611 against 0.36111 locally.

### 3.5 Scores to beat

| Measure | V18 | Source |
|---|---|---|
| Public board | 0.705 | README |
| Out-of-fold on all of `train.csv`, TF-IDF groups | 0.7517 | `reports/phase2_modernbert_eval.json` |
| Mean of the 4 test-like structures, with GLM drift | 0.7418 | same |
| Refitted, no groups, after the GLM step | 0.7320 balanced accuracy, 0.7851 log-loss | `reports/step4_blend_v18.json` (`refit`) |
| Refitted, centred experts on TF-IDF groups, after the GLM step | 0.7509 balanced accuracy, 0.7428 log-loss | same (`refit_centred_natives`) |

"Refitted" means every temperature and weight fitted again by log-loss inside the other folds
(section 6.1). The README's results table lists every submission's score.

## 4. The submission notebook

Built by `kaggle_notebook.py`. Never edited by hand.

### 4.1 Inputs

Every input is found by a glob under `/kaggle/input/**`. Each pattern must match exactly one thing:
Qwen3-Embedding-8B once matched the 8B LoRA's base-model lookup and was loaded in its place for four
versions.

| Input | Found by | Kaggle source in V18 |
|---|---|---|
| Competition data | a folder holding both `train.csv` and `test.csv` | `name-that-llm` |
| Open Pool | `ntl_open_pool.parquet` | `crtproduction/name-that-llm-open-pool` |
| LoRA member `<name>` | the folder holding `lora_classifier.safetensors`, named `<name>` (dashes read as underscores) | kernel `muhammadkemalhanan/name-that-llm-lora-qwen3-14b-2-gpu-split-5-fold` |
| LoRA base model | the first `config.json` whose `model_type`, `hidden_size` and `num_hidden_layers` equal `cfg.base` in the member's `meta.json`; paths containing `embedding` are skipped | `qwen-lm/qwen-3/Transformers/14b-base/1` |
| ModernBERT folds | `<MBERT_DIR>/fold0/model.safetensors` | kernel `muhammadkemalhanan/name-that-llm-modernbert-large-5-fold-v17` |
| ModernBERT base | a `config.json` with `model_type` `modernbert` and 28 layers, answer-ai's first | `answer-ai/modernbert/Transformers/large/2` |
| Expert fold states | `<asset_dir>/manifest.json`, `fold{k}/trainables.safetensors` and the calibration files | `lightningv08/ntl-olmo2-native24-final-inference-assets` |
| Expert base models | `model.safetensors.index.json` under a path containing `qwen-3-embedding`; `model.safetensors` under `wemm-embedding-4b` | `qwen-lm/qwen-3-embedding/Transformers/8b/1`, `dangkhoa2016/tencent-wemm-embedding-4b/Transformers/default/1` |
| GLM segments | each of the 25 files in `kaggle_glm_features.SEGMENTS`, at its exact size in bytes | `tbn12321/glm53-iq3xxs-segs-a-mirror2`, `-b-mirror2`, `tbn12321/glm53-flash-iq3xxs-segs-mirror2` |
| `ntl-segrun` binary | `ntl-bin/ntl-segrun`, with its CUDA 13 libraries in `lib/` | kernel `estopadilla/ntl-glm-likelihood-train` |
| GLM train features | `<GLM_TRAIN_FEATURES>/**/{flash,glm53}_features.csv` | `muhammadkemalhanan/ntl-glm-userturn-train-features` |
| PB-115 train features | `paired_token_features.parquet` next to a `spec.json` whose `format` is `ntl-prefixb-115-v1` | `lumibee/ntl-prefixb-full-115` |

V22 adds the LoRA member `lora_out_gemma4_12b_step4` (kernel
`muhammadkemalhanan/ntl-lora-gemma4-12b-step4`) and its base, `google/gemma-4/Transformers/gemma-4-12b/2`,
found by `model_type` `gemma4_unified` alone (its layer sizes sit in a nested `text_config`).

The notebook runs on GPU T4 ×2 with internet off, on a pinned Docker image
(`gcr.io/kaggle-private-byod/python@sha256:de153e6d…`, transformers 5.20.2). Before every
submission, check that the GLM segment datasets are still on Kaggle: one public copy was emptied on
30 November, and losing the GLM stage costs about 0.05 on our own checks.

### 4.2 Output

- `/kaggle/working/submission.parquet` with two string columns, `id` and `model`: one row per row of
  `test.csv`, ids unique, every `model` one of the 18 labels. `write_submission` asserts all of this
  before it writes.
- The file is written as soon as the base blend exists, then rewritten after each later stage that
  succeeds (Q8, WeMM4, a late LoRA member, GLM). A late or failed stage leaves the last complete
  file in place.

### 4.3 Interactive runs and the hidden-test rerun

The environment variable `KAGGLE_IS_COMPETITION_RERUN` marks the hidden-test rerun. Without it the
run is interactive (a commit or a save) and adds checks against the stored results.

| | Interactive run | Hidden-test rerun |
|---|---|---|
| Replay: 24 `train.csv` passages per fold (120) scored again by that fold's LoRA and ModernBERT model, against `oof_logits.parquet` | runs; `FAILED` stops the run | skipped |
| SVM check (`--svm-check`): the SVM refitted without fold 0 on `train.csv` alone, against `reports/replay_svm_fold0.json` | under 90% of the same predictions stops the run | skipped |
| Experts' probe check: CHEN Han's 24 fold-0 probes, among up to 400 `train.csv` passages | at least 23 of 24 keep their top label and every logit gap is under 0.5, or the run stops | skipped |
| Experts' agreement with the blend, with at least 100 test rows | never reached on the 3 visible rows | an expert with a fold whose top label agrees with the blend's on under 35% of test passages raises, and the rerun goes on without it |
| GLM check: 8 `train.csv` passages scored again | Flash `lp_mean` within 0.05 of the stored value, or the run stops | skipped |
| Replay of a late LoRA member (V22's Gemma 4), the same 120 passages, after the experts | runs when all six adapters ran; `FAILED` stops the run | skipped |
| An expert, late LoRA or GLM stage that raises | the run fails | caught; the last written submission stands |

The SVM, LoRA and ModernBERT steps are not wrapped: if one of them fails in the rerun, no
submission is written.

A replay is `OK` with at least 95% of top labels kept, a mean gap of row-centred logits of at most
0.10 and a mean probability difference (half the L1 distance between the two probability rows) of
at most 0.02. It is `FAILED`, and stops the run, with under 90% of top labels kept or a mean
probability difference over 0.08; anything between is printed as `MISMATCH`. Results go to
`/kaggle/working/replay_report.json`.

### 4.4 Time budget

The rerun must finish in 9 h; the notebook plans for 8.5 h.

- `T_START` is set in the first cell, and `DEADLINE_S = 8.5 × 3600` counts from it.
- **GLM cost** on two T4s, both models: 1,330 s fixed (mostly loading the 25 segments) plus 4.75 s a
  passage, × 1.25 when scoring up to 512 tokens instead of 160 (PB-115), so 5.94 s. Fitted on the
  train runs of 40 passages (1,512 s) and of 2,699 passages (14,144 s).
- **GLM stage size:** `n = min(max(1, round(0.3 × n_test)), int((time_left / 1.25 − 1,330) / 5.94))`.
  With `n < 1` the stage is skipped.
- **Expert deadline:** each expert must end by `T_START + DEADLINE_S − reserve`, with
  `reserve = 1.25 × (1,330 + 5.94 × round(0.3 × n_test))`, so the GLM stage keeps its full cover.
  The worker is told that deadline less one fold's time per 4,000 passages (Q8 1,050 s, from
  the 9 December commit's fold times, 13.1 to 15.7 min scaled; WeMM4 900 s), it starts only if
  600 s and one fold fit before the deadline, and a worker stopped at the deadline keeps the folds
  it finished.
- **Late LoRA members** (V22's Gemma 4) run after the experts, to the same deadline. A stage
  starts only if 300 s of loading and one adapter (0.14 s a passage until one is timed) fit;
  before each adapter, the full fit first, it checks that 1.1 times the slowest adapter so far
  still fits, and stops otherwise. With no adapter scored the blend keeps its earlier weights.
  V22's commits loaded Gemma 4 in 33 and 35 s.
- **For 4,000 test passages** the reserve is 1.25 × (1,330 + 5.94 × 1,200) ≈ 10,570 s (2.9 h): the
  SVM, the LoRA, ModernBERT and both experts must be done about 5.6 h after the start.
- Measured parts: the SVM trains in about 13 min on CPU. ModernBERT took 1,039 s for five folds
  on 123 passages, nearly all of it before scoring (about 22 min at 4,000 passages). A LoRA
  adapter scores a passage in 0.167 s (Qwen3-14B) or 0.137 s (Gemma 4 12B) on the split trunk,
  from the training runs' 540-passage fold evaluations, which use the same code and batch size.
  Q8 takes 13 to 18 min a fold and WeMM4 about 10 min a fold per 4,000 passages. So V18 needs
  about 205 to 240 min before the GLM stage, and V18 with Gemma 4 beside the 14B 261 to 297 min,
  against the 334 min allowed. Both the need and the reserve grow with the test, so the experts
  start losing folds past about 5,050 to 5,550 test passages. Gemma 4 runs after them in V22, so
  it is what gives way first: past about 4,350 to 4,750 test passages it scores fewer than six
  adapters. A commit on the 3 visible test rows does not measure the rerun's length.

A new slow stage must run after the submission is first written, stop by a deadline that leaves the
GLM stage its reserve, and leave the submission unchanged if it fails in the rerun.

### 4.5 Drift

- GLM-5.3's scores (not Flash's) depend on which passages share a batch, through its sparse
  attention. The same 8 passages one batch position later gave per-token log-probabilities about 0.2
  nats apart and mean log-probabilities within ±0.08, about 13% of a feature's spread. Identical
  batches reproduce bit for bit.
- The train features carry the same noise. Simulated on the out-of-fold blend, the drift costs at
  most about 0.002 (`reports/glm_drift_sim.csv`). The checks tolerate it; do not tighten them.
- WeMM4 runs one passage at a time in fp16 with strict matmuls, as CHEN Han ran it; the two-GPU
  split keeps that.

### 4.6 Builder options

`uv run python -m name_that_llm.kaggle_notebook --help` lists them. The ones that shape the model:

| Option | Default | Effect |
|---|---|---|
| `--lora name=w`, `--lora-temp name=T` | none | a LoRA member, its weight and the divisor of its logits |
| `--lora-cent`, `--lora-cent-temp` | none | a member's prompt-centred head, on groups of 2 to 18 passages |
| `--t-svm`, `--w-svm` | 1.0, 1.0 | multiplier of the SVM scores, weight of the SVM |
| `--modernbert-w`, `--modernbert-temp`, `--modernbert-dir` | 0 (off), 1.0797, `modernbert_out` | the ModernBERT member |
| `--docsvc-w`, `--docsvc-alpha` | 0 (off), 2.8707 | the prefit DocSVC member (V19 only) |
| `--groups` | off | test prompt groups, and with them CHEN Han's experts: without it Q8 and WeMM4 are not run, whatever their weights. Takes effect only with the GLM stage |
| `--group-embed`, `--group-sim` | off, 0.70 | dense Qwen3-Embedding-8B groups instead of TF-IDF |
| `--centre-f`, `--assign` | 0.5, on | blend-level centring and one model per passage within a group |
| `--native-w`, `--native-temp` | 2.0, 1.0 | Q8 (0: not run) |
| `--wemm-w`, `--wemm-temp` | 0 (off), 1.0 | WeMM4 |
| `--glm-cover` | 0 (no GLM stage) | share of the test the GLM stage scores |
| `--glm-mode`, `--glm-weight`, `--glm-c`, `--glm-c18`, `--glm-w18` | `18class`, 2.0, 0.05, 0.02, 0.4 | the GLM head (section 5.6) |
| `--glm-prefix`, `--glm-features` | `max`, `stored` | `pb115` needs `user-turn` |
| `--balance` | 0.3 | Sinkhorn strength (0: off) |
| `--replay-rows`, `--svm-check` | 24, off | the interactive checks |
| `--push-dir` | none | write into a pulled kernel and add inputs to its metadata |

Name a submission notebook after its members and steps, as `kaggle_submission_v18_cal_14b_mbert18_q8_wemm4_tfidfgroup_pb115hybrid`
is named, and keep every submitted version.

## 5. Training pipelines and their outputs

### 5.1 The LoRA recipe ("LoRA24")

`lora.py` and `lora_ddp.py`, built into notebooks by `kaggle_lora_train.py`. The defaults:

| Part | Setting |
|---|---|
| Trunk | the first 24 decoder layers, with the final norm switched off |
| Adapters | LoRA on every linear layer of those layers: r 16, alpha 32, dropout 0.05. Written in plain torch, without peft |
| Readout | the mean hidden state (first token left out) at layers 2, 4, 6, 8, 12, 16, 20 and 24, each through its own LayerNorm, concatenated, then one linear layer to the 18 labels |
| Length and batch | 384 tokens; a global batch of 8 whatever the number of GPUs |
| Stage 1 | 1 epoch on the variant's pool sample; learning rates 1e-4 (LoRA) and 1e-3 (head) |
| Stage 2 | from the stage-1 weights, 2 epochs on `train.csv`: once per fold, leaving it out, then once on all of it; learning rates 5e-5 and 5e-4 |
| Precision | T4: fp16 autocast with a GradScaler that starts at 2^12 (since 10 December). Compute capability 8 or more (A100, H100, L4): bf16. TPU: bf16 without autocast, padded to fixed shapes |
| Bad steps | a batch whose loss is not finite on any GPU is skipped on all of them (`skipped`); a step the scaler drops is done again at the lower scale, up to 8 times (`scaler_skipped`) |
| Memory | with one process (a split trunk, or one GPU on Colab), each batch leaves the last layers on each GPU unchecked, as many as its tokens leave memory for (`CheckpointPlan`, since 10 December); a step that still runs out of memory is redone with every layer checkpointed. Several processes checkpoint every layer |

Variants override parts of this, for example `llama8b-full32` (all 32 layers, 8 depths, 512 tokens,
batch 16, label smoothing 0.05, 3 stage-2 epochs, a centred head), `4b-step3d` (Qwen3-Embedding-4B,
36 layers, read at the last token with the final norm kept) and `gemma4-12b-step4` (30 of 48
layers).

### 5.2 Variants

`VARIANTS` in `kaggle_lora_train.py` is the source of truth. Each variant has its own Open Pool draw
(`pool_seed`), so members differ in data as well as backbone.

| Variant | Base | Stage-1 data | Output folder | Use |
|---|---|---|---|---|
| `4b`, `8b`, `4b-big`, `8b-big` | Qwen3-4B / 8B-Base | 2,000 to 5,500 per label | `lora_out`, `lora_out_8b`, … | early members |
| `4b-full` | Qwen3-4B-Base | 12,000 per label (186k) | `lora_out_4b_full` | dropped in Tier 1 |
| `8b-full` | Qwen3-8B-Base | 9,000 per label (152k) | `lora_out_8b_full` | dropped in Tier 1 |
| `mistral7b-full` | Mistral-7B-v0.1 | 8,000 per label (136k) | `lora_out_mistral7b_full` | dropped in V18 |
| `14b-full` | Qwen3-14B-Base, split over both T4s | 12,000 per label (193k) | `lora_out_14b_full` | **in V18** |
| `llama8b-full`, `qwen25-7b-full` | Llama-3.1-8B, Qwen2.5-7B | 8,000 / 9,000 per label | `lora_out_llama8b_full`, `lora_out_qwen25_7b_full` | not submitted |
| `llama8b-full32` | Llama-3.1-8B, all 32 layers, split | clean v17 pool + Mark Barney 1k ×2 | `lora_out_llama8b_full32` | V21 (0.704) |
| `4b-step3a` to `d` | Qwen3-4B-Base; d: Qwen3-Embedding-4B | the step-3 pools | `lora_out_4b_step3*` | step 3 of the plan |
| `14b-step4` | Qwen3-14B-Base, split | the step-4 pool, uniform | `lora_out_14b_step4` | failed the member rule (6.3) |
| `gemma4-12b-step4` | Gemma 4 12B (Apache 2.0), 30 of 48 layers, split | the step-4 pool, `match_weight` | `lora_out_gemma4_12b_step4` | 0.6305 out-of-fold; passes the member rule (6.3) beside the 14B, fails in its place |

### 5.3 A training run's output folder

```
<out>/                          e.g. lora_out_14b_full/
  lora_classifier.safetensors   the fit on all of train.csv (trainable weights only)
  meta.json                     labels, cfg, world_size, stage1, folds, stage2_all,
                                oof_balanced_accuracy, holdout_balanced_accuracy
  oof_logits.parquet            every train.csv passage, scored by the fold model that left it out
  holdout_logits.parquet        fold 0's rows of oof_logits.parquet, without the fold column
  fold0/ … fold4/               lora_classifier.safetensors, meta.json, holdout.npz (written last)
  stage1/                       lora_classifier.safetensors, meta.json
  centered_head.safetensors     only with a centred head, with oof_centered_raw.parquet and
                                centered_bias.npy (one bias per fold)
  stage1_resume.pt              while a resumable stage 1 is unfinished
```

- `oof_logits.parquet` columns: `id`, `model` (the true label), `fold` (0 to 4; −1 marks a passage
  a timing run did not score), then the 18 labels in the order of section 1, holding raw logits
  before any temperature. ModernBERT's file also has `prompt_id`, after `id`.
- `meta.json`: the notebook reads `labels` (must match section 1), `cfg` (the recipe; `cfg.base`
  is what the base-model lookup matches) and prints `oof_balanced_accuracy`.
- A run resumed on the same folder skips stage 1 and every fold whose `holdout.npz` exists.

### 5.4 ModernBERT-large

`modernbert.py` and `modernbert_ddp.py`, built by `kaggle_modernbert_train.py`. The v17 recipe, as
its `meta.json` records it:

- Stage 1: Open Pool v17 without near-train prompts or the contaminated gemini-3.7-flash rows, at
  most 14,000 per label drawn by `match_weight` (seed 17), plus Mark Barney 1k twice. 2 epochs,
  batch 64, learning rate 5e-5 (head 3e-4).
- Stage 2: 3 epochs per fold on `train.csv`, batch 32, learning rate 2e-5 (head 2e-4). No fit on all
  of `train.csv`: the notebook averages the 5 fold models.
- 512 tokens, depths 7/14/21/28, dropout 0.1, weight decay 0.01, label smoothing 0.05, seed 42.
- On T4s: fp16, `attn_implementation="sdpa"`, `reference_compile=False`.
- Output: `stage1/`, `fold0/` to `fold4/` (`model.safetensors`, `meta.json`), `oof_logits.parquet`
  and `meta.json` (`labels`, `cfg`, `fold_balanced_accuracies`, `oof_balanced_accuracy`, `oof_nll`).
  Out-of-fold: 0.6157 balanced accuracy, 1.1117 log-loss.

### 5.5 Runs longer than one session

- A Kaggle session ends after 12 h and keeps the output only of a run that finished. A split variant
  saves stage 1 every 20 minutes and each fold as it ends. After `stop_after_min` (default 660) it
  saves, prints `PAUSED` and exits with code 0.
- The next session continues from the previous one's output attached as an input, or from the
  private dataset `<user>/lora-out-<variant>` holding `progress.bin` (a tar of the output folder).
  Build it with `--need-saved`, so a missing state fails at the start instead of training anew.
- `remote_train.py from-kaggle <variant> --user <user>` copies a paused session's state into that
  dataset. `remote_train.py colab <variant>` writes the Colab notebook the user runs in a browser,
  which restores from the same dataset and backs up to it. It clones the pushed
  `glm-likelihood-features` branch, so push first.
- Push one version at a time. A new version does not cancel a running one, and it replaces the
  kernel's output, which the next session restores from. A timing run of a variant under way gets
  its own `--slug`.
- Pay-to-scale is on for the account: every session must stop well before the week's GPU quota runs
  out.
- `--tpu` builds a notebook for Kaggle's TPU v5e-8. No TPU training run has finished: the only one
  (4B, 13 November) crashed at startup.

### 5.6 GLM likelihood features

- Two of the labels are open-weight models. José Padilla's `ntl-segrun` (a llama.cpp b12247 patch)
  scores each passage under GLM-5.3 (IQ3_XXS, 19 layer segments) and GLM-5.3-Flash (6 segments), one
  segment at a time, on two T4s.
- Per model and passage there are 24 features from the per-token log-probability, entropy,
  E[log p²] and rank (`glm_ll/features.py`): token count, log-probability mean, spread, quantiles
  and minimum, entropy mean and spread, Fast-DetectGPT curvature, surprisal, z-score, log-rank,
  top-1/5/20 and rank ≥ 100 rates, first- and second-half means, bits per character, tokens per
  character.
- The member reads 54 of them: both models' 24 and 6 Flash − GLM-5.3 differences (`lp_mean`,
  `lp_q50`, `ent_mean`, `top1`, `logrank_mean`, `fdg`), on the first 160 tokens. PB-115 adds
  lumibee's 61 token-aligned features of both models on the whole passage, so PB-115 scores up to
  512 tokens.
- Prefix `user-turn`: `[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>`,
  where `{user}` asks for one paragraph of about as many words as the passage has. Train and test
  features must use the same prefix.
- Train features: José Padilla's `ntl-glm-prefix-ab` outputs (versions 1 and 2, 800 + 1,899
  passages) in `ntl-glm-userturn-train-features`, and lumibee's `ntl-prefixb-full-115`.
  `kaggle_glm_features.py` builds our own scoring notebook (GPU, or the TPU VM's CPUs with
  `--tpu`); `modeling/glm_compare.py` checks that two runs give the same features.
- Head modes (`glm_member.GLM_MODES`): `18class`, `3way_lr`, `3way_rbf_svc`, `hybrid` and
  `hybrid_rbf_svc`. The 3-way heads add `weight × LLR_3way`; the hybrid ones add
  `w18 × log P_18class` too.

### 5.7 Smoke tests

- A training notebook run off Kaggle trains a tiny random model (`data/interim/tiny_*`, from
  `kaggle_lora_train smoke-model --arch qwen3|llama|mistral|gemma4`) in 2 CPU processes through
  both stages and all 5 folds in a few minutes. Its balanced accuracy is near chance (0.07 to 0.09
  in the stored smoke runs); what matters is that every step runs and nothing is skipped.
- A submission notebook run off Kaggle reads `../data/raw/` and
  `../data/external/open_pool/`, takes LoRA folders from `NTL_LORA_DIRS` (`name=path,...`) and base
  models from `NTL_LORA_BASE` and `NTL_MBERT_BASE`, and writes
  `../data/processed/submission_from_notebook.parquet`.

## 6. Validation and acceptance

### 6.1 How a number is measured

- Out-of-fold on the folds of section 2.2, over all 2,699 passages. Balanced accuracy is the mean
  recall over the labels present.
- Whatever is fitted on labels (temperatures, blend weights, the GLM head, Sinkhorn strength) is
  fitted on the other four folds. `calibrated_blend.nested_cv_base_calibration` fits one temperature
  per member by log-loss, then non-negative log-linear weights.
- Intervals come from a paired prompt bootstrap: draw the 150 prompts with replacement (1,000 or
  2,000 times), score both blends on the same draws, and report the 2.5% and 97.5% quantiles of the
  difference.
- Log-loss goes beside balanced accuracy. Balanced accuracy after the GLM step resolves only large
  members (dropping Q8 costs 0.017, `reports/step3_blend_v18.json`); log-loss resolves the others.
- Each measurement writes `reports/<tag>.json` under a descriptive tag.

### 6.2 Test-like checks

The hidden test is built differently from `train.csv`. Two steps that lean on prompt groups gained
out-of-fold and lost on the board: centring the blend within groups (−0.006) and one model per
passage within a group (−0.021). `calibrated_blend.STRESS_STRUCTURES` draws `train.csv` subsets that
look like the test:

| Structure | Share of passages kept | Spread of the share across labels | Groups | Centred expert heads | Draws |
|---|---|---|---|---|---|
| `sparse-unequal-nogroup` | 6% | log-normal, σ 1.2 | none | no | 200 |
| `testlike-bestfit` | 12% | log-normal, σ 1.2 | pairs of prompts merged | yes | 200 |
| `testlike-flat` | 12% | equal | pairs of prompts merged | yes | 200 |
| `full-train-cent` | 100% | equal | TF-IDF groups | yes | 1 |

The "three test-like checks" are the first three. "Drifted" versions add the measured GLM feature
drift (`reports/glm_drift_columns.csv`) to the held-out GLM features. `modeling/testlike.py` holds
the older structures that were fitted to the board deltas.

### 6.3 Acceptance rules

| Change | Accepted when | Source |
|---|---|---|
| A new member, or a new model in an old member's place | In refitted V18, with the GLM step after it, log-loss falls and the whole 95% range is below zero, and it loses on none of the three test-like checks. Balanced accuracy is reported but does not decide | plan section 20; `modeling/step4_blend.py` |
| A change to the second training stage | Two seeds of the change against two of the plain recipe gain at least twice the luck (the bootstrap spread of the two plain runs' difference ÷ √2) and at least 0.005 balanced accuracy. Log-loss is a second opinion | plan section 5; `modeling/stage2_tests.py` |
| New data or a new backbone for a member | The plain out-of-fold balanced accuracy, without groups, beats the old recipe by 0.015 or more with the 95% range above zero | plan section 5; `modeling/step3_compare.py` |
| Anything that uses prompt groups | It also gains on the test-like checks; an out-of-fold gain alone has not carried over to the board | AGENTS.md; `modeling/testlike.py` |
| A submission | The user agrees first. It changes one thing against the base and sets `--group-embed` or `--no-group-embed` on purpose. Its score goes into the README's results table | AGENTS.md; plan section 22 |

Blend weights are never tuned on the public board alone.

## 7. Engineering requirements

[AGENTS.md](AGENTS.md) has the details; these are the constraints.

- Python 3.12 (`requires-python = "~=3.12.0"`) with uv. `uv sync` installs the base; `uv sync
  --group lora` adds torch and transformers. Development is on Windows.
- Ruff with line length 99, import sorting (`force-sort-within-sections`) and scope
  `name_that_llm/**/*.py`; `glm_ll/` stays excluded. `make lint` must pass.
- Every module starts with a docstring: what it does, why, and the exact `uv run python -m ...`
  command.
- There is no test suite. A change to a notebook builder is checked by rebuilding and reading the
  diff, a change to training code by the smoke test, a change to the modelling by running its
  `modeling/*` script and comparing with `reports/`.
- Modules copied into notebooks (`features.py`, `postprocess.softmax`/`sinkhorn`, `glm_member.py`,
  `native_member.py`, `native_q8.py`, `native_wemm4.py`, `qwen_groups.py`, `docsvc_member.py`,
  `lora.py`, `lora_ddp.py`, `modernbert.py`, `modernbert_ddp.py`, `glm_ll/*`) import only what the
  Kaggle image has (stdlib, numpy, pandas, scipy, scikit-learn, torch, transformers, safetensors;
  `torch_xla` on TPU), never peft. `lora_ddp.py` and `modernbert_ddp.py` import `lora` and
  `modernbert` as sibling files, and fall back to `name_that_llm` only when run inside the package.
  After changing one, rebuild the notebooks that copy it; submitted notebooks stay as they were
  built.
- T4s are compute capability 7.5: fp16 with loss scaling, no bf16. Each has about 15 GB, so a trunk
  larger than that (the 14B's 24 layers, Gemma 4's 30) is split over both GPUs in one process.
- Third-party files stay unchanged, with no reformatting or lint fixes: `glm_ll/*` and
  `glm_ll/segrun/*` (José Padilla), `glm_ll/token_features.py` (lumibee), `native_q8.py` and
  `native_wemm4.py` (CHEN Han, via lightningv08) and `native_member.capped_agglo`. `glm_ll/segrun/**`
  keeps LF line endings, and `kaggle_glm_features.SEGRUN_FILES` checks their sha256. Each author is
  credited by name in the file header and in the README.
- Never read, print or commit credentials (`.env`, `~/.kaggle/kaggle.json`, `KAGGLE_API_TOKEN`).
  Never use Google Drive; back runs up to private Kaggle datasets.

## 8. The explorers

| | `gui/` | `gui3d/` |
|---|---|---|
| What | the blend in five steps: a guessing game, a walk-through of one passage, a line-up of the 18 models, a weight mixer, next moves | V18 in nine three.js chapters |
| Data | `gui/build_data.py` writes `data.js` (each member's out-of-fold scores, summary numbers) and `passages.js` (competition text, git-ignored; the GUI works without it) | `gui3d/build_data.py` writes `data.js`: aggregates only (each member's recall per label; V18's base blend before the GLM step, 0.6846 plain and 0.7035 with TF-IDF groups; its confusion matrix), plus numbers copied from `reports/` and the README, each with its source |
| Serve | `.claude/launch.json` entry `gui`, port 8765 | entry `gui3d`, port 8766; three.js r170 from cdn.jsdelivr.net |
| Contract | | [gui3d/js/chapters/README.md](gui3d/js/chapters/README.md). Open with `?debug` and read `window.__ntl3d.errors` after a change |

## 9. Words used here

- **Adapter:** one LoRA fit, either on all of `train.csv` or on one fold's four-fifths.
- **Centred head:** a head that reads a passage's features minus their mean over its prompt group.
- **Cover:** the share of test passages the GLM stage scores, taken from the top of the GLM mass.
- **Drifted:** with the measured GLM-5.3 feature drift added (section 4.5).
- **GLM mass:** P(glm-5.3) + P(glm-5.3-flash) under the blend so far.
- **Prompt group:** test passages that look written for the same prompt, found by TF-IDF similarity
  (`native_member.prompt_groups`: `capped_agglo`, threshold 0.15, at most 18 a group). A group of 2
  to 18 passages is eligible for the group steps.
- **Refitted V18:** V18's members with every temperature and weight fitted again by log-loss inside
  the other folds.
- **Stage 1, stage 2:** training on the external pool, then on `train.csv`.
- **Test-like checks:** section 6.2.
