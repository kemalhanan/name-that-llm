# name-that-llm

My solution for the Kaggle code competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm). The task is to tell which of 18 LLMs wrote a passage of text, scored by balanced accuracy.

**Best public LB: 0.749** (V27b), a fork of public work: lightningv08's V65 pipeline plus paysis's Qwen3.8-27B NF4 reader at kozykappa's weight 2.20, with an 8.5 h deadline on the late stages after aikhmelnytskyy (`kaggle_fork_public.py`).

**Best build of this repository's own model: 0.712** (V25). That build extends V24 with a 5-fold **ATLAS-4B** (`Qwen3-4B-Base`) soft-prompt generative likelihood reranker (`clipped_ll`, `pre_glm`, `top4_budget40`, `w=0.25`, `alpha=41.96`; `0.7572` TF-IDF OOF / `0.7424` nested plain OOF), on top of V24's calibrated ensemble: 5-fold bidirectional `ModernBERT-large` encoder trained on Open Pool v17 + Mark Barney 1k (`0.6157` OOF; about 17 min at test time on Kaggle, nearly all of it before scoring), temperature-calibrated TF-IDF + stylometry LinearSVC (29 punctuation/style features, `--pool-clean`), 5-fold Qwen3-14B LoRA and late 5-fold Gemma 4 12B LoRA (`0.16375` share of 14B weight, `T=1.7678`; souped + pipelined), and CHEN Han's 5-fold Qwen3-Embedding-8B and WeMM-Embedding-4B experts (WeMM4 parallelized across both T4s), followed by a bounded `hybrid_rbf_svc` PB-115 GLM-5.3 likelihood head (`1.25×3way_rbf_svc + 0.35×18c_lr`, `llr_cap=2.0`, top 30% GLM-mass passages, 512-token cap, no Sinkhorn). Using TF-IDF prompt groups on the blend itself (centring within a group, or assigning one model per passage) gains out-of-fold but lost on the public leaderboard, so both stay off.

## Approach

1. **TF-IDF + stylometry SVM** ([features.py](name_that_llm/features.py), [modeling/train.py](name_that_llm/modeling/train.py))
   - Character 1-5-grams and word 1-2-grams, plus 29 punctuation and style features (rates per 100 words, presence flags, length and lexical diversity) (separating spaced vs unspaced em-dashes and curly vs straight apostrophes and double quotes). A LinearSVC classifies them.
   - Punctuation and quote style separate model families almost on their own, so the text keeps its punctuation and unicode.
   - Trained on `train.csv` plus a class-balanced, style-matched sample of the community [Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) ([dataset.py](name_that_llm/dataset.py)).
2. **LoRA classifiers on Qwen3 and Mistral-7B** ([lora.py](name_that_llm/lora.py), [lora_ddp.py](name_that_llm/lora_ddp.py))
   - Only the first 24 decoder layers of Qwen3-4B-Base, Qwen3-8B-Base, Qwen3-14B-Base or Mistral-7B-v0.1 are kept. Every linear layer gets a LoRA adapter (r=16, alpha=32).
   - A linear head reads mean-pooled hidden states from several depths.
   - Training has two stages: 1 epoch on a large Open Pool sample (186k passages for the 4B, 152k for the 8B, 193k for the 14B, 136k for the Mistral-7B), then 2 epochs on `train.csv`.
   - The Qwen3 4B and 8B run in fp16 with DDP on Kaggle's two T4 GPUs; the Mistral-7B ran in bf16 on one Colab A100.
   - The 14B's 24-layer trunk is 16.2 GiB in fp16, more than one T4 holds. It is split instead: embeddings and layers 0-9 on the first GPU, layers 10-23 on the second, in a single process. Its run began on a Colab A100 and finished on Kaggle.
   - Each model has 6 adapters: one fitted on all of `train.csv` plus one per prompt-grouped fold. At test time their temperature-scaled log-probabilities are averaged.
3. **Native embedding experts** ([native_q8.py](name_that_llm/native_q8.py), [native_wemm4.py](name_that_llm/native_wemm4.py), [native_member.py](name_that_llm/native_member.py))
   - CHEN Han's (concyclics) 5-fold multi-depth Qwen3-Embedding-8B and WeMM-Embedding-4B (Qwen3.5 linear-attention hybrid) experts, from `lightningv08/ntl-olmo2-native24-final-inference-assets`.
   - `native_wemm4.py` splits folds `[0, 1, 2]` on `cuda:0` and `[3, 4]` on `cuda:1` in parallel (~10.1 min/fold effective per 4k passages on 2× T4, 24/24 probe match).
4. **Calibrated blend & PB-115 GLM-5.3 likelihood stage** ([modeling/calibrated_blend.py](name_that_llm/modeling/calibrated_blend.py), [glm_member.py](name_that_llm/glm_member.py), [modeling/postprocess.py](name_that_llm/modeling/postprocess.py))
   - Each base member is temperature-scaled and combined via nested-CV NLL-optimal log-linear weights (`svm 0.1176 @ T_svm=3.45`, `Mistral-7B 0.1022 @ T=1.9873`, `Qwen3-14B 0.3275 @ T=1.6615`, `Q8 0.4203 @ T=1.0259`, `WeMM4 0.2254 @ T=1.0411`; dropping 4B and 8B improves OOF and frees GPU time).
   - On the top 30% of passages by GLM probability mass, `ntl-segrun` scores full passages (capped at 512 tokens) under GLM-5.3 and GLM-5.3-Flash with the user-turn prefix, extracts lumibee's 115 token-aligned features (`token_features.py`, trained on `lumibee/ntl-prefixb-full-115`), and adds a 3-way Bayesian RBF-SVC LLR (`C=1.0`, weight `1.5`, preserving relative odds among the 16 non-GLM classes).

All cross-validation is `GroupKFold(5)` by `prompt_id`. Every model answered every prompt, so a random split would leak topic between folds.

## Results

| Submission | Public LB |
|---|---|
| SVM + LoRA 4B | 0.537 |
| SVM + LoRA 4B + LoRA 8B | 0.544 |
| + a 4B LoRA trained on a 96k pool sample | 0.563 |
| + an 8B LoRA trained on an 88k pool sample (4 LoRA members) | 0.569 |
| + a 5-fold 4B LoRA trained on a 186k pool sample | 0.589 |
| SVM + 5-fold 4B (186k) + 5-fold 8B (152k) only | 0.607 |
| + a 5-fold Mistral-7B LoRA (136k) | 0.611 |
| + a 5-fold Qwen3-14B LoRA (193k) | 0.629 |
| + a GLM-5.3 likelihood member on the 20% most GLM-like passages | 0.655 |
| the same, with the passage scored after a user-turn prefix (OOF 0.6916) | 0.662 |
| + TF-IDF prompt groups, CHEN Han's Qwen3-Embedding-8B expert and one model per passage within each group (OOF 0.8495) | 0.663 |
| the same without one model per passage within each group (OOF 0.7391) | 0.684 |
| the same without centring the blend within each group (OOF 0.7217) | 0.690 |
| the same re-weighted on a test-like validation: LoRA weights ×0.3, Sinkhorn 0.15, GLM weight 3 | 0.689 |
| the same with the 8B LoRA on its own base (since v8 it had loaded Qwen3-Embedding-8B) | 0.687 |
| Tier 1: calibrated 5m (`SVM + 14B + Mistral-7B + Q8 + 2-GPU WeMM4`, drop 4B/8B) + 3-way RBF-SVC on `PB-115` (`C=1.0`, cov 30%, w 1.5, no Sinkhorn; OOF 0.7491, plain 0.7305, mean `testlike` 0.7378) | 0.704 |
| Phase 1+2 (V18): drop Mistral-7B + 5-fold `ModernBERT-large` v17 (`w=0.14`, `T=1.08`, 0.6157 OOF, ~40 min faster) + `PB-115` `hybrid_rbf_svc` (full OOF 0.7517, mean drifted `testlike` 0.7418) | 0.705 |
| V19: V18 + prefit 236k 4-view `DocSVC-07nov` (`w=0.10`) + dense `Qwen3-Embedding-8B` prompt grouping (`sim=0.70`) | 0.701 |
| V21: V18 + 5-fold full-depth `Llama-3.1-8B` (32L, 512-tok, clean v17 + Mark Barney 1k) prompt-centered head (`wc=0.18`, `T=0.80`; 0.6161 plain / 0.6275 centered OOF; full OOF 0.7554, mean drifted `testlike` 0.7439) | 0.704 |
| V22: V18 + 5-fold `Gemma 4 12B` step-4 LoRA scored after the experts (half the 14B's weight, `T=1.7678`; 0.6305 OOF) + SVM pool sample without the post-ruling proxy texts | 0.704 |
| V23: V18 + `PB-115` `hybrid_rbf_svc_len` (OOD short-passage length-interaction failure) | 0.696 |
| V24: V18 + souped/pipelined `Gemma 4 12B` late + `PB-115` `hybrid_rbf_svc` (`llr_cap=2.0`) + hardened Open Pool (`--pool-clean`) | 0.706 |
| **V25: V24 + 5-fold `ATLAS-4B` (`Qwen3-4B-Base` soft-prompt generative reranker, `clipped_ll`, `pre_glm`, `top4_budget40`; `0.7572` TF-IDF / `0.7424` nested plain OOF)** | **0.712** |
| V26: V25 + A3b conformal top-k (`budget=1.20`, `max_mean=1.35`, `w=0.357`) + A3a routed stacker (`log_words/entropy/margin`, `sigma=0.05`; OOF `0.7602` / drifted `0.7463`, failed OOD length/confidence shift) | 0.704 |
| V27: unchanged fork of the public 0.754 pipeline (lightningv08 V65 + paysis's Qwen3.8-27B NF4 reader, kozykappa's weight 2.20; `kaggle_fork_public.py`). The hidden rerun exceeded the 9 h limit: this version has no overall deadline on its GLM, Kimi and ATLAS stages | no score (timeout) |
| **V27b: V27 + an 8.5 h deadline on the GLM, Kimi, GPT-reader and ATLAS stages (a stage still running then is killed and the last validated submission stays; scoring code unchanged; `kaggle_fork_public.py --variant v27b`). A practice run on 4,000 passages took 7.48 h** | **0.749** |
| V28: fork of lightningv08's public 0.766 pipeline, which uses omerfarukmerey's inference for the two Bi-Cluster readers of stupidxie, yangkuangou, derrickkwan and isahht (Phi-4 and Qwen3-14B) in place of the five L24 LoRA readers, plus evereschen's Flash pair review. Ours: the V27c stage deadlines and two guards on the base readers (`kaggle_fork_bicl.py`, [notes](references/2026-12-22-v28-bicluster-fork.md)) | not submitted |

The GLM-5.3 features computed at test time drift from the stored train features: its sparse attention depends on which passages share a batch. Simulated on the out-of-fold blend, the drift costs at most about 0.002 ([reports/glm_drift_sim.csv](reports/glm_drift_sim.csv)), so the member is left as it is.

The Tier 1 5-member calibrated blend (`SVM + 14B + Mistral-7B + Q8 + WeMM4`) scores **0.7491** out-of-fold with TF-IDF groups (**0.7305** plain without groups; **0.7378** mean across 4 `testlike` structures) and **0.704** public LB. Without the GLM stage, the calibrated 5-member base scores 0.6783 plain / 0.6987 with TF-IDF groups (vs 0.6746 without WeMM4 and 0.6531 for SVM + the 4 older LoRAs alone). Per-run metrics are in [reports/](reports/).

## Reproducing

Python 3.12 with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Put the competition files (`train.csv`, `test.csv`, `sample_submission.parquet`) in `data/raw/`. Put `ntl_open_pool.parquet` from the Open Pool dataset in `data/external/open_pool/`.

Local SVM pipeline:

```bash
uv run python -m name_that_llm.dataset --n-per-label 2000
uv run python -m name_that_llm.modeling.train
uv run python -m name_that_llm.modeling.postprocess --tag pool2000_w1
```

The LoRA models train on Kaggle (GPU T4 x2, internet off). These scripts build self-contained notebooks into [notebooks/](notebooks/):

```bash
uv run python -m name_that_llm.kaggle_lora_train main --variant 8b-full
uv run python -m name_that_llm.kaggle_notebook --lora lora_out_4b_full=0.25 --lora lora_out_8b_full=0.5 --lora lora_out_mistral7b_full=0.5 --lora lora_out_14b_full=1.0 --t-svm 2.0 --path notebooks/kaggle_submission_lora_4bfull_8bfull_mistral7bfull_14bfull.ipynb
```

- **Training notebook:** set `MODE = "timing"` for a 15-minute speed check, or `"full"` for the real run (about 9 h for the 8B). It needs the competition data, the Open Pool and the base model as inputs.
- **Runs longer than one session:** the `14b-full` variant needs about 30 h on two T4s, more than Kaggle's 12-hour session. Its notebook saves stage 1 every 20 minutes and each fold as it finishes, and stops cleanly after 11 hours so Kaggle keeps the output. To continue, attach the previous version's output (or a dataset holding its `progress.bin`) as an input and run it again; build it with `--need-saved` to make it fail at the start if no saved state is attached. Wait for one version to finish before pushing the next: a new version does not cancel a running one.
- **Submission notebook:** needs the training runs' outputs and their base models attached as inputs. A member trained off Kaggle is attached as its private dataset.
- **TPU:** add `--tpu` to build a training notebook for Kaggle's TPU v5e-8 instead of the two T4s, for example `kaggle_lora_train_4b_full_tpu.ipynb`. It trains in bf16 with fixed tensor shapes and writes the same outputs to a folder ending in `_tpu`. It needs internet on, so it can install PyTorch/XLA if the image lacks it.
- **Off Kaggle:** `name_that_llm/remote_train.py` runs the same training on any CUDA machine, such as a rented A100 or H100, without using Kaggle GPU quota. It trains in bf16 on those GPUs and keeps the global batch at 8. Upload the output as a private dataset and attach it to the submission notebook:

  ```bash
  uv sync --group lora
  uv run python -m name_that_llm.remote_train fetch mistral7b-full
  uv run python -m name_that_llm.remote_train run mistral7b-full --mode timing
  uv run python -m name_that_llm.remote_train run mistral7b-full --mode full
  uv run python -m name_that_llm.remote_train package mistral7b-full --user <kaggle user>
  ```

  `fetch` needs a Kaggle API token in `KAGGLE_API_TOKEN` (or the legacy `KAGGLE_USERNAME` and `KAGGLE_KEY`). Outputs go to `data/remote/out/`.
- **Colab:** [notebooks/colab_lora_train_mistral7b_full.ipynb](notebooks/colab_lora_train_mistral7b_full.ipynb) runs the full run on a Colab A100 with `remote_train unattended` ([open in Colab](https://colab.research.google.com/github/kemalhanan/name-that-llm/blob/main/notebooks/colab_lora_train_mistral7b_full.ipynb)). Nothing is written to Google Drive: stage 1 saves every 20 minutes and each fold as it finishes, every save is backed up to a private Kaggle dataset, and a restarted run restores the last backup and continues. Build it for another variant with `uv run python -m name_that_llm.remote_train colab <variant>`.
- **Colab without a browser tab:** [scripts/colab/](scripts/colab/) starts the same run on a runtime created through the Colab API. `push.py <runtime url> <proxy token>` copies the working tree and your Kaggle token to the runtime, `ensure.sh` reports the run and starts it if it is not running, and `boot.sh` installs and runs it.

GLM-5.3 likelihood features (two of the 18 labels are open-weight models, scored under their real weights with José Padilla's `ntl-segrun`, see [name_that_llm/glm_ll/](name_that_llm/glm_ll/)):

```bash
uv run python -m name_that_llm.kaggle_glm_features --mode timing
uv run python -m name_that_llm.kaggle_glm_features --tpu --mode timing
uv run python -m name_that_llm.modeling.glm_compare <gpu output dir> <tpu output dir>
uv run python -m name_that_llm.modeling.glm_blend <features dir>
```

- The first notebook runs on two T4s with the author's CUDA build. The `--tpu` one spends TPU quota instead: llama.cpp cannot use the TPU chips, so it builds `ntl-segrun` for the TPU VM's host CPUs (internet on), checks the build with the author's segmented-vs-whole validation, and runs one thread per core. `probe` mode only checks the machine and the inputs; `SHARD = (k, n)` splits a full run over sessions.
- `glm_compare` checks that CPU and GPU runs give the same features on the 40 passages both timing runs score, since a submission would score the test on GPUs.
- `glm_blend` fits the likelihood member fold by fold and reports its gain on the out-of-fold blend. On all of `train.csv` (the full GPU run, about 4 h), scoring the 20% of passages the blend most suspects of being GLM and adding the member at weight 2 raises the blend from 0.6531 to 0.6831 (+0.030, 95% prompt-bootstrap interval +0.023 to +0.037). Almost all of the gain is on the two GLM labels: recall goes from 0.30 to 0.61 for glm-5.3 and from 0.44 to 0.65 for glm-5.3-flash.
- `--glm-cover 0.2` on `kaggle_notebook` adds that member to the submission notebook ([glm_member.py](name_that_llm/glm_member.py) is shared by both). After the blend, the notebook scores up to 20% of the test passages under both models, as many as fit before 8.5 h (about 25 min plus 5 s per passage). It writes the blend without the member first, so a failed or late GLM stage in the hidden-test rerun still leaves a submission. Interactive runs also score 8 train passages again and check them against the stored features. That check showed GLM-5.3's scores (not Flash's) move with the passages batched alongside: the same 8 passages, one batch position later, gave per-token log-probs about 0.2 nats apart and mean log-probs within ±0.08 (about 13% of a feature's spread), while the same batches reproduce bit for bit. The train features carry the same noise (train.csv is shuffled), and adding a fresh draw of it to the held-out features leaves the gain at +0.029. `--push-dir` takes a pulled copy of the Kaggle notebook (`kaggle kernels pull <id> -p <dir> -m`) and adds the segment datasets, the binary notebook and the train-features notebook to its inputs:

```bash
uv run python -m name_that_llm.kaggle_notebook --lora lora_out_4b_full=0.25 --lora lora_out_8b_full=0.5 --lora lora_out_mistral7b_full=0.5 --lora lora_out_14b_full=1.0 --t-svm 2.0 --glm-cover 0.2 --path notebooks/kaggle_submission_lora_4bfull_8bfull_mistral7bfull_14bfull_glm.ipynb --push-dir <pulled notebook dir>
```

- `--glm-prefix user-turn` switches both GLM models to the user-turn prompt of José Padilla's later notebook ([0.716 | Robust GLM-5.3 Likelihood + User Prefix](https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix), prvsiyan's idea). Before each passage the models see a request for one paragraph of about as many words as the passage has, under `Reasoning Effort: Low`; `run_pipeline.py` builds that per-passage prefix with his `user_prefix_tokens`. The train features are the outputs of his `ntl-glm-prefix-ab` notebook (versions 1 and 2 cover all 2,699 passages), merged into the private dataset `ntl-glm-userturn-train-features`. On our out-of-fold blend they raise the score from 0.6831 to 0.6916 at the same cover and weight (+0.0087, paired prompt-bootstrap 95% interval +0.002 to +0.016), with glm-5.3 recall 0.61 → 0.69 and glm-5.3-flash 0.65 → 0.75 (claude-fable-5 dips 0.47 → 0.44). In the Kaggle commit, 8 train passages scored again matched his features (Flash mean log-prob within 0.004).

```bash
uv run python -m name_that_llm.modeling.glm_blend data/interim/glm_ll_prefixb --tag glm_prefixb
uv run python -m name_that_llm.kaggle_notebook --lora lora_out_4b_full=0.25 --lora lora_out_8b_full=0.5 --lora lora_out_mistral7b_full=0.5 --lora lora_out_14b_full=1.0 --t-svm 2.0 --glm-cover 0.2 --glm-prefix user-turn --path notebooks/kaggle_submission_lora_4bfull_8bfull_mistral7bfull_14bfull_glm_userturn.ipynb --push-dir <pulled notebook dir>
```

- **Tier 1 calibrated 5-member + PB-115 submission (public LB 0.704):** drops redundant 4B/8B LoRAs, applies nested-CV per-member temperature calibration ([modeling/calibrated_blend.py](name_that_llm/modeling/calibrated_blend.py)), adds CHEN Han's 5-fold `WeMM-Embedding-4B` parallelized across both T4s ([native_wemm4.py](name_that_llm/native_wemm4.py)), and scores full passages (capped at 512 tokens) under lumibee's 115 token-aligned features (`lumibee/ntl-prefixb-full-115`) with a 3-way Bayesian RBF-SVC head (`--glm-mode 3way_rbf_svc`, `C=1.0`, cover 30%, weight 1.5, no Sinkhorn):

```bash
uv run python -m name_that_llm.modeling.calibrated_blend
uv run python -m name_that_llm.kaggle_notebook \
  --path notebooks/kaggle_submission_tier1_cal_14b_mistral_q8_wemm4_pb115.ipynb \
  --lora lora_out_14b_full=0.3275 --lora lora_out_mistral7b_full=0.1022 \
  --lora-temp lora_out_14b_full=1.6615 --lora-temp lora_out_mistral7b_full=1.9873 \
  --t-svm 3.45 --w-svm 0.1176 \
  --groups --centre-f 0.0 --no-assign \
  --native-w 0.4203 --native-temp 1.0259 --wemm-w 0.2254 --wemm-temp 1.0411 \
  --glm-cover 0.3 --glm-weight 1.5 --glm-c 1.0 --glm-mode 3way_rbf_svc \
  --glm-prefix user-turn --glm-features pb115 --balance 0.0 \
  --push-dir <pulled notebook dir>
```

Each training run writes held-out logits. Compare and blend them with:

```bash
uv run python -m name_that_llm.modeling.lora_blend <oof_logits.parquet>... --names <output dirs> --tag <name>
```

Design notes for each step are in [references/](references/).

## Model explorer

[gui/](gui/) is a small browser GUI that explains the blend in five steps: a guessing game against the model, a step-by-step walk-through of one passage, a line-up showing how often each of the 18 models is caught, a mixer that recomputes the out-of-fold score as you move the judges' weights, and a list of next moves. Build its data from the reports and out-of-fold predictions, then serve the folder:

```bash
uv run python gui/build_data.py
uv run python -m http.server 8765 --directory gui
```

Open http://localhost:8765. `gui/passages.js` holds a sample of competition passages and is not tracked.

## The model in 3D

[gui3d/](gui3d/) is a three.js walk through the V18 submission in nine chapters: the 18 suspects, the five judges, which judge catches which model, the calibrated blend, the GLM-5.3 gate, the confusion matrix, the prompt-grouped validation, the two T4s and the nine-hour budget, and the leaderboard history. Every number comes from `gui3d/data.js`, which `build_data.py` recomputes from the out-of-fold logits (each member's recall per model, and the V18 base blend before the GLM stage: 0.6846 plain, 0.7035 with prompt groups) or copies from `reports/` (the GLM stage, test-like validation, public scores). It holds aggregate numbers only, no passage text.

```bash
uv run python gui3d/build_data.py
uv run python -m http.server 8766 --directory gui3d
```

Open http://localhost:8766 (internet needed: three.js r170 loads from cdn.jsdelivr.net). Drag to orbit, scroll to zoom, ← → between chapters, hover any mark for its numbers; each chapter's panel has a table of the numbers behind the scene. `?bloom=0` turns the glow pass off on slow GPUs. Chapters are modules in `gui3d/js/chapters/`; their contract is in [gui3d/js/chapters/README.md](gui3d/js/chapters/README.md).

## Layout

```
gui/             browser GUI: game, walk-through, blind spots, mixer, next moves
gui3d/           three.js explorer of the V18 model (chapters, shared kit, data builder)
data/            raw competition data, external Open Pool, interim logits (not tracked)
name_that_llm/   package: features, SVM training, LoRA model, blend, notebook builders
notebooks/       EDA and the generated Kaggle training / submission notebooks
references/      plans and notes on approaches
reports/         CV and blend metrics as JSON
```

Project template: [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/).
