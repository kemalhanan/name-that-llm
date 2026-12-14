# Plan: Attacking the Major Error Clusters (2026-12-14)

**Baseline:** **V18 (`0.705` public LB)** — plain OOF **`0.7361`** balanced accuracy (`0.7856` NLL, `712` errors / `2,699` passages, `0.8818` Top-2), TF-IDF grouped OOF **`0.7513`** BA (`0.7431` NLL), refitted plain `0.7320` BA / `0.7851` NLL, refitted TF-IDF `0.7509` BA / `0.7428` NLL ([ambiguity_audit_v18.json](../reports/ambiguity_audit_v18.json), [SPECS.md](../SPECS.md)).  
**Active candidate:** **V22** (V18 with half of Qwen3-14B's weight moved to Gemma 4 12B, submitted 13 December ref `59791495`, score pending) lowers post-GLM NLL (`0.7856 → 0.7781` plain, `0.7431 → 0.7360` TF-IDF) with `0.7357` plain / `0.7491` TF-IDF OOF BA (`25` fixed vs `26` broken plain, `24` vs `30` TF-IDF).  
**Constraints:** **One-week execution sprint (14–21 December 2026)** using **off-Kaggle GPU compute** (rented A100/H100 or browser Colab A100 via [remote_train.py](../name_that_llm/remote_train.py), running bf16 in a single process without `split_trunk`), backed up to **private Kaggle datasets** (never Google Drive). Kaggle T4 ×2 quota is reserved for interactive replay/probe commits, `glm_compare` cross-checks, and submissions. Because training hours are no longer the bottleneck, the **binding constraint shifts to Kaggle test-time inference**: final submissions still run **offline on Kaggle GPU T4 ×2 within 9 h** (`DEADLINE_S = 8.5 h`, `~334 min` before the `2.9 h` GLM reserve at 4,000 test passages; V18 uses `205–240 min`, V22 uses `261–297 min` leaving `37–73 min` spare). Any new reader must fit in that headroom or **replace** an existing member (replacing `Qwen3-14B` frees `~67 min`; replacing `ModernBERT v17` frees `~22 min`). Every change must pass [SPECS.md §6.3](../SPECS.md#L532-L542) (lower post-GLM NLL with 95% CI < 0 and no regression on the three drifted `testlike` structures).

---

## 1. Error-Cluster Map of V18 (`712` Plain OOF Errors)

Of the `712` errors on `train.csv` (`2,699` passages), **`650` (`91.3%`)** sit in six disjoint clusters. Nearly every cluster is concentrated in passages under 100 words (`mean_w` below `105`), while `V18` already gets the author family right ~90% of the time:

| Cluster (disjoint) | Errors | Share of 712 | BA ceiling | Top-2 hit | Mean words | `<100` words | Weakest classes & key mechanism |
|---|---:|---:|---:|---:|---:|---:|---|
| **GPT within-family (all 5)** | **177** | 24.9% | `+0.0656` | 57.6% | 98.8 | 58.2% | `gpt-5.6-sol` (`0.5933`), `luna` (`0.6600`), `terra` (`0.6867`), `gpt-5.5` (`0.6933`); **`151`** (`21.2%`, `+0.0559`) are inside the 4-way `5.5 / luna / sol / terra` core (`58.9%` top-2). |
| **Gemini within-family (all 4)** | **165** | 23.2% | `+0.0611` | 72.1% | 94.9 | 64.8% | `gemini-3.7-flash` (`0.5333`), `3.8-flash` (`0.6267`); **`135`** in `3.6/3.7/3.8-flash`, **`89`** (`12.5%`, `+0.0330`) purely `3.7 ↔ 3.8` (`87.6%` top-2). |
| **`Claude ↔ GLM` (cross-family)** | **122** | 17.1% | `+0.0452` | 50.8% | **78.2** | **76.2%** | `claude-fable-5` (`0.4966`, `FN=75`, `38`→GLM with `81.6%` top-2). **`72`** Claude→GLM + **`50`** GLM→Claude (**43/50 <100w, 0 ≥150w**, mean `67.1`w, `d3` median `−0.09`). Inside the 30% gate: `171` rescues vs `32` false overwrites (`16` Claude→GLM, `87.5%` top-2, mean `85.1`w, `d3` mean `+2.04`, where `ModernBERT` and `Gemma 4` each already hit `68.8%`). |
| **Claude within-family (all 5)** | **101** | 14.2% | `+0.0374` | 56.4% | 102.0 | 58.4% | `claude-fable-5` (`0.4966`), `opus-4-8` (`0.7533`), `sonnet-5` (`0.7667`). |
| **`GPT ↔ Kimi` (cross-family)** | **45** | 6.3% | `+0.0167` | 51.1% | 100.0 | 57.8% | `kimi-k3` (`0.6333`, `FN=55`); **`28`** purely `gpt-5.5 ↔ kimi-k3` (`71.4%` top-2). Punctuation inversion: **`26`** GPT→Kimi have 4× normal GPT em-dashes (`0.59` vs `0.15/100w`) and `36.6` wps; **`19`** Kimi→GPT are short (`84.7`w, 13/19 <100w) with low em-dashes (`0.23` vs `0.79/100w` for `kimi_ok`). **`WeMM4` scores `1/28` (`3.6%`)** on `gpt-5.5 ↔ kimi-k3`. |
| **`Kimi ↔ Claude/GLM` (cross-family)** | **40** | 5.6% | `+0.0148` | 17.5% | 97.4 | 62.5% | `kimi-k3` starved of clean high-reasoning Stage-1 data (`5,920` rows vs `12,100–13,000` for GPT/Claude in [step4_pool_counts.json](../reports/step4_pool_counts.json)). |
| **Remainder** | **62** | 8.7% | `+0.0230` | — | — | — | `Qwen ↔ any` (`44`, `6.2%`, `79.5%` <100w), `GLM within-family` (`3`, `0.4%`), other cross-family (`15`, `2.1%`). |

---

## 2. Closed Doors (Tested and Falsified — Do Not Repeat)

| Idea tested | Measured outcome | Source |
|---|---|---|
| Pure length damping on GLM LLR (`len_rational`, `len_ramp`, `len_plus_conf_gate`) | Lowers NLL by `−0.0031` to `−0.0034` vs constant NLL control, but slashes `glm-5.3` recall (`0.827 → 0.747`) and **loses `−0.0035` to `−0.0038` BA on drifted `testlike-flat`** | [ambiguity_audit_v18.json](../reports/ambiguity_audit_v18.json) |
| Constant NLL refit of GLM `(w3, w18)` (`1.25 → 0.45`) | Cuts NLL `−0.0322`, but drops `glm-5.3` recall (`0.827 → 0.753`) and loses `−0.0030` BA on `testlike-flat` | [ambiguity_audit_v18.json](../reports/ambiguity_audit_v18.json) |
| 4-way RBF-SVC, prior-debiased 3-way, joint Claude–GLM linear heads | `−0.0042` / `−0.0019` drifted `testlike`; joint linear heads `−0.0015` to `−0.0426` nested CV | [phase1_pb115_sinkhorn.json](../reports/phase1_pb115_sinkhorn.json), [audit_checks_v18.json](../reports/audit_checks_v18.json) |
| Alternative GLM passage routing (uncertainty, Claude×GLM) | At 30% cover, at most `+0.0007`; existing `glm_mass` gate already captures **`297 / 300` (99.0%)** of true GLMs | [top10_ideas_checks_v18.json](../reports/top10_ideas_checks_v18.json), [top10_reply2_checks_v18.json](../reports/top10_reply2_checks_v18.json) |
| Standalone `ModernBERT` Gemini-Flash 3-way specialist | Redundant once 18-class `ModernBERT-large` enters (`0.7418 → 0.7412` mean drifted `testlike`, `SKIPPED`) | [phase2_modernbert_eval.json](../reports/phase2_modernbert_eval.json) |
| Hard two-stage `family → version` routing | Drops SVM BA (`0.356 → 0.349`), crushes single-model families (`kimi-k3` `0.273 → 0.080`), locks in `Claude ↔ GLM` & `GPT ↔ Kimi` errors | [two_stage_cv_metrics.json](../reports/two_stage_cv_metrics.json) |
| Group centering / Hungarian `assign` / uniform & target-mixed Sinkhorn / top-40% pseudo-labels | `−0.006` / `−0.021` LB; target-mixed Sinkhorn `−0.0038` to `−0.0080` sparse drifted; top-40% confident set holds only `5` Fable rows | [README.md](../README.md), [phase1_pb115_sinkhorn.json](../reports/phase1_pb115_sinkhorn.json), [audit_checks_v18.json](../reports/audit_checks_v18.json) |
| Stage-2-only prompt-centered loss + label smoothing (`2h`) | Degraded trunk (`−0.002` on Stage-1 features); must be consistent across **both** Stage 1 and Stage 2 | [2026-12-02-top10-zero-budget-plan.md](../references/2026-12-02-top10-zero-budget-plan.md) |

---

## 3. Prioritized Action Plan (Ordered by ROI × Test-Time Budget)

### Track 1 (Day 1, ~15 min local CPU) — Tuned / Asymmetric Soft-Capping of GLM LLR (`Claude ↔ GLM`)

- **Why:** In [ambiguity_audit_v18.json](../reports/ambiguity_audit_v18.json), **`llr_tanh_cap`** (`w3 * cap * tanh(d3 / cap) + w18 * d18`, fitted `w3 ≈ 1.48`, `cap ≈ 0.94`, `w18 ≈ 0.22`) was the **only** GLM parameterization that preserved `glm-5.3` / `flash` recall (`0.813 / 0.820` on `v18_refit_tfidf`, `0.807 / 0.827` on `v18_fixed_tfidf`) while cutting false overwrites (`29 → 24` refitted, `29 → 21` fixed) and slashing OOF NLL by **`−0.0344`** (`95% CI: [−0.0505, −0.0200]`). On `v18_refit_tfidf` drifted `testlike`, it stayed flat-to-positive (`+0.0005` sparse, `+0.0003` bestfit, `−0.0001` flat) and hit `0.7520` BA on `v18_fixed_tfidf`, with only a `−0.0013` (`1.6 SE`) dip on `v18_fixed_tfidf` `sparse`.
- **Experiment:** Extend [ambiguity_audit.py](../name_that_llm/modeling/ambiguity_audit.py) to sweep `cap ∈ {1.0, 1.25, 1.5, 2.0, 2.5}` (trading a fraction of NLL for higher BA stability on `sparse`) and test **asymmetric capping** (tighter `cap_pos` on positive GLM LLR spikes that flip `claude_ok` passages vs looser `cap_neg` on non-GLM evidence), evaluated on both **V18** and **V22** (with Gemma 4).
- **Acceptance gate:** Must clear [SPECS.md §6.3](../SPECS.md#L532-L542) (95% NLL CI strictly below zero AND non-negative / within `1 SE` across all three drifted `testlike` structures on both fixed and refitted V18/V22) before editing [glm_member.py](../name_that_llm/glm_member.py). Zero test-time inference cost.

### Track 4 (Days 1–2, ~1–3 h on A100/H100 — Promoted Ahead of Track 3) — Confusion-Aware Loss, Hierarchical Head & Kimi Oversampling Ablations

- **Why:** With off-Kaggle A100/H100 compute, we can validate **zero-extra-inference-time** objective and sampling tweaks in a few hours before launching Track 3's full-scale reader runs:
  1. **Confusion-aware / hard-pair margin loss:** Upweight or penalize margin errors specifically along the non-saturated cross-family and sibling boundaries (`gpt-5.5/luna/sol/terra`, `gpt-5.5 ↔ kimi-k3`, `claude-fable-5 ↔ glm-5.3`) instead of spending uniform gradient budget on saturated classes (`gpt-6-astra` `0.900`, `gemini-3.1-pro` `0.893`).
  2. **Shared-backbone hierarchical head:** Train a joint 6-way family head + 4 conditional within-family version heads (`log P(family) + log P(version | family)`) on the same multi-depth features—capturing hierarchical regularization without hard routing's irreversible Stage-1 failures or extra inference cost.
  3. **Controlled `1.5×` Kimi oversampling:** Repeat clean host-matched Kimi (`mb2k` + `kimi_reasoning`) `1.5×` in Stage 1 to close the `5,920` vs `13,000` sample gap without unstable fp16 `class_w` spikes.
- **Stop rule ([SPECS.md §6.3](../SPECS.md#L537)):** Run 2 seeds on `ModernBERT-large` or `Qwen3-4B` (bf16 off Kaggle). Promote only modifications that gain at least `2×` the luck SE and `≥0.005` BA (plus lower NLL) over the plain recipe.

### Track 6 (Day 2, ~10 min off-Kaggle GPU) — Fast Cross-Model Proxy Perplexity Check (`GPT ↔ Kimi`)

- **Idea:** Extract single-pass token surprisal, entropy, `fdg`, and rank quantiles on `train.csv` under an already-loaded base model (`Qwen3-14B` or `Gemma 4 12B`) to test whether vocabulary-predictability curves separate `gpt-5.5` from `kimi-k3` when punctuation inverts (motivated by `0.35 × 18c_lr` on GLM token stats lifting non-GLM `claude-fable-5` by `+0.021`). On an A100/H100 this takes minutes, so run it immediately rather than deferring it.
- **Caveat:** Self-authorship accounted for `~0.049` of GLM's `+0.052` gain; keep only if it cleanly clears the [SPECS.md §6.3](../SPECS.md#L532-L542) NLL + drifted `testlike` gate and adds negligible test-time cost.

### Track 2 (Days 2–4, ~1–2 h off-Kaggle GPU + 40-Passage Kaggle T4×2 Check) — Sharpening the White-Box Signal on `<100w` Passages (`Claude ↔ GLM`)

- **Why:** Post-hoc recalibration cannot recover the `50` `glm_to_claude` passages where `43/50` are `<100` words and `d3` median collapses to `−0.09`. The bottleneck is quantization noise (`IQ3_XXS` + sparse-attention batch drift `±0.08`) and single generic-prefix mismatch on short texts.
- **Pilot (~1–2 h off-Kaggle + Kaggle 2× T4 timing probe):** Score a stratified **400-passage slice** of `train.csv` (enriched in `<100w` Claude and GLM passages) comparing:
  1. **Higher-precision GLM-5.3 quant (`IQ4_XS` / `Q4_K_M`)** sliced via [slice_gguf.py](../name_that_llm/glm_ll/segrun/slice_gguf.py) — measure separation gain vs `IQ3_XXS` and exact Kaggle 2× T4 latency vs the `5.94 s/passage` baseline (including trading cover % if needed, e.g., 25% cover at higher precision inside the 2.9 h reserve).
  2. **Dual-prefix / topic-conditioned prefix scoring** — score each passage under `user-turn` plus a second complementary prompt prefix (or short inferred topic prefix) to stabilize short-passage log-probs.
- **Full run & cross-check:** If the pilot clears a clean `<100w` gain and fits the 2.9 h Kaggle T4×2 reserve, score all 2,699 `train.csv` passages off Kaggle and verify exact numerical agreement against Kaggle 2× T4 `ntl-segrun` on 40 passages via [glm_compare.py](../name_that_llm/modeling/glm_compare.py).

### Track 3 (Days 3–5, ~4–8 h per full 5-fold reader on A100/H100 via `remote_train.py`) — Full-Depth Clean-Pool Readers with Consistent Centered Loss (`GPT 4-way` + `Claude 5-way` + `GPT ↔ Kimi`)

- **Why:** Attacks **`323` combined errors** (`GPT` 177 + `Claude` 101 + `GPT ↔ Kimi` 45) at the representation level, fixing V18's stale v12 pool (`Qwen3-14B` never saw `newauth_cg` `+14.2k`, `kimi_reasoning` `+2.26k`, or `mb2k` `+12.97k`), `WeMM4`'s **`1/28` (`3.6%`)** blind spot on `gpt-5.5 ↔ kimi-k3`, and Run D's missing layer-L L2 norm + `Instruct:` template. Because off-Kaggle bf16 runs ~5–8× faster than T4×2, we can train **1–2 full-depth readers** within the week and package outputs to private Kaggle datasets:
  1. **True embedding-backbone reader:** e.g., `Qwen3-Embedding-8B` (shares Q8's Kaggle base model, saving upload/disk) or `Qwen3-Embedding-4B` / an orthogonal Apache-2.0 embedding model, using CHEN Han's exact last-token pooling, final-layer L2 norm, and `Instruct:` prompt on the clean `step4` pool (`--draw match_weight`, `gen_reasoning == "high"` strictly enforced) + Track 4 winners + **consistent Stage-1 and Stage-2** prompt-centered auxiliary loss, `label_smoothing = 0.05`, `dropout = 0.1`.
  2. **Replacement/upgrade candidate for V18's `Qwen3-14B` or `ModernBERT v17` (only if Track 4 yields a clear recipe win):** Replacing an existing member keeps Kaggle test-time latency neutral or lower (`~67 min` freed if replacing `14B`, `~22 min` if replacing `ModernBERT`), whereas an additive member must fit in V22's `37–73 min` `--late-lora` window.
- **Verification:** Every bf16 off-Kaggle model must pass Kaggle's fp16 T4 replay check (`--replay-rows 24`, ≥95% top labels kept, mean probability diff ≤0.02) on the pinned Docker image.

### Track 5 (Explicit Deprioritization) — `Gemini 3.7 ↔ 3.8 Flash` (`89` Errors)

- No standalone Gemini specialist run is planned regardless of training budget. Both our 5-fold `ModernBERT Gemini-Flash 3-way` specialist ([phase2_modernbert_eval.json](../reports/phase2_modernbert_eval.json)) and community experiments on 8,748 matched Vertex pairs (`discussion 763835`) hit a hard ceiling (`~0.876` top-2, near-identical generation distribution). Remaining Gemini gains will come passively from Track 3/4 general readers trained on clean `mb2k` + `markbarney_1k` Vertex data.

---

## 4. Seven-Day Execution Schedule (14–21 December 2026) & Acceptance Gates

| Day | Track | Action | Compute | Exit / Acceptance Gate |
|---|---|---|---|---|
| **Day 1 (Dec 14)** | **Track 1 + Track 4 + Track 6** | Sweep `llr_tanh_cap` (`cap ∈ [1.0, 2.5]`) + asymmetric caps on V18 & V22 OOFs (local); launch Track 4 2-seed ablations (`ModernBERT-large` / `Qwen3-4B`) & run Track 6 proxy-perplexity check (`train.csv`) | Local CPU + ~2–3 h off-Kaggle A100/H100 | Track 1: 95% NLL CI < 0 & non-negative on 3 drifted `testlike` structures; Track 6: passes [SPECS.md §6.3](../SPECS.md#L532-L542) or drop |
| **Day 2 (Dec 15)** | **Track 4 + Track 2** | Judge Track 4 ablations (`2×` luck SE & `≥0.005` BA); run Track 2 400-passage GLM pilot (`IQ4_XS` / dual-prefix) off Kaggle + 40-passage Kaggle T4×2 timing & `glm_compare` check | ~2–3 h off-Kaggle + ~1 h Kaggle T4×2 | Track 2: clear `<100w` gain & fits 4k-row `8.5 h` budget (trading cover % only if net positive) |
| **Days 3–4 (Dec 16–17)** | **Track 3 (+ Track 2 full)** | Train 1–2 full 5-fold readers (`remote_train.py` bf16: embedding backbone + optional `14B`/`ModernBERT` replacement with Track 4 winners & Stage-1/2 centered loss); run full 2,699-row GLM scoring if Track 2 pilot passed; package to private Kaggle datasets | ~8–16 h off-Kaggle A100/H100 | `oof_logits.parquet` matches `GroupKFold(5)` folds; `glm_compare` clean if Track 2 ran |
| **Day 5 (Dec 18)** | **Offline Evaluation** | Run nested-CV refits & 4-structure drifted `testlike` checks ([step4_blend.py](../name_that_llm/modeling/step4_blend.py), [ambiguity_audit.py](../name_that_llm/modeling/ambiguity_audit.py)) across all passing tracks; finalize **V23** weights and 4k-row Kaggle time budget | Local CPU (~30 min) | Strictly passes [SPECS.md §6.3](../SPECS.md#L536) (NLL 95% CI < 0, no drifted `testlike` loss) and fits `≤8.5 h` |
| **Day 6 (Dec 19)** | **Kaggle Commit** | Build **V23** via [kaggle_notebook.py](../name_that_llm/kaggle_notebook.py); run interactive Kaggle T4×2 commit to verify bf16→fp16 replay (`120/120` top labels), expert probes (`≥23/24`), GLM check, and scaled 4k-row timing margin | ~1.5 h Kaggle T4×2 | Replay `OK`, probes `OK`, GLM check `OK`, projected rerun `<8.5 h` |
| **Day 7 (Dec 20–21)** | **Submit & Polish** | Submit **V23** (with explicit user approval), log LB in [README.md](../README.md), and run at most one follow-up polish submission (**V24**) if V23 confirms LB gain and a second passing track remains | ~1–2 h Kaggle T4×2 | Explicit user approval before every submission |

Every Kaggle competition submission requires **explicit user confirmation** beforehand, run state is backed up only to private Kaggle datasets (never Google Drive), and every submitted notebook stays archived under `notebooks/` with its scored LB result recorded in [README.md](../README.md).
