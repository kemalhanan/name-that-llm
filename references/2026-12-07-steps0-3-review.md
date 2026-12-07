# Review of Steps 0–3 of the Zero-Budget Plan (2026-12-07)

Forensic review of Steps 0–3 of [2026-12-02-top10-zero-budget-plan.md](2026-12-02-top10-zero-budget-plan.md) (sections 14–17; 26.2 GPU hours spent), verified against the training code, Kaggle logs, pool parquets, and out-of-fold logits.

**Short verdict:** Most of the "negative" results across Steps 0–3 were caused by concrete code/hyperparameter bugs, confounded pool sampling, and judging models on raw uncalibrated log-loss and discrete BA rather than the underlying ideas failing. Once temperature is calibrated per fold on Step 3's OOF logits, **both the 2nd Stage-1 epoch (`p = 0.002`) and `Qwen3-Embedding-4B` (`p = 0.004`) were statistically significant wins** that section 17 misread as noise.

---

## 1. Concrete Code & Hyperparameter Bugs

### A. Step `2c` (pull-back) actively erased Stage-2 learning during cosine cooldown

- **Where:** [lora_ddp.py](../name_that_llm/lora_ddp.py#L480-L483), [kaggle_stage2_tests.py](../name_that_llm/kaggle_stage2_tests.py#L48)
- **Bug:** `p.lerp_(p0, 0.002)` pulls weights 0.2% toward Stage 1 on **every step at a constant rate**, independent of the current cosine learning rate `lr_t`. Standard decoupled L2-SP / OLOR scales by `lr_t` (`p.lerp_(p0, lr_t * wd)`).
- **What happened:** In the last ~200 steps as `lr_t → 0`, AdamW stopped updating while `lerp_(p0, 0.002)` kept dragging weights `1 - 0.998^200 = 33%` back toward Stage 1 (`0.5708`). Training loss **rose at the end of every fold** in `data/interim/stage2_4b/ntl-stage2-4b-full-acdeb-seed100.log` (lines 131–177):
  - Fold 0: step 400 `0.7703` → step 500 `0.8299` → step 540 `0.8784` (vs `2a` plain falling `0.642 → 0.629 → 0.641`).
  - Fold 1: `0.7223 → 0.6993 → 0.7738`; Fold 2: `0.7403 → 0.8408 → 0.8149`.
- **Consequence:** Section 15 noted `2c` improved raw log-loss (`1.089` vs `1.137`), but that was **100% smaller logit scale** (`z_std 7.44` vs `8.41`, optimal `T = 1.36` vs `1.61`). After per-fold temperature calibration, `2c` was **significantly worse** than `2a` (`calNLL 1.0539` vs `1.0446`; `+0.0093`, 95% CI `[+0.0022, +0.0166]`).

### B. Step `2b` (prompt-centred loss) catastrophically overfit due to a mismatched Stage-2 recipe

- **Where:** [kaggle_stage2_tests.py](../name_that_llm/kaggle_stage2_tests.py#L47), [lora_ddp.py](../name_that_llm/lora_ddp.py#L177-L204)
- **Bug:** Compared to CHEN Han's actual `ce_centered` config in `data/external/native_q8/study.json` (lines 14–24), `2b` changed four things in the wrong direction and discarded the centered head:

| Setting | CHEN Han (`study.json`) | Our `2b` |
|---|---|---|
| `official_epochs` | `2` | **`4`** (2× passes over 2,159 rows) |
| Prompts per optimizer step | `4` (72 rows/step → **60 steps total**) | `1` (18 rows/step → **480 steps**, 8× updates) |
| `label_smoothing` / `head_dropout` | `0.05` / `0.1` | **`0.0` / `0.0`** |
| Centered head at eval | Kept & calibrated | Discarded (evaluated `model.head` only) |

- **What happened:** Combined with the `1.5×` total loss scale (`ce_plain + 0.5 * ce_centred`), Stage-2 training loss collapsed to **`0.111–0.213`** (`ntl-stage2-4b-full-acdeb-seed100.log`, lines 369–412), logit std nearly doubled (`8.41 → 15.48`), optimal `T` blew up to **`3.38`**, raw NLL exploded (`1.134 → 1.819`), and even calibrated NLL degraded by `+0.0379` (`[+0.0189, +0.0534]`). `2b` tested 4-epoch unregularized overfitting, not CHEN Han's centered loss.

### C. Step `2g` (frozen Stage-1 feature probe) had a PCA-whitening bug that destroyed ~0.06–0.09 BA

- **Where:** [stage2_tests.py](../name_that_llm/modeling/stage2_tests.py#L113-L118)
- **Bug:** The pipeline ran `StandardScaler() → PCA(512) → StandardScaler() → LogisticRegression`. Putting a **second `StandardScaler()` after `PCA(512)`** whitened all 512 principal components to unit variance, blowing up ~450 tiny-eigenvalue noise components to the exact same weight as PC1.
- **Measured impact on the exact same `stage1_features.npz`:**
  - Stage-1 linear head alone: **`0.5708`** (`calNLL 1.1259`)
  - Broken `Std → PCA(512) → Std → LR` (what section 15 reported): **`0.4953–0.5278`**
  - Same `PCA(512) → LR` **without** the 2nd `StandardScaler`: **`0.5749`** (`+0.0693` jump from deleting one line)
  - Exact 20,480-dim `L2-Linear-SVC (C=0.5)`: **`0.5838`** (`+0.0130` above Stage-1 head)
  - Exact 20,480-dim `L2-RBF-SVC (gamma=0.5, C=1.0)`: **`0.5842`** (`+0.0134` above Stage-1 head, zero GPU training)
- Also: sections 5 and 13 committed to repeating `2g` on Run D if trained, but Run D never saved `stage1_features.npz`.

### D. Step 3 Run D (`Qwen3-Embedding-4B`) suffered a Stage-1 warmup loss explosion and dropped early surface layers

- **Where:** `data/interim/lora4b_step3d/ntl-lora-4b-step3d.log` (lines 47–50), [kaggle_lora_train.py](../name_that_llm/kaggle_lora_train.py#L212-L216), [lora.py](../name_that_llm/lora.py#L169-L184)
- **What went wrong in Run D:**
  1. **Warmup explosion at step 1,200:** Running `bs=8` with `lr_lora=1e-4, lr_head=1e-3` across all 36 layers (`252` LoRA modules vs `168` in 24L) spiked Stage-1 loss **above random chance (`ln 18 = 2.890`)**: `2.3908` (step 1000) → **`3.0405`** (step 1200) → `2.8507` (step 1400) → `2.7000` (step 1600), wasting ~1,000 steps recovering. (Compare Run B at steps 1000–1600: `2.215 → 2.277 → 2.284 → 2.150`; CHEN Han used `bs=64`, `lr_head=5e-4`, `label_smoothing=0.05`.)
  2. **Skipped early surface/punctuation layers:** Run D read depths `[8, 12, 16, 20, 24, 28, 32, 36]`, discarding layers `2–7` where token/punctuation/quote cues live. Base 4B read `[2, 4, 6, ...]` and CHEN Han's `Q8` read `[3, 6, 9, 12, 18, 24, 30, 36]` ([native_q8.py](../name_that_llm/native_q8.py#L22)).
  3. **Missing layer-36 L2-norm and instruction prefix:** `native_q8.py` applies `F.normalize` to `last_hidden_state` before its `LayerNorm` ([native_q8.py](../name_that_llm/native_q8.py#L208-L209)) and prepends the `Instruct: ...\nQuery: ` template; Run D omitted both.

### E. Minor code bugs across Steps 0, 2, 3

- **Step 0 (`swap_our_14b_for`):** [honest_readers.py](../name_that_llm/modeling/honest_readers.py#L174) plugged `q14v5` into V18 at hardcoded `T = 1.0`, whereas our `14B` uses `T = 1.66` and `q14v5`'s optimal temperature is **`T = 1.64`** (`calNLL 0.9979` vs our `14B`'s `0.9920`). At `T = 1.66`, the swap delta shrinks from `-0.0041` to `-0.0018` (`[-0.0100, +0.0056]`).
- **Steps 2–3 (`GradScaler` + `sched.step()`):** [lora_ddp.py](../name_that_llm/lora_ddp.py#L476-L486) calls `sched.step()` (and `2c`'s `lerp_`) unconditionally even when `scaler.step(opt)` skips an fp16 gradient-overflow step, firing PyTorch's `lr_scheduler.step() before optimizer.step()` warning on almost every run and reporting `skipped: 0`.
- **Step `2d` (`fresh_rank`):** [lora_ddp.py](../name_that_llm/lora_ddp.py#L336) turned weight decay off for *all* parameters (including the fresh LoRA, norms, and head) rather than just the frozen `r` slices.

---

## 2. Data & Experimental Design Flaws in Step 3

### A. `step3_pool.py` crippled Pool B before training even started

- **Where:** [step3_pool.py](../name_that_llm/step3_pool.py#L50-L90)
- Four compounding mistakes turned Pool B into a weak test of "new data":
  1. **79.6% of Pool B was already in old Open Pool v12** — only `20,709 / 101,401` (`20.4%`) rows were genuinely new.
  2. **The `5,744`/label cap threw away 60% of `B_available` (`254,203` rows) and 64.5% of `newauth_cg` Claude rows** — keeping only `5,042 / 14,202` overall and just **`1,045 / 2,841`** new `claude-fable-5` rows (while v18 itself added only **1** new `claude-fable-5` row over v12).
  3. **`data/external/mb2k/passages.csv` was downloaded on Dec 6 right before `step3_pool.py` ran and completely omitted (`0.0%` in v18, `0.0%` in Pool B).** That file holds **`12,968` brand-new rows targeting the exact 8 weakest/thinnest models**: `~2,000` each for all 5 Claude models (including `2,000` `claude-fable-5`), `999` `gemini-3.7-flash`, `999` `qwen3.8-max`, and `989` high-reasoning `kimi-k3`.
  4. **Confounded "new data" with "drop `match_weight` without filtering noisy sources":** Switching to unfiltered uniform sampling cut median `match_weight` from `1.130` (A) to `0.780` (B), kept `5,041` rows from `kilupy/ntl-claude-family-passages` (the off-style Claude source section 10 explicitly warned about — equal to all of `newauth_cg`), and left `34.1%` `flag_kb_proxy` (`8.7%` `flag_kb_proxy_after_ruling`) in Pool B.
- **Even with all four handicaps, Pool B gained on every targeted hard class** (`B` vs `A` per-class recall):
  - `claude-fable-5`: `0.289 → 0.336` (**`+0.047`**, `0.362` in C)
  - `claude-opus-4-6`: `0.700 → 0.740` (**`+0.040`**, `0.773` in D)
  - `gemini-3.8-flash`: `0.540 → 0.580` (**`+0.040`**)
  - `kimi-k3`: `0.487 → 0.520` (**`+0.033`**)
  - `gemini-3.7-flash`: `0.413` (`4b-full`) → `0.493` in C and D (**`+0.080`**)
  - What dragged B's aggregate down were mainly `qwen3.8-max` (`0.740 → 0.680`, `-0.060`) and `gpt-5.6-terra` (`0.620` in `4b-full` → `0.513` in C, `-0.107`).

### B. Comparing Run C (`101k × 2`, uniform) to old `4b-full` (`186k × 1`, `match_weight`) is apples-to-oranges

- Section 17 concluded *"C only ties our old 4B (`0.5953` vs `0.5972`), so the gain may be mostly step count rather than better data; don't spend 28 h on a 14B."*
- On calibrated NLL, **`4b-full` (`1.0466`) beats `C` (`1.0774`) by `-0.0307` (`95% CI: -0.0510 to -0.0109`, `99.9%` win rate)**. Repeating `101k` rows twice is not equivalent to `186k` unique rows once (C's epoch-2 Stage-1 loss plunged `1.21 → 0.76` from memorization), and `4b-full` also had `match_weight` matching `train.csv` style. **Unique passage volume (`186k` vs `101k`) clearly matters**, and Step 3 starved A, B, C, and D at `101k`.

### C. Judging Step 4 by adding a starved 101k 4B model to V18 (`step3_blend.py`) is a category error

- V18 already contains `Qwen3-14B` (`calNLL 0.992`), `Q8` (`Qwen3-Embedding-8B`, `0.954`, trained on `196k × 2 = 392k` presentations), `WeMM4` (`1.015`), and `ModernBERT-large` (`1.107`).
- Even `4b-full` (`calNLL 1.047`) gets **`0.000` weight** in V18. A `101k × 1` `Qwen3-Embedding-4B` (`calNLL 1.069`) adding nothing on top of a `196k × 2` `Qwen3-Embedding-8B` (`0.954`) says nothing about whether **replacing V18's old `14B`** with a 200k+ clean/2-epoch `14B` (or a non-Qwen3 backbone) improves V18.

---

## 3. Evaluation & Statistical Methodology Mistakes

### A. Reading raw uncalibrated log-loss instead of temperature-calibrated NLL inverted Step 3's conclusions

- **Where:** [step3_compare.py](../name_that_llm/modeling/step3_compare.py#L70), [2026-12-02-top10-zero-budget-plan.md](2026-12-02-top10-zero-budget-plan.md#L675-L681)
- Section 17 wrote *"Log-loss gets worse from A to C (1.158 to 1.212): the second pass makes the model more sure, not more often right"* and dismissed both `C - B` and `D - B` as within luck on noisy discrete BA.
- Per-fold temperature calibration (which V18 always applies) and paired prompt-bootstrap on `calNLL` flip that verdict:

| Comparison | BA Δ (95% CI) | Raw NLL Δ | **Calibrated NLL Δ (95% CI)** | Cal-NLL win rate | Folds won (BA) |
|---|---|---|---|---|---|
| `B − A` (new data, uniform vs v12 `mw`) | `+0.0093` (`-0.0059, +0.0245`) | `+0.0047` | `+0.0014` (`-0.0275, +0.0239`) | `42.2%` | `3W / 2T / 0L` |
| **`C − B` (2nd Stage-1 epoch)** | `+0.0078` (`-0.0066, +0.0226`) | `+0.0484` | **`-0.0254` (`-0.0427, -0.0078`)** | **`99.8%`** | **`4/5`** (`+0.011` to `+0.017`) |
| **`D − B` (`Emb-4B` 36L vs `Base-4B` 24L)** | `+0.0100` (`-0.0074, +0.0267`) | `-0.0049` | **`-0.0342` (`-0.0602, -0.0090`)** | **`99.6%`** | **`4/5`** (`+0.007` to `+0.024`) |
| `D − C` (`Emb-4B` 1ep vs `Base-4B` 2ep) | `+0.0022` | `-0.0533` | `-0.0089` (`-0.0379, +0.0205`) | `72.2%` | — |
| `C − 4b-full` (`101k×2` vs `186k×1`) | `-0.0018` (`-0.0185, +0.0137`) | `+0.0719` | **`+0.0307` (`+0.0109, +0.0510`)** | `0.1%` | — |

- **What the data actually proved:**
  1. **2nd Stage-1 epoch (`C − B`) is real (`-0.0254` calNLL, `p = 0.002`)** — raw NLL went up only because optimal `T` increased `1.47 → 1.77`.
  2. **`Qwen3-Embedding-4B` (`D − B`) is a large win (`-0.0342` calNLL, `p = 0.004`)** — in 1 epoch on 101k rows, even with the step-1200 warmup explosion and missing layers 2–6, it beat 2-epoch `C` on both BA (`0.5975` vs `0.5953`) and calibrated NLL (`1.0685` vs `1.0774`), and tied 186k `4b-full` in BA (`0.5975` vs `0.5972`).
  3. **Unique volume (`186k` vs `101k`) is also large (`-0.0307` calNLL)** — which is why capping Step 3 at `101k` kept `C` and `D` below `4b-full`.

### B. Step 2's `luck` metric measured prompt-sampling SE, not training-seed variance

- **Where:** [stage2_tests.py](../name_that_llm/modeling/stage2_tests.py#L76-L78)
- `d = [ba(seed0, boot_i) - ba(seed100, boot_i)]`; `luck = d.std() / sqrt(2)` measures the **evaluation prompt-bootstrap SE of the fixed pair**, not run-to-run training seed variance (`seed 0` and `seed 100` agreed on `89.85%` of passages and differed by only `0.0015` BA).

### C. Step 0 and Step 3 blend checks froze V18's existing weights and tuned on discrete BA

- **Where:** [honest_readers.py](../name_that_llm/modeling/honest_readers.py#L145-L160), [step3_blend.py](../name_that_llm/modeling/step3_blend.py#L67-L82)
- V18's hardcoded weights (`0.7361` plain BA) sit `+0.0041` higher on `train.csv` OOF than nested NLL-refit V18 (`0.7320` plain BA, virtually identical base NLL `0.8438` vs `0.8440`), and freezing `q14 = 0.3275` / `q8 = 0.4203` prevents a new member from displacing a correlated member. Nested NLL-refit gave `q14v5` weight **`0.216`** (`baseNLL -0.0060`, pre-GLM BA `+0.0030`) whereas fixed-V18 BA grid search pinned it at `w = 0.03`. *(After the GLM step, `+ q14v5` on nested NLL-refit was still `+0.0000` `[-0.0059, +0.0056]`, so Step 0's decision not to pay for a 2nd 14B still holds.)*

### D. Step 1 (Replay Check) passed what it tested, but left two items from sections 8 and 12 unresolved

- Step 1 cleanly ruled out an inference bug in `14B` (`120/120`, EOS `<|im_end|>`) and `ModernBERT` (`120/120`).
- **Still unchecked:**
  1. `SVM + Open Pool` was `SKIPPED` because Kaggle serves Open Pool v18 (`245,586` rows) while local was v12 (`211,369`), so V18's live submission retrains its SVM on v18 with unmeasured OOF effect.
  2. V18's **9-hour runtime margin** on a 4,000-row hidden test (flagged open in sections 8 and 12) was never recorded, and `replay_report.json` / the Kaggle replay log were not saved to `reports/` or `data/interim/`.

---

## 4. What to Fix Before Spending Week 2's 30 GPU Hours

1. **Do not cancel Step 4 based on section 17's reading of Step 3.** Step 3 gave strong (`p < 0.005`) evidence that **unique pool size (`~200k+`)**, **2 Stage-1 passes (`-0.0254` calNLL)**, and **36L embedding backbones (`-0.0342` calNLL)** all work.
2. **Build a proper full-size clean pool (`~200k–250k` rows):** include all `12,968` unused rows in `data/external/mb2k/passages.csv`, all `14,202` `newauth_cg` Claude rows, and `kimi_reasoning`; filter out `flag_kb_proxy_after_ruling` and off-style `kilupy` Claude passages instead of diluting new Claude data under a `5,744` cap.
3. **Fix the four bugs before any rerun:**
   - `lora_ddp.py`: scale `2c` pull-back by `lr_t` (`lr_t * wd`), do not advance `sched.step()` when `GradScaler` skips `opt.step()`, and if re-testing `2b`, match CHEN Han (`epochs=2`, `4` prompts/step, `label_smoothing=0.05`, `head_dropout=0.1`, keep the centered head).
   - `stage2_tests.py`: remove the 2nd `StandardScaler()` after `PCA(512)` (or use L2-normalized RBF-SVC / unwhitened LR) and test `2g` on stronger Stage-1 features (`14B` / `Run D`).
   - `kaggle_lora_train.py` / `lora.py` for any 36L embedding run: include early layers (`[3, 6, 9, 12, 18, 24, 30, 36]`), add `F.normalize` on layer 36 + `label_smoothing=0.05`, and use gradient accumulation (`bs=32–64`) or `lr_head=5e-4` to prevent the step-1200 warmup spike.
   - `step3_compare.py` / `stage2_tests.py`: always evaluate **per-fold temperature-calibrated NLL** (with paired prompt-bootstrap CI) alongside BA, and evaluate Step 4 candidates by **replacing** their counterpart in V18 (with nested NLL re-weighting), not by bolting a 4B onto frozen V18.
