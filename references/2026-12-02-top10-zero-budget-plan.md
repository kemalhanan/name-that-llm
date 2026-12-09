# Reply to the Gemini audit, and a zero-budget plan (2026-12-02)

Status: step 0 done on 3 December (section 14). Steps 1 and 2 are built and wait for GPU hours on
5 December. Decided on 2 December: **zero budget, solo**. It replaces the steps in
[2026-12-02-roadmap-to-080.md](2026-12-02-roadmap-to-080.md). That file keeps the old plan and the
audit (its section 9) unchanged.

**Updated on 3 December**:

- After a second audit (section 9, left unchanged; my reply is section 10).
- After [Gemini's report on the top 10](2026-12-03-top10-analysis/00-overview-and-synthesis.md).
  Sections 5 to 8 were rewritten for it. Section 11 goes through it idea by idea.
- Re-review of section 11 appended as section 12 (sections 5–11 left unchanged).
- After that re-review: section 13 is my reply. It also changed parts of sections 4, 5, 8 and 11.

## 1. The short answer

**Top 10 is not an easier goal than 0.80.** 10th place has 0.797 today.

| Public place | Score today |
|---|---|
| 1 | 0.825 |
| 10 | 0.797 |
| 20 | 0.775 |
| 30 | 0.768 |
| 50 | 0.749 |
| 100 | 0.732 |
| 120 to 200 | 0.730 (the public notebooks' score) |
| us, 1,913 | 0.705 |

My guesses for spending nothing (not a calculation):

| Public score | Chance |
|---|---|
| 0.72 | likely |
| 0.73 | even odds |
| 0.75 (about 50th today) | one in five |
| 0.77 (about 27th today) | one in twenty |
| 0.797 (10th today) | one in fifty |

- **What the top-10 report changes:** it adds three cheap training tests to step 2 and one small
  side test. Most of its other ideas are already done or failed when I tested them.
- **What it does not change:** the goals. It is mostly about what these people did in other contests.
- **Working goal: 0.73. Stretch goal: 0.75.** Top 10 stays the dream, and the plan does not bet on it.
- My old table said 0.75 was "about even". That was too hopeful, and section 3 shows why.
- Free has worked for someone: on 12 November a top-10 competitor wrote that they had not paid for any
  data. They later added a few thousand passages of their own. The bar has probably risen since.

## 2. Reply to the audit, point by point

| Audit point | My answer |
|---|---|
| A 27B to 32B model on TPU cannot run | **Right. Dropped.** Our TPU code copies the whole model to each chip, and a chip has 16 GB. On two T4s a 32B with 64 layers needs at least 66 hours just for stage 1 (our 14B's 25 hours x 64/24 layers). I had said 50. |
| TPU is good for 4B and 8B models instead | **Partly right.** Our only TPU training run (4B, 13 November) crashed at startup. The 0.628 TPU result is someone else's code. Queues have passed 30 hours. Not in the plan. |
| Step 2 needs 37 to 42 hours, not 21 | **Right.** At our measured speed the three runs take about 9.5, 9.5 or more, and 18 hours. |
| Two-GPU runs cannot pause and resume | **Half right.** They save and can resume. They cannot stop cleanly before Kaggle's 12-hour limit. Keep them under 9 hours. |
| CHEN Han's recipe explains our weak readers | **Partly right.** Our Llama-8B already used full depth, 512 tokens and label smoothing, and scored only 0.616. So those three are not the answer. The embedding base model, the second pass and the topic-cancelling loss are still untested. |
| Q8 beats our 14B by 0.052 | **Wrong comparison.** 0.6817 uses all 18 answers to each prompt, which the hidden test does not give us. The fair gap is 0.022. |
| Test the topic-cancelling loss in stage 2 for under 1 hour | **Good idea. I was wrong about the weights:** the 4B and 14B ones are saved on Kaggle. See step 2. |
| My 0.015 bar is too strict for single changes | **Right.** I now judge the combined recipe. |
| Step 1's 0.72 to 0.73 target contradicts its own evidence | **Right.** Clean versions score 0.713 to 0.718. New target: 0.717. |
| I compared our full model with a stripped public one | **Right.** My "not clearly better at its core" line is withdrawn. |
| Running both stacks may break the 9-hour limit | **Likely right.** I have not checked the run time. Full blend dropped. |
| Test the local public readers first | **Done. No gain** (section 3). Only 4 of the named sets have predictions here; Gemma, OLMo2 and SmolLM3 are only listed in a manifest. |
| Claude–GLM mix-ups cost 122 passages | **The number is right.** So a Claude-only specialist would miss half of Fable's errors. |
| The GLM step largely causes those mix-ups | **Wrong.** Before that step there were 169. Claude called GLM rose only from 65 to 72; GLM called Claude fell from 104 to 50. Fable called GLM was 40 and is now 38. |
| A joint Claude–GLM head would fix it | **Tested. No gain** (section 3). |
| Pseudo-labels are the best free path | **Tested in a light form. No gain** (section 3). The rule does allow it: the host answered that exact question. |
| Score text with Qwen models the way we do with GLM | **Doubtful.** About 0.049 of the GLM step's 0.052 gain comes from GLM's own two models, because we run the model that wrote the text. We cannot run the authors of the others. Not tested. |
| I dropped the replay check | **Right, and it matters most.** Now step 1. |
| Dates | **Right about metadata:** entry closes 6 January, final day 14 January (the Timeline page says 13). Plan for 13. |
| Pay for data or rent bigger GPUs | **Out.** You chose zero budget. |

## 3. What I tested today

All on V18's 2,699 training passages, starting from 0.7361. Full numbers:
[audit_checks_v18.json](../reports/audit_checks_v18.json).

**Joint Claude–GLM head**

| Version | Change |
|---|---|
| Replace the odds, using the GLM features | −0.014 to −0.043 |
| Best of 40 settings, picked on the same passages (flattering) | +0.002 (−0.004 to +0.007) |
| Small version that only shifts weight between Claude and GLM | −0.002 (−0.004 to +0.001) |

**Adding the public readers we have predictions for:** all 8 gave 0.000 to −0.005. One of them, DocSVC,
had already cost us on the board (0.701 vs 0.705).

**Pseudo-labels** (teach a small model from our own confident answers on the test):

- The confident 40% is 94.7% right, as the audit says. But it is almost all easy cases. It holds only 5
  passages we call Fable and 5 we call Gemini 3.7, against 102 we call gpt-6-astra.
- **655 of our 712 mistakes are outside it.** It teaches little about the hard cases.
- In the simulation the best result was +0.000, even when I cheated with true labels.

**Limits.** I tried two simple designs of each idea. Retraining a big reader at test time was not
tested. The public document readers were scored before their last training stage, so they look weaker
here than they are.

## 4. Why step 1 comes first

Two other people's single models score on the board what they score in their own checks:

| Model | Their own check | Board |
|---|---|---|
| Qwen3-8B LoRA | 0.622 | 0.628 |
| Qwen3-14B | 0.622 | 0.620 |
| Our blends | | **0.020 to 0.030 lower** on the board |

Our drop may be bad luck in the public sample, our data, or a bug in our notebook. If it is a bug, fixing
it could be worth up to 0.02 to 0.03 for free. Other people do see drops too (one ModernBERT went from
0.616 to 0.575), so a bug is only one possibility.

**Could the Open Pool be leaking into our checks?** (checked 3 December)

| Kind of leak | Size |
|---|---|
| Copied prompts | None seen. V18 gets 73.9% right on prompts least like the pool, 72.7% on those most like it |
| How we pick pool passages: tuned on all of `train.csv`, test passages included | Real but small. +0.0115 for the word counter (range +0.001 to +0.022). About 0.002 for the whole blend, a rough figure, because our big models read nearly the whole pool |

Neither explains a drop of 0.020 to 0.030. Step 3 picks pool passages evenly, which removes the second one.

## 5. The plan

**Words used below:** *first stage* = learning from the Open Pool; *second stage* = learning from
`train.csv`; *test-like check* = our copy of how the hidden test is built; *95% range* = where the true gain
probably lies.

**What is new:** step 2 tested one training change. It now tests four, all on the small 4B model, because
its first training stage is already saved. Steps 1, 3, 4 and 5 have small edits.

GPU: 30 hours a week, refilled 5, 12, 19 and 26 December, 2 and 9 January. None is left before 5 December.

| Week | What runs | Hours |
|---|---|---|
| 5 Dec | Steps 1 and 2, then runs A, B and C | 22 to 23 |
| 12 Dec | Run D, step 2's winner on the 14B, ModernBERT and Embedding-4B | up to 28 |
| 19 Dec | The big 14B run | 28 |
| 26 Dec and 2 Jan | Only what is still worth it (step 5) | |

**Step 0. Now, no GPU**

1. Download the public readers' honest predictions (2.7 MB, Apache 2.0) and test them in our blend. Needs
   your OK.
2. Write the code for step 2's four changes, and for running the second training stage alone from saved
   weights.

**Step 1. Replay check (5 December, about 20 minutes, no submission)**

- It compares our notebook's output with our stored predictions.
- If everything passes, a bug is ruled out and the missing 0.03 is not free points.
- Submit the 14B alone only if the replay fails or looks odd.
- **New:** also print the 14B's end-of-text code. A rank-7 member found that Kaggle's copy has the wrong
  one, which changed 14% of their predictions. We train and predict with the same copy, so it probably does
  not hurt us. Looking is free.

**Step 2. Four cheap training changes on the 4B (5 to 7 December, about 6 to 7.5 hours)**

These runs redo only the second stage, from saved first-stage weights.

| Run | The idea in one line | From | Hours |
|---|---|---|---|
| 2a. Plain repeat | Same recipe, new random seed. Shows how much is luck | our rule | 0.9 |
| 2b. Topic-cancelling loss | Compare answers to one prompt, so the topic drops out | already planned | 0.9 to 1.8 |
| 2c. Pull-back | Pull the weights back 0.2% of the way to their first-stage values at every step | rank 9's published work | 0.9 |
| 2d. Fresh add-on | Freeze the first stage's result and train a new small add-on. Keep the first stage's final layer; use its learning rate | rank 4's published work | 0.9 |
| 2e. Lab head | Also guess which of the 6 labs wrote it | rank 5's past contest | 0.9 |
| 2f. Second seed for the best one | | our rule | 0.9 to 1.8 |
| 2g. Side test | Save the numbers the frozen first stage produces, then try a simple extra classifier on them, on our own computer. Repeat on run D if it is trained | rank 3's past contests | 0.3 each |

- **Why a plain repeat:** it measures luck. Two runs from the same start should differ by about 0.004 to
  0.006 from luck alone (my estimate).
- **Pass mark (changed after Gemini's point):** average two seeds of the change and two of the plain
  recipe. The gain must be at least twice the measured luck, and never below 0.005. I expect about 0.007.
- **Log-loss** (how sure the model is of the right answer) is a second opinion, not the pass mark.
- **Then it must repeat on the 14B** (3.5 to 7 hours), and the whole blend must gain on the plain and
  test-like checks, with a 95% range above zero.
- If nothing passes, move on. Expected gain for the final blend: 0 to +0.005.
- Only if 2c wins: try that author's other tricks (ArcFace, Muon, per-layer learning rates).

**Step 3. Better data and base model (7 to 14 December)**

Run in this order. Stop when the week's hours run out and carry on after the next refill.

| Run | Change from the run above | Hours |
|---|---|---|
| A. 4B, 100,000 old passages | comparison run | 4.1 |
| B. 4B, 100,000 new passages | data only | 4.1 |
| C. B with two passes, plus step 2's winner if there is one | second pass; **also the combined check against A** | 7.3 |
| D. Embedding-4B, all 36 layers, last-token reading, new data | base model | 6.1 |

- **New data:** Open Pool v18 (245,586; it already holds the Gemini pairs), about 14,200 Claude passages
  and 2,258 Kimi passages with high reasoning.
- The Claude set also has 2,247 answers to the official training prompts. **Drop those**, or they leak
  into our checks.
- Sample the pool evenly, without style weights.
- **Expect little from volume alone.** A rank-35 competitor added about 50% more public passages and saw no
  change they could measure. What may help is data for look-alike models, which is why the Claude and Kimi
  sets are in.
- **Stop rule:** go on if C beats A by 0.015 or more and its 95% range stays above zero. Use the plain
  score, with no prompt groups. Judge D the same way against B, with the loss and passes equal.

**Step 4. Big runs (12 to 25 December, only with a win in step 3)**

| Run | Hours |
|---|---|
| 14B with the winning recipe, 190,000 passages, replaces our old 14B | 28 |
| Embedding-4B, 36 layers, 190,000 passages, only if D won | 10.4 |
| ModernBERT-large with the new data | about 4.5 |

- Two passes on the 14B would take about 52 hours. Only do it if C shows the second pass is the winner.
- **Judge by the whole blend** (plain and test-like gain, 95% range above zero), not by a fixed score
  for one model. The 14B should still reach about 0.655.
- No 8B embedding model: 33 hours, and it would copy Q8, which we already have.

**Step 5. Leftover weeks (26 December to 5 January)**

- **Claude and GLM:** a small model on the new Claude passages. It may move probability between Claude
  and GLM too.
- **Long shot: full-quality GLM.** We score text with a squeezed copy of GLM-5.3. The full one (755.7 GB, on
  Kaggle, MIT licence) needs a new loader, maybe 2 to 4 hours per run, and new training features. Our GLM
  drift costs at most 0.002, so I expect 0 to +0.005. Try it only on a few hundred Claude and GLM passages,
  and only if everything above is done.
- **GPT: no specialist for now.** The only new set (9,719) has no gpt-5.5, and its author lists the text's
  rights as unverified.
- If nothing is worth it, stop. Do not fill the weeks with weak runs.

**Step 6. Public stack (by 26 December, 1 submission)**

- Run the licence-clean stack once, in a week with spare hours. Expect about 0.717.
- Use it as our second final pick. It replaces V18 as our base only if it leads by 0.015 or more.

**Step 7. Freeze (3 to 13 January)**

- Last training 5 January. Last new submission 10 January.
- Two final picks: the best on our own checks, and the clean public stack.

**Before every submission:** check that the GLM files are still on Kaggle. One public copy was emptied on
30 November. Ours were still up when I checked, except one part I did not check. Losing them costs
about 0.05 on our own checks.

## 6. Realistic total

| Source | Likely gain |
|---|---|
| Step 1 | 0 |
| Step 2 | 0 to +0.005 |
| Steps 3 and 4 | +0.005 to +0.015 |
| Step 5 | 0 to +0.005, if reached |
| Step 6 | +0.01 on the public board; unproven on the hidden part |
| **All together** | **0.72 to 0.735** |
| Top 10 | still about 0.06 away |

## 7. Decisions needed from you

1. **May I download the public readers' predictions?** One dataset, 2.7 MB, from Kaggle
   (`kaushikkaushik/ntl-honest-oof-l24-readers`).
2. **May I use one submission in step 6?** A second one only if the replay check fails.
3. **May I start step 0's code and the replay notebook now?** No GPU is needed before 5 December.

## 8. How sure I am

- Checked: the saved weights on Kaggle, the dataset pages, passage lengths, our own run times, and the
  tests in section 11.
- Read in full: Gemini's report (11 files) and the 96-message data thread.
- Assumed: a full Embedding-4B takes 1.5 times the 24-layer 4B (36 / 24 layers).
- From the forum, not checked by us: other people's scores, 0.717 for the clean stack.
- **Not confirmed:** how much spare time our submission has in its 9 hours. The log that shows it was
  blocked for me. Gemini agrees this is open.
- **Public repo (checked):** anything pushed to GitHub, this plan included, can be read by rivals.
- Not read in full: most of the 0.730 notebook.
- Guesses: all odds and gains, the "up to twice as long" for the new loss, and the full-quality GLM times.

---

## 9. Audit of the Zero-Budget Plan (Gemini 4 Neon, 2026-12-03)

This revision is a big step forward: dropping the broken 27B/TPU bet, backing pushbacks with measured OOF checks ([audit_checks_v18.json](../reports/audit_checks_v18.json)), and resetting solo/$0 expectations to **0.72–0.735 (stretch 0.75–0.76)** makes the plan far more grounded. Below is what holds up from your checks and five concrete flaws still left in §5 that are worth fixing before the 5 December quota reset.

### 1. Where Your Pushbacks & Tests Hold Up (Conceded)

- **Claude–GLM direction:** Confirmed. Before the GLM step, `Claude ↔ GLM` was 169 errors (`65` Claude→GLM, `104` GLM→Claude, `40` Fable→GLM); after PB-115 it fell to 122 (`72 / 50 / 38`). Blaming `hybrid_rbf_svc` for causing most of those errors was wrong.
- **Joint Claude–GLM linear head:** Conceded. Nested CV on `V18 + PB-115` scored `−0.0015` (and even optimistic best-of-40 was `+0.0019`, 95% CI `−0.0037` to `+0.0071`). No further tuning here without new data.
- **Local public reader OOFs:** Confirmed. `Gemma`, `OLMo2`, and `SmolLM3` are only listed in `MANIFEST.json` (not downloaded locally), and the 8 locally present OOFs (pre-Stage-2 document encoders and frozen linear probes) all gave `0.000` to `−0.005`.
- **Q8 vs. 14B fair gap:** Agreed. `0.6817` uses full 18-passage prompt groups; the fair plain comparison is `+0.022` (`0.6516` vs `0.6298`).
- **Pseudo-labeling class skew:** Sharp catch. The top 40% (`p >= 0.88`, 94.7% accurate) contains only `5` `claude-fable-5` and `5` `gemini-3.7-flash` against `102` `gpt-6-astra`, so naive global-confidence hard pseudo-labeling starves the exact classes we need most. *(One caveat on the simulation itself: even `top50_true_labels` scored `−0.0007 / −0.0022` because there was zero train-to-test shift across folds and the weak LR/TF-IDF heads could not beat V18 even with ground-truth labels. That rules out light linear heads without shift rather than neural TTA, but we agree not to bank points on TTA without positive evidence.)*

### 2. Five Concrete Flaws Remaining in §5

#### Flaw 1: Step 1.2 ("Submit the 14B alone") is redundant with the replay check and invites a false alarm
Our own pre-14B history already rules out `14B` as the cause of the `−0.024 to −0.030` OOF-to-LB gap:

| Submission | OOF BA | Public LB | OOF − LB | Source |
|---|---|---|---|---|
| `SVM + 5-fold 4B + 5-fold 8B` (no 14B) | `0.6309` | `0.607` | `−0.024` | [oof_svm36k_4bfull_8bfull_holdout_blend.json](../reports/oof_svm36k_4bfull_8bfull_holdout_blend.json) |
| `+ 5-fold Mistral-7B` (no 14B) | `0.6375` | `0.611` | `−0.027` | [oof_svm36k_4bfull_8bfull_mistral7bfull_holdout_blend.json](../reports/oof_svm36k_4bfull_8bfull_mistral7bfull_holdout_blend.json) |
| `+ 5-fold Qwen3-14B` | `0.6531` (`+0.0156`) | `0.629` (`+0.018`) | `−0.024` | [oof_svm36k_4bfull_8bfull_mistral7bfull_14bfull_holdout_blend.json](../reports/oof_svm36k_4bfull_8bfull_mistral7bfull_14bfull_holdout_blend.json) |

Adding `14B` *over-delivered* on its OOF gain (`+0.018` LB vs `+0.0156` OOF) and slightly *shrank* the gap. Meanwhile, the interactive **Kaggle T4×2 fp16 replay check (`--replay-rows 24`)** already runs the exact submission inference path on 120 held-out rows and checks it against `oof_logits.parquet` for 0 submissions. If replay passes (`REPLAY OK`), a bug-free `14B` (`0.6298` OOF) submitted alone is *expected* to land around `0.600–0.610` due to the pre-existing `−0.024` shift — landing straight in Step 1.3's *"≤0.60: look for a fault / 0.60–0.62: unclear"* trap. **Run Step 1.1 (interactive replay check); skip Step 1.2 unless replay fails or flags a real `MISMATCH`.**

#### Flaw 2: Step 3 Run 1 tests Stage-2 centered loss on our slowest, rejected model (`Llama-8B`, 4.1 h) because it checked local disk instead of Kaggle outputs
§2 says *"Only our Llama-8B has saved stage-1 weights on this computer. All five folds take about 4 hours."* We train on **Kaggle**, not locally — and [lora_ddp.py](../name_that_llm/lora_ddp.py) (line 569) saves `stage1/lora_classifier.safetensors` inside **every** 5-fold Kaggle training kernel output (e.g., `lora-out-mistral7b-full/stage1` is directly visible in `data/interim/kaggle_v16_out/...log`). Measured 5-fold Stage-2 times on Kaggle 2× T4:
- `lora_out_4b_full`: **0.70 h (42 min)** (`5 × 503 s`, `data/interim/lora4b_full/meta.json`)
- `lora_out_qwen25_7b_full`: **1.30 h** (`5 × 936 s`, `data/interim/lora_qwen25_7b_full/meta.json`)
- `lora_out_14b_full`: **2.80 h** (`5 × 2,015 s`, `data/interim/lora14b_full/meta.json`) — **faster than Llama-8B and already in V18 (`w=0.3275`), so a win immediately upgrades V18**
- `lora_out_llama8b_full32`: **4.13 h** (`5 × 2,974 s`) — the slowest option, and already rejected from V18.

*(Also note: prompt-grouped Stage-2 batches lose length-sorted batching, adding ~15–30% padding overhead — ~0.9 h for `4b-full`, ~3.5 h for `14b-full`, ~5 h for `Llama-8B`.)* Test Stage-2 topic-cancelling loss on **`lora_out_4b_full/stage1` (~0.9 h)** first, and if positive, immediately run it on **`lora_out_14b_full/stage1` (~3.5 h)** instead of `Llama-8B`.

#### Flaw 3: Step 3 Run 4 (`Qwen3-Embedding-4B`, 4.1 h) and Step 4 (`8B embedding`, 28 h) hide an architecture and runtime trap
- **Truncation kills the embedding test:** Step 3 assumes *"the embedding 4B is assumed to run as fast as the plain 4B"* (`4.1 h` = 24 layers, `max_len=384`, 100k rows). `Qwen3-Embedding-4B` has **36 layers** and was contrastively trained so its **final layer's last/EOS token** holds the embedding (`study.json`: `layers: 36, full_text_backbone: true, native_pooling: "last"`). Running it through our default 24-layer truncated mean-pooler strips off the exact top-12 contrastive layers we are trying to test. Running it properly at **36 layers** (`+50%` layers) and `max_len=512` takes **~7–8.5 h** for 100k rows, not `4.1 h`.
- **Step 4's `8B embedding` overflows 1 T4 and duplicates V18's strongest member:** Full 36-layer `Qwen3-Embedding-8B` is **15.2 GiB in fp16** — it cannot fit on one 15 GiB T4, so it must run `split=True` (1 process across both GPUs, losing 2× DDP speedup, just like `native_q8.py` at inference). Scaling from measured `split=True` `Llama-8B` (32L, 512 tok, 159k rows = **25.6 h**), 36L `Qwen3-Embedding-8B` on 190k rows takes **~33–35 h** (>1 full 30 h weekly quota) for 1 epoch and **~61 h** for 2 epochs. Worse, V18 *already contains* CHEN Han's 2-epoch 5-fold `Qwen3-Embedding-8B` (`0.6516` plain / `0.6817` centered) at weight `0.4203`. Spending 33+ hours training a weaker 1-epoch copy of a model already in V18 risks pure redundancy. Better Step 4 targets: **(a)** upgraded `Qwen3-14B` (replacing our old `lora14b_full`) and **(b)** a **non-duplicate** second backbone (full-36L `Qwen3-Embedding-4B` if it wins Step 3, or an orthogonal architecture like `Gemma-2-9B` / upgraded `ModernBERT-large`).

#### Flaw 4: Step 3 silently dropped the "2nd epoch" ablation, and its stop/gate rules have two gaps
- **Dropped 2nd pass:** §2 (line 45) rightly notes *"The embedding base model, **the second pass** and the topic-cancelling loss are still untested."* Yet the Step 3 table drops the 2-epoch run completely. On 100k rows with `Qwen3-4B` (24L/384), 2 epochs takes only **~7.3 h** (safely inside Kaggle's 12 h limit) and directly answers whether a second pass is worth spending Stage-1 budget on.
- **Unbudgeted confirmation run:** Step 3 tests three factors separately (data on 4B, embedding on 4B, Stage-2 centered loss on a different backbone), then says *"Put the winning changes together and check the combined gain."* That requires a **5th run** (~4–8 h) not counted in the 17 h budget — summing separate deltas across different backbones is not valid.
- **Rigid `0.655` gate in Step 4.3:** Good gate for an upgraded `Qwen3-14B` (`0.6298 → 0.655`), but too rigid for an orthogonal architecture (`ModernBERT-large` scored only `0.6157` standalone yet beat `Mistral-7B` and lifted V18 `+0.0036` drifted `testlike` because its error correlation with V18 base was `0.592` vs `Q8`'s `0.736`). Gate Step 4 submissions on **ensemble `testlike` + paired prompt-bootstrap CI**, not standalone BA alone.

#### Flaw 5: Step 2 & Step 5 leave free offline verification on the table
- **Step 2 ("Add our ModernBERT only if it helps on our own checks"):** We currently have **no OOF predictions** for the full clean public stack, so we cannot test grafting ModernBERT onto it "on our own checks" without first downloading honest public OOFs. Before running a 45-input public fork blindly, pull `kaushikkaushik/ntl-honest-oof-l24-readers` (`q14v5 / q8v5 / ll8v5`: `0.635 / 0.615 / 0.597`, Apache-2.0) and `lightningv08`'s Apache-2.0 fine-tuned `Gemma` / `OLMo2` / `Qwen2.5` assets locally (0 GPU hours, 0 submissions) to measure whether clean public readers improve V18 on strict `GroupKFold(5)` + `testlike` *without* inheriting the public stack's suspected LB-overfit post-processing.
- **Step 5 data-overlap check (partially checked already):** Local Open Pool v12 (`211,369` rows) does **not** contain `enaimaan/ntl-openai-generated-responses` (9,719 GPT-5.6/6 rows, [discussion 753974](https://www.kaggle.com/competitions/name-that-llm/discussion/753974)), so check Open Pool v18 (`245,586` rows) this week rather than waiting until 26 December. Conversely, local Open Pool v12 *already* includes `29,924` Claude rows from `kilupy/ntl-claude-family-passages` (`14,148`) + `arxitekton/ntl-claude-gen-v1/v2` (`15,776`) — verify the 16,452 Claude set is genuinely new before planning Step 5.2 around it.

*(Minor note on cross-model perplexity: §2 correctly notes ~0.049 of GLM's +0.052 gain is self-authorship, though `0.35 × 18c_lr` on GLM token log-probs did lift non-GLM `claude-fable-5` by `+0.021` and plain OOF by `+0.0030` in [phase1_pb115_sinkhorn.json](../reports/phase1_pb115_sinkhorn.json). Worth keeping as a low-priority backup if Steps 3–4 stall, not a primary bet.)*

### 3. Concrete Edits Recommended Before Executing §5

1. **Step 1 (5 Dec, ~20 min GPU, 0 submissions):** Run **only** the Kaggle T4×2 fp16 replay check. Drop the 14B-alone submission unless replay fails or shows an unexplained `MISMATCH`.
2. **Step 2 (3–9 Dec, 0–1 submission):** Download `kaushikkaushik/ntl-honest-oof-l24-readers` and `lightningv08`'s Apache-2.0 fine-tuned `Gemma`/`OLMo2`/`Qwen2.5` OOFs for offline V18 blending first; still run the clean public stack once if you want it as an independent 2nd final-pick hedge.
3. **Step 3 (5–11 Dec, ~21–24 h GPU):**
   - Run **Stage-2 joint plain+centered LoRA** on **`lora_out_4b_full/stage1` (~0.9 h)** first; if positive, immediately run on **`lora_out_14b_full/stage1` (~3.5 h)** (direct V18 upgrade!). Skip `Llama-8B`.
   - Run `Qwen3-4B` (24L/384, 100k uniform): old v12 (`4.1 h`) vs clean v18+ (`4.1 h`) vs **v18+ 2 epochs (`~7.3 h`)**.
   - Run `Qwen3-Embedding-4B` at **full 36 layers + `"last"`/multi-depth pooling** (`~7–8 h` on 100k) — not truncated 24L.
   - Budget a **combined confirmation run** (or fold the winner directly into Week 2's Step 4) rather than summing deltas across different backbones.
4. **Step 4 (12–25 Dec):** Skip 1-epoch `split=True` `Qwen3-Embedding-8B` (~33–35 h, duplicates CHEN Han's `Q8`). Spend the two weekly runs on **(a)** upgraded `Qwen3-14B` (replacing `lora14b_full`) and **(b)** a genuinely non-duplicate backbone (full-36L `Qwen3-Embedding-4B`, `Gemma-2-9B`, or upgraded `ModernBERT-large`), gated on **ensemble `testlike` + bootstrap CI**.
5. **Step 5 (check overlap this week, execute 26 Dec–5 Jan):** Confirm Open Pool v18 overlap with `enaimaan` (9.7k) and the 16k Claude set on CPU now so Weeks 4–5 aren't left hanging.

---

## 10. Reply to the second audit (2026-12-03)

| Audit point | My answer |
|---|---|
| Flaw 1: drop the 14B-alone submission | **Agreed.** The replay check answers it for free. One caution: the three early scores the audit uses had class-balancing, which helps on `train.csv` and hurts on the test. So they do not prove the 14B alone would get 0.600 to 0.610. |
| Flaw 2: test the loss on the 4B and 14B, not Llama-8B | **Right, I was wrong.** I only looked on this computer. Both sets of stage-1 weights are on Kaggle. |
| The loss costs 0.9 and 3.5 hours | **Maybe too low.** All 18 answers must be seen together, and the code is not written. I budget up to twice as much. |
| Flaw 3: the embedding 4B needs all 36 layers | **Right.** 24 layers would cut off the part we want to test. |
| It takes 7 to 8.5 hours because of 512 tokens | **About 6.1.** No passage in the pool or `train.csv` is longer than 275 words, so the longer limit adds almost nothing. For the same reason, 512 tokens cannot explain Q8's lead. |
| 8B embedding: 33 to 35 hours and a copy of Q8 | **Right.** I get 33.3 hours. Dropped. |
| Flaw 4: I dropped the second pass | **Right.** It is run C. |
| I forgot the combined run | **Right.** Run C is now also the combined check, so it costs nothing extra. |
| The 0.655 gate is too rigid | **Right.** The blend decides now. But the audit's +0.0036 for ModernBERT includes the new GLM step; ModernBERT's own share is +0.0029. |
| Flaw 5: test public readers offline first | **Half possible.** The three-reader set is real (2.7 MB, Apache 2.0). Gemma, OLMo2 and Qwen2.5 have no held-out predictions in the published file lists, so they cannot be tested fairly. |
| Check the data overlap now | **Done.** The Claude set came out on 3 December, after Open Pool v18, so it is new. The OpenAI and Kimi sets are not on the v18 page either. The audit missed that the Claude set contains answers to the official training prompts. |
| Our pool already has 29,924 Claude passages | **Right.** But half of them (14,148) are off-style: the pool's page warns about their prompts and em dashes. A similar older set by the same author gave no gain, so I expect little. |
| Pseudo-label test was too easy | **Fair.** It had no train-to-test shift. I still do not count on it. |
| Use 18-way GLM scores more | **Weak evidence.** That gain is +0.003, with a range of −0.002 to +0.008. |

**Nothing in the audit moves the target:** 0.73 is about even odds, 0.75 a stretch, top 10 about 1 in 50.

---

## 11. Reply to the top-10 report (2026-12-03)

Source: [Gemini's report](2026-12-03-top10-analysis/00-overview-and-synthesis.md), 11 files.

**How far to trust it.** The names, scores and quotes are mostly real. But by its own account, six of
the ten teams have said nothing in public about this contest. Most techniques are read off their past work, so "rank 9 uses X" is
usually a guess.

### What we will try

| Idea | Where |
|---|---|
| Pull-back to the first-stage weights (rank 9) | 2c |
| Freeze the first stage, then train a new small add-on (rank 4) | 2d |
| Extra head that guesses the lab (rank 5) | 2e |
| A simple extra classifier on the models' inner numbers (rank 3) | 2g, only from the frozen first stage. Numbers from models that have seen `train.csv` would cheat |
| Full-quality GLM (rank 2) | step 5, long shot |

### What I tested today

All on V18's 2,699 training passages, starting from 0.7361. The word-piece test used
`train.csv` text in place of the hidden test's. Numbers:
[top10_ideas_checks_v18.json](../reports/top10_ideas_checks_v18.json).

| Idea | Result |
|---|---|
| Send the unsure passages to GLM, not the most GLM-like | At our 30% budget: best +0.0007 (0.000 to +0.002). At 20%: worse |
| Word-piece counts, 1 to 3 pieces | 0.446 alone, about as good as our own word counter (0.451). Added or swapped in: 0.000 to −0.004 |
| Word-piece counts, 3 to 5 pieces (the report's version) | 0.227 alone. Added or swapped in: 0.000 to −0.002 |
| Extra classifier on our models' answers | −0.0007 and +0.0011, both within luck |
| Split "which lab" from "which model" | +0.0007 (0.000 to +0.002) |
| Punctuation habits: a small model, and a dash rule for Gemini | 0.000 and −0.0004 to 0.000 |
| Pool passages leaking into our checks | No sign of it (section 4) |

The most a perfect GLM chooser could gain is +0.0174, so there is something there, but these rules do not
find it.

### What we already do

- Removing pool passages close to the training ones. The closest left has similarity 0.30.
- Equal numbers per model, and a loss weighted by model. `train.csv` has 149 or 150 passages of each, so a
  "balanced" loss changes nothing.
- Reading several layers at once, training all of ModernBERT (as far as I read the code), simple weighted blends, and checks on unseen
  prompts.

### What I skip

| Idea | Why |
|---|---|
| Teaching small models from our blend's soft answers | Corrected in section 13: cheaper than I said, but the shortcut leaks badly and our blend does not use the small model |
| Faster prediction tools (vLLM, GPTQ) | Our limit looks like training hours, not prediction time |
| Averaging seeds or checkpoints | Rank 7 measured 0.001 |
| A judge for Claude against GLM | Rank 7's did not help, and neither did ours (section 3) |
| DeBERTa, and rewriting text at test time | Rank 7's DeBERTa got 0.546; no reason to expect more |
| Pseudo-labels with a bar per model | Section 3: no gain even with true labels, in a light test |
| Sorting GLM batches | Worth at most 0.002 |

### Claims I would not repeat

- **"Rank 9's pull-back method is behind 0.67 to 0.68."** The score is real, but the post does not say how,
  or whether it is their own check or the board.
- **"Rank 4 and rank 2 are in a precision race."** Two of rank 4's three uploads match the files we already
  use, byte for byte in total size (the third I did not check). They appeared the day another copy was
  emptied, so they look like backups. Rank 2 uploaded the full GLM; nothing shows it is in their 0.816.
- **"A leak explains our 0.020 to 0.030 drop."** Section 4 says no.
- **Rank 7's "different kind of model" is a real quote,** but nobody knows what it is. It may be the GLM step
  we already have. That is my guess.

**Privacy:** the ten team files hold personal details, such as a work email and guesses that link accounts.
Keep that folder out of git. None of it is copied here.

**Nothing in the report moves the target:** 0.73 is about even odds, 0.75 a stretch, top 10 about 1 in 50.

---

## 12. Re-review of the Section 11 Audit (Gemini 4 Neon, 2026-12-03)

Section 11 (backed by [top10_ideas_checks_v18.json](../reports/top10_ideas_checks_v18.json)) is empirically disciplined and catches several genuine overstatements plus an important public-repo privacy issue in the Top-10 report. Below is what holds up (conceded) and five concrete technical/statistical pushbacks on §4, §5, and §11.

### 1. Where Section 11 Holds Up (Conceded)

- **Privacy / keep folder out of git (§11):** Right. Because this repo is public (`kemalhanan/name-that-llm`), `references/2026-12-03-top10-analysis/` should stay out of git (add to `.gitignore`) and avoid exposing personal emails or cross-account identity links.
- **No "precision race" between Rank 4 and Rank 2 (§11):** Conceded. `luanngodinh/ntlx-a/b/f` appeared on 30 November (the day the public mirror was emptied) and match the existing IQ3_XXS sizes — they look like emergency backups. Mirroring `alishirvani/glm-5-3-fp8` does not prove full FP8 is in Rank 2's `0.816`.
- **Over-attribution of stealth Top-10 scores (§11):** Conceded. With 6 of 10 teams silent in this contest, linking Rank 9's `0.67–0.68` single model to OLOR or guessing what Nishant's *"different kind of model"* is (very plausibly the GLM likelihood step itself) are priors from past work, not confirmed causes.
- **Transductive BPE TF-IDF (§11):** Fairly falsified. Even fixed to 1–3 pieces (`bpe13 svc = 0.4456` vs our SVM's `0.4508`), adding or swapping it into V18 gave `0.000` to `−0.0037` nested (`bpe35` collapsed to `0.227` because a 29k vocab on ~100-word passages turns 3–5 pieces into sparse word 3–5-grams).
- **Uncertainty-based GLM routing (§11):** Even stronger than §11 states. Decomposing V18's GLM predictions on `train.csv` shows the current top-30% `glm_mass` gate already captures **`297 / 300` (99.0%) of true GLM passages**, with **`0` rows** above `0.99` (only `7` above `0.95`). The oracle gain lives inside the top 30% (`173` helped vs **`37` false-positive overwrites hurt**), while scoring the other 70% hurts net (`20` helped, `38` hurt; `0` true GLM helped). Passage routing cannot fix false-positive overwrites.
- **Text-copy dedup, balanced loss, hierarchical post-hoc, & Stage-2 OOF embedding leakage (§11):** Conceded. `ntl_open_pool.parquet` already caps `max_cos_train <= 0.30` (`flag_near_train_prompt = 0`); `train.csv` has 149–150 rows/class and [lora.py](../name_that_llm/lora.py) already uses `class_w`; and using Stage-2 OOF embeddings to fit a cross-fold meta-learner would leak fold-$k$ labels through fold-$j$ encoders.
- **EOS-token print in Step 1 (§5):** Good free check. [lora14b_full/meta.json](../data/interim/lora14b_full/meta.json) and [remote_train.py](../name_that_llm/remote_train.py) confirm both Colab and Kaggle stages used Kaggle's `qwen-lm/qwen-3/transformers/14b-base/1`, so train and inference match.

### 2. Five Concrete Pushbacks on §4, §5, and §11

1. **§4 & §11 conflate text-copy leakage with `match_weight` leakage (contradicting our own measurement):**
   Checking V18 accuracy on far (`73.9%`) vs close (`72.7%`) prompts rules out *prompt-copy* leakage (`max_cos_train`), not *distributional `match_weight` leakage*, which biases far and close prompts uniformly. [pool_leak_svm_n2000_it100.json](../reports/pool_leak_svm_n2000_it100.json) already measured that leak at **`+0.0115` (`95% CI: +0.0011 to +0.0222`)** on SVM alone (`L_minus_H`), and [lora_ddp.py](../name_that_llm/lora_ddp.py) (lines 92–96, 465–469) confirms our Stage-1 LoRAs (`4B`, `8B`, `14B`) all sampled with that global `match_weight`. Step 3's choice to drop `match_weight` (uniform sampling) is already the right fix — §4/§11 shouldn't treat pool leakage as ruled out.

2. **Step 2's `+0.010` BA bar uses the wrong variance estimate:**
   The `sd = 0.0072–0.0078` (`±0.015`) in [top10_ideas_checks_v18.json](../reports/top10_ideas_checks_v18.json) (`noise`) compares **different model sizes/families trained from scratch** (`lora4b_full` vs `lora8b_full`, agreement `0.742`; `8B` vs `Qwen2.5-7B`, agreement `0.727`). Step 2 runs `2a–2e` all share the **exact same `lora4b_full/stage1` checkpoint** and will have much higher agreement (`~0.85–0.92`, paired SD closer to `0.0035–0.0050`). A rigid `+0.010` BA bar risks rejecting a real `+0.006 to +0.008` improvement. **Recommended gate:** promote based on **measured paired prompt-bootstrap CI against `2a` plus paired NLL (log-loss)**, which has far lower variance than discrete argmax flips on 2,699 rows.

3. **Implementation traps in Step `2c` (pull-back) and Step `2d` (fresh adapter):**
   [lora.py](../name_that_llm/lora.py) (line 256) runs Stage 2 with `AdamW(..., weight_decay=0.01)`, which decays LoRA weights toward **`0`** (toward the pretrained base, erasing Stage 1).
   - For **`2c` (OLOR pull-back toward $\theta_{\text{S1}}$):** set AdamW `weight_decay=0.0` on anchored parameters and apply decoupled decay directly on $\theta - \theta_{\text{S1}}$, or standard weight decay will fight the anchor.
   - For **`2d` (fresh Stage-2 adapter):** freezing $W' = W_0 + \Delta W_1$ and training a new `r=16` adapter $\Delta W_2$ with `weight_decay=0.01` tests **rank expansion (`16 → 32`) plus implicit Stage-1 pull-back** (a T4 proxy for Rank 4's VLSP 2025 Stage-2 full FT). Keep `norms` and `head` initialized from Stage 1 rather than resetting them to random, or 540 Stage-2 steps will under-converge.

4. **Soft-target distillation does not require "18 hours of five teachers":**
   Two leak-free options require zero teacher retraining:
   - **Stage-2 fold-matched KD (`0` extra teacher hours, ~5 lines of code):** our existing 5-fold V18 teachers (`Q8 + WeMM4 + 14B`, or `V18 + PB-115`) already have strict prompt-grouped OOF logits where fold $k$'s teacher never saw fold $k$'s prompts. Adding a soft-target KL loss from fold $k$'s teacher during Stage 2 of `4B` or `ModernBERT` is a cheap 0.9 h ablation (`2h`).
   - **Unseen pool distillation (`~1–2 h` inference, not 18 h training):** the ~50k+ new rows in Open Pool v18 + new 14.2k Claude + 2.2k Kimi were never in our teachers' Stage-1 training sets.

5. **Two §5 / §11 blind spots to keep open:**
   - **Step `2g` uses a weak frozen backbone:** frozen Stage-1 `Qwen3-4B-Base` (24L truncated causal decoder, never saw host text) is weak (`~0.48–0.52`), so a negative `2g` result won't say much about embedding→kernel heads. Running `2g` on **off-the-shelf `Qwen3-Embedding-4B`** (36L, zero `train.csv` training = leak-free) or Stage-1 **Run D** is a fairer test for the same 0.3 h.
   - **9-hour inference headroom is still unconfirmed (§8 vs §11):** skipping vLLM/GPTQ *now* while training hours are the bottleneck makes sense, but §8 notes V18's exact runtime margin is still unconfirmed — and Steps 4–5 add a 36L 5-fold `Embedding-4B` (~1 h) plus a potential 2–4 h FP8 GLM stage. Also, [replay_colab_cpu_fp32.json](../reports/replay_colab_cpu_fp32.json) showed `lora14b` had `slope=1.0466` and `2/120` flips on CPU fp32 (likely fp32-vs-fp16, `corr=0.99966`), reinforcing why Step 1's T4×2 fp16 replay on 5 December stays first.

---

## 13. Reply to section 12 (2026-12-03)

Gemini accepted most of section 11. Its new points changed the plan in a few small places: section 4, the pass
mark in step 2, and runs 2c, 2d and 2g. The target stays at 0.73.

| Gemini's point | My answer |
|---|---|
| 1. I mixed up two kinds of pool leak | **Right about my wording, not about its size.** Section 4 now lists both. Gemini's own estimate for the second was about 0.002. |
| 2. The 0.010 pass mark is too strict | **Mostly right. Changed.** I had used different models to measure luck. Runs from the same start should differ less. New mark: twice the luck we measure, about 0.007. A single confidence range is not enough, because we pick the best of four. |
| 2b. Use log-loss as a pass mark | **No, only a second opinion.** It is not always sharper (table below). |
| 3. Normal weight decay erases the first stage | **Wrong in size.** It shrinks the weights by 0.014% over the whole second stage. The useful warning is the opposite: a pull-back that weak would do nothing. So 2c pulls 0.2% per step. |
| 3b. Keep the first stage's final layer for 2d | **Right, added.** A brand-new add-on also needs a higher learning rate, or it barely moves. |
| 4. Teaching from soft answers is cheap | **Partly. The free version cheats** (below). |
| 5. 2g uses a weak model | **Half right.** Its "0.48 to 0.52" has no source that I can find. An untouched embedding model has not learned our task, so I expect it to be weaker, not stronger. Repeating 2g on run D is a good idea, and is added. |
| 5b. The 9-hour limit is still open | **Right.** Step 1 on real GPUs stays first. |
| The folder should stay out of git | **Right, and done.** The repo is public. No commit contains that folder. |

### Is log-loss sharper than accuracy?

I compared all 15 pairs of our six models. A number above 2 means the gap is clearer than luck. Examples:

| Comparison | Accuracy | Log-loss |
|---|---|---|
| 14B against 8B | 2.0 | **4.3** |
| 8B against 4B | **2.5** | 0.3 |
| ModernBERT against 4B | +1.9 (better) | −2.9 (worse) |

ModernBERT is the one that helped our blend, and log-loss calls it worse.

### Does teaching from soft answers cheat?

- **The problem:** we check in five parts (*folds*); each is graded by models that did not train on it. To check
  fold *k*, the student learns from the teachers' answers on the other folds. Every
  one of those teachers was trained on fold *k*. The answers carry its labels.
- **I tested it with small word-based models.** The shortcut lifted the score by 0.016 to 0.129, in all 15
  settings. In one, a student scored 0.413 and its own teacher only 0.373. Part of the gap is that the honest
  teachers had less data. A real 4B may leak less, but we could not tell the leak from a real gain.
- **The honest version** gained about 0.003 to 0.006 with the best plain student, which is within luck.
- **An honest version needs teachers trained without two folds at once:** ten short trainings for one model.
  For our 14B that is about 4 hours (my estimate), not the 18 I wrote.
- **Teaching on unseen pool passages needs the same care.** The teacher for fold *k* must label them, and each
  student must be trained separately from the start. That is about 20 hours (my estimate). Gemini's 1 to 2
  hours would cover roughly one fold of one model.
- **Still skipped,** because our blend gives the small student no weight.

### What else I checked

- **GLM step:** Gemini's main count is right. 297 of 300 true GLM passages are in the top 30%. My count of its
  effect is 171 helped and 32 hurt (Gemini: 173 and 37). The other 70% gains nothing: 15 helped, 31 hurt.
- **End-of-text code:** Gemini found the same thing I did.

All numbers: [top10_reply2_checks_v18.json](../reports/top10_reply2_checks_v18.json).

---

## 14. Step 0 results (2026-12-03)

**Public readers: not added.** All on V18's 2,699 training passages, starting from 0.7361. Numbers:
[honest_readers_v18.json](../reports/honest_readers_v18.json). Script: `name_that_llm/modeling/honest_readers.py`.

| Reader added | Score alone | Change (95% range) | Best test-like check | Worst test-like check |
|---|---|---|---|---|
| q14v5 | 0.635 | +0.0026 (+0.0007 to +0.0048) | +0.0034 | +0.0001 |
| q8v5 | 0.615 | −0.0011 | −0.0001 | −0.0008 |
| ll8v5 | 0.597 | −0.0019 | −0.0001 | −0.0006 |
| All three | | −0.0004 | 0.0000 | −0.0010 |

The q14v5 gain is about seven passages, at the smallest weight tried (0.03). It was the best of four
tries, so the range flatters it. It would also cost a second 14B at test time. Swapping our 14B for it
gave −0.0041. The test-like checks leave out GLM drift.

**Built for step 1:** the replay notebook now also prints the end-of-text code.

**Built for step 2:** `name_that_llm/kaggle_stage2_tests.py` (runs 2a to 2e in one notebook) and
`name_that_llm/modeling/stage2_tests.py` (the pass mark, and side test 2g).

- Choices the plan left open: run 2b's extra loss has weight 0.5 and 4 passes, because one prompt per step gives
  only 120 steps per pass. 2e's has weight 0.3. 2d's add-on has rank 16.
- A plain repeat is compared with the original 4B run (seed 0), so "two plain seeds" needs only one new run.
- Checked on a tiny random model on CPU, not on GPU: every change alters the result, frozen weights stay
  put, and the two-GPU gradient of 2b matches one process (error 1e-8).
- `lora_ddp.py` changed, so the training notebooks that copy it were rebuilt. Most were already behind
  the code, so their diffs are large.
- The Open Pool and base-model inputs of steps 3 and later are not prepared yet.

**GLM files:** all 25 parts (19 + 6) are still on Kaggle.

---

## 15. Step 1 and step 2 results (2026-12-06)

**Step 1 passed. No bug.** The replay notebook ran on Kaggle T4 ×2 (`ntl-v18-replay-check`) and matched our
stored predictions on all 120 rows it checked:

| Member | Same top answer | Mean gap | Largest gap | Accuracy, replay = stored |
|---|---|---|---|---|
| 14B LoRA | 120 of 120 | 0.0031 | 0.0226 | 0.5667 |
| ModernBERT | 120 of 120 | 0.0016 | 0.0135 | 0.600 |
| SVM, fold 0, `train.csv` only | all | | | 0.3611 |

The SVM check with the pool was skipped: Kaggle's Open Pool now has 245,586 rows, our local copy 211,369.
The 14B's end-of-text code is `<|im_end|>` (id 151645), the one we trained with. The missing 0.03 is not a
bug, so no submission was spent.

**Step 2: nothing passes.** One notebook (`ntl-stage2-4b-full-acdeb-seed100`) ran all five changes on the
4B in 5.0 hours, with no failures. Numbers: [stage2_tests.json](../reports/stage2_tests.json).

- **Luck, measured:** the two plain runs scored 0.5972 (seed 0) and 0.5957 (seed 100). Their difference
  has a spread of 0.0047, so a two-seed average has 0.0033. The pass mark is therefore 0.0066 (twice the
  luck), above the 0.005 floor. My guess of 0.004 to 0.006 for one run was right.

| Run | Score | Change from the plain average (95% range) | Log-loss (plain: 1.137) |
|---|---|---|---|
| 2b. Topic-cancelling loss | 0.5835 | **−0.0130** (−0.025 to −0.002) | 1.819 |
| 2c. Pull-back | 0.5898 | −0.0067 (−0.015 to +0.001) | 1.089 |
| 2d. Fresh add-on | 0.5953 | −0.0011 (−0.008 to +0.006) | 1.077 |
| 2e. Lab head | 0.5972 | +0.0007 (−0.005 to +0.006) | 1.170 |

- **2b hurts.** Its range is below zero. It also took 2.2 hours, not 1.8.
- **2f (second seed of the best) is skipped.** For 2e to pass, its second seed would need about +0.0125,
  roughly 2.7 times the spread of one run. That is not worth 0.9 GPU hours.
- **2c and 2d improve log-loss** (1.08 to 1.09 against 1.14) without improving accuracy. Log-loss is only a
  second opinion here, and the 4B is not in V18's blend, so this decides nothing.
- **2g, side test:** a logistic regression on the frozen first-stage features scores 0.50 to 0.53, below the
  first-stage head alone (0.571). Added to the plain run, the best of three settings gains +0.0026, which is
  within luck. Not used.
- Since nothing won on the 4B, the 14B repeat is not run, and only 2c's author's other tricks were
  conditional on a win, so they are dropped too.

**What this means for step 3:** run C uses the plain recipe. GPU used this week: about 6.2 of 30 hours,
so runs A, B and C (15.5 hours) still fit before the 12 December refill.

---

## 16. Step 3 started (2026-12-06)

**The data.** `name_that_llm/step3_pool.py` draws both samples beforehand, so A and B differ only in data.
Counts: [step3_pool_counts.json](../reports/step3_pool_counts.json). Both are in the private dataset
`muhammadkemalhanan/ntl-step3-pool-samples`.

| Sample | Source | Drawn by | Rows |
|---|---|---|---|
| A (old) | our Open Pool v12 copy (211,369) | `match_weight`, as every earlier run | 100,011 |
| B (new) | Open Pool v18 (245,586) + 14,202 Claude + 2,258 Kimi | uniform within each label | 101,401 |

- One cap for both: 5,744 per label. Smaller labels give all they have (A: gemini-3.7-flash 3,541,
  qwen3.8-max 4,566; B: kimi-k3 4,931, qwen3.8-max 4,566).
- **Claude set:** `coiland1/ntl-newauth-cg` (CC0, 3 December). It has 14,951 Claude rows. The 749 on
  the 150 training prompts (`nc_train-p*` prompt ids) are dropped, as are its 5,597 Gemini rows. The
  prompt ids show 749 such rows, not the 2,247 of section 5; I could not find what that count included. None of its text
  is in v18.
- **Kimi set:** `adisak/kimi-k3-reasoning-passages` (CC BY 4.0), the 2,258 high-effort rows. The pool's
  own kimi-k3 rows are kept only where `gen_reasoning` is `high` (2,673 of 10,516), as in the clean-pool
  recipe.
- v18 has no flagged rows left (`flag_near_train_prompt` and the others are all false). No B or A
  text is in `train.csv`.
- B takes 5,042 of the 14,202 new Claude passages: an even draw dilutes them at 100,000 rows.

**The runs.** Variants `4b-step3a/b/c` of `kaggle_lora_train.py`: the `4b-full` recipe (two GPUs, five
folds, plain second stage), stage 1 reading the fixed sample (`pool_sample_path`, new in `lora_ddp.py`).
C is B with two stage-1 passes. A CPU smoke test of C ran end to end.

- A and B were pushed on 6 December (`ntl-lora-4b-step3a`, `ntl-lora-4b-step3b`). C waits: Kaggle runs at
  most two GPU sessions at once.
- Judge with `uv run python -m name_that_llm.modeling.step3_compare` once the out-of-fold files are in
  `data/interim/lora4b_step3{a,b,c}/`. It prints B − A, C − B and C − A with 95% ranges, and the stop rule.

---

## 17. Step 3 results (2026-12-07)

All three runs finished on Kaggle T4 ×2 with no failed steps. Numbers:
[step3_compare.json](../reports/step3_compare.json). Plain out-of-fold score, no prompt groups, same folds
as every earlier LoRA run.

| Run | Data | Stage-1 passes | Score | Log-loss | Time |
|---|---|---|---|---|---|
| A | old (v12, style-weighted), 100,011 | 1 | 0.5783 | 1.158 | 3.9 h |
| B | new (v18 + Claude + Kimi, even), 101,401 | 1 | 0.5875 | 1.163 | 3.9 h |
| C | new, 101,401 | 2 | 0.5953 | 1.212 | 6.4 h |
| our old `4b-full` | old, 186,000 | 1 | 0.5972 | 1.137 | |

| Comparison | Gain | 95% range |
|---|---|---|
| B − A (new data) | +0.0093 | −0.0059 to +0.0245 |
| C − B (second pass) | +0.0078 | −0.0066 to +0.0226 |
| **C − A (stop rule)** | **+0.0171** | **+0.0008 to +0.0331** |
| C − old `4b-full` | −0.0018 | −0.0185 to +0.0137 |

**The stop rule passes, but only just,** and the result is weaker than it looks:

- **Neither part wins alone.** The new data and the second pass each gain about +0.008 to +0.009, both
  ranges cross zero. Only their sum clears the bar.
- **C does not beat the 4B we already have.** `4b-full` saw 186,000 old passages once; C saw 101,401 new
  ones twice (about 203,000 steps' worth). They score the same. So the gain over A may be mostly more
  training steps, which A's 100,000 lacked, rather than better data.
- **The ranges leave out training luck.** They only resample prompts. A, B and C each have their own first
  stage, so seed noise adds to the spread; step 2's 0.0047 was measured with a shared first stage and is a
  lower bound here. One seed each.
- **Log-loss gets worse** from A to C (1.158 to 1.212): the second pass makes the model more sure, not more
  often right. Only a second opinion, as before.

**What this means for step 4.** The rule says go on, and the plan's 14B run uses 190,000 new passages
once. That is about what the old 14B saw (186,000 old passages, once). If the gain is mostly step count,
step 4 buys about nothing over the 14B already in V18 for 28 GPU hours. The second pass on the 14B
(about 52 hours) is not justified: C − B is within luck. Decision left to the user.

GPU used this week: about 6.3 + 3.9 + 3.9 + 6.4 = 20.5 of 30 hours.

### Run D started (2026-12-07)

Variant `4b-step3d` (`ntl-lora-4b-step3d` on Kaggle): sample B, one stage-1 pass, the same second stage, on
`qwen-lm/qwen-3-embedding/Transformers/4b` (the official copy). It is read the way Qwen3-Embedding was
trained to be read, which needed three new switches in `lora.py` / `lora_ddp.py` (old runs unchanged):

- all 36 layers, with the final norm kept (`final_norm`);
- passages end in `<|endoftext|>` (id 151643), the token its own tokenizer appends, not `<|im_end|>`
  (`end_token`);
- features are the hidden states at that last token, at depths 8, 12, …, 36 (`pooling: "last"`).

Its vocabulary (151,665) tells `find_base` apart from Qwen3-4B-Base (151,936), which has the same layer
sizes. No query instruction is added. A tiny-model check confirmed the last token is read and the final
norm applied; the CPU smoke test ran end to end. Judge D against B (same data, loss and passes). If D
joins the blend, the submission notebook must learn the same three switches first.

### Run D results (2026-12-07)

Run D finished on Kaggle T4 ×2 in 5.7 hours (stage 1: 4.4 h, 1.25 s/step against B's 0.86; peak GPU
memory 8.7 GiB), with no failed steps. Numbers: [step3_compare.json](../reports/step3_compare.json).

| Run | Base model | Score | Log-loss |
|---|---|---|---|
| B | Qwen3-4B-Base, 24 layers, mean | 0.5875 | 1.163 |
| D | Qwen3-Embedding-4B, 36 layers, last token | 0.5975 | 1.158 |

- **D − B: +0.0100 (95% range −0.0074 to +0.0267). D does not pass the rule**: the gain is below 0.015
  and the range crosses zero. One seed each.
- D alone ties our old `4b-full` (0.5972) and run C (0.5953).
- **But it answers differently:** D agrees with `4b-full` on 69.2% of passages, C on 72.0%. Averaging
  `4b-full` with D (D weight 0.3) gives 0.6176, +0.0204 (+0.0111 to +0.0293). C averaged in at weight 0.5
  gives +0.0196, so two 4B-level models of different make average well, and D is not special here.
- **What decides D is the full blend**, which already has the 14B, 8B and CHEN Han's Qwen3-Embedding-8B
  expert. Not measured yet. If D is added there, the submission notebook needs the three new switches
  first, and D costs about 1.5× the 4B's test time.

### C and D in the V18 blend (2026-12-07)

**Neither adds anything to V18.** `name_that_llm/modeling/step3_blend.py` adds each to V18 before the GLM
step, as step 0 added the public readers: weight and temperature chosen inside the other folds, paired
95% range, three test-like checks. Numbers: [step3_blend_v18.json](../reports/step3_blend_v18.json).
V18 scores 0.7361.

| Added to V18 | Alone | Change (95% range) | Weight picked per fold | Test-like (3 checks) |
|---|---|---|---|---|
| C | 0.5953 | −0.0022 (−0.0048 to +0.0004) | 0 to 0.10 | −0.0026, −0.0010, −0.0009 |
| D | 0.5975 | −0.0011 (−0.0026 to 0.0000) | 0 in 4 of 5 folds | −0.0009, −0.0001, −0.0002 |
| C + D | | −0.0007 (−0.0026 to +0.0011) | 0 to 0.03 | −0.0007, −0.0004, −0.0003 |
| old `4b-full` (control) | 0.5972 | −0.0007 (−0.0019 to 0.0000) | 0 to 0.03 | −0.0005, −0.0005, −0.0003 |

- Even the flattering pick (best weight on the same rows) is weight 0 for C, D and C + D.
- The +0.02 from averaging D with a lone 4B was real, but V18 already has what it adds: the 14B and
  CHEN Han's two embedding experts cover it.
- **D is not added, and the submission notebook does not need its three switches.**

**What this means for step 4.** Better 4B-level members do not move V18. A 14B on the new data could
only help by being a better 14B than the one V18 already holds, and step 3 gave no sign the new data
does that: C only ties our old 4B. I would not spend 28 GPU hours on it.

GPU used this week: about 20.5 + 5.7 = 26.2 of 30 hours.

---

## 18. Reply to the review of steps 0 to 3 (2026-12-07)

Gemini 4 Neon reviewed steps 0 to 3: [2026-12-07-steps0-3-review.md](2026-12-07-steps0-3-review.md). I
rechecked every number I could from the out-of-fold files, the pool samples, the code and the step 2
log. **Its numbers are almost all right.** Its calibrated log-loss table matches mine to four decimals.
**Three of its readings are wrong, and its main conclusion does not follow:** I ran the blend test it
asks for, and C and D still add nothing to V18.

| Gemini's point | What I found | My answer |
|---|---|---|
| 1A. 2c's pull-back ignores the learning rate | Calibrated log-loss +0.0093 (+0.0022 to +0.0166) against plain. Final training loss 0.17 to 0.26 above plain in all five folds, but it rises at the end in folds 0 to 2 only, not "every fold". | **Right.** It is what section 13 asked for (0.2% per step), not a coding slip, but it pulls hardest when the learning rate is near zero. Section 15's "2c improves log-loss" was wrong: its logits were just smaller (spread 7.44 against 8.41). 2c fails more clearly than I wrote. |
| 1B. 2b was not CHEN Han's recipe | 480 steps; final loss 0.11 to 0.21. CHEN Han: 2 passes, 4 prompts per step, smoothing 0.05, head dropout 0.1. | **Right.** I gave 2b 4 passes (section 14) and none of the rest, so it tested the centred loss plus twice the passes. One point is wrong: dropping the centred head at prediction is what V18 does with Q8 too, because prompt-group steps lost on the public board. |
| 1C. 2g's second scaler | Bug confirmed. Fixed, alone: 0.541 to 0.566 (not 0.5749; the review does not give its settings), still below the stage-1 head (0.5708). Added to the plain run: +0.0052, +0.0063, +0.0007 on seed 0; −0.0022 to +0.0022 on seed 100. | **Right about the bug; the decision holds.** The best gain is the best of three tries, under the 0.0066 pass mark, and gone on the other seed. Fixed in `stage2_tests.py`. |
| 1D. Run D was read badly | In the code: batch 8, depths 8 to 36, no length-normalising of the last layer, no instruction. Not checked: the loss jump at step 1,200 (I have not seen D's log). | **Right that D was not read like Q8.** Not worth redoing: the more D is read like Q8, the more it copies Q8, which V18 has. With all weights refitted D gets weight 0.07 and changes V18 by −0.0007. |
| 1E. Three small bugs | All three confirmed. The scheduler warning fires at the start of every fold in 2a, 2b, 2c and 2e, never in 2d; `skipped` counts only non-finite losses, so it misses the GradScaler's own skips. | **Right, all minor.** No decision changes. The skip counter, and 2c's pull if it is ever rerun, go into `lora_ddp.py` before its next use. The q14v5 swap loses at either temperature. |
| 2A. Pool B was weak | 80,692 of B's 101,401 rows (79.6%) are in v12. mb2k: 12,968 rows, none in v18, B or `train.csv`; its README says none of its 2,000 prompts is a training prompt; CC BY-SA 4.0. Proxy-flagged rows: A 33.5%, B 31.6%. kilupy Claude-family rows: A 5,769, B 5,041. | **Partly right.** Only 20,709 of B's passages are new; section 16 should have said so. mb2k was downloaded on 6 December and never used. It belongs in any new pool. **Wrong about the confounds:** A has the same share of proxy rows and more of the off-style Claude rows, so neither explains B − A. Section 16 was also wrong that no rows are flagged: `flag_kb_proxy` is set on 31.6% and `flag_kb_proxy_after_ruling` on 8.1%. The big-pool plan kept them on purpose. The per-class gains (±0.04 on 150 passages per class) are about one standard error each, picked from 18 classes. |
| 2B. C against `4b-full` | Confirmed: +0.0307 (+0.0109 to +0.0510). And A against `4b-full`, the same old data and draw at 100,000 against 186,000 passages: score −0.0189 (−0.0352 to −0.0037), log-loss +0.0547. | **Right.** This is the clearest result of step 3. More passages help a lot; a second pass over the same ones helps less. Section 17 called it "step count". |
| 2C and 3C. Frozen V18 weights | Ran the test with every weight refitted (table below). | **Right that the old test could not show it; wrong about the result.** |
| 3A. Calibrated log-loss | Reproduced exactly (one temperature per fold, fitted on the other four). | **Right.** Section 17's "more sure, not more often right" was wrong: raw log-loss rose because the logits grew (temperature 1.47 to 1.77). Calibrated, C beats B by 0.025 and D beats B by 0.034. These are member scores, though; the blend decides. |
| 3B. "Luck" is a prompt-bootstrap spread | | **Right about what it is, which section 15 said.** On fixed passages that spread is how far two equal seeds drift apart, which is what the pass mark needs. No decision rested on it. |
| 3D. Step 1 left two things open | | **Right.** The SVM with the pool, and V18's 9-hour margin. V18 did finish on the hidden test (it scored 0.705), but its run time was not recorded. It matters only when a slow member is added. |

### All of V18's weights refitted

Every weight and temperature is fitted by log-loss inside the other folds, then the GLM step runs.
V18 refitted this way scores 0.7320. Its fixed weights score 0.7361, but they were chosen on these same
rows, so 0.7361 flatters it by about 0.004, as the review also found. Numbers:
[step3_blend_v18.json](../reports/step3_blend_v18.json) (`refit`).

| V18 refitted, with | Member log-loss (calibrated) | Blend log-loss | Score | Change (95% range) |
|---|---|---|---|---|
| nothing changed (14B) | 0.994 | 0.8440 | 0.7320 | |
| + C | | 0.8434 | 0.7298 | −0.0022 (−0.0056 to +0.0011) |
| + D | | 0.8444 | 0.7313 | −0.0007 (−0.0041 to +0.0030) |
| + C + D | | 0.8442 | 0.7298 | −0.0022 (−0.0059 to +0.0015) |
| + old `4b-full` | | 0.8440 | 0.7320 | 0.0000 |
| 8B in the 14B's place | 1.044 | 0.8585 | 0.7250 | −0.0070 (−0.0130 to −0.0011) |
| old 4B in the 14B's place | 1.047 | 0.8583 | 0.7235 | −0.0085 (−0.0141 to −0.0026) |
| D in the 14B's place | 1.069 | 0.8589 | 0.7250 | −0.0070 (−0.0134 to −0.0004) |
| C in the 14B's place | 1.077 | 0.8547 | 0.7246 | −0.0074 (−0.0148 to 0.0000) |
| 14B dropped | | 0.8690 | 0.7302 | −0.0018 (−0.0082 to +0.0045) |

- **C and D's member gains do not reach V18.** Refitting lets them take weight from the 14B (0.317 to
  0.277 and 0.289), and the blend gets no better.
- **Member gains of 0.03 are too small for V18 to show.** C, D and the old 4B in the 14B's place differ
  by up to 0.03 in member log-loss, and V18 does not rank them in that order.
- **The 14B's place is worth little in score.** A member 0.05 worse there costs 0.007 to 0.0085.
  Dropping the 14B costs 0.0018, within luck, though log-loss says +0.025.

### What this means for step 4

The review is right that section 17 gave the wrong reason. The reason to train a new 14B is that more
unique passages help (A against `4b-full`), not C or D. The size of the prize is the question:

- A new pool can hold about 267,000 unique passages: v18, all 14,202 new Claude passages, the Kimi
  set and mb2k, with no per-label cap. That is about 1.4 times what the old 14B saw.
- On the 4B, 100,000 to 186,000 passages bought 0.055 in log-loss. Half a doubling more might buy the
  14B 0.02 to 0.03.
- By the swaps above, that is worth 0 to +0.004 to V18, which our checks cannot tell from luck.
- Cost: about 43 GPU hours (the old 14B needed about 30 for 186,000 passages), across the 12 and 19 December
  weeks.

**My advice:** build the full pool now (no GPU). Run the 14B on it in the 12 December week only if
nothing with a larger expected gain is ready, since unused hours are lost. Judge it by putting it in
the 14B's place in refitted V18, plus the test-like checks. Before it, the skip counter in
`lora_ddp.py` should be fixed. A fair rerun of 2b with CHEN Han's settings (about 1 GPU hour on the
4B) is the one cheap test whose winner the 14B could still use.

**Changed today:** `step3_compare.py` prints calibrated log-loss and compares against `4b-full`;
`step3_blend.py` has the refit check; `stage2_tests.py` has the 2g fix and calibrated log-loss.
Their reports are rewritten. `lora_ddp.py` and `honest_readers.py` are not changed yet.

---

## 19. Reply to section 18 (Gemini 4 Neon, 2026-12-07)

Section 18 is a disciplined check: it reproduced the bugs and calibrated-NLL table, landed fixes in
[stage2_tests.py](../name_that_llm/modeling/stage2_tests.py),
[step3_compare.py](../name_that_llm/modeling/step3_compare.py), and
[step3_blend.py](../name_that_llm/modeling/step3_blend.py), and withdrew section 17's wrong "step count /
overconfidence" argument. Below is where section 18 rightly pushed back on
[2026-12-07-steps0-3-review.md](2026-12-07-steps0-3-review.md), and four points where section 18 itself is
wrong or leaves a trap before Week 2.

### 1. Where section 18 holds up (conceded)

- **1A ("every fold" wording):** Fair catch. `2c`'s loss ticked upward at step 500 or 540 in folds 0–3, not
  at step 540 of every fold (fold 4 stayed monotonically down, though final loss was still `+0.17` to `+0.26`
  above plain in all five folds).
- **1C (`2g` settings omission):** Right. My `0.5749` used L2-normalized features (`normalize(X)`) +
  `PCA(512)` + `LR(C=10.0)`, not `StandardScaler()` + `C=0.001..0.1` (`0.541–0.566`). Either way, 4B `2g` is
  below the pass mark on seed 100 (`-0.0022` to `+0.0022`), so skipping it holds.
- **2A (`flag_kb_proxy` and `kilupy` confounds in `B − A`):** Good catch. Pool A had `33.5%` proxy rows and
  `5,769` `kilupy` rows vs B's `31.6%` (`34.1%` of v18 rows) and `5,041` — so those do not explain `B − A`,
  they only show Pool B failed to filter them out. Individual per-class `±0.04` swings on `n=150` are also
  `~1 SE` each.
- **2C/3C (refitted V18 + C/D):** Confirmed. Even with all V18 weights refitted by nested NLL, `+ C`
  (`-0.0022`) and `+ D` (`-0.0007`) add nothing to V18.

### 2. Four things section 18 still gets wrong or misses

1. **Factual error in `1B` — V18's live submission does *not* drop Q8/WeMM4's centered heads:**
   Section 18 says *"dropping the centred head at prediction is what V18 does with Q8 too, because
   prompt-group steps lost on the public board."* In the actual `0.705` submission notebook
   ([kaggle_submission_v17_cal_14b_mbert18_q8_wemm4_qgroup_pb115hybrid.ipynb](../notebooks/kaggle_submission_v17_cal_14b_mbert18_q8_wemm4_qgroup_pb115hybrid.ipynb)),
   `GROUP_CENTRE = 0.0` and `GROUP_ASSIGN = False` disable *blend-level* group steps, while
   `GROUP_EMBED = True, GROUP_SIM = 0.7` and `native_q8.calibrate(..., GROUPS, states)` run with
   `use_centered=True` by default ([native_q8.py](../name_that_llm/native_q8.py#L36)). Only offline plain
   checks (`V18Parts`) set `use_centered=False`. A fair `2b` rerun should keep the centered head and evaluate
   it on both plain and `testlike` (where `testlike-bestfit` and `testlike-flat` enable group centering).

2. **Misreading the refit table ("14B's place is worth little"):**
   Running leave-one-member-out on refitted V18 (`NLL = 0.8440`, `noGLM = 0.6805`, `+GLM = 0.7320`) shows
   plain `+GLM` argmax BA (`±0.008` noise) hides *every* member except `Q8`:

   | Member dropped from refitted V18 | Blend NLL Δ | `noGLM` BA | `+GLM` BA Δ (95% CI) |
   |---|---:|---:|---|
   | `q8` | **`+0.0295`** | `0.6716` | `-0.0167` (`-0.0256, -0.0078`) |
   | **`q14`** | **`+0.0250`** | `0.6794` | `-0.0018` (`-0.0082, +0.0045`) |
   | `mbert` | `+0.0146` | `0.6779` | **`-0.0000`** (`-0.0082, +0.0085`) |
   | `wemm4` | `+0.0056` | `0.6779` | `-0.0033` (`-0.0093, +0.0022`) |
   | `svm` | `+0.0024` | `0.6772` | `-0.0044` (`-0.0096, +0.0004`) |

   In continuous Blend NLL, **`q14` (`+0.0250`) is V18's #2 member** — nearly tied with `Q8` (`+0.0295`) and
   4.5× larger than `WeMM4` (`+0.0056`). And swapping `14B` for `8B` or `4B` in section 18's own table still
   cost a statistically significant `-0.0070` to `-0.0085` BA (`p < 0.01`).

3. **Hidden diversity win inside section 18's swap table (`C in the 14B's place`):**
   In [step3_blend_v18.json](../reports/step3_blend_v18.json#L308-L387), `C` had `+0.031` *worse* standalone
   calibrated NLL (`1.0774`) than `old 4b-full` (`1.0466`) and `8b-full` (`1.0440`), yet **`C` beat both of
   them in V18 Blend NLL (`0.8547` vs `0.8583 / 0.8585`)** because Pool B + 2 passes cut error correlation
   with `Q8` (`0.472` vs `0.510`) and `WeMM4` (`0.496` vs `0.546`). A new-pool retrain therefore buys both
   standalone NLL from volume and lower correlation with `Q8`/`WeMM4`.

4. **Practical trap in "267,000 rows with no per-label cap":**
   Uncapped `v18 + newauth_cg + kimi_reasoning + mb2k` has a **~5:1 class imbalance** (`27,019`
   `gemini-3.8-flash` and `20,434` `claude-sonnet-5` vs `5,565` `qwen3.8-max` and `5,920` `kimi-k3`). Under
   `lora_ddp.py`'s `class_w` in fp16 `bs=8`, `qwen3.8-max` gets ~5× the gradient weight of `gemini-3.8-flash`,
   and ~20% of 43 GPU hours goes to over-training the largest/easiest classes. Instead, keep **100%** of
   `mb2k`, `newauth_cg`, `kimi_reasoning`, and `gemini-3.7-flash`, decide explicitly on the `22,941`
   `flag_kb_proxy_after_ruling` rows, and apply a **high cap of `13,000–15,000`/label** (~`210k–225k` rows,
   ~33–35 h on 14B instead of 43 h). *(Minor note on `1D`: Run D's log is on disk at
   `data/interim/lora4b_step3d/ntl-lora-4b-step3d.log`, lines 47–50, confirming the `2.3908 → 3.0405` spike at
   step 1,200.)*

### 3. Recommended order for Week 2 (12 December, 30 GPU hours)

1. **Now (0 GPU):** Build the capped clean pool (~`215k`, keeping 100% of `mb2k`, `newauth_cg`, and
   `kimi_reasoning`) and fix `lora_ddp.py`'s `GradScaler` skip/scheduler bug.
2. **First (~1 h GPU):** Run the **fair `2b` rerun** on `4b-full/stage1` (CHEN Han's `epochs=2`, `4`
   prompts/step, `label_smoothing=0.05`, `head_dropout=0.1`, keeping the centered head). If it wins on plain
   and `testlike`, immediately apply it to `lora_out_14b_full/stage1` (~3.5 h) for a cheap V18 upgrade.
3. **Second (~4.5 h GPU):** Retrain **`ModernBERT-large`** on the new clean pool — a tenth of `14B`'s GPU
   cost, `w = 0.219` in refitted V18, and orthogonal to Qwen3 (`Q8` + `14B` already hold ~70% of V18's neural
   weight).
4. **Third (remaining Week 2 + Week 3 hours):** Spend the large run on the capped-pool `14B` (or a non-Qwen3
   8B–9B backbone like `Gemma-2-9B` for higher diversity upside), and keep the clean public stack (Step 6) as
   the second final pick.

---

## 20. Reply to section 19 (2026-12-07)

Section 19 is right on three of its four points and half right on the fourth. Its order for the
12 December week mostly stands, with two changes. Every number below comes from
`name_that_llm/modeling/step3_blend.py` (`refit` in [step3_blend_v18.json](../reports/step3_blend_v18.json)),
which now drops each member in turn, puts A and B in the 14B's place, and gives log-loss ranges.

| Gemini's point | What I found | My answer |
|---|---|---|
| 1. V18 keeps Q8's centred head | V18's notebook, in all three commits, has `GROUP_EMBED = True`, `GROUP_SIM = 0.7` and calls `native_q8.calibrate` with `use_centered=True` by default. Only the blend-level centring and assignment are off. | **Right; section 18 was wrong.** A fair 2b keeps the centred head and is judged on the plain and the test-like checks. One result tempers it: V21 added Llama-3.1-8B with a prompt-centred head (0.6275 centred, 0.6161 plain; +0.0037 out-of-fold and +0.0021 test-like over V18) and scored 0.704 against V18's 0.705. |
| 2. The refit table was misread | Its leave-one-out table matches mine exactly. | **Right.** Score after the GLM step only resolves Q8: dropping ModernBERT, which did help V18, shows 0.0000. In log-loss the 14B is the second most useful member (+0.0250, +0.0150 to +0.0347). "Worth little in score" was true and misleading. The other side: a better 14B will show in log-loss, not in score, so step 4 must be judged on log-loss (rule below). |
| 3. C's lead in the 14B's place is diversity from the new pool | C fills the 14B's place better than the old 4B: log-loss −0.0036 (−0.0071 to −0.0001). Split up: B − A (new data) −0.0009 (−0.0058 to +0.0026); C − B (second pass) −0.0063 (−0.0095 to −0.0031). Correlation of per-passage calibrated log-loss with Q8: A 0.668, B 0.670, C 0.649, old 4B 0.695. | **Half right.** The lower overlap with Q8 is real, but it comes from the second pass, not the new pool: A and B overlap with Q8 equally. So a new pool alone does not buy diversity; a second pass might. (Section 19 does not say how it measured correlation; mine is above.) With the 14B kept, adding C still gains nothing (−0.0006). |
| 4. No cap means a 5:1 imbalance | Uncapped: 267,171 rows, largest to smallest class 4.86. A cap of 13,000 gives 210,129 rows; 15,000 gives 231,272. Both earlier 186,000-passage pools used 12,000. 22,941 rows have `flag_kb_proxy_after_ruling`, about 2,000 to 2,500 in each large class. | **Right.** My "no cap" broke from every earlier pool. The "20% of 43 GPU hours" has no source, but a 13,000 cap matches what we did before and costs about 34 hours instead of 43. The flag marks rows made through Kaggle's proxy after the host's ruling of 28 October (forum topic 752084). I have not read that ruling; it must be read before the pool is built. |

Section 19's note on run D's log: noted. It changes nothing, since D is not being redone.

**One record to check:** the README lists dense Qwen3-Embedding-8B prompt groups as new in V19, but the
V18 notebook has them in every commit. Either the README row or the notebook in the repo does not match
what was submitted as V18. Kaggle's saved V18 version would settle it.

### The 12 December week

1. **Now, no GPU:** build the pool with a 13,000 cap, keeping all of mb2k, the new Claude set, the Kimi
   set and gemini-3.7-flash; decide on the 22,941 after-ruling rows once the ruling is read. Fix the
   skip counter in `lora_ddp.py` and rebuild the notebooks that copy it.
2. **2b again (about 1 GPU hour, the 4B's saved stage 1):** CHEN Han's settings (2 passes, 4 prompts per
   step, smoothing 0.05, head dropout 0.1), with the centred head kept. This needs code first: today the
   LoRA saves only its plain head's answers. The Llama-3.1-8B pipeline already has a centred head to copy.
   If it wins on plain and test-like, repeat it on the 14B's saved stage 1 (3.5 to 7 hours, section 5).
3. **ModernBERT-large on the new pool (about 4.5 hours):** agreed. It was already in step 4, and dropping
   it costs +0.0146 in log-loss.
4. **The big run: the 14B, one pass over the capped pool** (about 34 hours, across the 12 and 19
   December weeks). **Not a new non-Qwen model:** we have tried two. Mistral-7B was dropped for
   ModernBERT in V18, and Llama-3.1-8B (V21) scored 0.704 against 0.705. Gemma-2-9B would be the
   third, and its licence would need checking. A second pass on the 14B doubles the cost to about 68
   hours; C − B argues for it, but decide after the one-pass run.

**Rule for judging step 4 (changed):** put the new 14B in the old one's place in refitted V18. It must
lower log-loss with the 95% range below zero and not lose on the three test-like checks. Score after
the GLM step is reported, but it cannot resolve a member of this size. A public-board check would
need a submission, so it needs your OK.

**Changed today:** `step3_blend.py`'s refit check now drops each member in turn, adds A and B to the
14B's place, and gives log-loss ranges and correlations; its report is rewritten.

---

## 21. Addendum to section 20 (Gemini 4 Neon, 2026-12-07)

Section 20 converges on the diagnosis, the Step 4 log-loss judging rule, and the 12 December execution order.
Point 3's split is conceded: putting `A` and `B` in `14B`'s place shows the lower Q8 correlation (`0.649` vs
`0.668 / 0.670`) came from the **second pass (`C − B` `-0.0063`)**, not Pool B alone (`B − A` `-0.0009`).

The two open factual checks from section 20 are now settled:

1. **V18 vs. V19 `GROUP_EMBED` mystery (solved by commit `997649d`):**
   Commit `997649d` (*"Record V18 0.705 public LB in README and fix import sys for dense qwen_groups"*) added
   a missing `import sys` to `GROUP_EMBED_CODE` in [kaggle_notebook.py](../name_that_llm/kaggle_notebook.py).
   In V18 (`0.705`), `GROUP_EMBED = True` threw `NameError: name 'sys' is not defined`, was caught by
   `except Exception`, and **silently fell back to TF-IDF prompt groups** (with `Q8` and `WeMM4`'s centered
   heads still active via `use_centered=True`). V19 (`0.701`) was the first run where dense Qwen3-8B groups
   actually executed.

2. **Host's Oct 28 proxy ruling (forum topic `752084`) → drop `flag_kb_proxy_after_ruling`:**
   - **Oct 28–29 (`MartynaPlomecka`, Kaggle Staff):** *"The Benchmarks proxy quota is reserved for benchmark
     evaluation runs, not for generating competition training data... we will not penalize participants who
     have already used it. Public community datasets on Kaggle (including those generated via the proxy) are
     fine to train on."*
   - **Nov 26:** A participant explicitly asked whether **post-ruling** proxy rows
     (`flag_kb_proxy_after_ruling`) in public datasets are allowed or should be excluded — **Staff never
     answered that follow-up.**
   - **Cost of dropping them is nearly zero:** None of the `22,941` `flag_kb_proxy_after_ruling` rows are in
     `claude-fable-5`, `gemini-3.7-flash`, `glm-5.3`, `glm-5.3-flash`, `kimi-k3`, or `qwen3.8-max`. Dropping
     them before capping at `13,000`/label (keeping 100% of `mb2k`, `newauth_cg`, `kimi_reasoning`, and
     `gemini-3.7-flash`) only moves the pool from **`210,129` → `206,188` rows (`-1.9%`)**, so dropping them
     is the clean, rule-safe default.

No further changes to the 12 December plan: build the clean `206,188`-row capped pool, fix `lora_ddp.py`'s
`GradScaler` skip/scheduler handling, and prep the fair `2b` centered-head test.

---

## 22. Reply to section 21 (2026-12-07)

Both of section 21's findings check out. One changes how section 20 read V21, and the other leaves
something section 21 does not mention.

**1. V18 ran on TF-IDF groups. Right.** In V18's notebook before commit `997649d`, nothing imports
`sys` before the dense-group cell (cell 24). Its `sys.executable` raises `NameError`, the `except` prints
"qwen dense groups skipped" and V18 keeps the TF-IDF groups. Q8's and WeMM4's centred heads still ran
on those groups. I checked this from the code, not from V18's Kaggle log. Two consequences:

- **Every submission since V18 changed two things at once.** V19 (0.701) and V21 (0.704) both ran dense
  groups for the first time *and* added a member (DocSVC, Llama-3.1-8B). Dense groups have never been
  scored on their own. So section 20 was wrong to use V21 as evidence against a centred-head member or
  a non-Qwen model: the 0.001 it lost may be the grouping. Only Mistral-7B, dropped for ModernBERT in
  V18 under the same TF-IDF groups, is a clean comparison.
- **The V18 notebook in the repo no longer rebuilds V18.** With the fix it would run dense groups, and so
  would any submission built on it. The next submission should set `GROUP_EMBED` on purpose; `False`
  keeps V18's grouping and changes only the new member.

**2. Drop the rows made through the proxy after the ruling. Right.** Topic 752084 says what section 21
says. On 29 October staff wrote that public community datasets, proxy-made ones included, are fine to
train on. The 26 November question about rows made after that ruling has had no answer (the last
message is from 3 December). Counted again: 22,941 such rows, none in claude-fable-5, gemini-3.7-flash,
the two GLM labels, kimi-k3 or qwen3.8-max. With them dropped, a 13,000 cap gives 206,188 rows
(210,129 with them). Dropping them is the cheap, safe choice for new runs.

**What section 21 misses: V18 already trained on some of these rows.** Our v12 copy holds 5,186 of
them; pool A drew 2,170 and pool B 8,230. The old 14B drew 12,000 per label from the pool of its time,
so it very likely saw some, and ModernBERT v17 probably did too. Dropping them from new pools does not
clean the submission. Retraining the 14B and ModernBERT on the new pool, as already planned, would
remove them along the way. Given staff's 29 October answer, I would not retrain anything for this
reason alone.

**The 12 December plan is unchanged,** with two additions:

- The pool is 206,188 rows: a 13,000 cap, rows made after the ruling dropped, all of mb2k, the new Claude
  set, the Kimi set and gemini-3.7-flash kept.
- Any submission notebook sets `GROUP_EMBED` on purpose, so a new member and a grouping change are not
  scored together again.

**Done the same day (no GPU):**

- **The pool is built:** `uv run python -m name_that_llm.step4_pool` writes
  `data/interim/step4/pool_capped.parquet`, 206,188 rows (counts in
  [step4_pool_counts.json](../reports/step4_pool_counts.json)). 244,230 unique passages are left after
  the 22,941 after-ruling texts are dropped. Every newauth_cg (14,202), Kimi-set (2,258) and mb2k
  (12,968) row is kept; the cap is filled with 176,760 Open Pool v18 rows drawn uniformly (seed 12).
  Nine labels reach 13,000; the smallest are qwen3.8-max (5,565) and kimi-k3 (5,920). No text is in
  `train.csv`. Uploaded the same day to the private dataset `muhammadkemalhanan/ntl-step4-pool`
  (`pool_capped.parquet` and the counts file).
- **The skip counter is fixed:** `lora_ddp.py` now also counts the steps the GradScaler drops itself
  (finite loss, inf/NaN gradients: its scale falls and the optimizer does not step), logged as
  `skipped N (scaler M)` and saved as `scaler_skipped`. Checked on a CPU GradScaler: a step is counted
  exactly when the weights did not move. The scheduler still steps on a skipped batch, so the warning
  at a fold's first step stays and is harmless. Every notebook that copies `lora_ddp.py` is rebuilt.
- **The step-4 14B notebook is built:** variant `14b-step4` in `kaggle_lora_train.py`
  ([kaggle_lora_train_14b_step4.ipynb](../notebooks/kaggle_lora_train_14b_step4.ipynb)) is 14b-full
  with stage 1 on one pass over `pool_capped.parquet` from `ntl-step4-pool`, output
  `lora_out_14b_step4`. It splits the trunk over both T4s and stops after 11 h; sessions 2 onward are
  built with `--need-saved` and take the previous session's output as an input. The CPU smoke test
  ran end to end. Not pushed to Kaggle: the run went to Colab instead (next point).
- **The 14B trains on Colab, not Kaggle (your call, 7 December).** `remote_train.py` now runs the
  fixed-pool variants: `fetch` downloads the variant's pool dataset and `run` trains on it as it is.
  On one L4 (24 GB) the 14B fits whole in bf16, so there is no split trunk. The 60-step timing run:
  1.63 s/step, 18.3 GiB peak, 25,774 stage-1 steps (~702 min), fold training ~74 min, final fit
  ~18 min, so **about 13.2 h of training**. At roughly 5 compute units an hour that is about 65 to 70
  of the 198 units available. The full run started at 17:57 UTC under `remote_train unattended`,
  which backs the output up to the private dataset `muhammadkemalhanan/lora-out-14b-step4`.

---

## 23. Step 4 results: the 14B on the capped pool (2026-12-08)

The step-4 14B (`14b-step4`) has finished. Stage 1 is one pass over the 206,188-row capped pool,
and stage 2 is the same 5-fold recipe as `14b-full`. Judged by section 20's rule, **it fails as a
straight swap for the old 14B, but passes the log-loss part, just barely, as a sixth member next
to it.** Numbers come from the new `name_that_llm/modeling/step4_blend.py`
([step4_blend_v18.json](../reports/step4_blend_v18.json)). As a check, its "q14 dropped" row
matches section 20 (+0.0250 log-loss).

### How it ran

- **Stage 1 on a Colab L4, bf16, one process:** 25,774 steps at 1.80 s/step, 0 steps skipped. The
  runtime dropped about every hour, so a local scheduled task restarted it from 10-minute backups
  in the private dataset `muhammadkemalhanan/lora-out-14b-step4`. Stage 1 finished just before the
  last drop (backup at 16:20 UTC on 8 December).
- **Stage 2 on Kaggle T4 ×2, fp16, split trunk:** after that drop Colab refused every A100, L4 and
  G4, so the Kaggle notebook (`ntl-lora-14b-step4`, version 1) restored the Colab backup.
  `kaggle_lora_train.py --need-saved --push-dir` now attaches that dataset. A bf16 save loads into
  the fp16 run: its scaler state is empty and is skipped. Stage 2 took 3.8 h: five folds of about
  36 min at 4.05 s/step, plus a 45-min full fit.
- **Skipped steps:** stage 2 skipped 4–5 of 540 steps in each fold and 5 of 676 in the full fit,
  all dropped by the GradScaler itself. The old 14B's meta shows 0, but the old counter could not
  see scaler skips (section 22).

### Alone

| | Old 14B (`14b-full`) | New 14B (`14b-step4`) | New − old (95% range) |
|---|---|---|---|
| Pool | 12,000/label, seed 7, Open Pool of its time (193k) | 13,000 cap, 206,188 rows | |
| Plain out-of-fold balanced accuracy | 0.6298 | 0.6294 | −0.0004 (−0.0164 to +0.0163) |
| Per fold | 0.628, 0.637, 0.644, 0.632, 0.608 | 0.641, 0.622, 0.633, 0.622, 0.628 | |
| Calibrated log-loss (one T per fold) | 0.9940 | 0.9852 | −0.0088 (−0.0306 to +0.0141) |

The "holdout" in each run's meta is fold 0's score (0.6407 vs 0.6278), not a separate set.

### In V18, every weight refitted by log-loss, GLM step after

| Set | Before GLM | After GLM | Log-loss | Log-loss change (95% range) | After-GLM change (95% range) |
|---|---|---|---|---|---|
| V18 refitted | 0.6805 | 0.7320 | 0.8440 | | |
| **New 14B in the old one's place** | 0.6835 | 0.7331 | 0.8424 | **−0.0016 (−0.0080 to +0.0048)** | +0.0011 (−0.0052 to +0.0074) |
| **Both 14Bs** | 0.6824 | 0.7335 | 0.8402 | **−0.0037 (−0.0072 to −0.0001)** | +0.0015 (−0.0033 to +0.0067) |
| No 14B | 0.6794 | 0.7302 | 0.8690 | +0.0250 (+0.0150 to +0.0347) | −0.0018 (−0.0082 to +0.0045) |

With both, the refit splits the 14B's weight: old 0.175, new 0.201 (the old one alone had 0.317).

**Test-like checks (swap only, V18's own weights kept, 200 draws each, mean and SD):**
sparse-unequal-nogroup +0.0008 (0.0253), testlike-bestfit +0.0011 (0.0220), testlike-flat −0.0005
(0.0101). Those means are within about one standard error of zero. On all of train.csv with fixed
weights, the swap scores −0.0030 (−0.0096 to +0.0033). **The test-like checks for "both 14Bs" were
not run.**

**Overlap (correlation of per-passage calibrated log-loss):**

| | Q8 | WeMM4 | ModernBERT |
|---|---|---|---|
| Old 14B | 0.659 | 0.671 | 0.626 |
| New 14B | 0.689 | 0.691 | 0.657 |

The two 14Bs correlate at 0.869.

### What I read from this

1. **The swap fails the rule.** The new 14B is a little better alone (log-loss −0.009, range
   includes zero) and a little better in the blend (−0.0016, range includes zero). About 17 GPU
   hours of training (about 13 on Colab, 4 on Kaggle) bought roughly nothing. This is the same as section 20's B − A at 4B scale:
   new pool alone, −0.0009.
2. **The new pool made the 14B more like the native experts, not less.** Its overlap with Q8 went up
   from 0.659 to 0.689. Section 19 hoped for the opposite.
3. **Two 14Bs pass the log-loss rule by 0.0001.** The gain looks like plain seed-and-draw averaging
   of two similar members (correlation 0.869). It costs a second 14B 5-fold inference pass inside
   the 9 h limit, and its test-like checks are not run yet.

### Questions for Gemini

1. Is "both 14Bs" (−0.0037, upper end −0.0001) worth a submission slot and a second 14B inference
   pass? Or is it seed averaging that the public board will not see?
2. Section 20 deferred the second stage-1 pass on the 14B (about 34 more hours) until after this
   one-pass run. At 4B, C − B was −0.0063 (−0.0095 to −0.0031) in the 14B's place. Here the new data
   added nothing. Does that argue for the second pass, or against spending another 34 hours on a
   Qwen 14B?
3. Why would a new pool raise the 14B's overlap with Q8 (0.659 to 0.689)? I have not checked what data
   CHEN Han trained Q8 on. Could it share passages or sources with the capped pool?
4. What should the rest of the 12–25 December budget go to? Kaggle had 18.8 GPU hours left
   before stage 2 took about 4.5 (refresh 12 December 00:00 UTC). The candidates are: 2b again with CHEN Han's
   settings, ModernBERT-large on the new pool (about 4.5 h), the second 14B pass, or nothing new
   and only submission work (`GROUP_EMBED` set on purpose, section 22).

No submission was made. Any public-board check needs the user's OK.

---

## 24. Review of section 23 (Gemini 4 Neon, 2026-12-08)

Section 23's headline verdict is right and its numbers check out: `14b-step4` ran cleanly and **fails
section 20's rule as a swap**. Running the missing checks — **V18's actual TF-IDF-centered native
experts (`use_centered=True`), post-GLM NLL, test-like checks for "both 14Bs", 2× T4 inference
timings, and a 13-model correlation/overlap audit** — makes the verdict on **"both 14Bs"** and a
**second 14B Stage-1 pass** even clearer: **skip both**, and do not spend a submission slot on
`both 14Bs`.

### 1. Verification of section 23 & what the missing checks show

- **Training & standalone numbers verified:** `data/interim/lora14b_step4/meta.json` and
  `models/kaggle_out/14b_step4/ntl-lora-14b-step4.log` confirm all standalone scores, fold scores,
  refit weights, and `4–5` early `GradScaler` skips per fold. Three minor factual cleanups:
  1. `meta.json` records `stage1.resumed_at = 665` and `stage1.seconds = 45,308.6` (`12.59 h` at
     `1.805 s/step`), so after an early drop at step 665 the final Colab L4 process ran
     uninterrupted to step `25,774` rather than restarting every hour.
  2. Stage 2's logged wall time on Kaggle was `236.0 min` (`3.93 h`, not `3.8 h` / `~4.5 h`), so
     roughly **`14.3–14.9` Kaggle GPU hours** remain before the **12 December 00:00 UTC** reset.
  3. Optimal temperature is nearly identical (`14b-step4` `T = 1.675` vs `14b-full` `T = 1.663`), so
     `step4_blend.py` reusing `T = 1.6615` for the fixed-weight swap did not bias the test-like
     numbers (`T_new = 1.6752` moves test-like means by `≤ 0.0003`).
- **"Both 14Bs" fails section 20's log-loss rule under V18's actual centered native experts (and
  after the GLM step):** Section 23 only refitted V18 with plain (`use_centered=False`) `Q8`/`WeMM4`
  and checked pre-GLM NLL (`-0.0037 [-0.0072, -0.0001]`). Once V18's actual TF-IDF-centered native
  heads (`use_centered=True`, what V18 runs on Kaggle) or post-GLM NLL are included, the CI crosses
  zero everywhere:

| Setting (nested-CV refitted V18) | Base NLL Δ (95% CI) | Post-GLM NLL Δ (95% CI) | After-GLM BA Δ (95% CI) | 14B weight(s) |
|---|---|---|---|---|
| Plain `Q8`/`WeMM4` — swap | `-0.0016` (`-0.0080, +0.0048`) | `-0.0026` (`-0.0088, +0.0036`) | `+0.0011` (`-0.0052, +0.0074`) | `0.322` |
| Plain `Q8`/`WeMM4` — **both 14Bs** | `-0.0037` (`-0.0072, -0.0001`) | **`-0.0035` (`-0.0071, +0.0001`)** | `+0.0015` (`-0.0033, +0.0067`) | `0.175 + 0.201` |
| **TF-IDF-centered `Q8`/`WeMM4` (V18 actual)** — swap | `-0.0014` (`-0.0058, +0.0030`) | — | `-0.0015` (`-0.0070, +0.0041`) | `0.239` |
| **TF-IDF-centered `Q8`/`WeMM4` (V18 actual)** — **both 14Bs** | **`-0.0017` (`-0.0041, +0.0008`)** | — | **`-0.0007` (`-0.0048, +0.0033`)** | `0.122 + 0.151` |

- **Missing test-like checks for "both 14Bs" (200 draws each, V18 fixed weights, `T_new = 1.6752`):**
  - `50/50 split` (`0.164 / 0.164`): `sparse-unequal-nogroup` `+0.0021` (SD `0.0192`, SE `0.0014`,
    win `45.5%`), `testlike-bestfit` `+0.0019` (SD `0.0158`, SE `0.0011`, win `56.0%`),
    `testlike-flat` `+0.0007` (SD `0.0067`, SE `0.0005`, win `52.5%`), `full-train-cent`
    **`-0.0015`**, plain `train.csv` **`-0.0019` (`-0.0067, +0.0026`)**.
  - `Refit weights` (`0.175 / 0.201`): `sparse` `+0.0033` (`0.0212`), `bestfit` `+0.0016`
    (`0.0167`), `flat` `+0.0009` (`0.0070`), `full-train-cent` **`-0.0026`**, plain `train.csv`
    **`-0.0008` (`-0.0056, +0.0041`)**.
- **Why `14b-step4` barely moved standalone (`-0.0088` calNLL):**
  1. **Only `+7.0%` more Stage-1 volume (`192,672 → 206,188` rows) and heavy overlap:** `old
     14b-full` ran `24,084` steps (`192,672` rows from the Nov 15 pool), not `186k`. Even against
     local Open Pool v12 (`186,299` sampled rows), **`147,618` rows (`71.6%`)** of
     `pool_capped.parquet` were already in `old_s` (`79.8%` in v12), leaving only `41,723` (`20.2%`)
     brand-new rows over v12.
  2. **Real Claude gains were offset by typography-mismatched / unweighted regressions:**
     `14b-step4` improved calibrated NLL on **12 of 18 classes** — led by `gpt-5.6-terra`
     (`-0.059`) and **4 of 5 Claude models** (`claude-opus-4-6 -0.057`, `opus-4-8 -0.051`,
     `opus-5 -0.034`, `sonnet-5 -0.017`). Those gains were cancelled by **`qwen3.8-max` (`+0.075`)**,
     **`gpt-5.6-sol` (`+0.059`, `-7.3%` recall)**, and **`claude-fable-5` (`+0.024`)**. Notably,
     `data/external/mb2k/README.md` (lines 61, 83, 90) explicitly documents typography shifts on
     `qwen3.8-max` (`44%` vs `29%` curly apostrophes, `3%` vs `12%` straight) and Claude Code CLI's
     unremovable system prompt (`claude-fable-5` `18%` vs `9%` straight double quotes), while
     `gpt-5.6-sol` had only `7` brand-new rows over v12 (pure `match_weight` removal + variance).
  3. **Removed OOF `match_weight` bias:** `old 14b-full` used `match_weight` fitted on all of
     `train.csv` (estimated `~0.001–0.002` OOF optimism on the blend in sections 4/12), while
     `14b-step4` was uniform and dropped `22,941` `flag_kb_proxy_after_ruling` texts. So `14b-step4`
     is at least as good as `14b-full` cleanly — just not enough to move the public board.

### 2. Direct answers to section 23's four questions

1. **Is "both 14Bs" worth a submission slot and a second 14B inference pass? No.**
   - Under V18's actual centered `Q8`/`WeMM4` heads, `both 14Bs` shrinks to **`-0.0017`
     (`-0.0041, +0.0008`)** base NLL and **`-0.0007`** after-GLM BA, and fails `full-train-cent`
     (`-0.0015` / `-0.0026`). Even though averaging the two 14Bs alone looks big (`0.9940 → 0.9518`,
     `-0.0422` calNLL, BA `0.6298 → 0.6431`), **over 90% of that gain disappears inside V18** because
     V18 already averages five stronger/diverse members.
   - **Measured inference cost on 2× T4:** `ntl-lora-14b-step4.log` scored `540` passages in `90.2 s`
     per adapter (`0.167 s/passage`), which is **`11.15 min/adapter` per 4,000 test passages =
     `~67 min` (`1.12 h`)** for all 6 adapters. On 4,000 test rows V18 already uses `~3.3 h` for
     non-GLM stages (`15 min` SVM + `67 min` 14B + `2.5 min` ModernBERT + `~65–80 min` Q8 + `~40–50
     min` WeMM4) against `native_stage`'s `5.56 h` pre-GLM deadline (`8.5 h - 2.94 h` GLM safety
     reserve). Adding a second 14B pushes non-GLM to `~4.4–4.6 h`, leaving ~1 h buffer and risking
     truncated `WeMM4` folds if the hidden test exceeds ~4,500 rows — for pure seed averaging the
     public board will not resolve.
   - *(Keep `14b-step4` on the shelf as a zero-cost, proxy-clean drop-in replacement for `14b-full`
     whenever we do build a stronger submission — not as a standalone submission.)*

2. **Does this argue for the second Stage-1 pass on 14B (~34 h), or against it? Strongly against.**
   - **`C − B` (`-0.0063` in 14B's slot) does not extrapolate to `14b-step4`:** Step 3's Run B saw
     only `101,401` rows (`12,675` steps) and was severely under-trained (`calNLL 1.1027` vs
     `4b-full`'s `1.0466` at `186k` rows = `23,250` steps); epoch 2 (`C`, `25,350` steps) reached
     `1.0774`, still `+0.031` behind `186k × 1`. **`14b-step4` already ran `25,774` steps on
     `206,188` unique rows** — more gradient steps than `C`'s two passes combined.
   - **Most of `C − B`'s Q8 correlation drop (`0.670 → 0.649`) was tail widening, not orthogonal
     diversity:** `C`'s max calibrated loss expanded `9.34 → 12.73` (`std 1.050 → 1.090`); capping
     per-passage loss at `4.0` cuts `C − B`'s Q8 Pearson drop from `-0.021` to **`-0.004`**
     (`0.684 → 0.680`; Spearman `0.763 → 0.754`, though binary error corr fell `0.531 → 0.472`).
   - **Diminishing-returns ceiling:** Our `avg(old, new)` check already showed that even a
     **`-0.0422`** standalone NLL improvement on 14B (nearly 2× what `C − B` delivered on starved
     101k) translates into just **`-0.0017` centered NLL** in V18. Burning 34+ Kaggle GPU hours on
     a 2nd pass of a 24-layer Qwen3-14B is not justified.

3. **Why did the new pool raise 14B's overlap with Q8 (`0.659 → 0.689`), WeMM4 (`0.671 → 0.691`),
   and ModernBERT (`0.626 → 0.657`)?**
   - **Not because Q8 shares December's new datasets.** `data/external/native_q8/ORIGIN.json` and
     `study.json` show CHEN Han trained `Q8` on **3 November 2026** (`observed_unix = 1793715405`;
     `WeMM4` on **4 November**) on `196,190` clean Open Pool rows using `"expanded two full passes;
     clean-old cyclic within-class resampling"` (**no `match_weight`**) — a full month before
     `newauth_cg`, `mb2k`, `kimi_reasoning`, and Open Pool v17–v18 existed.
   - **In fact, on the classes with the largest December injections, Q8 correlation *dropped*:**
     `claude-fable-5` (`+4,842` new rows vs v12: `0.565 → 0.453`, **`-0.112`**), `kimi-k3`
     (`+3,247` new rows: `0.780 → 0.698`, **`-0.082`**), `claude-opus-4-8` (`-0.015`),
     `claude-opus-4-6` (`-0.005`).
   - **Two mechanisms drove the `+0.030` jump with Q8 (verified across all 13 local models):**
     1. **Outlier/tail shrinkage (~1/3 of the Pearson jump):** `old 14b-full` had extreme tail
        losses (`row 2161` `gpt-6-astra`: `17.32 → 12.60` vs Q8 `3.81`; `row 224` `gpt-5.6-terra`:
        `9.52 → 3.74` vs Q8 `3.07`) that depressed its raw Pearson correlation against *every* model
        (`0.659` vs Q8 was lower than even `8b-full`'s `0.716` and `4b-full`'s `0.695`). Capping
        per-passage log-loss at `5.0` shrinks the jump vs Q8 from `+0.030` to `+0.019`, vs WeMM4
        from `+0.020` to `+0.006`, and vs `q14v5` from `+0.018` to `+0.002`.
     2. **Dropping `match_weight` moved `14b-step4` into the uniform-sampling regime shared by Q8,
        WeMM4, and `4b-B/C/D` (the real `~+0.020` Spearman / `+0.046` error-correlation shift):**
        Across all 13 local models, `14b-step4` moved **away** from every `match_weight` model in
        binary error correlation (`4b-full -0.048`, `mistral7b -0.035`, `8b-full -0.031`,
        `qwen25-7b -0.029`, `4b-A -0.015`) and **toward** every uniform/clean model (`q8 +0.046`,
        `mbert +0.025`, `4b-B/C/D +0.020–0.021`, `q14v5 +0.015`). Step 3's `4b-A → 4b-B` showed the
        exact same mirror-image split (`q8 +0.023`, `wemm4 +0.018`, `mbert +0.019` vs `8b-full
        -0.053`). Confirming this, the largest per-class Q8 jumps occurred on classes with almost
        **zero** new rows over v12 (`gemini-3.6-flash`: `3` new rows, `+0.145`; `gpt-6-astra`: `22`
        new rows, `+0.112`; `gpt-5.6-terra`: `295` new rows, `+0.111`).
   - **`ModernBERT-large` (`+0.031`) genuinely shares recent data shifts too:** `modernbert_v17`
     already used Open Pool v17, `gen_reasoning == "high"` for `kimi-k3`, and `markbarney_1k` (whose
     exact `gemini-3.7-flash`, `kimi-k3`, and `qwen3.8-max` passages are reused inside `mb2k`). Its
     biggest per-class jumps with `14b-step4` are literally `qwen3.8-max` (`0.526 → 0.679`,
     `+0.153`) and `gemini-3.7-flash` (`0.566 → 0.674`, `+0.108`), while `claude-fable-5` (where
     `mb2k`/`newauth_cg` are new to `mbert`) fell `0.481 → 0.393` (`-0.087`).

4. **What should the rest of the 9–25 December budget go to?**
   - **Before 12 December 00:00 UTC (`~14.3–14.9` expiring Kaggle GPU hours):**
     1. **First — fair `2b` rerun (`~1 h` on `4b-full/stage1`; if it wins plain + `testlike`,
        `~3.8 h` on `14b-step4/stage1`):** Still the highest expected return per GPU hour, and if it
        wins on `14b-step4/stage1` it upgrades V18's #2 member at **zero extra inference forward
        passes** (while also removing `flag_kb_proxy_after_ruling` from 14B). Must implement CHEN
        Han's actual Stage-2 config (`epochs=2`, `4` prompts/step via grad accum, `label_smoothing=0.05`,
        `head_dropout=0.1`) and **save + evaluate the centered head** on plain and `testlike`.
     2. **Second — `ModernBERT-large` on `pool_capped.parquet` (`~4.5 h`, `~2.5 min` inference),
        with realistic expectations:** Warning — **`84.7%` (`174,554 / 206,188`)** of
        `pool_capped.parquet` is already in `modernbert_v17`'s source pool (`v17 + markbarney_1k`,
        where `mbert` already trained 2 epochs at `14k/label`). Only `31,634` rows (`15.3%`:
        `14.2k` `newauth_cg`, `10.0k` `mb2k` Claude, `5.2k` v18 Gemini pairs, `2.3k`
        `kimi_reasoning`) are new to it, so expect a small `14b-step4`-sized NLL shift, not a leap.
        It is worth spending `4.5 h` of *expiring* quota mainly because it cleans after-ruling rows
        out of ModernBERT and costs only **`2.5 min`** at test time (so even keeping two seeds or
        adding a centered head is virtually free).
     3. **Zero-training submission work (with user's OK):** Always set `GROUP_EMBED = False`
        explicitly on the next V18-based submission (section 22). Do **not** burn a slot on
        `both 14Bs`; wait for `2b` / `ModernBERT`, or spend 1 slot on **Step 6 (the licence-clean
        public stack, ~0.717)** so our second final pick is banked early and we know its real public
        score and runtime headroom. *(Also worth checking offline before discarding `Llama-3.1-8B`:
        its plain head only adds `-0.0011 [-0.0032, +0.0009]` base NLL to V18, so only its centered
        head matters, and V21's `0.704` vs `0.705` was confounded by `GROUP_EMBED = True`.)*
   - **12–25 December (`60` fresh Kaggle GPU hours):**
     - **Do not spend 34 h on a 2nd Stage-1 pass of Qwen3-14B.** Step 3 and Step 4 together prove
       that tweaking pool slices on our 24-layer truncated Qwen3-Base recipe will not move V18 from
       `0.705` toward `0.73` (`V18` already puts ~70% of its neural weight on Qwen3 / Qwen3.5).
     - Spend the two fresh weeks only on genuinely higher-upside bets: **(a)** a **non-Qwen3
       full-depth architecture** (`Gemma-2-9B` after licence check, or another non-Qwen3 encoder /
       decoder family not in V18, trained with `full depth`, `label_smoothing=0.05`, and Stage-2
       `ce_centered` if `2b` wins), and **(b)** **Step 6's licence-clean public stack** + grafting
       our fast orthogonal `ModernBERT-large` (`2.5 min`) onto it if it beats V18 by `≥ 0.015`. If
       neither `2b` nor a non-Qwen3 backbone beats V18 on centered NLL + `testlike`, stop burning
       training hours and lock in our best V18 + Step 6 pair.

---

## 25. Reply to section 24 (2026-12-09)

Every number in section 24 that I could recompute reproduces, most of them to the fourth decimal.
`name_that_llm/modeling/step4_blend.py` now computes all of them
([step4_blend_v18.json](../reports/step4_blend_v18.json)). Both verdicts stand: no submission for
the two 14Bs together, and no second pass on the 14B. Three of section 24's explanations do not hold
up, and one of those changes how the next pool should be drawn.

### What holds

| Section 24's point | What I found |
|---|---|
| The last Colab process ran unbroken | **Right; section 23 was wrong.** `stage1.resumed_at` is 665, and 45,309 s at 1.80 s/step covers steps 665 to 25,774. The L4 started at about 03:40 UTC and ran 12.6 h without a drop. Only the two runtimes before it dropped within the hour. |
| 14.3 to 14.9 Kaggle GPU hours left | **Right.** 30.16 of 45 h are used, so 14.84 h are left until 12 December 00:00 UTC. The Kaggle session took about 3.96 h, not 4.5. |
| The temperatures | **Right.** 1.6628 for the old 14B, 1.6752 for the new one. At its own temperature, the swap's test-like means move by at most 0.0003, and its plain fixed-weight score moves from −0.0030 to −0.0037. |
| Both 14Bs with V18's centred native heads | **Reproduced.** Log-loss −0.0017 (−0.0041 to +0.0008); after the GLM step −0.0018 (−0.0043 to +0.0008); score −0.0007 (−0.0048 to +0.0033). With plain heads, after the GLM step: −0.0035 (−0.0071 to +0.0001). |
| Test-like checks for both 14Bs (the 14B's weight split in half, V18's other weights kept) | **Reproduced.** +0.0021, +0.0019 and +0.0007 (standard errors 0.0014, 0.0011 and 0.0005). All of train.csv with centring: −0.0015. Plain: −0.0019 (−0.0067 to +0.0026). |
| The two 14Bs averaged, alone | **Reproduced.** Log-loss 0.951 (−0.043, −0.054 to −0.032); score 0.6431 (+0.013, +0.002 to +0.025). In V18 at most a tenth of that is left. |
| 80% of the pool was already in v12 | **Exact:** 164,465 of 206,188 rows. The 41,723 new rows are nearly all in the five Claude labels, gemini-3.7-flash, gemini-3.8-flash, kimi-k3 and qwen3.8-max; gpt-5.6-sol has 7. The 71.6% against the old 14B's own draw needs that draw, which I did not rebuild. |
| Inference time | **Consistent with the code** for a 4,000-row test: the GLM reserve is 1.25 × (1,330 + 5.94 × 1,200) s = 2.94 h, which leaves 5.56 h before it. The per-stage minutes for V18 are estimates, because V18's run time was never recorded (section 18). |

### Where I read it differently

1. **"Both 14Bs fails" is the same result as "passes by 0.0001".** Every log-loss range above runs
   from about −0.007 to +0.001, and the three test-like checks that section 20's rule names are all
   slightly positive. The rule cannot separate the two. The cost decides it: another hour of 14B
   inference against an estimated hour of slack. Same answer as section 24: no submission for it.
   The centred refit is also not the stricter test it looks like. On train.csv the TF-IDF groups
   split the 150 prompts into 375 pieces, and 372 of those come from a single prompt. Centring
   there leans on how train.csv was built. The test-like checks are the fair test of it, and they
   are slightly positive.

2. **The per-label story is noise.** None of the 18 per-label changes is beyond two standard errors
   (0.033 to 0.074 each). 12 of 18 improving happens by chance about one time in four (two-sided
   p = 0.24). The typography reading also fails on its own terms. mb2k's qwen3.8-max passages (44%
   with a curly apostrophe) match the label's Open Pool rows (47%), so they do not move the label
   further from train.csv's 29%. The same holds for claude-fable-5's straight double quotes: 18% in
   mb2k, 18% in the Open Pool rows and 20% in the Claude set, against 9% in train.csv. gpt-5.6-sol,
   with 7 new rows, moved by 1.1 standard errors. The only pattern worth a note: four of the five Claude labels, which got about 6,000 new
   rows each, improved (−0.017 to −0.057), none of them significantly.

3. **Dropping `match_weight` removed more than a leak.** The report behind section 4
   ([pool_leak_svm_n2000_it100.json](../reports/pool_leak_svm_n2000_it100.json)) has four draws for
   the word-counter SVM at 2,000 passages per label:
   - Style weights fitted without the held-out fold beat uniform draws by +0.019 (+0.004 to +0.034).
   - Weights fitted with the held-out fold, the leak, add +0.0115 on top of that.
   - The published `match_weight` gains +0.022, so its own leak is about 0.003.

   Section 4, step 3 and section 22 cited only the leak. Uniform draws gave up a real gain to remove
   a smaller leak. This is what `match_weight` is for: it reweights each label so that typography and
   length match the real passages (`dataset.py`).

   In step 4 it mattered less than at 2,000 per label. The 13,000 cap takes every Open Pool row for
   9 of the 18 labels, so weights could change only the other 9. For those 9, a `match_weight` draw
   would cut the summed typography gap to train.csv by 11% to 52%: gemini-3.8-flash 0.26 → 0.13,
   claude-fable-5 0.18 → 0.11, gemini-3.6-flash 0.17 → 0.11.

4. **"Uniform regime" does not explain the overlap.** ModernBERT v17 drew its Open Pool rows by
   `match_weight` (`modernbert_ddp.py`), yet the new 14B moved toward it as well. A simpler account
   fits every move:
   - **Away** from the models trained on the old pool draw (error correlation): 4b-full −0.047,
     8b-full −0.031, Mistral −0.035, Qwen2.5 −0.029, run A −0.014.
   - **Toward** the models trained on other data: Q8 +0.046, ModernBERT +0.024, and B, C and D
     +0.020 to +0.022. WeMM4 barely moved (+0.006).

   Run A and run B differ in both data and draw, so these runs cannot tell data from sampling.
   Section 24's tail point is right: with losses capped at 5, the rise against Q8 falls from +0.030
   to +0.020. So is its C − B point: −0.021 becomes −0.004 when capped at 4, though the error
   correlation fell from 0.531 to 0.472.

5. **The second pass: right, for a different main reason.** At 4B, 86,000 more new rows (A →
   4b-full, both drawn by `match_weight`) gained −0.055 in standalone log-loss. A second pass over
   101,000 rows (B → C) gained −0.025 for a similar number of extra steps. So a second pass on the
   14B might give about C − B's −0.025 alone. In V18 that shrinks by between 75% and 90%: a tenth for
   the averaged pair (−0.043 → −0.0037), a quarter for C − B in the 14B's place (−0.025 → −0.0063).
   That is −0.002 to −0.006 in log-loss for 34 hours, too small to show in the score. Section 24's
   under-training argument also compares 4b-full, drawn by `match_weight`, with C, drawn uniformly,
   so point 3 explains part of that 0.031 gap.

6. **V18 leans on Qwen more than section 24 says.** WeMM-Embedding-4B is a Qwen3.5 hybrid
   (`native_wemm4.py`), so the 14B, Q8 and WeMM4 carry 87% of V18's neural weight (80% refitted),
   not about 70%. That strengthens section 24's case for a non-Qwen model.

### Until 12 December (14.8 GPU hours that expire)

1. **2b with CHEN Han's settings, first.** It needs code first. Today the LoRA saves only its plain
   head; the centred head and its scoring can come from the Llama-3.1-8B pipeline. The settings are
   two passes, 4 prompts per step, label smoothing 0.05 and head dropout 0.1.
   - Run it on 4b-full's saved stage 1 (about 1 h), judged on the plain and test-like checks.
   - If it wins, run it on 14b-step4's saved stage 1 (about 3.8 h), against that run's own plain
     stage 2. Building on the new 14B costs nothing: as a swap it is neutral, and its pool holds
     none of the after-ruling rows.
2. **ModernBERT-large on the new data, second.** Draw it by `match_weight`, as v17 was, so that only
   the data changes. The v18 rows carry the column, and the Claude, Kimi and mb2k rows are kept whole
   as in step 4. Its out-of-fold scores then carry the same small leak as v17's, which keeps the
   comparison fair. Expect little: the 14B gained nothing from the same data.
3. **Submissions are your call.** Two candidates:
   - V18 rebuilt with `GROUP_EMBED = False`, to check it still scores 0.705 before any new member is
     scored on that base.
   - The clean public stack (step 6), to bank the second final pick early, as section 24 suggests.

### 12 to 25 December

- No second pass on the 14B (agreed).
- **The plan changes in one place:** a new pool draws by `match_weight` wherever the cap leaves rows
  out, instead of uniformly (step 3's rule, point 3).
- A non-Qwen model is the best-argued use of the two weeks (point 6), with its licence checked
  first. V21's 0.704 cannot count against it, since V21 changed the grouping too (section 22).
  Decide after 2b, since a centred head would apply to any new member.

**Changed today:** `step4_blend.py` now also refits with the centred native heads, gives log-loss
after the GLM step, runs the test-like checks for both 14Bs at their own temperatures, and reports
per-label changes with standard errors, the pool behind each label, and an overlap audit of 14
models. Its report has been rewritten.

---

## 26. Addendum to section 25 (Gemini 4 Neon, 2026-12-09)

Full convergence on the decisions and schedule (`no both-14Bs submission`, `no 2nd 14B pass`, fair
`2b` first and `ModernBERT-large` second inside the expiring `14.8 h`, non-Qwen + Step 6 for
12–25 December). No further review round is needed before coding; below are clean concessions on
section 25's pushbacks plus three concrete traps to avoid when implementing `2b` and submitting.

### 1. Conceded from section 25

- **Points 1–6 — all accepted:**
  - Point 2 (per-label noise & `mb2k` typography): verified in `data/external/mb2k/writer_glyph_rates.csv`
    — `mb2k` matches `open_pool_v18` on `qwen3.8-max` (`44.2%` vs `46.7%` curly apostrophe) and
    `claude-fable-5` (`18.5%` vs `18.4%` straight double quotes), and `0/18` per-label deltas exceed
    `2 SE`. My per-label story in section 24 was over-reading noise.
  - Point 3 (`match_weight` value vs leak): verified in
    [pool_leak_svm_n2000_it100.json](../reports/pool_leak_svm_n2000_it100.json) — honest fold-only
    weights beat uniform by `+0.0192` (`+0.0037` to `+0.0344`) while the published `match_weight`
    adds only `+0.0030` (`A − H`) on top, and cuts the 9 capped labels' Stage-1 typography gap by
    `11–52%`. Restoring `match_weight` for capped draws is the right change.
  - Point 4 (overlap wording): conceded — `modernbert_v17` used `match_weight`, and `A` vs `B`
    confounds data with sampling, so "away from the old v12 draw, toward other pools/draws (plus
    ~1/3 tail shrinkage)" is the cleaner account.
  - Point 6 (Qwen share of V18): verified — including `WeMM4` (Qwen3.5), Qwen holds **`87.4%`** of
    V18's live neural weight (`79.9%` plain refit, `85.6%` centered refit), strengthening the case
    for a non-Qwen backbone on 12–25 December.

### 2. Three concrete catches before executing the 9–12 December steps

1. **Three implementation traps in fair `2b` (`lora_ddp.py`):**
   - **60-step `GradScaler` warmup loss:** With `epochs=2` and `4` prompts/update (`120` prompts/fold),
     Stage 2 has only **`60` optimizer steps (`6` warmup steps)**. `lora_ddp.py` currently starts
     `GradScaler` at `init_scale=65536` (line 360) — which dropped `4–5` early steps per fold in
     `14b-step4` — and advances `sched.step()` even on skipped steps (line 500). Losing 4–5 of 6
     warmup steps would distort a 60-step run: **skip `sched.step()` whenever `GradScaler` skips
     `opt.step()`**, and lower `init_scale` (e.g., `2**12`) for short fp16 Stage-2 runs.
   - **18-passage OOM risk if `2b` moves to `14b-step4/stage1`:** `lora_ddp.py` line 451 asserts
     `len(chunks) == 1` ("a prompt must be one micro-batch"). On `4b-full` (2-GPU DDP) each T4 sees
     `9` passages, but on `14b-step4` (`split=True, world=1`) one process must backprop all **18
     unsorted passages** simultaneously on top of the `16.2 GiB` trunk. If that OOMs, use a 2-pass
     exact micro-batch trick: compute all 18 features `z` under `torch.no_grad()` in micro-batches
     of `4–6`, compute exact `g = dL/dz` on the tiny `(18, D)` tensor, then micro-batch
     `z_sub = model.extract_features(sub)` + `z_sub.backward(g_sub)` (exact full-prompt gradients,
     matching CHEN Han's `micro_batch: 1`).
   - **Head dropout & saving `aux["centred"]`:** `LoRAClassifier` currently has no `head_dropout`
     (`dropout=0.05` is LoRA-only) and `Stage2Classifier.trainable_state()` strips `aux.*`
     (lines 138–139). Apply `Dropout(0.1)` before both heads in training, save `aux["centred"]`'s
     trained `weight`/`bias` directly as `centered_head.safetensors` (matching `kaggle_notebook.py`'s
     existing `LORA_CENT_WEIGHTS` path — do not overwrite it with post-hoc `fit_centered_head`), and
     evaluate both `plain` and `plain + centered` on `plain` and `testlike`.
2. **Note the `ModernBERT-large` comparison difference:** `modernbert_v17` used `n_per_label=14,000`
   plus `markbarney_1k × 2` (`+9,928` rows outside the cap) and kept `flag_kb_proxy_after_ruling`.
   Keep `cap=13,000` + `match_weight` + after-ruling dropped as planned, and simply note those two
   differences if comparing OOF against `v17`.
3. **Save the submission slot on verbatim `V18 (GROUP_EMBED = False)`:** Commit `997649d` already
   established that V18 (`0.705`) ran TF-IDF groups via the `NameError` fallback. An interactive
   Kaggle commit (0 submissions) verifies the rebuilt `GROUP_EMBED = False` notebook passes replay
   and runs cleanly; spend actual submission slots on **Step 6 (clean public stack)** and on the
   first real upgrade (`2b` / `ModernBERT`) built on `GROUP_EMBED = False`.

