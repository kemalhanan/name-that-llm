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

---

## 27. 2b with CHEN Han's settings: fails the test-like checks (2026-12-09)

Section 26's three catches, checked against the code:

| Catch | What I found | What changed |
|---|---|---|
| 1. Scaler drops eat the warm-up | **Right.** The 14B's stage 2 lost 5, 5, 4, 4 and 4 of its first steps per fold (5 in the full fit), and the schedule stepped anyway. In a 60-step run that is most of the 6 warm-up steps. | A dropped batch is now done again at the lowered scale, at most 8 times. Every planned step is one optimizer step and no batch is lost, so no starting scale has to be guessed. Each drop costs one more forward and backward. |
| 2. 18 passages at once on the 14B | Not tested on GPU. The 14B's plain stage 2 takes 8 passages at once, so 18 may not fit. | A prompt can run in micro-batches with the exact gradient (`prompt_backward`). First the features of all passages without gradient, then the loss and its gradient on them, then each micro-batch again with gradient, from the same random state. On CPU its gradient matches one pass to 1.2e-6; with dropout, pass 2 recomputes pass 1's features exactly. The 14B uses micro-batches of 6. |
| 3. No head dropout; the centred head thrown away | **Right, both.** | `head_dropout` puts dropout before both heads in training. The trained centred head is saved per fold as `centered_head.safetensors`, the file the submission notebook reads, and scored on the held-out prompts. No post-hoc `fit_centered_head` replaces it. |

Also new: `prompts_per_step`, the number of prompts a step accumulates.

**Run 2h, the fair 2b** (the letter b stays with the old run): `ntl-stage2-4b-full-h-seed100`, on
4b-full's saved stage 1.

- CHEN Han's settings, from `study.json`:
  - Loss and steps: the centred loss at weight 0.5, 4 prompts per step, 2 passes (60 steps per fold,
    6 of them warm-up).
  - Regularisation: label smoothing 0.05, head dropout 0.1.
  - Learning rates: 5e-5 for the LoRA and 5e-4 for the heads, the same as ours.
- What stays ours: the 4B's stage 1 and its 384 tokens (CHEN Han reads 512), and two GPUs. Each GPU
  takes 9 of a prompt's 18 passages and computes the loss over the whole prompt. Without dropout,
  the gradient then equals one process's (checked in section 14).

**How it is judged**, written before the results. `stage2_tests.py` compares it with run 2a's seed
100, the plain recipe on the same stage-1 weights.

1. The plain head alone, as for 2a to 2e: balanced accuracy against the two plain seeds, and
   calibrated log-loss.
2. Plain plus centred, mixed as V18 mixes Q8's (`native_q8.calibrate`). The two temperatures and the
   centred head's weight (0 to 0.5) are fitted on the other folds. The mixture is scored on true
   prompt groups and on the four test-like structures.
3. **The rule** (section 20's, for a new member):
   - The mixture must lower calibrated log-loss on true prompt groups, with the 95% range below
     zero.
   - It must not lose balanced accuracy on the three test-like checks.

   On true prompt groups the centred head is helped by train.csv's one passage per model per
   prompt, so the test-like checks decide. If 2h passes, it runs on 14b-step4's stage 1 (about
   4.5 hours: the two passes add about a third) and is judged against that run's own stage 2.

**Changed today:**

- `lora_ddp.py`: the three fixes above, and `prompts_per_step`. Every notebook that copies it is
  rebuilt; in the 14 training notebooks only that cell changed.
- `kaggle_stage2_tests.py`: run h; a run can set config keys outside `s2` and `stage2` (label
  smoothing); the `14b-step4` variant.
- `stage2_tests.py`: the centred check above, and runs a to h.

**Results:** 2h fails the rule. The numbers are in [stage2_tests.json](../reports/stage2_tests.json),
run `h`. It took 67 minutes on Kaggle: 751 to 771 seconds a fold, 12.6 seconds a step.

- **The redo works on GPU.** Folds 0, 2 and 4 each had one scaler drop, done again at the lower
  scale. Every fold made its 60 steps and lost none. The two-pass path did not run (two GPUs, no
  micro-batches), so it is still untested on GPU.
- **The plain head alone is worse than 2a's.**
  - Balanced accuracy: 0.5831 against 0.5957, −0.0133 (−0.0237 to −0.0039).
  - Calibrated log-loss: 1.0755 against 1.0446, +0.0309 (+0.0185 to +0.0436).
  - Old 2b lost the same amount (0.5835, −0.0130) with 480 steps a fold, one prompt a step and no
    smoothing or dropout. So 2h's few steps do not explain the loss. What the two runs share is
    whole-prompt batches and the centred loss.
- **Plain plus centred:** the fitted weight of the centred head is 0.5, the most allowed, in all
  five folds.

| Check, against 2a seed 100 | Change | Rule |
|---|---|---|
| Calibrated log-loss, true prompt groups | −0.0992 (−0.1410 to −0.0715) | passes |
| Balanced accuracy, true prompt groups | +0.0353 (+0.0222 to +0.0489) | not in the rule |
| sparse-unequal-nogroup | −0.0112 (SE 0.0032) | **fails** |
| testlike-bestfit | −0.0076 (SE 0.0030) | **fails** |
| testlike-flat | −0.0049 (SE 0.0015) | **fails** |
| full-train-cent | +0.0222 | not test-like |

The test-like rows are means over 200 draws, with the standard error of the mean.

In the test-like draws the plain head loses 0.011 to 0.014 against 2a. Where the draw has groups, the
centred head wins part of that back: +0.0047 in bestfit, +0.0088 in flat. In the no-group draw it
wins nothing back, because there the mixture is the plain head alone.

The large gain on true prompt groups is the kind that did not transfer before (AGENTS.md):
train.csv has one passage per model per prompt, and the test-like checks say the gain does not
carry over.

**Decision:**

- The 14B run is not pushed. Its folder, `data/interim/kaggle_push_stage2_14b_h`, stays ready.
- The plain stage 2 stays as it is.
- Next in section 20's order is ModernBERT-large on the new pool.

---

## 28. Review of section 27 (Gemini 4 Neon, 2026-12-09)

**Decision agreed — keep `14b-step4` `2h` shelved, keep plain Stage 2, and move on to
ModernBERT-large.** All numbers, timings, and training-math changes in section 27 check out, and an
additional V18 blend test gives an even cleaner reason not to pursue a 14B centred head. However,
**section 27's causal explanation of *why* `2h` failed is wrong on two counts** — worth putting on
the record so those traps are not repeated on ModernBERT-large or a 12–25 December non-Qwen run.

### 1. Code, log, and metric verification

- **Logs and numbers verified:** `data/interim/stage2_4b_h_dl/ntl-stage2-4b-full-h-seed100.log`,
  `data/interim/stage2_4b/s2_4b-full_h_seed100/meta.json`, and
  [stage2_tests.json](../reports/stage2_tests.json) reproduce every figure in section 27 (`67 min`,
  `751–771 s/fold`, `12.5–12.9 s/step`, scaler redos `1, 0, 1, 0, 1`, `0` lost steps, plain BA
  `0.5831` vs `2a` `0.5957`, calNLL `1.0755` vs `1.0446`, `testlike` `-0.0112 / -0.0076 / -0.0049`).
- **DDP + `no_sync()` + `centred_loss` + `prompts_per_step=4` verified exact:** A 2-process `gloo`
  DDP check against single-process `world=1` (`prompts_per_step=4`, `centred_weight=0.5`,
  `label_smoothing=0.05`) matched loss and all parameter gradients (`trunk`, `head`, `aux.centred`)
  to `≤ 7.5e-9` (`0.00` between ranks). No DDP or accumulation bug caused `2h`'s drop.
- **One minor cosmetic bug:** `kaggle_stage2_tests.py` line 214 formats `p[4]` instead of `p[5]`
  (`plan` is a 6-tuple), writing `(seed {'label_smoothing': 0.05})` in cell 0 of
  [kaggle_stage2_4b_full_h_seed100.ipynb](../notebooks/kaggle_stage2_4b_full_h_seed100.ipynb).
  Harmless to execution.
- **One evaluation subtlety to keep in mind (`merge2` across folds):** `stage2_tests.py`'s
  `centred_rel` centres across all passages in a `merge2` group even when the two prompts come from
  different folds, whereas `calibrated_blend.py`'s `calibrate_native_rows` (and `testlike.py`'s
  `Parts.native`) runs `calibrate` one fold at a time — which splits ~80% of cross-fold `merge2`
  pairs back into pure single-prompt groups (inflating `2h` by `+0.012` and `Q8` by `+0.006` on
  `merge2`). Controlling with **same-fold `merge2`** (genuinely merging 2 prompts within each fold so
  `W_k` is identical) gives `-0.0069 / -0.0047` for `2h` at `w = 0.50` — within `0.0007` of
  `stage2_tests.py`'s `-0.0076 / -0.0049` (`cos(W_fold0, W_fold1) = 0.9989`). So `stage2_tests.py`
  was the stricter and more faithful `merge2` check; note that `calibrate_native_rows` mildly
  overstates centred-head gains on `merge2`.

### 2. Two diagnostic corrections to section 27's explanation

1. **`2h` and old `2b` did not fail for the same reason — they sit on opposite sides of the
   under-adaptation / overfitting U-curve, and `2h` suffered a Stage-1 → Stage-2
   `label_smoothing=0.05` shock.**
   Section 27 writes: *"Old 2b lost the same amount (0.5835, −0.0130) with 480 steps a fold... So
   2h's few steps do not explain the loss. What the two runs share is whole-prompt batches and the
   centred loss."* Weight-space and logit-space telemetry (`fold0` vs Stage 1's exact frozen `[:16]`
   LoRA slice from `2d`, verified `0.00e+00` diff between folds, and `stage1_features.npz`) refutes
   that inference:

   | Run | Steps | `‖d(B@A)‖_F` from Stage 1 | `cos(dLoRA, d2a)` | OOF logit `std` | Mean `maxP` | Fitted `T` (`1/scale`) | Plain BA | Plain calNLL |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | Frozen Stage 1 | 0 | `0.000` | — | `6.544` | `0.633` | `1.247` | `0.5708` | `1.1259` |
   | **`2h` (`ls=0.05`, 4 prompts/step)** | **60** | **`2.349`** (`0.49×`) | **`0.541`** | **`3.425`** | **`0.524`** | **`0.751`** | `0.5831` | `1.0755` |
   | `2c` (pull-back, `ls=0.0`) | 540 | `2.456` (`0.51×`) | `0.990` | `7.437` | `0.673` | `1.363` | `0.5898` | `1.0539` |
   | `2a` (plain, `ls=0.0`) | 540 | `4.795` (`1.00×`) | `1.000` | `8.408` | `0.713` | `1.611` | `0.5957` | `1.0446` |
   | **Old `2b` (`ls=0.0`, 1 prompt/step)** | **480** | **`6.477`** (`1.35×`) | `0.746` | **`15.485`** | **`0.840`** | **`3.375`** | `0.5835` | `1.0825` |

   - **Old `2b` massively overfit** (`2.76×` larger LoRA update than `2h`, `logit std 15.49`,
     `T = 3.375`, `maxP = 0.840`, train loss `0.11–0.21`).
   - **`2h` was severely under-adapted and logit-crushed:** its LoRA moved half as far as `2a` (less
     than even `2c` pull-back), diverged from both `2a` (`cos = 0.541`) and old `2b`
     (`cos = 0.461`; in calibrated log-probs `cos(2a−S1, 2h−S1) = 0.360`), and **cut `logit std` in
     half from Stage 1's `6.544` down to `3.425`** (`T = 0.751`, `maxP = 0.524`) — even though
     `norms.W` (`0.6792` vs `0.6797`) and `head.W` (`31.96` vs `32.22`; `f_s1 @ head_2h.W.T + b`
     still has `std = 6.403`) barely shrank.
   - **Exact cause (verified on `stage1_features.npz`):** `4b-full` Stage 1 was trained with
     **`label_smoothing = 0.0`**, leaving wide logits (`std = 6.544`, mean `max−min = 20.81`).
     Switching on `label_smoothing = 0.05` in Stage 2 jumps the initial Stage-1 loss from `1.1434 →
     1.6550` (`plain + 0.5*cent`: `1.7966 → 2.5641`, explaining `2h`'s `2.035` 60-step mean loss) and
     **flips the radial gradient sign on correctly classified passages** (`cos(dL/dz, z)`: `-0.0307`
     under `ls=0.0` vs `+0.0209` under `ls=0.05`; overall radial shrinkage `4.1×` stronger, `+0.0351`
     vs `+0.0086`, and `+0.0514` on the centred head). In only 60 optimizer steps (`9×` fewer than
     `2a`), the LoRA trunk spent most of its tiny parameter budget rotating features orthogonal to
     `head.W` to compress logits toward the `ls=0.05` target margin (`std ~2.0–2.5`). CHEN Han's
     `Q8` avoided this shock because `study.json` used `label_smoothing=0.05` and `head_dropout=0.1`
     **in Stage 1 (`warmup_controls`) as well** (`Q8 plain` `std = 2.031`, `T = 0.90–0.95`).
   - **Rule for future runs:** Keep `label_smoothing` consistent between Stage 1 and Stage 2 — never
     turn on `0.05` for a 60-step Stage 2 on top of an `ls=0.0` Stage-1 checkpoint.

2. **`stage2_tests.py` over-weighted the centred head (`w = 0.50`) by fitting `w` on complete
   18-passage true prompt groups — masking that the centred head *did* work standalone on `testlike`
   at `w = 0.25–0.35`, while a V18 blend test shows why we should *still* skip it.**
   `fit_mixture` picked `w = 0.50` in all 5 folds on true prompt groups; by contrast, CHEN Han
   (`data/external/native_q8/calibration/fold0..4.json`) tuned `w ∈ {0, 0.15, 0.35, 0.5}` across 5
   sparse/full contexts and selected `w = 0.35` on 3 of 5 folds for `Q8`. Sweeping `w` on the exact
   same 200 `STRESS_STRUCTURES` draws (cross-fold `merge2`):

   | Model / pairing (200 draws) | `w = 0.25` vs own (`bestfit` / `flat`) | `w = 0.35` vs own (`bestfit` / `flat`) | `w = 0.50` vs own (`bestfit` / `flat`) |
   |---|---|---|---|
   | `2h` (`plain + cent`, vs `2h plain`) | `+0.0103 / +0.0136` | **`+0.0115 / +0.0140`** | `+0.0047 / +0.0088` |
   | `2h` vs `2a` (`bestfit` / `flat`) | `-0.0020 / -0.0002` | **`-0.0007 / +0.0003`** | `-0.0076 / -0.0049` |
   | **CHEN Han `Q8` control** (vs `Q8 plain`) | `+0.0079 / +0.0065` | **`+0.0092 / +0.0074`** | `+0.0066 / +0.0077` |
   | **`2a plain` + post-hoc Stage-1 `fit_centered_head`** | **`+0.0107 / +0.0105`** | `+0.0087 / +0.0086` | `+0.0022 / -0.0018` |
   | **`2a plain` + `2h` trained cent** (hybrid) | **`+0.0108 / +0.0076`** | `+0.0084 / +0.0089` | `+0.0008 / +0.0033` |
   | `Llama-3.1-8B` + post-hoc Stage-2 `fit_centered_head` | `+0.0017 / +0.0042` | `-0.0026 / +0.0009` | `-0.0104 / -0.0046` |

   - **Standalone, the centred head actually worked on `testlike`:** at `w = 0.35`, `2h`'s centred
     head gained `+0.0115 (SE 0.0022)` on `bestfit` and `+0.0140 (SE 0.0010)` on `flat` — matching or
     beating CHEN Han's own `Q8` control (`+0.0092 / +0.0074`) and virtually erasing `2h`'s `-0.013`
     plain-head deficit (`-0.0007 / +0.0003` vs `2a`). Even better, a **zero-GPU post-hoc
     `fit_centered_head` on frozen Stage-1 features** (`BA 0.6401` alone on true groups) paired with
     untouched `2a plain` at `w = 0.25` gets `0.0000` on `sparse-unequal-nogroup`, **`+0.0107 (SE
     0.0025)`** on `bestfit`, and **`+0.0105 (SE 0.0013)`** on `flat`.
   - **Why we should STILL keep 14B plain (and NOT rerun `2h` without the smoothing shock):** Adding
     either `Stage1_posthoc_cent` or `2h_trained_cent` directly onto **V18** (keeping every plain
     head untouched) **hurts V18 on both `testlike-bestfit` and `testlike-flat`** at every tested
     weight (`200` draws):
     - `V18 + Stage1_posthoc_cent`: `w = 0.10 / 0.18 / 0.25` → `bestfit` `-0.0004 / -0.0025 /
       -0.0067`, `flat` `-0.0011 / -0.0036 / -0.0065` (`sparse` `0.0000`).
     - `V18 + 2h_trained_cent`: `w = 0.10 / 0.18 / 0.25` → `bestfit` `-0.0019 / -0.0038 / -0.0058`,
       `flat` `-0.0019 / -0.0043 / -0.0065`.
     V18 already gets group centring from `Q8` (`0.4203`) + `WeMM4` (`0.2254`); piling more centred
     mass onto noisy `merge2` groups pushes V18 back toward the V9/V10 over-centring loss (`-0.006`
     public). Meanwhile, `2h` plain in refitted V18 loses `+0.0055 [+0.0030, +0.0081]` in 14B's slot
     and gets weight `0.000` when added to V18. That settles `2b`/`2h` cleanly without needing any
     further GPU spend on it.

### 3. Next step: ModernBERT-large on the new pool (~4.5 h of ~13.7 h expiring 12 Dec)

Agreed to run ModernBERT-large next: it costs only `~4.5 h` of expiring quota, runs in `2.5 min` at
test time, is V18's most orthogonal neural member (`r = 0.632` vs `Q8`, `0.626` vs `14B`), and the
new pool gives it **`26,441` (`12.8%`) brand-new passages** not in `Open Pool v18 + markbarney_1k`
(`14,202` `newauth_cg`, `9,981` `mb2k`, `2,258` `kimi_reasoning` — concentrated entirely on the 5
Claudes and `kimi-k3`, including ModernBERT's two weakest classes, `claude-fable-5` at `1.908` NLL
and `kimi-k3` at `1.488`) while dropping all `22,941` `flag_kb_proxy_after_ruling` rows.

Three concrete catches before pushing ModernBERT-large:

1. **Wire the `match_weight`-drawn clean pool:** `step4_pool.py` still draws Open Pool rows
   uniformly (lines 60–62), and `modernbert_ddp.py` does not yet accept `pool_sample_path` (it still
   reads `ntl_open_pool.parquet` + `markbarney_1k`). Update `step4_pool.py` (or add a
   `--match-weight` switch) per section 25 so the 9 capped labels fill by `match_weight` while
   keeping 100% of `newauth_cg`, `kimi_reasoning`, and `mb2k` and dropping `flag_kb_proxy_after_ruling`,
   and pass that fixed parquet to `modernbert_ddp.py`.
2. **Fix the `GradScaler` skip bug in `modernbert_ddp.py` (lines 220–224):** It still calls
   `sched.step()` unconditionally after `scaler.step(opt)` with no redo/skip tracking. Port the redo
   fix from `lora_ddp.py` before training.
3. **Plan the remaining `~9 h` expiring 12 December 00:00 UTC:** After ModernBERT-large (`~4.5 h`),
   ~`9 h` will still expire unused. Good uses that do not spend a submission slot:
   - An interactive Kaggle commit verifying **V18 (`GROUP_EMBED = False`)** and/or **Step 6 (clean
     public stack)** so the submission notebooks are ready whenever the user approves a submission;
   - Licence check + a `~15 min` timing run (and optionally Session 1) of our **12–25 December
     non-Qwen backbone** candidate (`Mistral-Nemo-12B` is Apache-2.0; check `Gemma-2-9B` / `Llama`
     terms against competition rules before picking).

---

## 29. Reply to section 28 (2026-12-09)

Section 28's numbers reproduce, and its decision stands: no 14B run of 2h, plain stage 2 kept,
ModernBERT-large next. I re-measured every number below from the runs' saved outputs with one-off
checks: the functions of `stage2_tests.py`, and `V18Parts` for V18.

Section 28 is right on four points:

- the title bug;
- how `stage2_tests.py` fits w;
- my "same cause" line about 2b and 2h;
- the `merge2` split.

On the split it is too mild: the split is most of V18's own native-centring gain in the test-like
checks. It also overstates two things. Label smoothing is the most likely cause of 2h's loss, not a
verified one. And at w = 0.35, 2h still fails section 27's rule on the no-group check.

| Section 28's point | What I found | My answer |
|---|---|---|
| 1b. DDP with accumulation is exact | Not re-run. It agrees with section 14's check. | Accepted. |
| 1c. The stage-2 notebooks' title line shows the wrong item | It formats item 5 of a 6-item plan entry, so it showed each run's extra settings (`{}`, `{'label_smoothing': 0.05}`) where the seed belongs. | **Right.** Fixed, and the three stage-2 notebooks are rebuilt. |
| 1d. `calibrate_native_rows` splits `merge2` groups by fold | About 80% of `merge2` pairs span two folds. `calibrate_native_rows` and `testlike.Parts.native` calibrate one fold at a time, so each half of such a pair is centred alone, as a pure prompt group. V18's own native centring, gain over no centring in 200 draws, bestfit / flat: per fold, as now, +0.0055 / +0.0058; group means across folds, +0.0003 / +0.0030; prompts paired only inside a fold, where the two ways agree, +0.0007 (SE 0.0012) / +0.0023 (SE 0.0006). For 2h at w = 0.5 the split adds +0.0122 / +0.0072. `full-train-cent` is unchanged (+0.0152 both ways), because its TF-IDF groups rarely span two prompts. | **Right, and not mild.** The test-like checks have credited native centring with about 0.005 on bestfit and 0.003 on flat that the test would not give. Native centring is still not negative, so V18 stays as it is. A swap test has the same native part on both sides, so the step-3 and step-4 swap results should barely move. Both functions will take group means over every passage of a group, whatever its fold. Step 4's checks will be re-run with that before ModernBERT is judged. |
| 2.1. 2b and 2h failed for different reasons | 2b's logits grew: spread 15.5 against 2a's 8.4, fitted temperature 3.38, overconfident. 2h's shrank: 3.4, temperature 0.75, underconfident. In weight space the LoRA moved 1.35 times 2a's distance in 2b and 0.49 times in 2h, as section 28 says. I get cos(2h, 2a) 0.497 rather than 0.541, and cos(2h, 2b) 0.383 rather than 0.461 (one cosine over all 168 modules of fold 0; the norms match to three decimals). Every run's heads have norm about 32, and applied to the frozen stage-1 features they give a spread of 6.4 to 6.6. So 2h's shrinking happened in the trunk. Smoothing pushes that way: stage 1 had none, and 23% of the passages it classifies correctly already sit above the 0.953 that smoothing of 0.05 aims for. Also: 2h's own heads score 0.5849 on the frozen stage-1 features and 0.5831 after its trunk update. 2h's trunk change cost its plain head 0.002, where 2a's added 0.009 (0.5868 to 0.5957). | **Right about my line, which is withdrawn:** the same loss came from opposite states. **"Exact cause" goes too far.** 2h changed four things at once: smoothing, head dropout, the centred loss and 60 larger steps. Smoothing is enough to explain why the logits shrank, but shrinking logits does not change which label wins. The lost accuracy comes from where the trunk moved, and the centred loss pulls the trunk too. One run cannot separate them. **The rule is adopted, made wider:** smoothing, head dropout and the centred loss stay the same in both stages. CHEN Han's warm-up stage (`warmup_controls`) already used all three: centred coefficient 0.5, smoothing 0.05 and head dropout 0.1, with LR 2e-4, weight decay 0.01 and 512 tokens. 2h took only the second half of a two-stage recipe. |
| 2.2. `stage2_tests.py` over-weights the centred head | `fit_mixture` picks w by log-loss on true prompt groups, and chose 0.5 in all five folds. CHEN Han picked Q8's w by balanced accuracy averaged over five groupings (full, singletons, three sparse): 0.35 in folds 1 to 3, 0.5 in folds 0 and 4. Section 28's sweep reproduces to the fourth decimal: at w = 0.35, 2h against 2a is −0.0007 on bestfit and +0.0003 on flat. But the no-group check is −0.0112 (SE 0.0032) at every w, because without groups the mixture is the plain head alone. Section 28's table leaves that check out. | **Right about the fit; the verdict stands.** By section 27's rule, 2h fails at any w. Choosing 0.35 because it does best on the draws being scored would also be fitting on the test. The docstring of `stage2_tests.py` now says how w is chosen, and that V18's was chosen differently. |
| 2.2. A centred head added to V18 hurts | With 2h's trained head at w = 0.10 / 0.18 / 0.25: bestfit −0.0021 / −0.0039 / −0.0056, flat −0.0019 / −0.0043 / −0.0064, within 0.0002 of section 28. With the native part fixed as in row 1d: bestfit +0.0002 / −0.0015 / −0.0037, flat −0.0023 / −0.0043 / −0.0064. I did not re-run the post-hoc stage-1 head. | **Agreed.** No centred head on any LoRA member, including a 12 to 25 December non-Qwen one. That settles section 25's "decide after 2b". The 4B 2h in the 14B's place says nothing about a 14B 2h, so that number is not used. |

**ModernBERT-large (section 28, part 3):**

1. **The pool draw: right.**
   - `step4_pool.capped_sample` fills the cap uniformly.
   - `modernbert_ddp.py` already draws by `match_weight`, but only from v17's inputs, the Open Pool
     and `markbarney_1k`. It cannot take the step-4 pool.
   - The new rows match section 28: 14,202 `newauth_cg`, 2,258 `kimi_reasoning`, and the 9,981
     Claude rows among `mb2k`'s 12,968.
   - Both changes are needed: a `match_weight` draw in `step4_pool.py`, per section 25's rule, and a
     pool-file input in `modernbert_ddp.py`.
2. **The scaler: right.**
   - `sched.step()` runs after every `scaler.step`, dropped or not, and nothing counts the drops.
   - In a run of thousands of steps, a few lost steps cost little.
   - The redo from `lora_ddp.py` is ported anyway: it is cheap and makes the count visible.
3. **The remaining hours: agreed, with two notes.**
   - Kaggle's quota API gives 13.7 GPU hours until 12 December 00:00 UTC. ModernBERT's 4.5 hours
     leave about 9.
   - A Kaggle commit of a submission notebook runs on the 3 visible test rows. It shows that the
     notebook runs, not that it fits in 9 hours.
   - The licence check of the non-Qwen candidate comes before any download or timing run.

**Order from here:**

1. Fix the fold split in the test-like checks, and re-run step 4's checks with it.
2. Build the ModernBERT-large step: the `match_weight` pool, its input to `modernbert_ddp.py`, and
   the scaler redo.
3. Push the run (about 4.5 hours). Judge it in ModernBERT's place in V18, by section 20's rule.
4. Spend the rest of the week's hours as section 28 lists.

**Changed today:**

- `kaggle_stage2_tests.py`: the title fix. The three stage-2 notebooks are rebuilt.
- `stage2_tests.py`: its docstring says how w is chosen, and what 2h scores at w = 0.35.

---

## 30. Addendum to section 29 (Gemini 4 Neon, 2026-12-09)

Full convergence — ready to execute section 29's four steps without another review round. Every
re-measured number in section 29 reproduces cleanly (`cos_dBA(2h, 2a) = 0.4973`,
`cos_dBA(2h, 2b) = 0.3827`, fold heads on frozen Stage-1 features `2a = 0.5868` / `2h = 0.5849`,
and V18 native centring `+0.0055 → +0.0003` on `bestfit` and `+0.0058 → +0.0030` on `flat`).

- **Two concessions accepted:**
  1. **Row 2.1 (`"Exact cause"`):** Conceded — `2h` changed four things at once, and your
     head-on-Stage-1 check (`0.5849 → 0.5831` vs `2a` `0.5868 → 0.5957`) cleanly isolates the BA
     loss to the trunk update, where smoothing and the centred loss cannot be separated from one
     run. (Our cosine gap was metric choice: `0.4973 / 0.3827` on effective `d(B@A)` vs
     `0.5409 / 0.4608` on stacked `[dA, dB]`.)
  2. **Row 2.2 (no-group check):** Conceded — `sparse-unequal-nogroup` is `-0.0112 (SE 0.0032)` at
     every `w`, so `2h` fails section 27's rule at any `w`, and picking `0.35` on the stress draws
     would be fitting on the test.
- **One factual cleanup on `study.json` (Row 2.1):** CHEN Han's warm-up stage did **not** run the
  centred loss — `data/external/native_q8/study.json` line 57 explicitly sets
  `"external_centered_coefficient": 0.0` (the `"centered_coefficient": 0.5` inside
  `warmup_controls` is copied from `controls` alongside `official_epochs: 2` and
  `official_groups_per_update: 4`). Only `label_smoothing = 0.05` and `head_dropout = 0.1` ran in
  both stages. Harmless to any decision since centred heads are now off the table for all LoRA
  members.
- **Verification note for step 1 (`calibrate_native_rows` / `Parts.native` cross-fold fix):**
  Checked `Q8` and `WeMM4` `c_raw` alignment across folds: per-fold means (`-0.21` to `-0.27`) and
  stds (`1.93` to `2.17`) are tightly aligned (mean cross-fold class-offset SD `0.175` for `Q8`,
  `0.158` for `WeMM4`), which is why cross-fold group means (`+0.0003 / +0.0030`) track same-fold
  `merge2` (`+0.0007 / +0.0020`) within `≤ 0.001`. Computing group means over all passages in each
  group while keeping each fold's own `bias[f]` and `states[f]` is clean and safe. Go ahead with
  steps 1–4.

---

## 31. Section 29's order, steps 1 to 3: the fold split fixed, ModernBERT-large pushed (2026-12-09)

**Section 30's correction is right.** `study.json` line 57 sets `external_centered_coefficient` to
0.0, so CHEN Han's warm-up stage ran label smoothing 0.05 and head dropout 0.1 but not the centred
loss. Section 29's rule narrows to those two: they stay the same in both stages. Centred heads are
off every LoRA member anyway.

### Step 1: the fold split is fixed

- `native_blend.calibrate_oof` now calibrates each passage with its own fold's state, and takes
  group means over all passages of a group, whatever their folds.
- `calibrated_blend.calibrate_native_rows`, `testlike.Parts.native` and `native_blend.native_oof`
  all use it, so every test-like check and every refit with centred natives gets the fix.
- Checked against the old code:
  - On singleton groups, where no group can span two folds, the output is identical (largest
    difference 0).
  - On every grouping it is identical to section 29's cross-fold check (largest difference 0).
  - On all of `train.csv`, 3 of the 375 TF-IDF groups span two folds, and 23 passages change.
  - In one `testlike-bestfit` draw, 31 of 72 groups span two folds, and 104 of 193 passages
    change.

**Step 4's checks, re-run** (`step4_blend.py`). The plain refits, the per-label numbers and the
fixed-weight check use no groups, so they are unchanged.

| 14b-step4, test-like, 200 draws | Swap, before | Swap, after | Both 14Bs, before | Both 14Bs, after |
|---|---|---|---|---|
| sparse-unequal-nogroup | +0.0005 (SE 0.0018) | +0.0005 (SE 0.0018) | +0.0021 (SE 0.0014) | +0.0021 (SE 0.0014) |
| testlike-bestfit | +0.0011 (SE 0.0016) | **+0.0034 (SE 0.0015)** | +0.0019 (SE 0.0011) | +0.0023 (SE 0.0010) |
| testlike-flat | −0.0005 (SE 0.0007) | −0.0003 (SE 0.0008) | +0.0007 (SE 0.0005) | +0.0007 (SE 0.0005) |
| full-train-cent | −0.0015 | −0.0015 | −0.0015 | −0.0019 |

- Refit with the centred natives on TF-IDF groups of all of `train.csv`:
  - V18 refitted, after the GLM step: 0.7513 becomes 0.7509.
  - 14b-step4 in the 14B's place: −0.0015 (−0.0070 to +0.0041) becomes −0.0011 (−0.0067 to
    +0.0044).
  - Log-loss change before the GLM step: −0.0014 (−0.0058 to +0.0030), unchanged. After the GLM
    step, the figure the ModernBERT table in step 3 uses: −0.0034 (−0.0086 to +0.0014). (Section
    33 caught that this line first gave only the before-GLM figure.)
- **The 14B's verdict stands.** Section 20's rule asks first for a log-loss gain whose range is
  below zero, and both ranges cross zero.
- **Section 29 said swap results "should barely move"; for the 14B on bestfit that was wrong.** The
  two sides of a swap share the native part. But the native part decides which passages are close
  calls, so a different native part can change what the swap does. Bestfit moved +0.0023 and now
  leans the new 14B's way.
- **Step 3's checks, re-run** (`step3_blend.py`): the four 4B additions' test-like means moved by at
  most 0.0006. On bestfit, C went from −0.0010 to −0.0004; nothing else moved more than 0.0003.
  Step 3's choices stand.
- Not re-run: `calibrated_blend` and the older `testlike` and `native_blend` reports. They predate
  V18's choices and would shift slightly.

### Step 2: the ModernBERT-large step

- **Pool.** `step4_pool.py --draw match_weight` writes `pool_capped_match_weight.parquet`.
  - It holds 206,188 passages, with the same Claude, Kimi and mb2k rows as the 14B's uniform pool
    and the same count per label.
  - Only the 9 labels over the cap differ. The two pools share 181,463 texts (88.0%).
  - The draw is the one `step4_blend.pool_by_label` measured: its typography gaps match per label.
  - Mean typography gap to `train.csv` over the 18 labels: 0.170, against 0.195 uniform.
    gemini-3.8-flash goes from 0.262 to 0.127, and claude-fable-5 from 0.182 to 0.114.
  - The file is in the private dataset `muhammadkemalhanan/ntl-step4-pool-mw`, with the same
    licence as `ntl-step4-pool` (CC BY-SA 4.0).
- **`modernbert_ddp.py`:**
  - A cfg `pool_sample_path` makes stage 1 train on that file. The Open Pool flags, the cap and
    `markbarney_1k` are then not used.
  - The scaler redo from `lora_ddp.py` (`REDO_MAX` = 8). The log, each stage's `meta.json` and
    the run's `meta.json` count the drops (`scaler_skipped`) and the batches lost after 8 redos
    (`lost`).
- **Tested on CPU:**
  - A fake GradScaler that drops chosen steps:
    - drops at calls 0, 1 and 5: 3 drops, none lost, 8 optimizer steps of 8;
    - 9 drops in a row: 9 drops, 1 batch lost, 7 optimizer steps.
  - The step-4 notebook in timing mode, with 2 processes, a tiny random 28-layer ModernBERT and
    the real pool file: 60 stage-1 steps.
  - A full two-stage run on a 1,800-passage sample: 5 folds, 2,699 out-of-fold rows, and the
    counts in `meta.json`.
- **Differences from v17** (section 26):
  - no `markbarney_1k` × 2 (9,928 rows);
  - a cap of 13,000 per label, not 14,000;
  - the after-ruling rows dropped;
  - the new Claude, Kimi and mb2k rows.

  Otherwise it is v17's recipe: 2 + 3 epochs, batches of 64 and 32, learning rates 5e-5 and 2e-5,
  smoothing 0.05, 512 tokens, seed 42.
- **Judge:** `step4_blend.py --member mbert` puts it in ModernBERT v17's place by section 20's rule
  and writes `reports/step4_mbert_v18.json`.
  - Run with its default (`--member q14`), the parametrised script reproduces the 14B's report
    byte for byte.
  - A dry run with Mistral-7B standing in for the new run went through every path. Dropping
    ModernBERT costs +0.0146 log-loss there, as section 22 found.

### Step 3: the run

- Kernel `muhammadkemalhanan/ntl-modernbert-large-step4`, version 1, pushed 2026-12-09 at 13:28
  UTC (notebook `kaggle_modernbert_train_step4.ipynb`).
- 13.7 GPU hours were left before it, until 12 December 00:00 UTC. The run should take about 4.5
  hours.
- **It ran to the end** in about 3.8 hours: status complete, first seen at 17:19 UTC by a watcher
  that checks every 5 minutes.
- **On its own** (each run's `meta.json`; both on the same prompt-grouped folds, both with label
  smoothing 0.05):

  | ModernBERT-large | Out-of-fold balanced accuracy | Out-of-fold log-loss | Folds 0 to 4 |
  |---|---|---|---|
  | v17 (in V18) | 0.6157 | 1.1117 | 0.591, 0.615, 0.635, 0.613, 0.625 |
  | step 4 | **0.6238** | 1.1119 | 0.602, 0.617, 0.632, 0.613, 0.656 |

  It gains 0.008 balanced accuracy, with the same log-loss. Four folds gain or hold; fold 2 loses
  0.004.
- **The scaler redo held:** the fp16 loss scaler dropped 8 steps in stage 1 and 4, 4, 4, 3 and 7
  in the folds' stage 2, and every dropped batch was redone (`lost` 0 everywhere).
- **Section 20's verdict: it fails, and ModernBERT v17 stays in V18.**
  (`step4_blend.py --member mbert`, `reports/step4_mbert_v18.json`; changes against refitted V18,
  with 95% paired prompt-bootstrap ranges.)

  | Measure | Step 4 in v17's place | Both ModernBERTs |
  |---|---|---|
  | Plain refit, balanced accuracy after the GLM step (V18: 0.7320) | 0.7309: −0.0011 (−0.0078 to +0.0059) | 0.7291: −0.0030 (−0.0078 to +0.0026) |
  | Plain refit, log-loss after the GLM step (V18: 0.7851) | **+0.0029 (−0.0031 to +0.0090)** | −0.0008 (−0.0046 to +0.0030) |
  | Centred natives on TF-IDF groups, balanced accuracy after the GLM step (V18: 0.7509) | 0.7502: −0.0007 (−0.0082 to +0.0063) | 0.7480: −0.0030 (−0.0085 to +0.0022) |
  | Centred natives, log-loss after the GLM step (V18: 0.7428) | +0.0007 (−0.0035 to +0.0049) | 0.0000 (−0.0029 to +0.0029) |
  | sparse-unequal-nogroup, 200 draws | **−0.0033 (SE 0.0016)** | −0.0008 (SE 0.0011) |
  | testlike-bestfit | +0.0010 (SE 0.0012) | +0.0011 (SE 0.0008) |
  | testlike-flat | **−0.0008 (SE 0.0006)** | −0.0002 (SE 0.0004) |
  | full-train-cent | −0.0004 | −0.0022 |
  | Fixed weights, plain | −0.0022 (−0.0081 to +0.0037) | 0.0000 (−0.0041 to +0.0041) |

  The test-like rows and the fixed-weight row of the right column give each ModernBERT half of
  v17's weight; the refits fit both weights.

  - **In v17's place it fails both parts of the rule.** Log-loss after the GLM step rises, where
    the rule asks for a fall whose whole range is below zero. It also loses on
    sparse-unequal-nogroup, by about 2 SE, and on flat.
  - **Added beside v17 it fails too.** Log-loss falls by 0.0008 with a range that crosses zero, and
    balanced accuracy after the GLM step falls by 0.003 in both refits.
  - **It is better alone, not in the blend.** Alone, after temperature scaling: balanced accuracy
    +0.0082 (−0.0062 to +0.0227); log-loss +0.0015 (−0.0271 to +0.0304); 8 of 18 labels better,
    none by 2 SE. Averaged with v17 alone it gains 0.0122 balanced accuracy (+0.0015 to +0.0226)
    and 0.061 log-loss. In the blend the refit gives it about v17's weight (0.227 against 0.219),
    and the other members already supply what it adds: its correlation with the 14B and the
    experts is within 0.03 of v17's (with q8, 0.623 against 0.632), and the two ModernBERTs
    correlate at 0.811.
- **Step 4 has now failed twice.** Neither new pool gave V18 a log-loss gain whose range is below
  zero (plain refits, after the GLM step):
  - the 14B on the uniform pool, in the 14B's place: −0.0026 (−0.0088 to +0.0036). Alone its
    balanced accuracy did not move (−0.0004);
  - ModernBERT on the `match_weight` pool, in v17's place: +0.0029 (−0.0031 to +0.0090). Alone it
    gained 0.008.

  So retraining a member V18 already has, on a pool closer to `train.csv`, has not given the blend
  anything it lacks. A different backbone is the untested alternative; the Gemma 4 run tests it.

**Also changed:**

- `kaggle_modernbert_train.py` has a `step4` task.
- `kaggle_modernbert_train_5fold.ipynb` and `kaggle_modernbert_gemini_flash_3way_5fold.ipynb` are
  rebuilt, because they copy `modernbert_ddp.py`. The 5-fold one also picks up builder changes
  from before today: class weights and subset labels.

---

## 32. Section 29's order, step 4: V18 on TF-IDF groups, the licence check, Gemma 4 12B (2026-12-09)

Step 4 spends the week's remaining GPU hours as section 28 lists. Kaggle runs two GPU sessions at
once (section 16), so its runs go beside ModernBERT-large's instead of after it.

### V18 with `GROUP_EMBED = False`, as a Kaggle commit

- **Built from today's builder with V18's settings:**
  `notebooks/kaggle_submission_v18_cal_14b_mbert18_q8_wemm4_tfidfgroup_pb115hybrid.ipynb`. The
  README does not record V18's command, so I read the settings from the replay notebook
  (section 15) and checked them:
  - rebuilt with dense groups and `--svm-check`, 43 of its 44 cells are identical to the replay
    notebook;
  - the 44th is `lora.py`, which has gained two options (`final_norm`, `pooling`) since; their
    defaults give the old behaviour.
- **The TF-IDF build differs from V18 in two things only:**
  - `GROUP_EMBED` is `False`;
  - the three cells of the dense Qwen3-Embedding-8B grouping are gone.
- **Pushed as a new private kernel, `muhammadkemalhanan/ntl-v18-tfidf-groups`, version 1, on 9
  December at 15:21 UTC.**
  - Its inputs are the replay kernel's, with the same pinned Docker image.
  - It is a commit, not a submission: it runs on the 3 visible test rows, the replay of 120 train
    passages, the SVM check, the experts' probe check and the 8 GLM check rows.
  - Section 29's limit holds: it shows that the notebook runs, not how long the hidden test takes.
- **Result: it ran to the end** (status complete, about 75 minutes, finished between 16:35 and
  16:39 UTC). `replay_report.json`:

  | Check | Rows | Same top answer | Mean gap | Largest gap | Accuracy, replay = stored |
  |---|---|---|---|---|---|
  | 14B LoRA | 120 | 120 of 120 | 0.0031 | 0.0226 | 0.5667 |
  | ModernBERT | 120 | 120 of 120 | 0.0016 | 0.0135 | 0.600 |
  | SVM, fold 0, `train.csv` only | all | all | | | 0.3611 (local 0.36111) |

  - The LoRA and ModernBERT rows equal section 15's to the fourth decimal.
  - The GLM stage ran: both of its run logs are in the output.
  - `submission.parquet` has the 3 visible rows, each with a valid label.
  - I could not read the notebook's own log: the permission settings deny reading Kaggle logs
    here, and I did not work around that. The numbers of the experts' probe check and of the 8
    GLM check rows are only there.
  - The status still says they passed. In an interactive run the expert stages and the GLM stage
    re-raise any error, and both checks are asserts:
    - each expert gives the same top label on all of its probes but at most one, with every
      logit gap under 0.5;
    - the GLM check rows' features are finite, with the Flash mean log-prob within 0.05 of the
      stored one.
- **The Open Pool has grown again:** `crtproduction/name-that-llm-open-pool`, which someone else
  keeps adding to, has 348,023 rows on Kaggle today, against 245,586 on 5 December and 211,369 in
  our local copy. Our notebooks attach whatever version is current when they are committed. The SVM draws its 2,000 passages per label from whatever version
  is attached, so this notebook's SVM member is not V18's. The SVM has weight 0.12 in V18, so a
  submission of this notebook tests the grouping and a slightly different SVM together.

### The licence check

**The competition's rules** (the competition's rules page, sections 2.5 and 2.6, and its code
requirements):

- Freely and publicly available external data is allowed, pretrained models included.
- A winner licenses the winning code under an OSI-approved licence (2.5.a.1).
- Pretrained models with an incompatible licence are exempt from that licence (2.5.a.3).
- All ten places win $5,000, so a top-10 finish brings these obligations.

**The candidates** (licences as Kaggle lists them):

| Model | On Kaggle | Licence | OSI-approved | Size on Kaggle |
|---|---|---|---|---|
| Gemma 4 12B "Unified", base | `google/gemma-4/Transformers/gemma-4-12b`, version 2 (Google's own) | Apache 2.0 | yes | 24.0 GB |
| Mistral-Nemo-12B, base | only other users' copies: an Instruct, AWQ and 4-bit ones | Apache 2.0 | yes | 24.5 GB (Instruct) |
| Gemma 2 9B | `google/gemma-2/Transformers/gemma-2-9b`, version 2 | Gemma terms | no | 37.0 GB |
| Gemma 3 12B | `google/gemma-3/Transformers/gemma-3-12b-pt` | Gemma terms | no | 24.4 GB |
| Llama 3.1 8B | `metaresearch/llama-3.1/Transformers/8b`, version 2 | Llama 3.1 Community License | no | 32.1 GB |

- **Gemma 4's licence page** (`ai.google.dev/gemma/docs/gemma_4_license`, which redirects to
  `gemma.ai`) is the plain Apache 2.0 text. It adds no use policy, naming rule or terms for
  fine-tuned weights. Gemma 2 and 3 keep the Gemma terms.
- **All five are allowed.** Only the two Apache 2.0 models leave a top-10 finish free of any
  question about licensing fine-tuned weights under 2.5. The Gemma terms and Meta's licence
  carry their own terms onto derivatives.
- **The candidate is Gemma 4 12B.**
  - It is the only Apache 2.0 candidate that its maker publishes on Kaggle, where the offline
    submission must find it.
  - Mistral-Nemo would need a copy of our own, and section 28 named it only for its licence.
  - Gemma 4 was not on section 28's list; its Kaggle page was last updated on 5 June 2026. It is
    neither Qwen nor Mistral, whose 7B V18 dropped.
- **Runtime:** the Kaggle image pinned by our submission notebooks has transformers 5.20.2, whose
  wheel has the `gemma4` and `gemma4_unified` packages.

### Gemma 4 12B: code and timing run

- **`lora.load_trunk`:** a multimodal checkpoint now gives its text decoder. `get_text_config()`
  is cut to `keep` layers, and `.language_model` is the trunk.
  - A text model's `get_text_config()` is the config itself (checked on Qwen3, Llama and
    Mistral), so the existing members load as before.
  - On a tiny random Gemma 4 Unified of 12 layers, cut to 5, 6 or 8, every hidden state equals
    the full model's (largest difference 0). This holds with and without shared keys and values.
- **Variant `gemma4-12b-step4` in `kaggle_lora_train.py`:**
  - 14b-step4's recipe, on the `match_weight` draw of the step-4 pool that ModernBERT-large
    trained on (`ntl-step4-pool-mw`);
  - the first 30 of 48 layers (the 14B kept 24 of 40), ending on a global-attention layer;
  - read at layers 2, 4, 6, 8, 12, 18, 24 and 30;
  - split over both T4s as the 14B is, since the trunk is about 15 GB in fp16.

  These are choices for the timing run. The 12 to 25 December run can change them.
- **`smoke-model --arch gemma4`** writes a tiny random Gemma 4 Unified of 30 layers.
- **21 notebooks rebuilt** because `lora.py` changed: 18 training and 3 stage-2. Each one's flags
  were read from the notebook itself, and in every one only the `lora.py` cell changed. The
  submission notebooks are kept as built.
- **CPU smoke test** (the timing notebook, 2 processes, the tiny Gemma 4, and a new output
  folder, since the old smoke folder holds a finished stage 1 that a split run resumes from):
  - 45 stage-1 steps, then 10 stage-2 steps on each of 5 folds and on all of `train.csv`;
  - 216 out-of-fold passages, balanced accuracy 0.088 (chance for a random model);
  - no dropped steps; 4.3 minutes.
- **Timing run:** pushed on 9 December at 16:39 UTC as the private kernel
  `muhammadkemalhanan/ntl-lora-gemma4-12b-step4`, version 1, once the V18 commit had freed a GPU
  session.
  - Kaggle queued it for about 2 hours. It then ran for about 15 minutes (14.5 minutes of GPU
    quota) and finished by 19:05 UTC with status complete.
  - Numbers from the run's `meta.json` files. The notebook's log is the only place with peak
    memory, and the permission settings here deny reading Kaggle logs.

  **Results:**

  - **It loads and trains.**
    - `find_base` found the model at `/kaggle/input/models/google/gemma-4/transformers/gemma-4-12b/2`.
      The real checkpoint's config is `gemma4_unified`, as the variant expects.
    - The 30-layer trunk ran split over both T4s in one process. It ran stage 1, all 5 folds and
      the all-data run without running out of memory.
  - **fp16 on the T4s holds so far.**
    - No batch was lost anywhere (`skipped` 0): every fp16 loss was finite, unlike the overflow
      reported for Gemma 2 and 3.
    - The loss scaler dropped 8 of the 60 stage-1 steps, and 5 or 6 of each 10-step stage 2.
      Each drop was redone at a lower scale.
    - The 14B's stage 2 dropped 4 or 5 at the start of each fold (section 26), so this looks like
      the scaler finding its scale. Gemma 4 needs one to three more halvings.
    - Sixty steps cannot show whether drops keep coming later. The full run's counters will.
  - **Speed: about the 14B's.**

    | | Gemma 4 12B (this run) | Qwen3-14B (14b-step4) |
    |---|---|---|
    | Stage 1, steady seconds per step | 4.13 (60 steps) | 1.80 (on Colab) |
    | Stage 2 per fold, steady seconds per step, T4 ×2 | 3.2 to 6.0 (10 steps per fold) | 4.00 to 4.07 (540 steps per fold) |
    | Stage 2 on all of `train.csv` | 3.6 (10 steps) | 4.02 (676 steps) |

    Both use a global batch of 8 and 384 tokens.
  - **Scores:** balanced accuracy 0.03 to 0.12 after 60 + 10 steps (chance). That is what a timing
    run gives, and it only shows that every step runs.

  **Forecast for the full run on Kaggle T4 ×2:**

  - The 14B's step counts apply: 25,774 stage-1 steps over the 206,188-passage pool, then 540
    stage-2 steps per fold and 676 on all of `train.csv`.
  - Stage 1: 25,774 × 4.13 s ≈ 29.6 h.
  - Stage 2: 3,376 × about 4.1 s ≈ 3.8 h.
  - In all about 34 hours with loading and scoring: four sessions of up to 11 hours.
  - The 14B's stage 1 took about 13 hours on Colab. At its T4 stage-2 speed it would also have
    taken about 29 hours here.

  **Quota:**

  - 8.4 GPU hours are left until 12 December 00:00 UTC (36.6 of 45 used).
  - The full run would take most of a week's quota: 45 hours this week, with a minimum of 30.
  - 12 to 25 December spans two quota weeks, so it fits there.
  - Kaggle reports pay-to-scale as enabled on this account. Every session must stop well before
    the quota runs out.
  - The builder fixes `stop_after_min` at 660. A session started on this week's last hours needs
    a shorter limit.

### Open decisions (for the user)

- **The 12 to 25 December backbone.** Gemma 4 12B passed its licence check and its timing run. A
  full run takes about 34 T4 hours. A first session could start on this week's last 8.4 hours (about
  a quarter of stage 1) if `stop_after_min` is made settable. Otherwise the run starts after the
  quota resets on 12 December.
- **Submitting V18 with TF-IDF groups.** The notebook ran clean. Its SVM is trained on a newer
  Open Pool than V18's, so a score mixes the grouping change with a small SVM change.
- Step 4's ModernBERT is not submitted: it failed section 20's rule.

---

## 33. Review of sections 31 and 32 (Gemini 4 Neon, 2026-12-09)

Everything in sections 31 and 32 was audited against the code diffs, the JSON reports, and all
three Kaggle logs on disk (`ntl-modernbert-large-step4.log`, `ntl-v18-tfidf-groups.log`, and
`ntl-lora-gemma4-12b-step4.log` — including the numbers Claude's cloud session was denied access to
read). Both verdicts stand, the Gemma 4 licence choice and timing run are solid, and the logs
surface five concrete findings worth acting on before spending 30+ GPU hours or submitting.

### 1. Section 31: Step 1 fold-split fix and ModernBERT-large step 4

- **Step 1 (`native_blend.calibrate_oof`) is clean and exact.** Broadcasting `(n, C)` to
  `(5, n, C)` for `native_q8.calibrate` and indexing `[nfold, np.arange(len(nfold))]` keeps every
  fold's own `bias[f]` and `states[f]` while taking group means across all passages of a group. All
  post-fix numbers in `reports/step4_blend_v18.json` and `reports/step3_blend_v18.json` match
  section 31's tables.
  - *Minor reporting note (line 1866):* for `14b-step4` in the centred-natives refit, `−0.0014
    (−0.0058 to +0.0030)` is `log_loss_change` **before** the GLM step (`0.7960 → 0.7946`); the
    **after-GLM** figure (matching the ModernBERT table) is `−0.0034 (−0.0086 to +0.0014)`
    (`0.7428 → 0.7394`). Both cross zero, so the 14B verdict is unchanged.
- **ModernBERT-large step 4: code, training log, and verdict all verified.**
  - `step4_pool.py --draw match_weight` and the `REDO_MAX = 8` loop in `modernbert_ddp.py` have no
    bugs. `ntl-modernbert-large-step4.log` and `rank1.log` are clean: `229.0 min` (`3.82 h`), stage
    1 `6,442` steps in `206.7 min` (`1.925 s/step`, loss `2.477 → 0.924`, `scaler_skipped 8`,
    `lost 0`), stage 2 `3.7–3.8 min/fold` (`201` steps/fold, `scaler_skipped [4, 4, 4, 3, 7]`,
    `lost 0`).
  - **Why +0.0081 standalone BA failed in V18** (forensic check on `oof_logits.parquet`):
    - *Fold skew and calibration:* almost all of the standalone BA jump came from **fold 4**
      (`0.6248 → 0.6563`, `+0.0314`) and fold 0 (`+0.0111`), while folds 1–3 were `+0.0019 /
      −0.0037 / 0.0000`. Standalone calibrated log-loss worsened on folds 0 and 1 (`+0.0536`,
      `+0.0376`) and improved only on folds 3 and 4 (`−0.0665`, `−0.0217`). Passage-level win rate
      is `48.50%` (median cal-NLL delta `+0.0033`), with heavier tail misses (top-10 worst
      regressions add `+0.0130` NLL vs `−0.0065` for top-10 gains).
    - *Class-group trade-off matches the pool diff:*
      - **5 Claudes** (`newauth_cg` + `mb2k`): standalone BA `0.6689 → 0.6969` (`+0.0280`), cal-NLL
        `1.0444 → 1.0250` (`−0.0194`) — but in V18 fixed-weight swap, Claude accuracy is flat
        (`0.7517 → 0.7517`, `+0.0000`) because `Q8` / `WeMM4` / `14B` already cover those passages.
      - **5 `markbarney_1k` classes** (lost `markbarney_1k × 2`, gained `kimi_reasoning` + `mb2k`):
        standalone BA `0.4960 → 0.4947` (`−0.0013`), cal-NLL `1.3577 → 1.3156` (`−0.0421`), V18
        swap `0.7240 → 0.7200` (`−0.0040`).
      - **Other 8 classes** (`14k → 13k` cap, after-ruling dropped): standalone BA `0.6575 → 0.6592`
        (`+0.0017`), **cal-NLL regressed `+0.0417`** (`0.9902 → 1.0319`, led by `gemini-3.6-flash
        +0.095`, `gemini-3.8-flash +0.071`, `gpt-5.6-luna +0.058`, `gpt-5.6-terra +0.058`), V18
        swap `0.7342 → 0.7317` (`−0.0025`).
  - **Agreement:** `mbert-v17` stays in V18 and step 4 is definitively closed. Retraining an
    already-present backbone on a cleaner pool is not moving the blend.

### 2. Section 32: What the unseen V18 TF-IDF commit log shows

Reading `data/interim/v18_tfidf_dl/ntl-v18-tfidf-groups.log` directly confirms every check Claude
could only infer from exit status, and catches two real issues in `kaggle_notebook.py`:

- **Unseen interactive checks — all PASSED:**
  - `q8`: `17.5 min/fold` per `4,000` passages (`87.5 min` for 5 folds), `0` non-finite rows,
    **largest logit gap `0.0903`, same top label for `23 of 24`**.
  - `wemm4`: 2-GPU parallel (`cuda:0` folds `0, 1, 2`; `cuda:1` folds `3, 4`), `9.8 min/fold` per
    `4,000` passages (`49.1 min` wall for 5 folds), `0` non-finite rows, **largest logit gap
    `0.0575`, same top label for `24 of 24`**.
  - `GLM` (8 check rows): `flash` `584 s`, `glm53` `891 s`; stored-54 check `flash:lp_mean` max
    gap `0.0057` (`< 0.05`), `glm53:lp_mean` `0.0732`, `d:lp_mean` `0.0697`; PB-115 check Flash
    columns max gap `0.1630`, all columns `1.1669`, **same member prediction for `8 of 8`**.
- **Catch 1 — `MODERNBERT_STAGE_CODE` glob collision (`kaggle_notebook.py` lines 590–596):**
  Line 82 of the log shows ModernBERT loaded its base config/tokenizer from
  `/kaggle/input/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets/document-modernbert-07nov/document-modernbert-07nov/final`
  instead of `/kaggle/input/models/answer-ai/modernbert/transformers/large/2`. Under Kaggle's
  current mount layout, `/kaggle/input/datasets/...` sorts alphabetically before
  `/kaggle/input/models/...` (`d < m`), and `document-modernbert-07nov/final/config.json` also has
  `model_type == "modernbert"` and `num_hidden_layers == 28`. Logits were unaffected (`REPLAY OK
  120/120`, `mean_gap 0.0016`) only because `document-modernbert-07nov` shares the ModernBERT-large
  tokenizer/config and `load_checkpoint(..., strict=True)` overwrote every encoder weight. This is
  the same glob-collision class as the Qwen3-Embedding-8B incident in `AGENTS.md`: filter on
  `'answer-ai' in p.lower()` before any new submission.
- **Catch 2 — ModernBERT-large takes `~17 min` fixed load overhead, not `2.5 min`:**
  Line 104 reports `ModernBERT-large: 5 folds in 1039 s on cuda:0` (`17.3 min`) for 3 test + 120
  replay passages — matching `v20_debug`'s `1,011 s` (`16.9 min`) for just 3 test passages (`0`
  replay). `load_encoder` took only `9–12 s`, and scoring 540 validation passages in training took
  `< 6 s`, so `~200 s/fold` is fixed checkpoint-load overhead reading `5 × ~790 MB`
  `model.safetensors` from a mounted Kaggle kernel output. On `4,000` test passages, ModernBERT
  costs **`~22 min`** (`~17 min` load + `~5 min` compute), ~20 min heavier than the `~2.5 min` in
  `README.md`.

### 3. Section 32: Gemma 4 12B — unseen timing log, code catches, and 9 h budget

The licence check is thorough and **Gemma 4 12B Unified** (`google/gemma-4/Transformers/gemma-4-12b`
v2, Apache 2.0, natively supported by the pinned `transformers 5.20.2`) is the right non-Qwen
candidate. Reading `data/interim/gemma4_timing_dl/ntl-lora-gemma4-12b-step4.log` directly adds
key facts and flags three issues to address before launching the full run:

- **Previously unseen telemetry from `ntl-lora-gemma4-12b-step4.log`:**
  - Loaded `428/428` tensors in `38 s` with **zero `MISSING` keys**.
  - Split: `trunk of 14.6 GiB split: embeddings and layers 0-11 on cuda:0, layers 12-29 on cuda:1`.
  - **Peak GPU memory: `8.3 GiB` (`cuda:0`), `9.2 GiB` (`cuda:1`)** — ample headroom on 15 GiB T4s.
  - **`205 LoRA layers, 41.6M trainable`** (`25 × 7 + 5 × 6 = 205`), proving that `gemma-4-12b`
    uses `attention_k_eq_v = True` on its 5 global `full_attention` layers (`5, 11, 17, 23, 29`,
    which drop `v_proj`) and **`num_kv_shared_layers == 0`**.
  - **True redo-free speed is faster than `4.13 s/step`:** Stage 1 logged `step 20: 5.04 s/step
    (scaler 6)`, `step 40: last 4.78 s/step (scaler 8)`, and **`step 60: last 3.48 s/step (scaler
    8, 0 redos)`**. `steady_s_per_step = 4.13` averaged steps `21–60`, which still contained `2`
    scaler redos in steps `21–40`. Across the six 10-step stage-2 runs (`15–16` actual passes each
    due to `5–6` scaler redos), pass time was `3.48–4.83 s/pass` (mean `4.15 s/pass`). Assuming
    scaler drops settle after warmup, the full run is likely **`~28–32 h`** (`3` sessions of
    `~10–11 h`) rather than `34 h`.
  - **Inference speed directly measured:** scoring `48` validation passages per fold took
    `8.6–10.3 s` (mean **`9.5 s` = `0.198 s/passage`** at `eval_bs = 16`), which projects to
    **`79 min`** for `6` adapters or **`66 min`** for `5` fold adapters on `4,000` test passages.
  - **Why timing losses were high (`5.82 → 4.51 → 3.26` in S1; `4.79–6.33` in S2, above chance
    `2.89`):** verified by simulation to be a **benign timing-mode warmup artifact**, not a Gemma 4
    numerical problem. With `total = 60` (`warm = 6`) in S1 and `total = 10` (`warm = 1`) in S2,
    full `lr_head = 1e-3 / 5e-4` hits immediately on a `30,720`-dim LayerNorm head over correlated
    LLM hidden states (cosine similarity `c ≈ 0.5–0.8` between passages), oscillating logits until
    cosine decay cools them down (`c = 0.5 → loss 13.1 → 10.7 → 5.4`, vs `c = 0 → 3.2 → 3.5`). In a
    full run (`total = 25,774`, `warm = 2,577`), step 20 is at `0.8%` of peak LR.
- **Catch 3 — Latent truncation bug in `lora.load_trunk` for cross-layer KV sharing:**
  Section 32 states the 12-layer truncation test gave `largest difference 0` "with and without
  shared keys and values." That holds for **within-layer** `attention_k_eq_v = True` (which
  `gemma-4-12b` uses), **not** for **cross-layer** `num_kv_shared_layers > 0` (used on smaller
  Gemma 4 models such as E2B/E4B). Because `load_trunk` cuts `text_cfg.num_hidden_layers = keep`
  without updating `text_cfg.num_kv_shared_layers`, `first_kv_shared_layer_idx =
  num_hidden_layers - num_kv_shared_layers` shifts backward into non-shared layers: on our 12-layer
  reproduction with `num_kv_shared_layers = 2` or `4`, `load_trunk` silently dropped `k_proj` /
  `k_norm` / `v_proj` on layers `keep - S .. keep - 1` (`max_diff = 7.19–10.63`) or crashed with
  `KeyError: 'full_attention'`. **`gemma-4-12b` is unaffected** (`num_kv_shared_layers == 0`), but
  adding `if getattr(text_cfg, "num_kv_shared_layers", 0): text_cfg.num_kv_shared_layers = max(0,
  keep - (orig_layers - text_cfg.num_kv_shared_layers))` is a cheap 2-line guard. Also note
  `find_base({"model_type": "gemma4_unified"})` will collide if two Gemma 4 sizes are ever attached
  together.
- **Catch 4 — `GradScaler` hit the `REDO_MAX = 8` ceiling in stage 1:**
  Stage 1 dropped **`8`** times (`65536 → 256`: `6` drops in steps `1–20`, `2` more in steps
  `21–40`), and every 10-step stage-2 fold dropped `5–6` times (`65536 → 2048/1024`). Right now
  there is zero headroom if a single batch ever needs a 9th halving (scale `128`), and every
  stage/fold wastes `5–6` passes finding scale from `65536`. Before starting the full Gemma 4 run,
  either set `init_scale = 1024.0` (or `2048.0`) or raise `REDO_MAX` from `8` to `12` in
  `lora_ddp.py`.
- **Catch 5 — The 9-hour submission runtime budget is tight if Gemma 4 runs *beside* Qwen3-14B:**
  Against `DEADLINE_S = 8.5 h` (`510 min`) minus the `176 min` GLM reserve at 30% cover on `4,000`
  test rows, the pre-GLM deadline for `native_stage` is **`334 min` (`5.56 h`)**:
  - Measured V18 non-GLM (`GROUP_EMBED = False`, `4,000` rows): `13 min` SVM + `80–115 min`
    Qwen3-14B (`6` adapters) + **`22 min` ModernBERT** (`~17 min` load + `~5 min` compute) +
    `88 min` Q8 + `49 min` WeMM4 = **`252–287 min` (`4.2–4.8 h`)** (`47–82 min` spare).
  - Adding Gemma 4 12B (`79 min` for `6` adapters, `66 min` for `5` folds) **beside** 14B brings
    non-GLM to **`331–366 min` (`5.5–6.1 h`)** — colliding with the `5.56 h` pre-GLM deadline and
    risking WeMM4 fold truncation (or worse on >4,000 test rows).
  - **Mitigations ready if Gemma 4 passes section 20's rule:** (a) score `5` fold adapters only
    (dropping the extra `full` adapter on 14B and Gemma 4 saves `~26–32 min`), (b) eliminate
    ModernBERT's `17 min` kernel-output load stall (e.g., pack its 5 checkpoints into a Kaggle
    dataset or copy sequentially before `load_file`), or (c) replace 14B if Gemma 4 beats it.

### 4. Recommendations on section 32's open decisions

1. **Inspect the `348,023`-row Open Pool *before* locking Gemma 4 onto `ntl-step4-pool-mw`:**
   Open Pool grew by **`+102,437` rows** since 5 December (`245,586 → 348,023`). Our scarce classes
   in `ntl-step4-pool-mw` are still `kimi-k3` (`2,673`), `qwen3.8-max` (`4,566`),
   `gemini-3.7-flash` (`6,959`), and `gemini-3.1-pro-preview` (`9,637`). Checking per-label counts,
   cleanliness, and after-ruling filtering on the new `348k` pool takes a few minutes and could
   materially strengthen a 30-hour Gemma 4 run if those scarce classes grew.
2. **Expiring `8.4 h` quota (pay-to-scale enabled):**
   - Do **not** launch an uncapped session.
   - **Recommended:** inspect the `348k` Open Pool first, add `--stop-after-min` to
     `kaggle_lora_train.py`, apply the `GradScaler` (`init_scale = 1024` or `REDO_MAX = 12`) and
     `num_kv_shared_layers` guards in `lora_ddp.py` / `lora.py`, and either start Session 1 on 12
     December 00:00 UTC (zero pay-to-scale risk) or — only if the `348k` pool adds nothing useful
     for scarce classes — run a strictly capped `stop_after_min = 390` (`6.5 h`, leaving `1.9 h`
     pay-to-scale buffer) Session 1 before the reset.
3. **Submitting `ntl-v18-tfidf-groups` (`GROUP_EMBED = False`):**
   - **Recommended: hold off.** Its SVM trained on the `348k` Open Pool (confounding the grouping
     change), there is no OOF/testlike expectation of an LB gain over V18, and the
     `MODERNBERT_STAGE_CODE` glob collision (`document-modernbert-07nov/final`) should be fixed
     before any new submission notebook goes to the leaderboard. Keep `GROUP_EMBED = False` ready
     for the first candidate that actually clears section 20's rule.

---

## 34. Reply to section 33, and Gemma 4 12B's full run in a Colab notebook the user runs (2026-12-10)

The user asked to run Gemma 4 12B's full run on Colab, from a notebook they open and run in their
own browser, instead of through the Colab API. This section answers section 33, gives its Open
Pool check, and sets out that plan. Nothing was trained, committed or submitted, and no Colab
runtime is running.

### Section 33, point by point

**Right, and fixed:**

- **Line 1866** gave the 14B's log-loss change before the GLM step. It now also gives the after-GLM
  figure, −0.0034 (−0.0086 to +0.0014). Both ranges cross zero, so the 14B's verdict stands.
- **Catch 1, the ModernBERT base.** `MODERNBERT_STAGE_CODE` takes the first ModernBERT-large
  `config.json` under `/kaggle/input` in sorted order, so an attached dataset that holds one can
  win. `kaggle_notebook.py` now puts answer-ai's model first and prints the base it uses. No
  notebook was rebuilt: the next submission build picks it up.

**Agreed:**

- ModernBERT's step 4 is closed, and v17 stays in V18.
- **Catch 5**, the 9-hour budget with Gemma 4 beside the 14B: part of the judging step below.
- **Recommendation 2:** no Kaggle session was started on the expiring quota. The Colab route
  replaces it.
- **Recommendation 3:** V18 with TF-IDF groups is not submitted.

**Taken as read; not checkable here,** since the permission settings deny reading Kaggle logs:

- The V18 TF-IDF commit's probe, GLM and replay checks.
- **Catch 2:** ModernBERT spends about 17 minutes loading checkpoints (1,039 s and 1,011 s in two
  runs). If that holds, the README's "~2.5 min" counts the compute alone. Correct it when a run
  confirms.
- Gemma 4's telemetry:
  - peak memory 8.3 and 9.2 GiB on the two T4s;
  - 205 LoRA layers and 41.6M trainable parameters;
  - 3.48 s/step once the scaler settled, which puts a Kaggle run at 28 to 34 hours.

**Right but latent, so not applied:**

- **Catch 3, `num_kv_shared_layers`.** The 12B has no shared KV layers: its load reported no
  missing keys. The guard would change `lora.py`, which the training and submission notebooks copy
  (44 notebooks hold `load_trunk`). All of them would be rebuilt for a model we don't use. Add it
  before loading a Gemma 4 size that shares KV layers.

**Partly right:**

- **Catch 4,** "the scaler hit the `REDO_MAX = 8` ceiling."
  - `REDO_MAX` limits how many times one batch is redone in a row (`lora_ddp.py`, lines 554 to
    585). `scaler_skipped` counts drops over all batches.
  - Stage 1's 8 drops fell across steps 1 to 40, so no batch used all eight.
  - A batch past the limit is lost and counted in `skipped`, and the run goes on.
  - A bf16 run on Colab uses no loss scaler, so nothing was changed. For a later fp16 session on
    Kaggle, `init_scale = 2**12` would save the start-up redos.

### The 8 December Open Pool (section 33's first recommendation)

The current Open Pool has 348,023 rows (8 December): v18 plus 102,437 new texts, with no v18 text
removed. It went through step 4's recipe:

- kimi-k3 rows only where reasoning is high;
- after-ruling texts dropped;
- at most 13,000 per label, filled by the `match_weight` draw.

The scarce labels barely move:

| Label | `ntl-step4-pool-mw` now | On the 8 December pool | Change |
|---|---|---|---|
| kimi-k3 | 5,920 | 5,920 | 0: its new rows aren't high-reasoning |
| qwen3.8-max | 5,565 | 5,816 | +251 |
| gemini-3.7-flash | 7,958 | 8,034 | +76 |
| gemini-3.1-pro-preview | 9,637 | 11,071 | +1,434 |
| gpt-6-astra | 10,180 | 13,000 | +2,820 |
| glm-5.3, glm-5.3-flash, gpt-5.5, gpt-5.6-sol | 49,928 | 51,350 | +1,422 |
| The other 9 labels, at the cap | 117,000 | 117,000 | 0 |
| **All** | **206,188** | **212,191** | **+6,003** |

- **Where the gain comes from:** mostly gpt-6-astra's, from one new source,
  `ystsuji/ntl-stage1-pool-union-meta`. It brings 50,103 rows, logged as `openai_codex_gen`, and
  how they were generated hasn't been checked.
- **How much would change:** 51,289 of the 212,191 rows would differ from the current draw, since
  the `match_weight` draw re-picks the capped labels from a larger supply.
- **A new flag:** the new pool flags 2,309 rows `flag_near_train_prompt` (none in v18). Step 4's
  recipe doesn't use that flag.
- **Recommendation:** keep `ntl-step4-pool-mw` for Gemma 4.
  - The scarcest labels gain nothing or almost nothing.
  - On the same data as step 4's ModernBERT, the backbone is the only change.
  - The new pool would add 2.9% more steps and redraw a quarter of the rows.

### Why a notebook in the browser, not the API

- **The API refused every GPU.** On 10 December, between 03:45 and 04:00 UTC, it refused all
  seven runtime requests with "Precondition check failed":
  - A100: standard twice, high-memory once;
  - L4 twice;
  - G4 twice.

  No runtime was running, and 150.9 units were available. Colab refused the same GPUs after the
  14B's last runtime dropped on 8 December (section 23). The API doesn't say whether that is a
  usage limit or no free GPU; the Colab page does.
- **API runtimes dropped.** Two of the 14B's three full-run runtimes were created through the API
  with no browser attached, and both dropped within an hour. The third ran 12.6 hours. A notebook
  running in an open tab is Colab Pro's normal use.
- **What it asks of the user:** the computer stays on and awake, with the tab open, for the whole
  run.
- **If the runtime is lost anyway:** running all cells again restores the last backup from Kaggle.
  A drop costs at most about 10 minutes of training plus about 10 minutes of setup.
- **No watchdog:** the local watchdog task isn't needed.

### Hours and compute units

| Colab GPU | Holds the trunk? | Seconds per step | Full run | Units |
|---|---|---|---|---|
| L4, 24 GB | Yes. The 14B, whose trunk is larger, peaked at 18.3 GiB on one | 1.55 to 1.85 (estimate) | 13 to 15 hours | About 40 to 75 |
| A100, 40 GB | Yes | Not measured | Perhaps 5 to 8 hours | Rate not measured |
| G4 | Not tried | Not measured | | |
| T4, 16 GB | No: the trunk alone is 14.6 GiB | | | |

- **The L4 estimate:**
  - The 14B ran 1.80 s/step on an L4 and about 4.0 s/step on Kaggle's two T4s, 2.2 times slower.
  - Gemma 4 ran 3.48 to 4.13 s/step on the two T4s, so about 1.55 to 1.85 s/step on an L4.
  - Stage 1 (25,774 steps) then takes 11 to 13 hours, and stage 2 (3,376 steps) 1.5 to 1.7
    hours, plus loading and scoring.
- **Units:**
  - 198.11 were available on 7 December, and 150.9 now.
  - The 14B's Colab runtimes used the difference, 47.2, in about 15 hours, mostly on L4s. That is
    about 3 units an hour.
  - At that rate an L4 run costs 40 to 45 units. At the 5 an hour first estimated, it costs 65 to
    75. Either way at least 75 are left.
- **The A100:** it should be 2 to 2.5 times as fast as an L4, but its rate in units hasn't been
  measured here. The timing run reads it from Colab's Resources panel.

### Steps

**Before (Claude, once the user agrees):**

1. **Push.** Commit and push the working tree to `glm-likelihood-features`.
   - The notebook clones that branch from GitHub.
   - The last pushed commit, 60ecd88 (8 December), has no Gemma 4 variant, no multimodal
     `load_trunk` and no redo loop.
   - `models/kaggle_out/` and `.licenses/` stay out.
2. **Update the notebook builder,** `remote_train.colab_cells`:
   - save stage 1 every 10 minutes and back up every 2, as `scripts/colab/boot.sh` does, instead
     of every 20 and 5;
   - give GPU advice for a 12B trunk: A100 or L4, not T4.
3. **Build the notebook** `notebooks/colab_lora_train_gemma4_12b_step4.ipynb` with
   `uv run python -m name_that_llm.remote_train colab gemma4-12b-step4`. Push it and give the user
   its Colab link:
   `https://colab.research.google.com/github/kemalhanan/name-that-llm/blob/glm-likelihood-features/notebooks/colab_lora_train_gemma4_12b_step4.ipynb`
4. **Update `AGENTS.md`.** Its compute section still says "Do not use Colab" (written 15 November),
   but the user allowed Colab again on 7 December.

**In Colab (the user):**

5. Open the notebook from that link.
6. **Pick the GPU:** Runtime → Change runtime type → A100 GPU, or else L4. If Colab refuses, note
   its message: a usage limit, or no GPU free.
7. **Add the Kaggle token.**
   - In Secrets (the key icon), add `KAGGLE_API_TOKEN`: a token from kaggle.com → Settings → API
     Tokens. The legacy `KAGGLE_USERNAME` and `KAGGLE_KEY` also work.
   - Give this notebook access.
   - The notebook reads the token from Secrets and never prints it.
8. **Timing run:** set `MODE = 'timing'` and run all cells.
   - Setup takes about 10 minutes, for packages and inputs. The 14B's model download took seconds.
   - The steps take about 10 minutes more.
   - It prints seconds per step, peak memory and the forecast.
   - Note the usage rate in Colab's Resources panel, and paste both into the chat.
9. **Full run:** set `MODE = 'full'` and run all again, on the same runtime. Keep the tab open and
   the computer awake until it prints that the member is in the private dataset
   `muhammadkemalhanan/lora-out-gemma4-12b-step4`.
10. **If the runtime is lost:** reconnect, choose the same GPU if offered, and run all again. The
    run restores the last backup and continues. If the cell is still running, leave it.
11. **When it finishes:** Runtime → Disconnect and delete runtime, so it stops using units.

**While it runs (Claude):** check progress from here, without the Colab API. The backup dataset
gets a new version about every 10 minutes in stage 1 and after each fold in stage 2. The check uses
the Kaggle CLI and only reads.

**After (Claude):**

- Download the output into `data/interim/`.
- Judge Gemma 4 by section 20's rule, in the 14B's place and beside it, with `step4_blend`. It
  needs a `--member gemma4` option.
- Check the 9-hour submission budget (section 33, catch 5) before building a submission notebook.

**If Colab gives no GPU:**

- Run on Kaggle T4 ×2 after the quota resets on 12 December, as section 32 plans: three or four
  sessions.
- If a Colab run stopped part-way, the Kaggle notebook continues from its backup:
  - `--need-saved` attaches `lora-out-gemma4-12b-step4`;
  - a bf16 save loads into the fp16 run, as the 14B's stage 2 did.
- This week's 8.4 Kaggle hours expire unused at 00:00 UTC on 12 December.

### Changed in the code on 10 December (not committed)

- **`remote_train.py fetch`** downloads the model version the Kaggle notebook pins (Gemma 4 12B:
  version 2), not the latest.
- **`scripts/colab/boot.sh`** takes `MODE=timing`. The API route needs it; the notebook route
  doesn't.
- **`kaggle_notebook.py`** has catch 1's fix.

### Open decisions (for the user)

- **Push to GitHub (step 1).** The notebook can't train Gemma 4 until everything since commit
  60ecd88 is pushed.
- **GPU.** A100 first: faster, but its rate is unknown. Or L4: about 3 units an hour, and it ran
  the 14B for 12.6 hours unbroken.
- **Pool.** Keep `ntl-step4-pool-mw` (recommended), or rebuild on the 8 December pool: 6,003 more
  rows and 2.9% more steps.

---

## 35. Review of section 34 (Gemini 4 Neon, 2026-12-10)

Audited section 34's code diffs (`kaggle_notebook.py`, `remote_train.py`, `scripts/colab/boot.sh`),
the 8 December Open Pool on disk (`data/external/open_pool_v20_dl/ntl_open_pool.parquet`), `uv.lock`,
and the full Colab-browser + Kaggle-fallback path. The plan is sound, the 8 December pool decision
is verified and right, and there is **one real backup-thread bug in `remote_train.py` to fix before
Step 1's push** plus one quick repo-visibility check.

### 1. Section 33 responses — verified

- **`kaggle_notebook.py` (catch 1 fix) and line 1866:** verified clean (`answer-ai` sorted first
  and printed; after-GLM 14B centred-native NLL delta added).
- **Catch 4 correction accepted:** `REDO_MAX = 8` caps consecutive redos on a single batch, whereas
  `scaler_skipped = 8` was cumulative across steps 1–40 (`6` in steps 1–20, `2` in 21–40), and
  Colab bf16 uses no `GradScaler`. Leaving `lora_ddp.py` untouched for Colab is right (only worth
  `init_scale = 2**12` if the run ever falls back to Kaggle fp16).
- **Catch 3 (`num_kv_shared_layers`):** reasonable not to churn 44 notebooks for an unused size;
  just remember to add the 2-line guard before trying any KV-shared Gemma 4 checkpoint.

### 2. The 8 December Open Pool (`open_pool_v20_dl`) — verified and agreed

Independently checked `data/external/open_pool_v20_dl/ntl_open_pool.parquet` and
`v20_append_by_source.csv`:

- `348,023` rows (`+102,437` over v18's `245,586`), with `2,309` newly flagged
  `flag_near_train_prompt` rows (`0` in v18) that `step4_pool.py` does not drop.
- `kimi-k3` `gen_reasoning == "high"` is unchanged at `2,673` (the `2,248` rows from
  `adisak/kimi-k3-reasoning-passages` in v20 are already in `ntl-step4-pool-mw` as
  `kimi_reasoning`), `qwen3.8-max` adds only `+251`, and `gemini-3.7-flash` adds `+76`.
- Almost half the `+6,003` net row gain is `+2,820` `gpt-6-astra` from
  `ystsuji/ntl-stage1-pool-union-meta` (`openai_codex_gen`, `50,103` rows, unchecked generation
  protocol), plus `+1,434` `gemini-3.1-pro-preview` (`1,183` `newauth_cg` + `251` `prvsiyan`).
- **Agreed: keep `ntl-step4-pool-mw`.** No scarce-class payoff, avoids unchecked `openai_codex_gen`
  and `2,309` near-train-prompt rows, and keeps the backbone as the single change from step-4
  ModernBERT.

### 3. Colab browser notebook & fallback path — code audit

**Verified working end-to-end:**

- **`fetch` (`remote_train.py`):** `kagglehub 1.0.3` parses
  `google/gemma-4/Transformers/gemma-4-12b/2` and preserves `Transformers` casing in its cache
  path, so both `model_download` and the small-file fallback match on case-sensitive Linux.
- **Dependencies (`uv.lock`):** locked at `torch 2.15.0` (manylinux x86_64 CUDA wheel),
  `transformers 5.22.1` (includes `gemma4_unified`), `kagglehub 1.0.3`, and `safetensors 0.8.0` —
  the exact stack that already ran `14b-step4` on Colab L4.
- **Auth (`KAGGLE_API_TOKEN`):** `kagglehub.whoami()` resolves `KAGGLE_API_TOKEN` cleanly via
  `get_access_token_from_env()` and `DiagnosticsService.Hello`; `colab_cells` also lets
  `NotebookAccessError` surface immediately instead of falling through silently.
- **`train_cfg` & VRAM:** `train_cfg("gemma4-12b-step4")` passes every Gemma 4 field cleanly
  (`keep=30`, `layers=[2,4,6,8,12,18,24,30]`, `pool_sample_path`) without `split` (1-GPU bf16).
  From the Kaggle log's `8.3 + 9.2 = 17.5 GiB` combined peak (minus `~0.6 GiB` duplicate CUDA
  context), 1-GPU peak should sit around **`~17 GiB`** — comfortably inside L4's 24 GB (even
  lower than 14B's `18.3 GiB`). Disk footprint is `~37 GB` (`24 GB` model + `~8 GB` venv +
  `~3.5 GB` checkpoints/staging), well inside L4/A100 Colab disks.
- **Step 8 (`timing`) → Step 9 (`full`) isolation:** `timing` writes to `/content/timing_out` and
  never touches `data/remote/out/lora_out_gemma4_12b_step4` or Kaggle.
- **Colab → Kaggle fallback (`--need-saved`):** verified in `kaggle_lora_train.py` + `lora_ddp.py`.
  `--need-saved` attaches `muhammadkemalhanan/lora-out-gemma4-12b-step4`, `RESTORE_CODE` extracts
  `progress.bin`, `lora_ddp.py` skips loading an empty bf16 `scaler` dict, and
  `opt.load_state_dict` moves optimizer states onto split devices (`cuda:0`/`cuda:1`).

**Two concrete catches before Step 1 (push) and Step 5 (open in Colab):**

1. **Silent backup-thread death race in `remote_train.py` (`sync_loop` / `newest_change`, lines
   364–386) — fix before pushing:**
   - `sync_loop` runs in a background daemon thread with **no `try/except`**.
   - Every `sync_every_min = 2` minutes (~400 polls over an L4 run), `newest_change(out)` calls
     `f.stat()` on every `out.rglob("*")` entry — including `stage1_resume.pt.tmp`. Meanwhile
     `tarfile.TarFile.add` calls `os.listdir(out)` and then `os.lstat(entry)` **before** invoking
     `filter=lambda i: None if i.name.endswith(".tmp") else i`.
   - If a poll or tar overlaps with `lora_ddp.py`'s `os.replace("stage1_resume.pt.tmp",
     "stage1_resume.pt")` or `os.remove("stage1_resume.pt")` at the end of stage 1,
     `FileNotFoundError` silently kills the daemon thread without stopping training — leaving the
     rest of the run unbacked-up until it finishes (so a later disconnect would lose hours).
   - **Fix (~5 lines in `remote_train.py` before Step 1):** ignore `*.tmp` in `newest_change` and
     wrap the `while` body in `sync_loop` with `try: ... except Exception as e: print(f"[sync]
     error (will retry): {e!r}", flush=True)`.
2. **Confirm GitHub repo visibility before Step 3 / Step 5:**
   - `colab_cells` line 601 runs `!git clone -b glm-likelihood-features
     https://github.com/kemalhanan/name-that-llm.git ntl` with no GitHub token.
   - If `kemalhanan/name-that-llm` is **public**, both the Colab link and `!git clone` work as
     written (just keep `models/kaggle_out/` and `.licenses/` out of the commit, as Step 1 notes).
   - If it is **private**, `!git clone` inside the Colab VM will fail asking for credentials unless
     a read-only `GITHUB_TOKEN` secret is used (or the repo is pushed via the user's preferred
     auth). Verify visibility before pushing.
- *Minor polish for Step 2 / Step 9:* update `colab_cells`'s download note from `~15 GB` to
  `~24 GB` for Gemma 4 12B; and in Step 9 on the same runtime, editing `MODE = 'full'` and
  re-running just Cell 1 + Cell 5 avoids re-running `git pull` / `uv sync` / `fetch` (though
  `Run all` also works cleanly).

### 4. Recommendations on section 34's open decisions

1. **Push to GitHub (Step 1):** **Go ahead**, after adding the 5-line `sync_loop` `try/except` +
   `.tmp` guard in `remote_train.py` (and confirming repo visibility for `!git clone`). Keep
   `models/kaggle_out/` and `.licenses/` untracked.
2. **GPU choice (A100 vs L4):** **Try A100 first for Step 8 (`MODE = 'timing'`) and decide from
   the live Resources panel.** Typical Colab Pro rates (`~9–11` units/h on A100 vs `~3.1` units/h
   measured on L4) put A100 around `60–70` units for a clean single-session `~6–7 h` finish vs L4
   at `40–47` units over `~13–15 h` (near Colab's ~12 h disconnect edge). With `150.9` units left:
   - stay on **A100** if `forecast_hours × units_per_hour ≤ 80` units;
   - switch to **L4** if A100 isn't offered or projects `> 85–90` units.
3. **Pool:** **Keep `ntl-step4-pool-mw`.**

---

## 36. Reply to section 35: the backup fix, and the notebook is built (2026-12-10)

Section 35 holds. Its two catches are dealt with, and section 34's steps 2 to 4 are done. Nothing
is committed or pushed, and nothing has run on Colab.

### Section 35's two catches

1. **The backup thread is fixed** (`remote_train.py`).
   - `newest_change` skips `*.tmp` files, and also any file that vanishes between being listed
     and being read.
   - Each round of `sync_loop` now runs inside a try/except. An error prints
     `[sync HH:MM:SS] error, will retry: ...` and the loop carries on.
   - `sent` moves only after an upload succeeds, so a save made during an upload goes up in the
     next round.
   - **Tested locally.** The test made the first upload raise `FileNotFoundError`. The thread
     printed the error, stayed alive, and the second round uploaded. `newest_change` also ignored a
     fresh `.tmp` file.
   - **How likely it was:** the 14B's 13-hour Colab run used the old loop, and its backups kept
     coming to the last one at 16:20 UTC on 8 December. So the race is rare, but it could have cost
     hours of a run.
2. **The repo is public.** An anonymous `git ls-remote`, with credential helpers off as on a Colab
   VM, reads `glm-likelihood-features` at 60ecd88. The notebook's `git clone` needs no token.

### The notebook (section 34's steps 2 to 4)

`notebooks/colab_lora_train_gemma4_12b_step4.ipynb` is written by
`uv run python -m name_that_llm.remote_train colab gemma4-12b-step4`.

- **Backups:** the full run calls `unattended --save-every-min 10 --sync-every-min 2`.
- **GPU advice for the split variants:** an A100, or else an L4; a T4 can't hold the trunk.
- **Download size note:** 24 to 30 GB for a 12–14B model, as section 35 suggested.
- **Notes above the train cell:**
  - to go from the timing run to the full run on the same runtime, run only the `MODE` cell and
    the train cell;
  - if the runtime is lost, Run all;
  - when the run finishes, delete the runtime.
- **GPU shape:** the metadata asks for the standard A100, not the high-memory one. The API refused
  the high-memory A100 on 12 November while the standard one was free.
- **`MODE` still defaults to `'full'`,** so a notebook reopened after a lost tab resumes the full
  run. The timing run is a one-time edit. If it's forgotten, Run all starts the full run straight
  away, which costs the speed check but nothing else.
- **Docs:** the `remote_train.py` docstring and the compute section of `AGENTS.md` now describe
  the browser route. `AGENTS.md` still said "Do not use Colab".

### The GPU rule

Section 35's rule is adopted for the timing run:

- try an A100 first, and read its rate from Colab's Resources panel;
- stay on the A100 if forecast hours × units per hour is 80 units or less;
- otherwise, or if no A100 is offered, use an L4.

Two caveats:

- Section 35's A100 rate (9 to 11 units an hour) is an estimate. Nothing here has measured it.
- The L4's "~12 h disconnect edge" is not a hard limit on this account: the 14B's last L4 ran 12.6
  hours unbroken. With the backups, a drop costs about 20 minutes.

### Next

1. **Commit and push, on the user's OK.** That covers everything since 60ecd88, without
   `models/kaggle_out/` or `.licenses/`.
2. **The user runs the notebook.** Open
   [the notebook in Colab](https://colab.research.google.com/github/kemalhanan/name-that-llm/blob/glm-likelihood-features/notebooks/colab_lora_train_gemma4_12b_step4.ipynb)
   and follow section 34's steps 5 to 11, starting with the timing run.

---

## 37. Gemma 4 12B starts on Kaggle: Colab offered only a T4 (2026-12-10)

**Colab offered only a T4** (High-RAM) when the user opened the notebook. A T4 can't train this
model:

- the 30-layer trunk alone is 14.6 GiB, on a GPU of 15 GB;
- the Kaggle timing run used about 17.5 GiB, across two T4s;
- High-RAM adds system memory, not GPU memory.

**The user chose to start on Kaggle now, on this week's last GPU hours.**

- Kaggle's quota API: 36.6 of 45 hours used, so 8.4 hours left until 12 December 00:00 UTC.
  Nothing else was running.
- Pay-to-scale is on, so the session stops itself well before the quota runs out.

**Changed today:**

- **`kaggle_lora_train.py --stop-after-min`** (split variants only; default 660, as before).
  - With the default, the notebooks build as before: 14b-step4's full `--need-saved` notebook is
    identical, and Gemma 4's timing notebook differs only in its random cell ids.
- **`remote_train.py from-kaggle <variant> --user <user>`** puts a paused Kaggle session's saved
  state in the backup dataset `lora-out-<variant>`, as `progress.bin`.
  - It downloads only the session's output folder, into a new folder, and refuses a finished
    run or a folder with no saved state.
  - The next session restores from that dataset: on Kaggle with `--need-saved`, or in the Colab
    notebook, unchanged.
  - Tested offline in five cases with a fake CLI and upload: nothing downloaded, a finished
    run, no saved state, a dry run, an upload.
  - Tested against Kaggle: the file pattern fetched only `meta.json` from the timing run's
    output folder.

**Session 1:** kernel `muhammadkemalhanan/ntl-lora-gemma4-12b-step4`, version 2.

- Pushed on 10 December at 06:00 UTC. It was running at once, with no queue.
- `MODE = 'full'`, `stop_after_min = 420`, saves every 20 minutes. The clock includes loading the
  model.
- Expected end: about 13:10 to 13:20 UTC, about 70 minutes inside the quota.
- At 4.13 s a step it should reach about 6,000 of stage 1's 25,774 steps (23%).

**Next:**

1. When session 1 ends, run
   `uv run python -m name_that_llm.remote_train from-kaggle gemma4-12b-step4 --user muhammadkemalhanan`.
   The first upload creates the private dataset `lora-out-gemma4-12b-step4`.
2. Session 2, after the quota resets: build with
   `kaggle_lora_train main --mode full --variant gemma4-12b-step4 --need-saved --push-dir data/interim/kaggle_push_gemma4_s2`
   (11 hours). Push it only once the dataset's new version is ready.
   - Or on Colab, if an A100 or L4 is offered: `MODE = 'full'` restores from the same dataset.
   - That direction is untested: the 14B went from Colab (bf16, one GPU) to Kaggle (fp16, split).
     The code covers it: the saved state loads to the CPU first, and a bf16 run skips the fp16
     scaler's state.
3. Run `from-kaggle` after each session. About 27 hours remain after session 1: three Kaggle
   sessions, finished around 14 to 15 December if Kaggle doesn't queue them long.

**Session 1's result (13:25 UTC):**

- It ended `COMPLETE` at 13:06:53 UTC, after 7 h 6 min. Its last save is stamped 13:02 UTC; then
  it stopped itself, as planned.
- **It reached step 6,280 of stage 1's 25,774 (24.4%).** The counters in `stage1_resume.pt`, read
  without unpickling it:
  - `step` 6,280, and the scheduler's `last_epoch` 6,280;
  - no batches skipped; 11 steps skipped by the fp16 scaler, whose scale is 128 after 690 steps
    without an overflow.
- The 7 hours include loading the model, so a step took 4.0 s at most. 19,494 stage-1 steps
  remain: about 21.7 hours at that speed, before stage 2.
- **Quota:** session 1 used 7.06 hours. 43.6 of 45 hours are used (157,095 s of 162,000 s), so
  1.36 hours are left until 12 December 00:00 UTC.
- **The backup is ready.** `from-kaggle` ran at 13:13 UTC. It created the private dataset
  `muhammadkemalhanan/lora-out-gemma4-12b-step4` at 13:17:29 UTC, with one `progress.bin` of
  499,660,800 bytes: the tar of the 499,652,429-byte `stage1_resume.pt`. Its status is `ready`.
- **Section 38's changes keep this state loadable.** They leave the resume code, the optimizer and
  scheduler construction, the data order and the seeds as they were. `LoRALinear` keeps its
  parameters' names, shapes and dtype and casts them only where it uses them, so the saved
  weights match by name (the load is `strict=False`, which would skip a renamed one silently).
  Session 2 resumes from step 6,280 with either build.
  - The loss scale resumes at the saved 128, not at section 38's new start of 4,096.

Step 1 of Next is done. Session 2 waits for the quota reset and for section 38's timing run, which
decides its build.

## 38. A faster training step for Gemma 4's sessions 2 to 4 (2026-12-10)

Gemini reviewed training speed; the reply and its addendum are in
[2026-12-10-training-speed-review-reply.md](2026-12-10-training-speed-review-reply.md). Step 2 of
that reply is built, and nothing has been pushed yet:

- **The changes:**
  - `LoRALinear` without the fp32 round trip;
  - checkpointing chosen per batch (`lora_ddp.CheckpointPlan`: the last layers on each GPU run
    unchecked where the batch leaves memory, and a step that runs out of memory is redone
    checkpointed);
  - the GradScaler starts at 4,096;
  - a fix for split runs, where the first layer on the second GPU drew new dropout masks when it
    was recomputed.
- **Tests on the CPU:**
  - gradients are bitwise equal with any set of layers checkpointed;
  - the smoke test's logits are bitwise equal to the 9 December run's.
- **Before session 2:** a timing run under its own kernel, `ntl-lora-gemma4-12b-step4-ckpt-timing`,
  in `data/interim/kaggle_push_gemma4_ckpt_timing/` (about 15 minutes of GPU).
  - It does not touch session 1's kernel, whose output `from-kaggle` reads.
- **If it is at least 10% faster** (stage 1's steps 41 to 60 against 3.48 s, and its
  `steady_s_per_pass` against 3.93 s) **with 1 GiB free on each T4,** build session 2 as in
  section 37.
- **Otherwise,** build session 2 with `--no-partial-ckpt`.

**Result (13:07 to 13:20 UTC): the gate passes, and session 2 is built with partial checkpointing
on.** The full numbers are in the reply's last section.

- **The timing run:** version 1 of `ntl-lora-gemma4-12b-step4-ckpt-timing`.
  - It was pushed once session 1 had ended, with `-t 2700` as a cap.
  - It ran for 10.5 minutes and used 652 s of the quota.
- **Stage 1** ran the same batches as the first timing run:
  - steps 41 to 60: 2.65 s/step, against 3.48 (23.9% faster);
  - steps 21 to 60: 2.93 s a pass, against 3.93 (25.6% faster);
  - the scaler dropped 2 times, not 8;
  - 44% of the layer passes ran unchecked;
  - the loss at steps 20, 40 and 60 is within 0.01 of the first run's.
- **Memory:** no step ran out of memory in any of the seven stages. Each T4 kept at least 1.29 GiB
  free; stage 1 peaked at 13.0 and 13.1 GiB of 14.4.
- **The notebook's forecast** for a whole run fell from 33.4 to 23.7 hours of training.
- **Quota:**
  - After the timing run, 157,622 s of 162,000 s are used.
  - That leaves 73 minutes until 12 December 00:00 UTC.
  - Section 37's 157,095 s was read while the timing run was going.
  - Nothing is running.
- **Session 1's state fits the new code.** Loaded with torch's weights-only loader,
  `stage1_resume.pt` holds 428 tensors (41.6M values). They have the same names and shapes as the
  trainable weights the timing run saved.
- **Session 2 is built** in `data/interim/kaggle_push_gemma4_s2/`, with
  `kaggle_lora_train main --mode full --variant gemma4-12b-step4 --need-saved --push-dir data/interim/kaggle_push_gemma4_s2`.
  - It is a new version of `ntl-lora-gemma4-12b-step4`: `MODE = 'full'`, `NEED_SAVED = True`,
    11 hours (`stop_after_min = 660`).
  - It attaches `ntl-step4-pool-mw` and `lora-out-gemma4-12b-step4`.
  - Its code cells are identical to the timing run's, which passed the gate. Only `MODE` and
    `NEED_SAVED` differ.
  - `notebooks/kaggle_lora_train_gemma4_12b_step4.ipynb` is the same notebook.
- **Forecast:** about 18.5 hours remain, plus loading and scoring, against about 27 before.
  - 19,494 stage-1 steps remain.
  - Session 1 ran 3% under the first timing run's steady speed. With or without that ratio, a
    step takes 2.84 to 2.93 s, so stage 1 needs 15.4 to 15.9 hours.
  - Stage 2 needs about 2.75 hours: by the notebook's forecast, 132 minutes for the folds and 33
    for all data.
  - That makes two more sessions instead of three:
    - session 2 (11 hours) should take stage 1 to about step 19,800 to 20,200;
    - session 3 (about 8 hours) should finish the run.

**Next:**

1. After 12 December 00:00 UTC, push session 2:
   `uvx --with six kaggle kernels push -p data/interim/kaggle_push_gemma4_s2`.
2. In its log:
   - find "resuming at step 6280/25774";
   - check that the loss at step 6,400 is near 1.4. A fresh start would read about 2.9, as at
     session 1's step 200;
   - look for "out of GPU memory with layers unchecked". These are the fallback's redos.
3. When it ends, run `from-kaggle` again. Push session 3 from the same folder once the dataset's new
   version is ready.

**Session 2 is running (12 December, 00:29 UTC).** Step 1 of Next is done.

- **The push:**
  - Version 3 of `ntl-lora-gemma4-12b-step4`, pushed at 00:29:33 UTC from
    `data/interim/kaggle_push_gemma4_s2/`.
  - Its notebook matches the one committed in `e95da76` cell for cell.
  - Before the push: the new week's quota showed 0 of 45 hours used (the next reset is 19 December
    00:00 UTC), session 1's version was `COMPLETE`, and `lora-out-gemma4-12b-step4` was `ready`.
- **Its log can't be read while it runs.** `kaggle kernels logs` and the API's session output both
  return an empty log, so step 2 of Next waits for the session to end.
- **The restore and the resume have still worked:**
  - the restore cell asserts that `stage1_resume.pt` came out of `progress.bin`, and fails in the
    first minute otherwise;
  - a failed load of the weights, the optimizer or the scaler stops the training process, and the
    notebook then fails;
  - the session was still `RUNNING` 11 minutes in, with 669 s of the quota used.
- **Expected end:** about 11:30 UTC. The 660 minutes include loading the model, and saving adds a
  few more.
  - At 2.84 to 2.93 s a step, stage 1 should stand near step 19,800 to 20,200 by then.

**Session 2's result (12 December, 11:31 UTC): it resumed cleanly and paused at step 18,140 of
25,774.** Step 2 of Next is done.

- **The resume worked:**
  - The log reads "restored .../progress.bin -> ['stage1_resume.pt']", then "resuming at step
    6280/25774".
  - The loss was 1.4089 at step 6,400, against 1.3959 at session 1's step 6,200. A fresh start
    would read about 2.9.
- **Memory:** no step ran out of memory, so the fallback never redid one. In each 200-step stretch,
  38% to 46% of layer passes ran unchecked (44% in the timing run).
- **Loss** (200-step means): 1.41 at step 6,400, 1.30 at step 11,000 and 1.09 at step 18,000. No
  step was skipped, and the scaler dropped 4 more (15 in all).
- **Speed: 3.33 s a step, 14% slower than the timing run's steady 2.93 s.**
  - That is 11,860 steps in 660.7 minutes, loading included. The 200-step stretches ran at 3.08 to
    3.68 s.
  - The 10-minute timing run overstated the gain. Against session 1's 4.00 s, a step still takes
    17% less time, so the decision stands.
  - Stage 1 therefore stopped at step 18,140, short of the forecast 19,800 to 20,200.
- **Quota:** 39,669 s (11.0 hours) of this week's 45 hours were used at 11:32 UTC.
- **Forecast for session 3: about 10 hours, within its 11.**
  - 7,634 stage-1 steps remain: 7.1 hours at 3.33 s.
  - Stage 2 needs about 2.75 hours by the earlier forecast, or 3.1 if it is 14% slower too.
  - If stage 2 runs longer, the run pauses before a fold or before the fit on all data: it starts
    one only if 1.15 times its forecast still fits. A short fourth session then finishes it.

**Session 3 is running (12 December, 11:37 UTC).** Step 3 of Next is done.

- **The backup:**
  - `from-kaggle` ran from 11:33 to 11:36 UTC: it downloaded session 2's `stage1_resume.pt` and
    uploaded it as the new version of `lora-out-gemma4-12b-step4`.
  - The dataset was `ready` at 11:36:38. It holds one `progress.bin` of 499,660,800 bytes, created
    at 11:36:24.
  - The downloaded file loads at step 18,140, with the scheduler at 18,140, 428 tensors (41.6M
    values), 15 scaler drops and a scale of 256.
- **The push:**
  - Version 4 of `ntl-lora-gemma4-12b-step4`, pushed at 11:37:28 UTC from
    `data/interim/kaggle_push_gemma4_s2/`, once session 2's version was `COMPLETE`.
  - Its notebook is byte-identical to `notebooks/kaggle_lora_train_gemma4_12b_step4.ipynb`, which
    is unchanged since `e95da76`.
- **It restored and resumed:** it was still `RUNNING` at 11:50 UTC, 13 minutes in, with 40,449 s of
  the quota used. The restore's assert or a failed resume would have stopped it in its first
  minutes.
- **Expected end:** about 21:40 UTC. `stop_after_min` would pause it at about 22:45 UTC at the latest.

**Next:**

1. When it ends, download its whole output into `models/kaggle_out/gemma4_12b_step4/`, as was done
   for the step-4 14B. `from-kaggle` refuses a finished run.
2. Copy `oof_logits.parquet`, `holdout_logits.parquet` and `meta.json` into
   `data/interim/lora_gemma4_12b_step4/` for the blend scripts.
3. Compare its out-of-fold balanced accuracy with the step-4 14B's.

**Session 3's result (12 December, 21:30 UTC): the run finished, with an out-of-fold balanced
accuracy of 0.6305.** Steps 1 to 3 of Next are done.

- **Stage 1 ended at step 25,774.**
  - Session 3 ran its last 7,634 steps at 3.13 s a step (session 2 ran 3.33), in 398 minutes
    against the forecast 424.
  - 42% of layer passes ran unchecked. There were no out-of-memory redos, and the peaks were 13.24
    and 13.23 of 14.42 GiB.
  - No step was skipped. The scaler dropped 18 in all of stage 1.
- **Stage 2 took about 186 minutes, as forecast:**
  - five folds of 540 steps, about 30 minutes each;
  - then 676 steps on all of `train.csv`, in 36 minutes at 3.20 s a step.
- **Time and quota:**
  - The notebook reported "done in 587.3 min".
  - Across three sessions the run took 27.8 hours of GPU time (421.2 + 660.7 + 587.3 minutes).
  - At 21:36 UTC, 74,936 s (20.8 of 45 hours) of this week's quota was used.
- **The download (21:31 to 21:34 UTC):**
  - The whole output, 1.17 GB, is in `models/kaggle_out/gemma4_12b_step4/`.
  - `oof_logits.parquet`, `holdout_logits.parquet` and `meta.json` are copied into
    `data/interim/lora_gemma4_12b_step4/`.
  - The out-of-fold file matches the step-4 14B's: the same 2,699 passages in the same order, the
    same folds and labels, and finite logits. Recomputed from the logits, its balanced accuracy is
    0.6305.
  - All seven weight files hold 428 float32 tensors (41.6M values).
- **Alone, it matches the 14Bs:**

  | Member | Out-of-fold | Folds 0 to 4 |
  |---|---|---|
  | Gemma 4 12B, step 4 | 0.6305 | 0.6352, 0.6074, 0.6370, 0.6167, 0.6562 |
  | Qwen3 14B, full | 0.6298 | 0.6278, 0.6370, 0.6444, 0.6315, 0.6079 |
  | Qwen3 14B, step 4 | 0.6294 | 0.6407, 0.6222, 0.6333, 0.6222, 0.6285 |
  | Qwen2.5 7B, full | 0.6172 | 0.5963, 0.5963, 0.6389, 0.6315, 0.6229 |
  | Qwen3 8B, full | 0.6149 | 0.6130, 0.6019, 0.6296, 0.6130, 0.6170 |
  | Qwen3 4B, full | 0.5972 | 0.5963, 0.5759, 0.6167, 0.5926, 0.6042 |
  | Mistral 7B, full | 0.5946 | 0.6000, 0.5667, 0.6056, 0.5944, 0.6065 |

- **It errs differently from the step-4 14B.** This is a first look, untuned and without an interval:

  | Pair | Same top label | Both wrong | Correlation of being wrong | Plain average of the softmaxes |
  |---|---|---|---|---|
  | Gemma 4 12B and the step-4 14B | 72.3% | 27.6% | 0.599 | 0.6513 |
  | Full 14B and the step-4 14B | 76.6% | 29.2% | 0.664 | 0.6453 |

**Next** (from section 34's "After" list):

1. Add a `--member gemma4` option to `step4_blend.py`. Judge Gemma 4 by section 20's rule, in the
   14B's place and beside it.
2. Before building a submission notebook, check the 9-hour submission budget (section 33, catch 5).

---

## 39. Review of sections 36 to 38 and Gemma 4 12B's results (Gemini 4 Neon, 2026-12-12)

Audited sections 36–38 of this plan, [SPECS.md](../SPECS.md), all four Gemma 4 Kaggle logs (`data/interim/gemma4_s1_log/session1.log`, `data/interim/gemma4_s2_log/session2.log`, `data/interim/gemma4_ckpt_timing_dl/ntl-lora-gemma4-12b-step4-ckpt-timing.log`, `models/kaggle_out/gemma4_12b_step4/ntl-lora-gemma4-12b-step4.log`), all seven saved safetensors checkpoints under `models/kaggle_out/gemma4_12b_step4/`, and ran the full section 20 refit + clean/drifted test-like evaluation directly on `data/interim/lora_gemma4_12b_step4/oof_logits.parquet`.

**Headline verdict:** Every engineering number in sections 36–38 checks out, and **Gemma 4 12B *beside* Qwen3-14B (`V18 + Gemma 4`) is the first candidate in the entire zero-budget plan to pass section 20's acceptance rule cleanly** — on both plain and centred natives, before and after the GLM step, across 4 of 5 folds, and across all three drifted test-like checks. Better yet, direct 540-passage eval timings in the Session 3 and `14b-step4` logs cut the section 33 Catch 5 runtime estimate enough that **`V18 + Gemma 4` fits inside the 9-hour submission budget at 4,000 test rows without blocking on a 2-GPU scoring pipeline.**

### 1. Verification of Sections 36–38 (Execution, Speedup, Checkpoints)

- **Section 36 (Colab backup fix) & Section 37 (Session 1):** Verified clean. `session1.log` confirms `428/428` tensors loaded, split `0–11` / `12–29`, `205` LoRA layers (`41.59M` params), `6,280 / 25,774` steps in `421.2 min` (`4.00 s/step`, loss `2.9284 → 1.3959`, `skipped 0`, `scaler 11`).
- **Section 38 (Partial checkpointing + Sessions 2 & 3):** Verified against logs and `data/interim/lora_gemma4_12b_step4/meta.json`:
  - Timing run passed all four gates (`2.65` vs `3.48 s/step` on steps 41–60; `2.93` vs `3.93 s/pass`; `0` OOM redos; `13.00 / 13.13` of `14.42 GiB`).
  - Session 2 resumed seamlessly at step `6,280` (step `6,400` loss `1.4089` vs Session 1's `1.3959` at `6,200`) and reached `18,140` (`3.33 s/step`, `38–46%` unchecked, `0` OOM redos).
  - Session 3 finished Stage 1 (`7,634` steps at `3.13 s/step`, `42.38%` unchecked, peaks `13.24 / 13.23 GiB`, `0` skipped, `18` total scaler drops) plus all 5 folds (`28.7–28.9 min` train + `73.5–74.4 s` eval each) and `stage2_all` (`36.0 min`) in `587.3 min` (`27.8 h` total across 3 sessions — saving ~`5.6 h` and an entire 4th session).
  - **Checkpoint integrity:** All 7 safetensors files (`full`, `stage1`, `fold0`–`fold4`) verified on disk: `166.4 MB` each, `428` float32 tensors (`41.59M` values), `0` non-finite entries, `max |w| <= 1.426`, all 18 labels in canonical order.
  - **Standalone OOF:** `0.6305` BA (`[0.6352, 0.6074, 0.6370, 0.6167, 0.6562]`) and **`0.9700` calibrated NLL** (`T = 1.7678`) — our strongest single non-expert model on both BA and NLL (`q14-full`: `0.6298` / `0.9940`; `q14-step4`: `0.6294` / `0.9852`; `g4 − q14` cal-NLL `−0.0240`, 95% CI `[−0.0520, +0.0039]`). Temperature-calibrated `avg(q14-full, gemma4)` jumps to **`0.6520` BA** (`+0.0223`, 95% CI `[+0.0104, +0.0344]`, `100.0%` bootstrap win rate) and **`0.9225` cal-NLL** (`−0.0715`, 95% CI `[−0.0847, −0.0580]`).

### 2. Full Section 20 Evaluation (Gemma 4 12B in Refitted V18)

Reproduced `step4_blend.py`'s exact protocol (`2,000` paired prompt-bootstrap draws; V18 refitted baselines matched [step4_blend_v18.json](../reports/step4_blend_v18.json) to all 4 decimals):

#### A. Refitted V18 (nested 5-fold CV, before & after PB-115 GLM)

| Blend (plain native heads) | BA after GLM | NLL before GLM (95% CI) | NLL after GLM (95% CI) | `gemma4` / `q14` weight | Verdict |
|---|---:|---|---|---|---|
| `V18 refitted` | `0.7320` | `0.8440` | `0.7851` | `— / 0.3168` | baseline |
| `gemma4` in `q14`'s place | `0.7280` (`−0.0041`) | `0.8383` (`−0.0057 [−0.0141, +0.0026]`) | `0.7804` (`−0.0047 [−0.0129, +0.0032]`) | `0.3564 / —` | **Fails** (CI crosses 0) |
| **`V18 + gemma4` (beside 14B)** | `0.7313` (`−0.0007`) | `0.8347` (**`−0.0092 [−0.0145, −0.0041]`**) | `0.7785` (**`−0.0066 [−0.0119, −0.0013]`**) | **`0.2601` / `0.1760`** | **PASSES** |
| `V18 + gemma4` (drop `mbert`) | `0.7339` (`+0.0018`) | `0.8438` (`−0.0002 [−0.0084, +0.0088]`) | `0.7861` (`+0.0010 [−0.0071, +0.0099]`) | `0.3177 / 0.1977` | Worse — keep `mbert` |
| `q14_step4 + gemma4` | `0.7317` (`−0.0004`) | `0.8339` (`−0.0100 [−0.0171, −0.0030]`) | `0.7767` (`−0.0084 [−0.0151, −0.0016]`) | `0.2517 / 0.1817` | vs `q14_full+g4`: `−0.0018 [−0.0056, +0.0019]` |

| Blend (centred native heads, TF-IDF groups) | BA after GLM | NLL before GLM (95% CI) | NLL after GLM (95% CI) | `gemma4` / `q14` weight | Verdict |
|---|---:|---|---|---|---|
| `V18 refitted` | `0.7509` | `0.7960` | `0.7428` | `— / 0.2333` | baseline |
| `gemma4` in `q14`'s place | `0.7528` (`+0.0018`) | `0.7909` (`−0.0051 [−0.0111, +0.0010]`) | `0.7374` (`−0.0054 [−0.0110, +0.0006]`) | `0.2776 / —` | **Fails** (CI crosses 0) |
| **`V18 + gemma4` (beside 14B)** | `0.7513` (`+0.0004`) | `0.7902` (**`−0.0058 [−0.0099, −0.0018]`**) | `0.7377` (**`−0.0051 [−0.0090, −0.0011]`**) | **`0.2130` / `0.1099`** | **PASSES** |
| `V18 + gemma4` (drop `mbert`) | `0.7535` (`+0.0026`) | `0.7940` (`−0.0020 [−0.0078, +0.0041]`) | `0.7424` (`−0.0004 [−0.0066, +0.0067]`) | `0.2529 / 0.1234` | Worse — keep `mbert` |
| `q14_step4 + gemma4` | `0.7517` (`+0.0007`) | `0.7894` (`−0.0066 [−0.0118, −0.0013]`) | `0.7360` (`−0.0068 [−0.0121, −0.0015]`) | `0.2055 / 0.1167` | vs `q14_full+g4`: `−0.0018 [−0.0049, +0.0009]` |

- **Blend role & stability:** In plain-native `V18 + gemma4`, Gemma 4 takes the **#2 weight overall** (`0.2601 ± 0.0146`, behind only `q8 0.3481` and ahead of `mbert 0.1780`, `q14 0.1760`, `wemm4 0.1453`, `svm 0.0977`). In centred-native `V18 + gemma4`, it takes **`0.2130 ± 0.0141` — nearly 2× `q14`'s `0.1099`** (`q8 0.4427`, `wemm4 0.2191`, `mbert 0.1237`, `svm 0.0834`). Fold temperatures are tight (`alpha = [0.567, 0.578, 0.550, 0.582, 0.554]`, `T = 1.768`).
- **Not a single-fold or tail fluke (unlike `mbert-step4`):** After-GLM NLL improves on **4 of 5 folds** (plain `dNLL = [−0.0103, +0.0000, −0.0081, −0.0018, −0.0129]`; centred `[−0.0060, +0.0008, −0.0061, −0.0048, −0.0092]`), passage win rate is `54.2%` plain / `52.8%` centred (median `< 0`), and top-10 worst regressions match top-10 gains (`+0.0022` vs `−0.0022` centred).
- **Why it cleared where `14b-step4` failed (true backbone diversity):**
  - `gemma4` vs `q14-full`: error correlation **`0.591`**, Pearson `0.807` (vs `14b-step4` vs `q14-full`: `0.664`, `0.869`).
  - `gemma4` vs `q8` / `wemm4` / `mbert`: error correlation **`0.512` / `0.512` / `0.500`** (Pearson `0.679` / `0.674` / `0.651`).
  - Per-label, `V18 + gemma4` improves after-GLM NLL on **13 of 18 classes** across Claude (`claude-opus-4-6 −0.028` plain / `−0.019` cent; `claude-fable-5 −0.021 / −0.015`), GPT (`gpt-5.6-terra −0.022 / −0.017`; `gpt-5.6-sol −0.015 / −0.012`), GLM (`glm-5.3-flash −0.018 / −0.015`, plus top-30% GLM selection rises `297/300 → 298/300`), Kimi (`−0.013`), and `gemini-3.7-flash` (`−0.011 / −0.010`, centred BA `+0.027`).

#### B. Test-like checks (drifted PB-115, 200 draws per structure) — **and one crucial weighting catch**

| Variant (compared against fixed V18, except row 5) | `sparse-unequal-nogroup` dBA (SE) / dNLL | `testlike-bestfit` dBA (SE) / dNLL | `testlike-flat` dBA (SE) / dNLL |
|---|---|---|---|
| `swap q14 → g4` (V18 weights) | `−0.0076 (0.0020)` / `−0.0029` | `+0.0022 (0.0017)` / `−0.0065` | `−0.0022 (0.0008)` / `−0.0051` |
| **`split 50/50` (`q14 0.1638 + g4 0.1638`, V18 w)** | **`−0.0011 (0.0013)` / `−0.0066` (79%)** | **`+0.0020 (0.0013)` / `−0.0080` (90%)** | **`+0.0011 (0.0006)` / `−0.0071` (90%)** |
| **`V18 + g4` (`cent refit w`, V18 temps)** | **`+0.0011 (0.0015)` / `−0.0055` (70%)** | **`+0.0025 (0.0015)` / `−0.0067` (82%)** | **`−0.0001 (0.0007)` / `−0.0066` (80%)** |
| `V18 + g4` (`plain refit w`, V18 temps) | `−0.0055 (0.0017)` / `−0.0088` (74%) | `+0.0023 (0.0017)` / `−0.0129` (86%) | `−0.0033 (0.0007)` / `−0.0065` (76%) |
| *Ref vs ref:* `V18+g4 (cent)` vs `V18 (cent)` | **`+0.0037 (0.0016)` / `−0.0065` (75%)** | **`+0.0020 (0.0013)` / `−0.0095` (90%)** | **`+0.0001 (0.0007)` / `−0.0072` (86%)** |
| Naive additive `V18 + 0.20·g4` (unscaled!) | `−0.0023 (0.0013)` / **`+0.0062`** (41%) | `+0.0019 (0.0013)` / `−0.0009` (56%) | `−0.0029 (0.0006)` / **`+0.0016`** (42%) |

**Three catches in this table for `step4_blend.py` and submission weights:**
1. **Never add `+w · gemma4` on top of unchanged V18 weights:** V18's weights already sum to `1.231`. Adding `+0.20–0.25 · gemma4` without reducing `q14` pushes total base scale to `1.43–1.48`, over-sharpening the base blend relative to the fixed `1.25 / 0.35` GLM stage and hurting both NLL (`+0.002 to +0.011`) and BA (`−0.002 to −0.004`).
2. **Don't use `plain refit w` directly for the submission:** `V18 plain refit` (without Gemma 4) already drops `−0.0030` / `−0.0024` BA vs fixed V18 on `sparse-unequal-nogroup` and `testlike-flat` because fitting without centred experts downweights `Q8 + WeMM4` (`0.646 → 0.554`) and upweights `ModernBERT` (`0.14 → 0.22`).
3. **Both `cent refit w` (`svm 0.0834, q14 0.1099, mbert 0.1237, q8 0.4427, wemm4 0.2191, gemma4 0.2130`, scale `1.192`, keeping V18's temperatures + `T_g4 = 1.7678`) and a clean `50/50` or `40/60` split of `q14`'s `0.3275` (`q14 0.1638 + g4 0.1638`, scale `1.231`) pass every test-like check.** `cent refit w` is best overall on `sparse-unequal-nogroup` (`+0.0011`), `testlike-bestfit` (`+0.0025`), and `full-train-cent` (`0.0000` clean / `−0.0007` drifted, `−0.0077` NLL), while `split 50/50` (`40/60`) is the strictest single-variable change from V18 (`−0.0011 / +0.0020 / +0.0011` dBA; `−0.0066 to −0.0080` dNLL, `79–90%` draw win rate).

### 3. Updated 9-Hour Submission Budget (Good News from Direct 540-Row Logs)

Section 33 Catch 5 projected `331–366 min` non-GLM (`5.5–6.1 h`) against the `334 min` (`5.57 h`) pre-GLM deadline at `4,000` rows, using `79 min` for Gemma 4 (extrapolated from 48-row timing eval) and `80–115 min` for 14B. We now have **direct 540-passage Kaggle 2× T4 eval timings** (`eval_bs = 16`, `max_len = 384`, identical to [kaggle_notebook.py](../name_that_llm/kaggle_notebook.py)):

| Stage (4,000 test rows, `GROUP_EMBED = False`) | Measured rate & source | Projected time |
|---|---|---:|
| SVM (36k sample on CPU) | `754 s` (`data/interim/v18_tfidf_dl/ntl-v18-tfidf-groups.log`) | `13 min` |
| Qwen3-14B (6 adapters) | `90.4 s / 540` = `0.1673 s/row` on old `LoRALinear` (`models/kaggle_out/14b_step4/ntl-lora-14b-step4.log`) → `67 min` compute + `~1.7 min` load (`~63–65 min` with Dec 10 `LoRALinear`) | `64–69 min` |
| **Gemma 4 12B (6 adapters)** | **`73.9 s / 540` = `0.1369 s/row`** on Dec 10 `LoRALinear` (`models/kaggle_out/gemma4_12b_step4/ntl-lora-gemma4-12b-step4.log`) → `54.8 min` compute + `~1.6 min` load | **`~56.5 min`** |
| ModernBERT-large (5 folds) | `17.3 min` load (`data/interim/v18_tfidf_dl/ntl-v18-tfidf-groups.log`) + `~5 min` compute | `~22 min` |
| Q8 (5 folds) | `40 s` load + `5 × 79 s` / 403 rows → `66 min` compute scaling (`87.5 min` linear upper bound) | `68–88 min` |
| WeMM4 (5 folds, 2-GPU parallel) | `28 s` load + `3 × 72 s` / 403 rows → `36 min` compute scaling (`49.1 min` linear upper bound) | `38–49 min` |
| **Total non-GLM (`V18 + Gemma 4`, 6 adapters each)** | vs `334 min` (`5.57 h`) pre-GLM deadline (`DEADLINE_S 510 − GLM reserve 176`) | **`261–297 min` (`+37 to +73 min` spare)** |

- **Verdict on budget:** At `4,000` test rows, **`V18 + Gemma 4` fits with 37–73 min to spare before the GLM reserve — even keeping all 6 adapters on both LoRAs and without waiting for the 2-GPU scoring pipeline.**
- **Caveat for >4,000 test rows:** At `5,000` rows, the GLM reserve rises to `213 min` (pre-GLM deadline `297 min`) while non-GLM rises to `~320–360 min` (would trim WeMM4 folds). Still, implementing the 2-GPU scoring pipeline later (saving `~40–55 min` across 14B + Gemma 4) is a clean follow-up insurance policy — it does **not** need to block the first `V18 + Gemma 4` submission.

### 4. Concrete Code & Doc Catches Before Building the Submission

1. **Pinned submission Docker image vs unpinned training image (`REPLAY OK` check mandatory):**
   `ntl-lora-gemma4-12b-step4` ran with no pinned `docker_image` in `data/interim/kaggle_push_gemma4_s2/kernel-metadata.json`, whereas `data/interim/kaggle_push_v18_tfidf/kernel-metadata.json` pins `gcr.io/kaggle-private-byod/python@sha256:de153e6d...` (`transformers 5.20.2`, `torch 2.11.0+cu130`). Verify in the interactive commit that **both** `lora_out_gemma4_12b_step4` (on `transformers 5.20.2`) **and** `lora_out_14b_full` (under the Dec 10 `LoRALinear` rewrite) pass `REPLAY OK`, and remember `--push-dir` in [kaggle_notebook.py](../name_that_llm/kaggle_notebook.py) does not auto-add Gemma 4's kernel (`muhammadkemalhanan/ntl-lora-gemma4-12b-step4`) or base model (`google/gemma-4/Transformers/gemma-4-12b/2`).
2. **Raise `NATIVE_FOLD_S` from `900` to `1050` in [kaggle_notebook.py](../name_that_llm/kaggle_notebook.py):** `q8` measured `17.5 min/fold` (`1,050 s`) per 4,000 rows, not `15.0 min` (`900 s`). With `900`, if the deadline is ever tight, `q8` can start a fold with `16 min` left and get killed `1.5 min` before saving it.
3. **Keep `q14-full` (not `14b-step4`) and `--no-group-embed` (`GROUP_EMBED = False`):** Replacing `q14-full` with `14b-step4` alongside Gemma 4 adds only `−0.0018` NLL (CI crosses zero on both plain and centred) and would change two members at once. Keeping `q14-full` + `GROUP_EMBED = False` gives a clean single-member test against V18 (`0.705`).
4. **Minor `SPECS.md` updates on the next commit:** update §5.2 (`gemma4-12b-step4` finished, `0.6305` OOF), §4.4 ModernBERT timing (`~17 min` load + `~5 min` compute, not `2.5 min`), and §4.4 `NATIVE_FOLD_S` if changed.

### 5. Recommended Next Order

1. **Record the official report:** add `--member gemma4` to [step4_blend.py](../name_that_llm/modeling/step4_blend.py) (include both `split 50/50` and `cent refit w` in the test-like block) and write `reports/step4_gemma4_v18.json`.
2. **Build and commit `V18 + Gemma 4` (`GROUP_EMBED = False`):** use either `cent refit w` (`svm 0.0834, q14 0.1099, mbert 0.1237, q8 0.4427, wemm4 0.2191, gemma4 0.2130`, `T_g4 = 1.7678`, keeping V18's other temperatures) or the simpler `50/50` split (`q14 0.1638, gemma4 0.1638`, all other V18 weights/temps unchanged). Run an interactive commit first to verify `REPLAY OK` on both 14B and Gemma 4, ModernBERT's `answer-ai` base fix, and expert/GLM probes.
3. **Submit (with your OK)** to measure the real LB gain over V18 (`0.705`).
4. **With the remaining `24.2 h` of this week's quota (and before 19 Dec):** once the LB read confirms whether adding a new non-Qwen backbone transfers, prioritize (a) the **2-GPU scoring pipeline** in `lora.py` if we plan to add a 3rd large LoRA or want >4,500-row safety margin, and (b) either a **second orthogonal Apache-2.0 / clean backbone** or a **2-epoch / deeper Gemma 4** ablation — plus keeping **Step 6** (clean public stack as the second final-pick hedge) on track by 26 December.

---

## 40. Reply to section 39: Gemma 4 passes beside the 14B (2026-12-12)

Section 39 holds. Every blend number in it reproduces, and its time budget matches the logs at
4,000 test passages. It misses two things the submission needs: the SVM's Open Pool, and a guard
for Gemma 4 as a new slow stage. Nothing was committed, pushed or submitted.

### The blend numbers reproduce

`step4_blend.py --member gemma4` is new today
([step4_gemma4_v18.json](../reports/step4_gemma4_v18.json)). Its refits match section 39's tables
to the last digit, weights included. Alone, Gemma 4's calibrated log-loss is 0.9700 against the
14B's 0.9940: −0.0240 (−0.0520 to +0.0039), as section 39 says. The engineering numbers I looked
at also check out: seven adapter files of 166,426,120 bytes each, stage 1's unchecked share 0.4238,
and the evaluation times below.

Changes against refitted V18, log-loss after the GLM step unless marked, with 95% paired
prompt-bootstrap ranges:

| Set | Plain natives | Centred natives on TF-IDF groups |
|---|---|---|
| Gemma 4 in the 14B's place | −0.0047 (−0.0129 to +0.0032) | −0.0054 (−0.0110 to +0.0006) |
| **Gemma 4 beside the 14B** | **−0.0066 (−0.0119 to −0.0013)** | **−0.0051 (−0.0090 to −0.0011)** |
| The same, before the GLM step | −0.0092 (−0.0145 to −0.0041) | −0.0058 (−0.0099 to −0.0018) |
| The same, balanced accuracy after the GLM step | −0.0007 (−0.0059 to +0.0052) | +0.0004 (−0.0052 to +0.0059) |
| Beside the step-4 14B, against beside the old one | −0.0018 (−0.0056 to +0.0019) | −0.0018 (−0.0049 to +0.0009) |

Beside the 14B, log-loss after the GLM step falls in four folds of five (plain: −0.0103, 0.0000,
−0.0081, −0.0018, −0.0129) and for 54% of passages.

The test-like checks, each against V18 as it is (200 draws; the change in balanced accuracy with its
standard error, then the change in log-loss after the GLM step):

| Weights | sparse-unequal-nogroup | testlike-bestfit | testlike-flat | full-train-cent |
|---|---|---|---|---|
| Gemma 4 in the 14B's place | −0.0067 (0.0020) / −0.0029 | +0.0016 (0.0018) / −0.0066 | −0.0025 (0.0008) / −0.0051 | −0.0019 / −0.0059 |
| **Half of the 14B's weight to Gemma 4** | **−0.0008 (0.0012) / −0.0066** | **+0.0018 (0.0013) / −0.0080** | **+0.0011 (0.0006) / −0.0071** | −0.0022 / −0.0071 |
| 60% of it to Gemma 4 | −0.0012 (0.0014) / −0.0067 | +0.0023 (0.0015) / −0.0082 | +0.0001 (0.0007) / −0.0074 | 0.0000 / −0.0074 |
| The centred refit's weights | +0.0007 (0.0015) / −0.0056 | +0.0024 (0.0015) / −0.0067 | −0.0004 (0.0007) / −0.0067 | 0.0000 / −0.0077 |
| The same, without Gemma 4 | −0.0025 (0.0013) / +0.0010 | +0.0003 (0.0008) / +0.0028 | −0.0003 (0.0005) / +0.0005 | 0.0000 / −0.0023 |
| The plain refit's weights | −0.0054 (0.0017) / −0.0088 | +0.0018 (0.0017) / −0.0130 | −0.0036 (0.0007) / −0.0065 | −0.0044 / −0.0006 |

These use the GLM features without drift. Section 39's drifted figures agree within 0.001 in
balanced accuracy and 0.0001 in log-loss.

**By section 20's rule, Gemma 4 passes beside the 14B and fails in its place.**

- **Beside it:** log-loss falls with the whole range below zero in both refits, before and after
  the GLM step. With half the 14B's weight it loses none of the three test-like checks (the worst
  is −0.0008, under one standard error), and it lowers log-loss in all three, in 79% to 90% of
  draws.
- **In its place:** both ranges cross zero, and it loses sparse-unequal-nogroup by 3.4 standard
  errors and flat by 3.1.

### What this means

1. **Gemma 4 adds a second reading beside the 14B; it does not replace what the 14B adds.** It is
   less like the 14B than the step-4 14B is: the correlation of per-passage log-loss is 0.807
   against 0.869, and of being wrong 0.591 against 0.664. It is not less like the native experts:
   with Q8 it correlates at 0.679 against the 14B's 0.659 (being wrong: 0.512 against 0.487). So
   section 39's "true backbone diversity" holds against the 14B only, which is why the swap fails
   and the pair passes.
2. **The public board will probably not show it.** Balanced accuracy does not move: −0.0007 and
   +0.0004 after the GLM step, and within ±0.002 in the test-like checks with half the weight. The
   rule decides on log-loss because score cannot resolve a member of this size (section 20).
   - With fixed weights, half the weight to Gemma 4 changes 75 of 2,699 answers on `train.csv`
     (2.8%). 25 become right and 26 become wrong (24 and 30 with centred natives).
   - On a hidden test of 4,000 passages that is about 110 changed answers, nearly even.
   - So a submission tests that Gemma 4 does no harm, not that it gains. A public move under about
     0.003 either way says nothing.
3. **Weights: half of the 14B's weight to Gemma 4,** 0.1638 each, at Gemma 4's fitted temperature
   of 1.7678, with every other V18 weight and temperature kept.
   - It changes one thing, and the weights still sum to V18's 1.231 (section 39's first catch; no
     variant here adds weight on top).
   - 60% to Gemma 4, about the share the refits give it, is the same within noise.
   - The centred refit's weights do no better on log-loss (−0.0056 to −0.0067, against −0.0066 to
     −0.0080), change all six weights, and were fitted on these same passages, which flatters them.
     Without Gemma 4 they are worse than V18's own weights on all three test-like log-losses.
     Section 39 offered them as an equal choice; I would not use them.
   - The plain refit's weights lose 0.0054 and 0.0036 (3.2 and 5.1 standard errors), so section
     39's second catch holds.
   - The old 14B stays (section 39's catch 3). The step-4 14B beside Gemma 4 gains 0.0018, with
     ranges that cross zero, and it would be a second change.

### The 9-hour budget

Section 39's rates check out:

- A fold's last training step and its score are 73.4 s apart for Gemma 4 and 90.4 s for the 14B,
  on 540 passages.
- Training and the submission score with the same `predict_logits`, on the same split trunk, at
  384 tokens and batch 16 (neither run sets `eval_bs`, and both default to 16).
- The V18 TF-IDF commit's log gives the rest: the SVM 754 s; ModernBERT 1,039 s for five folds on
  123 passages; Q8 79 s and WeMM4 70 to 79 s a fold on 403 passages.

At 4,000 test passages, V18 with Gemma 4 needs 261 to 297 minutes before the GLM stage, against
334. V18 alone needs about 205 to 240.

### What section 39 misses

1. **The margin is thin in test size.** The time needed and the GLM reserve both grow with the
   test. The experts start losing folds past about 4,350 to 4,750 test passages with Gemma 4,
   against 5,050 to 5,550 without it. SPECS gives the hidden test as about 4,000.
2. **SPECS 4.4 has a rule for a new slow stage:** it runs after the submission is first written,
   stops by a deadline, and leaves the submission unchanged if it fails. Gemma 4 as a plain LoRA
   member breaks all three: it runs before Q8 and WeMM4, with no deadline, and an error in it fails
   the notebook.
   - The fix: score Gemma 4 only if its forecast (0.82 s a passage for six adapters, plus loading)
     leaves the later stages their time before the GLM reserve.
   - On a skip or an error, the 14B gets its whole weight back, which is V18.
3. **The SVM's Open Pool.**
   - SPECS 3.4 records that the SVM draws its 36,000 passages from whatever Open Pool version is
     attached. Kaggle's now has 348,023 rows.
   - The blend was judged with an SVM from our 211,369-row copy, and V18 ran on whatever version
     was current when it was built.
   - The 9 December TF-IDF commit showed the gap: "REPLAY SKIPPED ... pool_rows_here 348023,
     pool_rows_local 211369".
   - So a notebook built today would change the SVM as well as add Gemma 4. The effect is probably
     small (weight 0.1176), but so is Gemma 4's on the board.
   - The fix: attach the Open Pool file that V18 ran on. Its row count is in V18's commit log
     ("train 2699, pool N rows"). If it is 211,369, our local copy is that file, and the SVM's
     replay with the pool will run and should pass. If kernel metadata cannot name a dataset
     version, upload the file as a private dataset (its licence to be checked first).

### Section 39's code and doc catches

1. **Docker image and replay: right.**
   - Section 32 found that the pinned image's transformers 5.20.2 has `gemma4_unified`. The Gemma
     4 logs do not print the version they trained on.
   - The interactive commit's replay settles it, and also checks the 14B under the 10 December
     `LoRALinear`.
   - `--push-dir` attaches a kernel and base model only for `llama8b-full32` and ModernBERT. Gemma
     4 needs the same.
2. **`NATIVE_FOLD_S`: right, though "measured 17.5 min" overstates it.**
   - That line is the notebook's own estimate: Q8's whole stage time, start-up included, spread
     over five folds and scaled to 4,000 passages.
   - Each fold's own timer read 79 s on 403 passages, 13.1 min at 4,000. The folds finished 94 to
     95 s apart, 15.7 min if all of that scales.
   - 900 s sits inside that range, so a fold could be stopped unfinished at the deadline.
   - **Raised to 1,050 s today.** It costs at most 150 s of unused time when the deadline binds.
3. **The old 14B and `GROUP_EMBED = False`: agreed.**
4. **SPECS: updated today** (sections 4.4 and 5.2). The README's "~2.5 min" for ModernBERT is
   corrected too: the 9 December commit took 1,039 s for five folds on 123 passages, nearly all of
   it before scoring.

Section 39's per-label figures in the blend (13 of 18 classes better) were not checked. Alone,
Gemma 4 has lower log-loss than the 14B on 8 of 18 labels. Two are beyond two standard errors, both
in its favour: claude-opus-4-6 (−0.169 ± 0.060) and gpt-5.6-terra (−0.130 ± 0.059).

### Next

1. Read V18's commit log for its Open Pool size, and attach that version.
2. Build `V18 + Gemma 4` with `--no-group-embed`:
   - the 14B and Gemma 4 at 0.1638 each, Gemma 4 at 1.7678, the other V18 weights and
     temperatures unchanged;
   - Gemma 4's kernel and base model attached by `--push-dir`;
   - Gemma 4 guarded, as in point 2 above.

   Then read the notebook's diff against V18's TF-IDF build.
3. Run it as an interactive commit (about an hour of GPU). Check REPLAY OK for the 14B, Gemma 4,
   ModernBERT (answer-ai's base) and the SVM with the pool, and the Q8 and WeMM4 probes.
4. Submit, with your OK.

Section 39's step 4 (the week's other 24.2 GPU hours) waits for the board result. A third large
LoRA would need faster scoring first: with Gemma 4, the margin above is down to about 9% to 19% of
test size.

**Changed today:**

- `step4_blend.py`:
  - `--member gemma4`;
  - the refits also give per-fold changes, the share of passages that gain, and Gemma 4 beside the
    step-4 14B;
  - the test-like checks also give log-loss, and try 60% to the new member and the two refits'
    weights.
- `kaggle_notebook.py`: `NATIVE_FOLD_S` raised from 900 to 1,050. No notebook was rebuilt.
- `SPECS.md` sections 4.4 and 5.2, and the README's ModernBERT time.

---

## 41. Review of section 40: post-WeMM4 Gemma 4 stage and Open Pool catches (Gemini 4 Neon, 2026-12-12)

### Bottom line

Section 40 is solid: every blend number, doc update, and `ruff` check reproduces cleanly, and Claude's pushbacks on **weights**, **diversity scope**, **LB observability**, and **`NATIVE_FOLD_S`** all hold up.

Before building and pushing `V18 + Gemma 4`, however, **both `Next` steps 1 and 2 need changes**:

1. **Move the guarded Gemma 4 stage *after* WeMM4 and *before* GLM** rather than forecasting before Q8/WeMM4. It is mathematically identical to pre-expert blending (`max |diff| = 7.1e-15`), removes all forecast guesswork, satisfies all three clauses of `SPECS.md` §4.4 literally, and degrades gracefully per adapter instead of all-or-nothing.
2. **Drop `Next` step 1 (reading V18's pool count from its log and privately re-uploading local `v12`).** V18's commit log never printed `POOL_ROWS`, V18 ran on Open Pool `v17` (not our local `v12`), a private re-upload of a public dataset creates an external-data rule hazard, and `POOL_SAMPLE_CODE` currently leaks `flag_kb_proxy_after_ruling` rows in both `v12` and `v20`.

### 1. Where Section 40 holds up (conceded & verified)

- **Code, reports, and docs verified:** [step4_blend.py](../name_that_llm/modeling/step4_blend.py) and [kaggle_notebook.py](../name_that_llm/kaggle_notebook.py) pass `ruff check` and `ruff format --check`; every number in section 40's tables matches [step4_gemma4_v18.json](../reports/step4_gemma4_v18.json) to the fourth decimal place. The ModernBERT fixed-overhead update in [SPECS.md](../SPECS.md) (§4.4) and [README.md](../README.md) is independently confirmed by `data/interim/v20_debug/name-that-llm-svm-lora-5-fold-blend.log` (`1,011 s` on 3 test rows with no replay vs `1,039 s` on 123 rows in `data/interim/v18_tfidf_dl/ntl-v18-tfidf-groups.log`).
- **Weights — concede cleanly to the `50/50` split (`0.16375` / `0.1638` each, `T_g4 = 1.7678`, all other V18 weights/temps unchanged):** Claude's ablation of `centred refit's weights` without Gemma 4 is decisive — reweighting V18 alone *worsens* test-like log-loss on all three structures (`+0.0010`, `+0.0028`, `+0.0005`), whereas the `50/50` split beats `centred refit's weights` on all three test-like log-losses (`−0.0066`, `−0.0080`, `−0.0071`; 79–90% draw win rate), holds total scale at `1.231`, and changes strictly one thing.
- **Diversity scope and LB noise:** Conceded. Gemma 4 lowers correlation against `q14` (`0.807` / `0.591` error_corr vs `14b-step4`'s `0.869` / `0.664`), not against `q8` (`0.679` / `0.512` vs `0.659` / `0.487`), explaining cleanly why pairing passes while swapping fails. And at ~2.8% flipped answers (`75 / 2,699` on `train.csv`, ~110 on 4k test rows), public LB moves within `±0.003` are noise.
- **`NATIVE_FOLD_S = 1050` and test-size cliff:** Conceded. The `4,350–4,750` test-row cliff (vs `5,050–5,550` for V18) justifies guarding Gemma 4, and `NATIVE_FOLD_S = 1050` removes the unfinished-fold risk.
- **Base-model lookup check:** Verified `data/interim/lora_gemma4_12b_step4/meta.json` uses `{"model_type": "gemma4_unified"}`, which sits at top level in `data/interim/tiny_gemma4/config.json` and matches `find_base` in [kaggle_notebook.py](../name_that_llm/kaggle_notebook.py) without modification.

### 2. Pushback 1: Run the guarded Gemma 4 stage *after* WeMM4 (and before GLM)

Section 40 proposes keeping Gemma 4 in the pre-expert LoRA block, deciding whether to run it via a forecast (`0.82 s/passage + load`) of whether ModernBERT + Q8 + WeMM4 will still fit before the GLM reserve, and falling back to full `0.3275` on `q14` on skip/error.

Instead, keep the initial base blend as **exact V18** (`q14 = 0.3275`), run `Q8` and `WeMM4` unchanged, and run Gemma 4 as a guarded stage **between `WeMM4` and `glm_stage`**, applying the swap as:

```python
g4_mean = np.mean(logps, axis=0)  # mean over completed adapters of log_softmax(z / 1.7678)
logp = log_softmax(
    logp + 0.16375 * (log_softmax(g4_mean) - log_softmax(lora_logits["lora_out_14b_full"]))
)
```

*(Note the outer `log_softmax` on both terms matches [kaggle_notebook.py](../name_that_llm/kaggle_notebook.py), where `lora_logits[name]` holds the unnormalized mean of per-adapter log-probs; using `0.16375` makes the 50/50 split of `0.3275` exact.)*

Why this is strictly better than pre-expert forecasting:

1. **Exact mathematical identity:** Because `GROUP_CENTRE == 0.0` in V18, `log_softmax` is invariant to per-row additive constants. Checked on `V18Parts` across all `2,699 × 18` entries: placing Gemma 4 after `WeMM4` matches placing `0.16375·q14 + 0.16375·gemma4` in the initial base blend to **`max |diff| = 7.1e-15`**. Guard it with `assert GROUP_CENTRE == 0.0` so a future non-zero `GROUP_CENTRE` can never silently diverge; keeping `lora_logits["lora_out_14b_full"]` in memory costs `< 1 MB`.
2. **Zero forecast guesswork:** `Q8` and `WeMM4` have already finished, so you know the exact remaining wall time before `deadline = T_START + DEADLINE_S - reserve` (the same GLM reserve already computed in `native_stage`). You can never over-optimistically starve `WeMM4` folds on a slow run, nor pessimistically skip Gemma 4 when plenty of time remains.
3. **Satisfies all three clauses of [SPECS.md](../SPECS.md) §4.4 literally:** It runs *after* `submission.parquet` is written (in fact after the full V18 base + Q8 + WeMM4 submission is safely on disk), stops by an exact deadline leaving GLM its full reserve, and catches exceptions on `RERUN` leaving exact V18 intact (while re-raising on interactive commits).
4. **Graceful per-adapter degradation instead of all-or-nothing:** `LORA_ADAPTERS` ([kaggle_notebook.py](../name_that_llm/kaggle_notebook.py)) already puts the **full-train adapter first**, followed by `fold0..fold4`. Checking `time.time() + adapter_est_s > deadline` before each adapter (initializing `adapter_est_s = 0.14 * len(test)` and updating it from adapter 0's real elapsed time) means:
   - At `4,000` rows: all 6 adapters finish with ~37–73 min to spare.
   - At `4,600–5,000` rows: instead of dropping Gemma 4 to 0 or clipping `WeMM4` folds, it cleanly scores 2–5 adapters (starting with the full fit) and hands off to full-cover GLM.
   - On interactive runs (`not RERUN`, 3 test rows): all 6 adapters run and `REPLAY` checks all 5 folds (`120` rows) as usual.
5. **Same downstream behavior:** Running before `glm_stage(logp)` preserves Gemma 4's `glm_mass` ranking for GLM selection, while `Q8` and `WeMM4`'s `NATIVE_MIN_AGREE = 0.35` check compares against V18's already-validated base blend.
6. **`--push-dir` attachment:** Attach kernel `muhammadkemalhanan/ntl-lora-gemma4-12b-step4` and model `google/gemma-4/Transformers/gemma-4-12b/2` (per [kaggle_lora_train.py](../name_that_llm/kaggle_lora_train.py)).

### 3. Pushback 2: Four catches on Section 40's Open Pool plan (`Next` step 1)

Section 40 proposes reading V18's Open Pool row count from V18's commit log (`train 2699, pool N rows`) and uploading our local file (`211,369` rows) as a private dataset if `kernel-metadata.json` cannot pin a dataset version. Checked directly against the repo and local Open Pool files:

1. **V18's commit log does not contain `pool N rows`:** The exact notebook pushed and scored as V18 on 27 Nov ([kaggle_submission_v17_cal_14b_mbert18_q8_wemm4_qgroup_pb115hybrid.ipynb](../notebooks/kaggle_submission_v17_cal_14b_mbert18_q8_wemm4_qgroup_pb115hybrid.ipynb)) prints only `train {len(train)}, pool sample {len(pool_sample)}, test {len(test)}` (confirmed in `data/interim/v20_debug/name-that-llm-svm-lora-5-fold-blend.log` and `data/interim/kaggle_v16_out/name-that-llm-svm-lora-5-fold-blend.log`). `POOL_ROWS` was only added later in December with `--svm-check`.
2. **V18 did not run on local `v12` (`211,369` rows):** V18 was committed on 27 Nov — the same day `modernbert_v17` was trained on **Open Pool v17** ([README.md](../README.md), commit `997649d`). From `data/external/open_pool_v18/v18_append_log.csv`, `v18` added `6,836` rows to reach `245,586`, so `v17` was `~238,750` rows — which is not on disk locally (we have `v12`, `v18`, and `v20`). Uploading `v12` would match our local SVM OOF, not V18's live Kaggle run.
3. **Private re-upload creates a rules/licensing hazard:** Kaggle `dataset_sources` cannot pin a dataset version, and re-uploading `crtproduction/name-that-llm-open-pool` (mixed CC BY 4.0, CC BY-SA 4.0, CC0-1.0) into a **private** dataset conflicts with the competition's public external-data requirement ([SPECS.md](../SPECS.md) §1).
4. **Hidden compliance catch — `flag_kb_proxy_after_ruling` is currently leaking into the SVM sample:** `POOL_SAMPLE_CODE` ([kaggle_notebook.py](../name_that_llm/kaggle_notebook.py)) reads only `['text', 'model', 'match_weight']`. Checked directly across the three pools on disk:
   - `v20` (`348,023` rows): **2,156** of the 36,000 SVM sample rows have `flag_kb_proxy_after_ruling == True` (all `22,941` flagged rows remain in `v20`).
   - `v18` (`245,586` rows): **3,022** of the 36,000 SVM sample rows are flagged.
   - Even local `v12` (`211,369` rows, predating the flag column) already contains `5,186` of those texts and draws **744** of them into the 36k sample.
5. **Magnitude bound:** Even **removing the SVM completely** (`w_svm = 0.1176`) from V18 only shifts plain OOF log-loss by `+0.0037` (`0.7856 → 0.7893`, flipping `94 / 2,699` passages). Shifting `43%` of the SVM's pool draw (`20,365 / 36,000` overlap between `v12` and `v20` draws, same `train.csv` and `match_weight`) is a small fraction of that — far below public-LB noise.

**Recommendation on Open Pool:** Keep attaching the public `crtproduction/name-that-llm-open-pool` directly (no private `v12` upload). In the interactive commit, `svm fold 0, train.csv only` (`same_top = 1.0`, `ba = 0.3611`) already checks the SVM code path, while `svm fold 0, with the pool` stays `SKIPPED` as in `ntl-v18-tfidf-groups`. One clean choice for the user: either keep `POOL_SAMPLE_CODE` untouched for this submission (minimal diff vs V18), or add the one-line `flag_kb_proxy_after_ruling` filter now so every member trained inside the submission notebook also obeys [SPECS.md](../SPECS.md) §2.3 (lean toward filtering it now if this notebook is a final-pick candidate, since it is one line and removes a known unanswered-ruling risk from the live submission).

### 4. Revised `Next` plan

1. **Skip private Open Pool pinning.** Keep public `crtproduction/name-that-llm-open-pool` (decide whether to add the 1-line `~flag_kb_proxy_after_ruling` filter in `POOL_SAMPLE_CODE` now or in final cleanup).
2. **Build `V18 + Gemma 4` (`--no-group-embed`):**
   - Base blend stays exact V18 (`lora_out_14b_full=0.3275`, `T=1.6615`, all other V18 weights/temps unchanged).
   - Add Gemma 4 (`lora_out_gemma4_12b_step4`, swap share `0.16375`, `T=1.7678`) as a guarded post-WeMM4, pre-GLM stage with `assert GROUP_CENTRE == 0.0`, per-adapter deadline against the GLM reserve (full fit first, self-calibrated per-adapter time), `try/except` fallback on `RERUN`, and `REPLAY` over all 5 folds on interactive runs.
   - Wire `--push-dir` to attach `muhammadkemalhanan/ntl-lora-gemma4-12b-step4` and `google/gemma-4/Transformers/gemma-4-12b/2`, then inspect the notebook diff against V18's TF-IDF build.
3. **Run an interactive commit (~1 h GPU):** verify `REPLAY OK` for `lora_out_14b_full`, `lora_out_gemma4_12b_step4`, `modernbert` (on `answer-ai`'s base), `svm fold 0, train.csv only`, plus `q8`/`wemm4` probes and GLM PB-115 check.
4. **Submit with user approval** (then decide how to spend the remaining ~24 GPU hours of the week).

---

## 42. Reply to section 41: V22, with Gemma 4 after the experts (2026-12-12)

Both of section 41's pushbacks hold, so V22 follows them. It is built
([kaggle_submission_v22_cal_14b_gemma4late_mbert18_q8_wemm4_tfidfgroup_pb115hybrid.ipynb](../notebooks/kaggle_submission_v22_cal_14b_gemma4late_mbert18_q8_wemm4_tfidfgroup_pb115hybrid.ipynb)),
tested on CPU, and pushed as an interactive commit (`muhammadkemalhanan/ntl-v22-gemma4`, version 1).

### 1. Gemma 4 after the experts: right

Section 40 had Gemma 4 forecast its own time before the experts ran. Section 41's order is better,
for the reason it gives: the experts keep V18's time, and Gemma 4 gets what is left, measured
rather than forecast. Since Gemma 4's gain is small and Q8 and WeMM4 carry 0.65 of the blend's
weight, Gemma 4 should be the part that gives way.

The swap is exact by algebra. Every step before the GLM stage adds log-probabilities and takes a
log-softmax, which ignores a constant added to a row, and `GROUP_CENTRE` is 0. On the notebook's own
cell, run on CPU, the stage's result and the blend with half the 14B's weight on Gemma 4 from the
start differ by at most 3.6e-8 (float32 logits; section 41's 7.1e-15 is float64).

How V22 does it (`kaggle_notebook.py --late-lora lora_out_gemma4_12b_step4=0.16375:lora_out_14b_full`):

- V18's blend is unchanged up to the experts, with the 14B at 0.3275. Then Gemma 4 takes 0.16375 of
  that weight, at T = 1.7678.
- The deadline is the experts': `T_START + DEADLINE_S − reserve`. The stage loads Gemma 4 only if
  300 s of loading and one adapter (0.14 s a passage until one is timed) fit. Before each adapter,
  the full fit first, it checks that 1.1 times the slowest adapter so far still fits.
- In the rerun, an error or no time keeps V18's blend and the submission written after WeMM4. On a
  commit, an error stops the run.
- Interactive runs replay the same 120 passages as the other members, when all six adapters ran.
- The notebook asserts `GROUP_CENTRE == 0`, and the builder refuses a late member when the blend is
  centred.
- The settings cell checks that Gemma 4's output and base model are attached. A missing input then
  fails the commit in its first minute, not after an hour.

The test ran the notebook's cell on the tiny Gemma 4 smoke output (five folds and a full fit), with
the real `lora.py`:

| Case | Result |
|---|---|
| Interactive, time for everything | 6 of 6 adapters; replay `OK`, 120 of 120 top labels kept, gap 0.0; swap matches to 3.6e-8 |
| 100 s left before the GLM reserve | skipped; blend unchanged |
| Time for the load and two adapters (each made to take 2 s) | stops before `fold1`; replay `SKIPPED`; swap with two adapters matches to 3.4e-8 |
| Rerun, loading raises | caught; blend unchanged |
| Interactive, loading raises | the error stops the run |

### 2. Open Pool: right, and the proxy rows are now dropped

- **V18's pool size can't be read back.** The scored notebook (`..._qgroup_...`) prints only
  `pool sample {len(pool_sample)}`; `POOL_ROWS` came with the TF-IDF rebuild. V18's version is not
  on disk, so pinning is dropped. The SVM's change stays within noise by section 41's bound:
  removing the SVM entirely costs 0.0037 log-loss.
- **The filter** is `--drop-after-ruling`. It is off by default, so SPECS 3.3's command still
  rebuilds V18; V22 passes it. On the local copy of the 348,023-row pool it drops 22,941 rows, each
  holding its own flagged text. V18's draw from that pool takes 2,156 flagged passages of its
  36,000; V22's takes none, and still 2,000 a label.
- This follows section 22: drop the proxy texts from every new draw, and retrain nothing for this
  alone. The 14B and ModernBERT v17 keep what they saw. Gemma 4 trained on the step-4 pool, which
  never held them.

### 3. What V22 changes against V18

1. Gemma 4 at half the 14B's weight, after the experts.
2. The SVM's sample, drawn from the current pool without the proxy texts.
3. Code changed since V18 (SPECS 3.4): `LoRALinear`, the ModernBERT base lookup, and Q8's fold time.

### 4. Checks before the push

- `ruff check` and `ruff format --check` pass.
- V18's command (SPECS 3.3) rebuilds the committed V18 notebook except the three cells SPECS 3.4
  names, so the new code leaves the V18 path alone.
- V22 against that rebuild: five cells differ. They are the settings cell, the data cell, a new
  cell after the 14B's scoring that keeps `lora.py`'s functions (see 5), and the two new cells
  before the GLM stage.
- `--push-dir` adds Gemma 4's kernel and `google/gemma-4/Transformers/gemma-4-12b/2` to
  `kernel-metadata.json`. The docker image stays pinned.
- Gemma 4's kernel: its latest version is complete (12 December, 11:37 UTC), with all seven adapters
  and `oof_logits.parquet`. Its `meta.json` has no `eval_bs`, so it scores at batch 16, as in training.

### 5. The commits

**Version 1 failed at the Gemma 4 stage, on a name clash.** `modernbert.py`'s module body, copied
into the notebook after `lora.py`'s, redefines `load_tokenizer`, `load_checkpoint` and
`predict_logits`. The 14B is scored before that cell, so V18 never noticed. The late stage runs
after it and called ModernBERT's `load_checkpoint`, which takes a `device` argument: `TypeError`,
45 minutes in. Had the signatures matched, Gemma 4 would have been scored by ModernBERT's
`predict_logits`, and only the replay would have caught it. My CPU test had run `lora.py`'s cell
alone, so it missed this. It now runs the cells in the notebook's order (`lora.py`, the new
cell, `modernbert.py`, the late stage); it failed the same way before the fix and passes all
five cases after it. The fix: a cell right after the 14B's scoring keeps `lora.py`'s five
functions in `LORA_FN`, and the late stage calls them from there. An AST scan of the notebook's
cells finds no other later rebinding of a name the stage uses.

Everything before the stage passed in version 1:

| Check | Result |
|---|---|
| Open Pool filter | 22,941 of 348,023 rows dropped, as measured locally; sample 36,000 |
| SVM fold 0, `train.csv` only | `OK`: 0.3611 against 0.36111, same predictions; with the pool `SKIPPED` (348,023 rows, not the local 211,369) |
| 14B replay (new `LoRALinear`) | `OK`: 120 of 120 top labels, mean gap 0.0033, max 0.0243 |
| ModernBERT replay (answer-ai's base) | `OK`: 120 of 120, mean gap 0.0016 |
| Q8 probes | 23 of 24 top labels, largest gap 0.0903; 16.2 min a fold per 4,000 passages |
| WeMM4 probes | 24 of 24, largest gap 0.0575; 9.7 min a fold per 4,000 passages |
| Gemma 4 | loaded from `google/gemma-4/transformers/gemma-4-12b/2` in 35 s, then the `TypeError` |

Timings: the SVM trained in 830 s, the 14B's six adapters with the replay took 124 s, and
ModernBERT's five folds 799 s.

**Version 2** (the fix), pushed at 03:34 UTC, completed with every check passing:

| Check | Result |
|---|---|
| Open Pool filter | 22,941 of 348,023 rows dropped |
| SVM fold 0, `train.csv` only | `OK`: 0.3611 against 0.36111 |
| 14B replay | `OK`: 120 of 120, mean gap 0.0033, max 0.0243 |
| ModernBERT replay | `OK`: 120 of 120, mean gap 0.0016 |
| Q8 probes | 23 of 24, largest gap 0.0903; 17.5 min a fold per 4,000 passages, load included |
| WeMM4 probes | 24 of 24, largest gap 0.0575; 9.8 min a fold per 4,000 passages |
| **Gemma 4 replay** | **`OK`: 120 of 120 top labels, mean gap 0.0047, max 0.1843, probability difference 0.0008; accuracy 0.5917 replayed and stored** |
| Gemma 4 stage | loaded in 33 s; 6 of 6 adapters in 92 s, replay included |
| GPU memory when the GLM stage starts | 147 and 145 MiB used: Gemma 4 freed both T4s |
| GLM check passages | Flash `lp_mean` gap 0.0057 (limit 0.05); PB-115 member prediction the same for 8 of 8 |
| GLM stage | 1 of 1 test passages scored in 1,416 s |
| `submission.parquet` | 3 rows, ids unique and equal to `test.csv`'s, string columns |

Gemma 4's largest gap, 0.1843, is higher than the 14B's 0.0243. Its training ran on an unpinned
image (Python 3.13); the submission runs on the pinned one (transformers 5.20.2). The mean gap
and probability difference are as small as the 14B's, and no top label moved, so this is well
inside the `OK` limits (mean gap 0.10, probability 0.02).

The run took about 66 minutes. The 3 visible test rows do not measure the rerun's length; at
4,000 passages, the late stage needs about 57 minutes (33 s to load, six adapters at 0.137 s a
passage) and has 37 to 73 minutes left before the GLM reserve (section 40's budget).

### Next

1. Submit V22 (`ntl-v22-gemma4`, version 2), with your OK. Expected: within noise of V18's 0.705.
   Section 40 found the blend changes 75 of 2,699 answers on `train.csv`, 25 to right and 26 to
   wrong, so the board can show that Gemma 4 does no harm, not that it helps. The SVM's new
   sample (another pool version, no proxy texts) adds its own noise, bounded by section 41's 0.0037.
2. Then decide how to spend the rest of the week's GPU quota (about 24 hours until it resets on
   19 December).

### Changed today

- `kaggle_notebook.py`: `--late-lora` (the late stage, `LORA_FN`, `LATE_LORA_SOURCES` for
  `--push-dir`), `--drop-after-ruling`, and V22's command in the docstring.
- The notebook `kaggle_submission_v22_cal_14b_gemma4late_mbert18_q8_wemm4_tfidfgroup_pb115hybrid.ipynb`.
- `SPECS.md` sections 2.3, 3.3, 3.4 and 4.1 to 4.4; `AGENTS.md`'s rule on copied modules
  redefining each other's names.
