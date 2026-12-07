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
