# V27b diagnosis: bugs, bottlenecks and weaknesses (2026-12-22)

V27b scored 0.749 public. Three agents examined the base-ensemble code, the late-stage code and the
predictive weaknesses. A fourth tried to refute all 20 findings: 12 were confirmed, 8 partly
confirmed and corrected, none refuted. This note states the corrected claims.

- All findings, verdicts and coverage notes: `reports/v27b_diagnosis.json`
- Scripts behind the numbers: `data/interim/v27b_diagnosis/` (not tracked). They were run from a
  scratch folder, so some paths in them need changing.
- Cell numbers refer to `notebooks/kaggle_submission_v27b_fork_lv65_q27b22_deadline.ipynb`, counted from 0.

## Summary

1. **No scoring bug was found.** Label order, row order, fold alignment, abort guards and the hard
   typography rules checked out. Our builder changed no scoring constant.
2. **Time is the main engineering problem.** At about 1.1x the practice run's duration, late stages
   start to be lost, and the time goes first to the one with the worst return (Kimi). Two practice
   runs of nearly the same pipeline already differed by 11%.
3. **About 38 min may be available from one setting.** The two-GPU pipelining code is present but
   switched off for the 14B readers.
4. **The accuracy weaknesses are the same as V25's:** Gemini 3.7 vs 3.8 Flash, Claude Fable 5 and
   passages under 100 words. Reweighting existing members does not fix them.

## What the evidence cannot show

- There is no log from the hidden rerun. Whether r27 hit its cap, or a late stage was cut, is unknown.
- Practice accuracy is meaningless, because the readers were trained on those passages. Only its
  timings, queue sizes and change counts are used here.
- Accuracy numbers come from a proxy: q14v5, q8v5 and ll8v5 (plain heads), native Q8, and stand-ins
  for the SVM, DeBERTa and GLM stages. The three readers are 35% of the reader weight. r27,
  n14b_clean, q25_14, the prefit SVMs, the prompt-group heads, Kimi, the GPT reader and ATLAS have no
  honest out-of-fold predictions here.

## Timeline at different speeds

Hours at the end of each stage, replayed from `stage_times.json`. The model assumes a uniform slowdown
and r27 stopping at its 1.15 h cap. "Full Kimi" adds 1,240 s for a realistic Kimi queue; that figure is
extrapolated, not timed. The late-stage deadline is 8.5 h.

| Slowdown | Base | GLM | Kimi (practice queue) | Kimi (full) | All stages (full Kimi) |
|---|---:|---:|---:|---:|---:|
| 1.00x | 4.86 | 6.24 | 7.33 | 7.68 | 7.82 |
| 1.05x | 5.11 | 6.55 | 7.70 | 8.06 | 8.21 |
| 1.10x | 5.35 | 6.86 | 8.07 | 8.45 | **8.60** |
| 1.15x | 5.54 | 7.12 | 8.38 | **8.78** | 8.94 |
| 1.25x | 5.92 | 7.64 | **9.01** | 9.44 | 9.62 |
| 1.40x | 6.49 | 8.42 | **9.95** | 10.44 | 10.64 |

V27 is the same pipeline without the deadline, and it passed 9 h. In this model that needs a slowdown
of about 1.16x or more. **If** V27b ran at that speed, Kimi was killed, the GPT reader and ATLAS never
started, and r27 left roughly the shortest 700 passages without a vote. V27b was a separate run, and
the same scoring code has finished within 9 h for other people, so this is a possibility, not a finding.

## Bugs

| Finding | Where | Severity |
|---|---|---|
| **Late stages start with as little as 60 s left.** No caller passes `minimum_s`, and the GLM cost estimate `V1_COST` is passed on but never read. Kimi saves only at the end, so it can use the time the GPT reader and ATLAS need (8.6 min) and return nothing. | cells 05, 28, 40, 46 | medium |
| **A native Q8 failure throws away a valid submission.** The base blend is already saved. If the worker then fails before its first fold, the code deletes the file and re-raises, so there is no score. V27b's test data did not trigger it; a memory or read fault could. | cell 23, end | medium |
| **The GPT-reader cell reads 8 GB (202 s) before it checks the deadline.** This uses 3.4 of the 30 reserve minutes. | cell 51 | low |

## Bottlenecks and time risks

| Finding | Time | Note |
|---|---|---|
| **The 14B readers use the two GPUs in turns.** `NTL_PIPE_WORKERS="1"` (cell 26) disables the pipelining in `pipe.py`. | about 38 min | Our benchmark measured 1.62x with identical logits, at 24 layers and batch 16. V27b uses 27 layers and batch 8, so speed and memory need a GPU check. `pipe.py` checks itself and falls back to one worker. |
| **Five fold passes for each of three readers.** One averaged adapter could replace them. | up to 80 min | Kept 98.3% of top answers on our own 14B, 288 passages. Untested on these adapters. Overlaps with pipelining. |
| **Kimi spends 78% of its layer time unpacking weights,** because its compiled unpacker fails with an `AssertionError`. Its last 23 layers serve only one contrast. | about 17 min in probe-only mode | Kimi took 66 min and changed 26 answers in practice; at most 12 depend on those layers. |
| **Fixed training features are recomputed every run.** | about 9 min | Can be computed once and attached. That covers the GPT reader and ATLAS. |
| **r27's cap has a 5.5% margin** at train-like passage lengths. Rows are scored longest first, so the shortest silently lose their vote: about 330 at 1.10x, 1,240 at 1.25x. | n/a | Accuracy cost not measured. A stand-in test showed none, but says little about r27. |
| **Practice understated the hidden run.** Its passages were 6.6% shorter, and Kimi's queue was 27,440 positions against roughly 93,000 to 106,000 for honest predictions. | about 20 min more | Extrapolated. |
| **The GLM stage is all-or-nothing.** A cut during Flash also discards the finished INT4 pass. | n/a | Needs about a 1.42x slowdown (`reports/v27b_diagnosis.json` says 1.36x, which ignores r27's cap). Removing GLM costs about 0.044 on our V25 stack, so it must be protected first. |

## Predictive weaknesses (proxy)

- **Within-Gemini errors are the largest cluster:** 171 of 742 errors, 86 of them 3.7/3.8 Flash swaps.
  The seven members separate that pair with 0.54 to 0.63 accuracy. Whether r27 does better is unknown.
- **Claude Fable 5 has recall 0.44.** 45 Fable passages end as GLM. A cross-validated GLM bias did not
  help: -0.0026 [-0.0056, 0.0004].
- **Kimi K3 (0.58) and GPT-5.6 Sol (0.60)** are about as weak as in V25.
- **Short passages:** error is 44% under 60 words, 32% at 60-100, 23% at 100-150 and 15% above 150.
- **Late stages cannot reach most errors.** About 54% cannot be fixed by any stage after GLM, and
  18-20% are also outside the GLM queue. Widening the gates is not the route to a large gain.
- **Members:** removing native Q8 costs 0.017 [0.009, 0.026]. Removing q8v5 and ll8v5 together changes
  +0.0026 [-0.0041, 0.0093], plain heads only.
- **Settings that look sound:** the Sinkhorn mix (alternatives within about 0.003 on balanced data).
- **Knobs tuned on the public board:** r27 at 2.0 / 2.2 / 3.0 scored 0.752 / 0.754 / 0.752, far less than
  one standard error (about 0.013).

## Recommended order

1. **V27c, reliability only, CPU-testable:** set a real minimum time per stage, run the GPT reader before
   Kimi (it does not use Kimi's result), reserve time for ATLAS, keep the base submission when native Q8
   fails, and check the deadline before the 8 GB read. Test with stub workers, cutting inside every stage;
   no test has ever cut a real stage.
2. **Short GPU check:** `NTL_PIPE_WORKERS=2` on one q14v5 adapter, comparing time, memory and logits. In the
   same session, print the full Kimi `AssertionError`.
3. **Use the time saved** for r27 coverage first: start its cap after loading, and leave the most confident
   passages for last instead of the shortest.
4. **Accuracy:** score r27 on train.csv (about 1 h of GPU). Near-perfect accuracy would show it was trained on
   those rows. Otherwise it shows whether r27 already separates Gemini 3.7 from 3.8, before a pairwise
   reader is built.

Steps 1-3 protect the score rather than raise it. In practice Kimi, the GPT reader and ATLAS changed
78 answers (2% of passages), so recovering them is probably worth well under 0.01. One public score
cannot resolve a change that small.

## V27c: step 1, built 2026-12-22, not submitted

`uv run python -m name_that_llm.kaggle_fork_public --variant v27c` writes
`notebooks/kaggle_submission_v27c_fork_lv65_q27b22_stagebudget.ipynb`. Compared with V27b:

- The GPT reader's three cells run before Kimi's.
- Minimum time to start: GLM 4,400 s, GPT reader 400 s, Kimi 3,500 s. Time left for later stages: the GPT
  reader leaves 120 s and Kimi 420 s.
- The GPT reader checks the clock before and during its 8 GB read.
- If native Q8 fails, the base blend and its logits are kept.

Readers, weights and decision rules are unchanged. The new order can still change a few answers, because
the GPT reader and Kimi each pick passages from the current answers.

Stages that finish at each slowdown, from the same replay as above. The slowdown is uniform and Kimi has
its full queue, so these are estimates. The practice run at the end of this note shows a slow disk does
not behave this way:

| Slowdown | V27b | V27c |
|---|---|---|
| up to 1.07x | all | all |
| 1.08x | all | GLM, GPT reader, ATLAS |
| 1.09-1.10x | GLM, Kimi | GLM, GPT reader, ATLAS |
| 1.11-1.37x | GLM | GLM, GPT reader, ATLAS |
| 1.38-1.40x | GLM | GLM, ATLAS |
| 1.41x | GLM | GLM |
| 1.42x and above | none | none |

- **Cost:** V27c gives up Kimi slightly sooner (1.08x instead of 1.11x). The new order also adds about
  3.5 min, because Kimi's reads can push the 4B base model that the GPT reader and ATLAS share out of the
  page cache.
- **Test:** `uv run python -m name_that_llm.fork_stage_test` runs the notebook's own late-stage cells on the
  CPU with stub workers. It covers a full run and refused, cut and crashed stages, plus a native Q8 failure:
  16 cases, all passing. It does not test GPU memory, disk speed or real stage times.
- **Still open:** the base ensemble has no overall deadline, and r27 still drops the shortest passages first
  when it runs out of time.

## V27c practice run, 2026-12-22: a slow disk, not a uniform slowdown

`muhammadkemalhanan/ntl-v27c-practice-timing` version 1 took 10.91 h against V27b's 7.48 h on the same
4,000 passages. Output: `data/interim/v27c_practice_out/` (not tracked). The practice deadline is 11 h.

| Measured | V27b run | V27c run | Ratio |
|---|---:|---:|---:|
| Setup cell (copies and unpacks inputs) | 282 s | 2,279 s | 8.1x |
| q14v5, one adapter | 609 s | 656 s | 1.08x |
| Native Q8, one fold | 749 s | 806 s | 1.08x |
| GLM INT4 pass (streams weights from disk) | 1,763 s | 4,478 s | 2.5x |
| GLM Flash pass | 3,143 s | 3,359 s | 1.07x |
| 4B base model read (GPT reader) | 202 s | 510 s | 2.5x |
| Kimi | 3,934 s, finished | cut after 8,274 s, past layer 50 | |
| ATLAS | 66 s | 77 s | 1.17x |

- **Cause:** GPU work was about 8% slower, disk reads 2.5 to 8 times slower. V27c's changes are not the
  cause: the setup cell is identical in both notebooks and runs before any changed code. Why Kaggle's
  storage was slow that day is unknown.
- **What worked:** the new stage order ran. Kimi was killed with 420 s left and ATLAS then finished in
  77 s, the first time a real GPU stage has been cut. The 4B model was still in the page cache.
- **r27 hit its 1.15 h cap** and left the 232 shortest passages without a vote.
- **Changed answers:** GLM 144, sibling 27, GPT reader 31, Kimi 0, ATLAS 35; 190 in total (V27b: 200).

**At the real 8.5 h deadline this machine would have kept only GLM, in V27b and V27c alike.** GLM would
have finished with 406 s to spare. The GPT reader would have been refused (282 s against its 400 s
minimum), and ATLAS would have had 402 s, less than the 510 s needed to read its model cold.

So the slowdown tables above are too simple: they scale every stage equally, while a slow disk hits
setup, GLM INT4 and Kimi hardest. GLM, worth about 0.044 on our V25 stack, came within 7 minutes of
being lost. V27c's stage order does not protect it; only a shorter base ensemble does. That makes the
two-GPU pipelining check (about 38 min) the next step ahead of further late-stage work.
