# V27 time budget on Kaggle 2xT4 (ws07, 2026-12-19)

Authoritative minutes for V25/V26 and for each V27 option, at the hidden rerun of about 4,000 passages.
Numbers: `reports/v27_ws07_time_budget.json` (`name_that_llm/modeling/v27_ws07_time_budget.py`) and
`reports/v27_ws07_glm_cover_eval.json` (`name_that_llm/modeling/v27_ws07_glm_cover_eval.py`).

## How the committed runs must be read

The V25/V26 commits (`data/interim/v25_v2_commit_out`, `v26_v1_commit_out`) score 3 test rows. Their
wall-clock (about 4,900 s and 5,560 s) is not the rerun's: it holds the SVM replay (731 s and 774 s),
LoRA/ModernBERT/ATLAS replay probes, 400 train check rows in the Q8 and WeMM4 stages, and a GLM stage that
is almost all segment loading (1,582 s and 1,703 s for 1 passage). So every stage is rebuilt from
rates: the notebook's own "min a fold per 4,000" prints (linear in rows, load included, so
conservative), the 288-passage LoRA bench, and the ATLAS pilot. No log of a real 4,000-row rerun is stored.

## Stage budget, V25 at 4,000 test rows (minutes)

| Stage | Low | Mid | High | Basis |
|---|---|---|---|---|
| Setup, data | 0.6 | 0.6 | 1 | log: 35 s |
| TF-IDF SVM | 13 | 14 | 15 | fit 760 / 768 s, plus scoring |
| Qwen3-14B soup, pipelined | 7 | 8 | 10 | load 74 s, merge, 4,000 x 0.0859 s |
| ModernBERT-large | 17 | 20 | 22 | README 17, SPECS 22 |
| Q8 expert | 69 | 85 | 95 | 17.0 (V25) / 19.0 (V26) min a fold x 5; 0.2 s/row fold rate gives 69 |
| WeMM4 expert (2 GPU) | 39 | 50 | 53 | 10.0 / 10.6 min a fold x 5; 3 folds on one T4 at 0.19 s/row gives 39 |
| Gemma 4 12B soup, pipelined | 6.5 | 7.5 | 9 | load, 4,000 x 0.0836 s |
| ATLAS-4B top4_budget40 | 37.5 | 44.5 | 53 | see below |
| **Before the GLM stage** | **190** | **230** | **258** | |
| GLM stage, 30% cover (n = 1,200) | | 141 raw, about 147 with the measured extra fixed cost | | 1,330 s + 5.94 s x n |
| GLM reserve the notebook keeps | | **176** | | 1.25 x raw |

- Latest start of the GLM stage: 510 - 176 = **334 min**. Planned free headroom: **144 / 104 / 75 min**
  (low / mid / high). Slack to the hard 9 h with the expected GLM time (raw plus 6 min): 203 / 163 / 135 min.
- V26 changes nothing material: A3b cuts the ATLAS scoring to 1.33 to 1.35 passes a row (saves about 7 min);
  A3a is free.
- Each extra 1,000 test rows cost about 90 min of headroom (47 pre-GLM, 37 reserve), so the mid headroom runs
  out near 5,150 rows. A longer test text mix has the same effect.
- ATLAS-4B: pilot and 5-fold runs scored 540 passages x 18 classes in 622 to 635 s under 2-rank DDP, so 0.128
  to 0.131 s per (passage, class) on one T4. V25 scores 1,600 rows x 4 classes with each of 5 fold adapters,
  3 folds on cuda:0 and 2 on cuda:1: 3 x 6,400 x 0.131 s = 42 min plus 2.5 min of start-up. The 1-row commit
  (150 s) only measures start-up, so this stage is a projection. An even 2.5/2.5 split of rows over the GPUs
  would save about 7 min.
- The GLM formula under-predicts the fixed cost by 4 to 6 min (V25 1,582 s, V26 1,703 s for one passage vs
  1,336 s predicted; Flash segment 651 s vs 490 s shows disk-speed spread). The 1.25 factor covers it. If
  the stages before it overrun, the stage shrinks its cover (`n = min(cover, time left)`), it is not dropped.

## Option prices (mid case; minutes added, and what is left)

"Headroom left" is the planned 104 min minus the pre-GLM minutes and extra reserve. "Slack to 9 h" uses the
expected raw GLM time. Safe means headroom left above about 30 min (about 9 min per 1,000 rows of test drift).

| Option | Added before GLM | Added reserve | Headroom left | Slack to 9 h | Verdict |
|---|---|---|---|---|---|
| A3b budget on ATLAS-4B (V26) | -6.6 | 0 | 111 | 170 | frees time |
| ATLAS-8B replaces 4B, naive 2-GPU split | +101 | 0 | 4 | 63 | too tight; 16.4 GB of fp16 weights do not fit one 15 GB T4, so the folds cannot run in parallel (`split: true` in its cfg) |
| ATLAS-8B replaces 4B, ping-pong pipelined (1.6x, as the 14B bench) | +47 | 0 | 57 | 116 | fits, needs a pipelined worker that does not exist |
| ATLAS-8B replaces 4B, ideal pipelined | +30 | 0 | 75 | 134 | lower bound |
| ATLAS-8B added beside 4B (pipelined) | +92 | 0 | 12 | 72 | too tight |
| Llama-3B ATLAS second reranker | +34 | 0 | 70 | 129 | fits; with A3b on both +29, headroom 75 |
| Qwen3-14B unsouped ens6, pipelined | +29 | 0 | 75 | 134 | fits (SPECS un-pipelined 0.167 s: 67 min, would not) |
| Gemma 4 unsouped ens6, pipelined | +34 | 0 | 71 | 130 | fits (`proj_*_ens6` 41.5 min at full coverage) |
| Both LoRAs unsouped ens6 | +63 | 0 | 41 | 100 | fits, thin |
| Gemma 4 ens6 on the least confident 40% only | +10 | 0 | 95 | 154 | cheap (17 min vs 6.5 soup) |
| GLM cover 30 to 35% | 0 | +25 | 80 | 144 | fits |
| GLM cover 30 to 40% | 0 | +50 | 55 | 124 | fits |
| GLM cover 30 to 50% | 0 | +99 | 5 | 84 | no room for anything else |
| GLM quant IQ4_XS class (x1.39 bytes) | 0 | +69 | 36 | 108 | not possible: only IQ3_XXS segments exist on Kaggle, and the 2,699 stored train features (3.9 GPU hours) would need recomputing |
| GLM quant Q5_K class (x1.8) | 0 | +141 | -37 | 51 | does not fit |
| Drop ModernBERT | -20 | 0 | 124 | | frees 20 min (OOF BA 0.6157; its blend value is not measured here) |
| Drop WeMM4 / Q8 | -50 / -85 | 0 | 154 / 189 | | CHEN Han's experts; not a candidate |

Combinations add. Examples: Llama-3B ATLAS (+34) with A3b (-7) and GLM 35% (+25) leaves about 52 min;
ATLAS-8B pipelined replacing 4B (+47) with ModernBERT dropped (-20) leaves about 77.

## What a larger GLM cover buys (offline, all 2,699 train passages)

Stored PB-115 GLM features, V25 nested OOF, pre-GLM blend held fixed, same gate as
`tier_a_v25_eval` (2,000-prompt bootstrap, 3 drifted `testlike` structures x 200 draws, 100 Dirichlet
prior-shift draws a concentration, `<10`-token clamp). BA deltas are against V25's 30%.

| Cover | TF-IDF BA (delta, 95% CI) | Plain BA delta (CI) | TF-IDF NLL delta | Mean drifted BA delta vs 30% | Prior-shift min recall (conc 1) |
|---|---|---|---|---|---|
| 0% (no GLM) | 0.7131 (-0.0441, [-0.0526, -0.0355]) | -0.0474 | +0.076 | -0.0485 | 0.326 |
| 20% | 0.7554 (-0.0019, [-0.0048, 0.0011]) | -0.0015 | -0.001 | -0.0006 | 0.422 |
| 25% | 0.7561 (-0.0011, [-0.0033, 0.0004]) | -0.0007 | +0.000 | -0.0005 | 0.420 |
| **30% (V25)** | **0.7572** | **0.7424** | 0.7056 | 0 | 0.423 |
| 35% | 0.7569 (-0.0004, [-0.0011, 0.0000]) | 0.0000 [-0.0011, 0.0011] | -0.002 | -0.0003 | 0.423 |
| 40% | 0.7550 (-0.0022, [-0.0041, -0.0007]) | -0.0019 | -0.003 | -0.0023 | 0.424 |
| 50% | 0.7543 (-0.0030, [-0.0056, -0.0004]) | -0.0019 | -0.001 | -0.0029 | 0.422 |
| 100% | 0.7557 (-0.0015, [-0.0056, 0.0026]) | -0.0015 | +0.000 | -0.0024 | 0.428 |

The GLM member is worth about +0.044 BA, but its gain is already saturated at 30%: 35% is flat, 40% to 50%
lose 0.002 to 0.003 (TF-IDF CI entirely below 0), and every drifted structure moves the same way.
The extra NLL gain (-0.002 to -0.003) is far below the +0.005 BA bar. **A larger cover is not worth its
25 to 99 reserve minutes.** The reverse is open: 25% loses only 0.001 BA, so the GLM cover could shrink
to 25% for 25 min of headroom if a promotable member needs the room. This does not test the drift that
the per-batch sparse attention adds at test time.

## Recommendation

- The V25 stack at 4,000 rows leaves about 104 min (75 to 144) planned headroom. Spend at most about
  70 min of it; that keeps about 30 min for test-length drift and the 5,000-row case.
- Fits: Llama-3B ATLAS (+34), a pipelined ATLAS-8B in place of 4B (+47), either LoRA unsouped (+29/+34),
  Gemma ens6 on 40% (+10). Do not buy GLM cover or a better quant.
- Any stage must run after the submission is first written and obey the expert deadline
  (`T_START + DEADLINE_S - reserve`), as `SPECS.md` section 4.4 requires.
