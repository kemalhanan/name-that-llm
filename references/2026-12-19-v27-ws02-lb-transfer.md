# V27 ws02: from out-of-fold gains to public-board gains (2026-12-19)

Question: what must V27 show offline to clear **0.720 public** (V25 = 0.712)? And what would it
take to reach the **0.752–0.754** that public notebooks now claim (Qwen3.8-27B NF4 reader)?

Script: `name_that_llm/modeling/v27_ws02_lb_transfer.py`. Report: `reports/v27_ws02_lb_transfer.json`.
It rebuilds V18, V19, V21, V22, V23, V24, V25 and V26 from `data/interim` logits under the V25
harness (GroupKFold(5) by `prompt_id`, the same GLM heads, nested ATLAS/stacker fits, the 3 drifted
`STRESS_STRUCTURES`, prior shifts, the `<10`-token clamp). Parity: V25 0.7424 plain / 0.7572
TF-IDF and V26 0.7424 / 0.7602 match `tier_a_combined_eval.json` exactly. Limits: the V22/V24
SVM pool change and V19/V21's dense Qwen grouping are not reproduced. Tier 1 and older versions
use the numbers recorded at the time.

## 1. How noisy is the public board?

The hidden test has about 4,000 passages (data page). The public fraction is not published, so
the script brackets it with 800, 1,200 and 2,000 public rows, unequal class counts
(Dirichlet α=5), and OOF predictions standing in for test predictions.

| Public rows | SE of one score | Paired SE, V24→V25 (4.7% of predictions change) | Paired SE, ~8% change |
|---|---|---|---|
| 800 | 0.017 | 0.0073 | 0.0095 |
| 1,200 | 0.013 | 0.0060 | 0.0078 |
| 2,000 | 0.011 | 0.0046 | 0.0060 |

Scores are shown to 3 decimals, so V25's 0.712 is somewhere in [0.7115, 0.7125). To display 0.720,
V27 needs a true public gain of 0.007–0.008.

- **As one score:** all of the 0.008 from 0.712 to 0.720 is inside the noise (0.6 SE at
  1,200 rows). The private board will not tell a 0.712 model from a 0.720 model.
- **As a paired difference on the same public rows:** 0.008 is 1.3–1.7 paired SE. A V27 whose
  true public gain is exactly +0.008 shows ≥ 0.720 only about 53% of the time.

## 2. What predicts public deltas

Each submission against its parent, rebuilt under one harness. z = ΔLB / (paired public SE ⊕
rounding), with the paired SE taken as the larger of the plain-mode and TF-IDF-mode values:

| Step | ΔLB | Δplain | ΔTF-IDF | Δdrifted | ΔNLL | Δshort10 clamp | Changed preds | z |
|---|---|---|---|---|---|---|---|---|
| V18→V19 | −0.004 | +0.0015 | −0.0026 | +0.0039 | −0.004 | +0.0022 | 3.3% | −0.9 |
| V18→V21 | −0.001 | 0.0000 | +0.0045 | +0.0004 | 0.000 | 0.0000 | 0% plain / 4.1% grouped | −0.2 |
| V18→V22 | −0.001 | −0.0004 | −0.0022 | −0.0001 | −0.008 | +0.0011 | 2.8% | −0.2 |
| V18→V23 | **−0.009** | −0.0004 | 0.0000 | −0.0003 | −0.007 | **−0.0281** | 0.4% | **−4.2** |
| V18→V24 | +0.001 | 0.0000 | −0.0015 | +0.0002 | −0.032 | +0.0004 | 2.8% | +0.2 |
| V24→V25 | +0.006 | **+0.0063** | +0.0074 | +0.0095 | −0.007 | +0.0015 | 4.7% | +1.0 |
| V25→V26 | −0.008 | **0.0000** | +0.0030 | +0.0002 | −0.013 | +0.0019 | 2.7% / 1.7% | −1.8 |

(Δshort10 is the `<10`-token GLM/length clamp minus the same version unclamped.)

Fits through the origin over the 7 steps (`transfer_fits`; null RMSE 0.0053):

- **Plain BA:** β 0.84, leave-one-out RMSE 0.0067.
- **TF-IDF BA:** β 0.28, LOO 0.0063.
- **Drifted mean:** β 0.40, LOO 0.0077.
- **NLL:** β −0.09. It has no predictive value: V24's NLL −0.032 became +0.001 on the board.
- **Short10 clamp:** β 0.31, LOO **0.0041**. This is the only metric that beats the null, and V23
  is the whole reason.

With 7 noisy steps, no single metric is predictive in a regression sense. The structure is clear,
though:

- **Without V23, the board moves equal Δplain plus public noise.** χ² of (ΔLB − Δplain) against
  the paired public SE is 4.66 on 6 df, and the transfer error left over is 0.000. Over the 15
  submissions with a plain OOF number, LB ≈ 0.912 × plain + 0.033 (a gap of 0.0296 ± 0.0056).
  Member additions carried over about 1:1: GLM +0.030 → +0.026, ATLAS +0.0063 → +0.006.
- **TF-IDF-only gains do not carry over.** V21 (+0.0045 TF-IDF, 0 plain), V26 (+0.003, 0) and
  v7/v8 (group centring and assignment) all lost or tied. The gap between TF-IDF and plain is
  group structure, which `train.csv` has and the test does not.

### Why each loss happened

- **V23 (−0.009, a real loss).** It changes only 0.4% of OOF predictions, so the paired SE is
  only 0.002, and −0.009 is −4.2σ. Its `hybrid_rbf_svc_len` head extrapolates when the length
  feature is out of range: the `<10`-token clamp costs V23 −0.0326 BA, against −0.0044 for V18.
  Train-range OOF cannot see this; the clamp test catches it.
- **V26 (−0.008).** Plain gain exactly 0.0000 (CI −0.0052 to +0.0052). The +0.003 TF-IDF gain
  comes from the routed stacker on grouped rows, which is group-dependent. NLL −0.013 does not
  carry over. The public loss is −1.8σ: it is consistent with a true effect of about 0 to −0.004
  plus an unlucky draw.

  In this rebuild, the shift tests do not flag V26 against V25: conf ×0.75 −0.0004, conf ×1.33
  0.0000, short-length tilt +0.0001, short10 +0.0019. Only the "plain must gain" rule would have
  stopped it. The earlier "failed OOD length/confidence shift" verdict is not reproduced here at
  the 1-SE level.
- **V19 (−0.004).** Noise: −0.9σ. Plain +0.0015 and drifted +0.0039 were both inside their
  bootstrap SDs (0.003). The dense Qwen grouping is not measured.
- **V21 (−0.001).** The gain was TF-IDF only: the centred head acts only on grouped rows, so plain
  is unchanged. No gain would be expected. A length/confidence test cannot see a group-only step
  (Δ 0 by construction). The plain rule catches it.
- **V22 (−0.001) and V24 (+0.001).** Both are noise. Plain did not move, so neither result was
  surprising.

Would the length/confidence shift tests have caught them?

- **The `<10`-token clamp:** yes for V23, and nothing else.
- **Confidence ×0.75 / ×1.33 and length tilts:** no flags beyond 1 SE for V19, V21, V22, V24 or V26.
- **Plain ≥ threshold:** catches V21, V22, V24 and V26, and would have let only V25 through.

## 3. Promotion gate for V27 (replaces the provisional "+0.005 plain and TF-IDF")

**Model:** the public gain is β × Δplain + N(0, σ²), where σ is the paired public SE for the
candidate's share of changed predictions, combined with rounding. The share of changed
predictions is measured on OOF plain argmax. Transfer error beyond noise is 0 (fitted).

**P(display ≥ 0.720)**, at 1,200 public rows:

| Δplain vs V25 | β=1, 4.7% changed | β=1, 8% changed | β=0.75, 8% changed |
|---|---|---|---|
| +0.005 | 0.34 | 0.38 | 0.32 |
| +0.008 | 0.53 | 0.53 | 0.42 |
| +0.010 | 0.66 | 0.63 | 0.50 |
| +0.012 | 0.77 | 0.72 | 0.58 |
| +0.015 | 0.89 | 0.83 | 0.68 |
| +0.020 | 0.98 | 0.95 | 0.83 |

**Minimum Δplain for a 70% chance:**

| Public rows | β=1, 4.7% changed | β=1, 8% changed | β=0.75, 8% changed |
|---|---|---|---|
| 800 | +0.0113 | +0.0125 | +0.0167 |
| 1,200 | +0.0107 | +0.0116 | +0.0155 |
| 2,000 | +0.0099 | +0.0107 | +0.0142 |

General formula for 1,200 public rows: needed Δplain ≈ 0.0075 + 0.524 × 0.0060 × √(changed / 0.047).

**V27 is promotable only if all of the following hold, against V25 in the V25 harness:**

1. **Plain OOF BA gains at least +0.012**, with the prompt-bootstrap lower bound above 0. That is
   about 72–77% to show ≥ 0.720 with β=1. At +0.015, the chance is about 70% even under β=0.75.
   The TF-IDF gain is not counted on its own. If ΔTF-IDF − Δplain > +0.003, treat the excess as
   group structure that will not carry over.
2. **Mean drifted `testlike` gains at least +0.006**, and no structure is below −1 SE (paired SE over
   100 draws: about 0.002–0.003 for sparse, 0.0015 for bestfit and 0.0008 for flat).
3. **The `<10`-token clamp:** the candidate's own clamped-minus-unclamped BA is no worse than
   −0.010, and no worse than V25's −0.0026 by more than 0.005. V23 was −0.033.
4. **Confidence shift:** members ×0.75 and ×1.33 each lose no more than 0.003 relative to V25's
   own shift. Also, the prior-shift `conc_1` BA does not drop below V25.
5. **No group-dependent step** that is not also measured in plain mode.
6. **Fits the 2×T4 budget** with the GLM reserve.

None of the measured steps since V18 would pass rule 1. V25's +0.0063 was the largest, and it was
already a coin flip to show; it did, at +0.006.

## 4. Public-notebook levels (0.752–0.754)

Reaching 0.752–0.754 from V25 needs a true public gain of +0.040 to +0.042. Using the same model,
with 8% of predictions changed (σ ≈ 0.0078 at 1,200 rows):

| Target | β=1, P50 | β=1, P70 | β=1, P90 | β=0.75, P70 |
|---|---|---|---|---|
| 0.752 | +0.040 | +0.044 | +0.050 | +0.059 |
| 0.754 | +0.042 | +0.046 | +0.052 | +0.062 |

With the level model (LB ≈ 0.912 × plain + 0.033), 0.752 needs a **plain OOF of about 0.789**,
against 0.742 today.

No blend tweak measured so far comes within 10× of that. A +0.04 step is the size of the GLM
member (+0.030 OOF → +0.026 LB) plus Q8 with groups (+0.030 → +0.028) together. It needs a new
member that is much stronger alone, such as a 27B reader, measured on our folds. Its own plain OOF
under GroupKFold(5) is the number to compare. Public notebook scores are single public-board
draws with an SE of about 0.013, so treat 0.752 vs 0.754 as the same number.

## 5. Caveats

- There are only 7 rebuilt steps. The fits are descriptive, and the gate rests on the noise model
  plus the level model (β ≈ 0.9), not on the regressions.
- OOF predictions stand in for test predictions. If test-time drift changes more passages than
  the OOF does, σ is larger (see the 8% column).
- The public row count is unknown. The gate uses 1,200 rows. At 800 rows, each threshold rises
  by about +0.001.
