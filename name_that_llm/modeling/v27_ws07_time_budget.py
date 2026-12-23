"""V27 ws07: the Kaggle 2xT4 time budget of the V25/V26 submission and the price of V27 options.

Every number is derived from logged or benchmarked rates, scaled to the hidden ~4,000-passage
rerun (the committed interactive runs score 3 test rows plus 400 train check rows and replay
probes, so their wall-clock is not the rerun's). Sources: the V25/V26 commit logs
(`data/interim/v25_v2_commit_out`, `v26_v1_commit_out`), `reports/lora_t4_speed_bench.json`,
`reports/phase_b_atlas_pilot.json` and the ATLAS 5-fold training logs, SPECS.md section 4.4, and
`reports/v27_rank1_rank5_eval.json` (`proj_*`). Writes `reports/v27_ws07_time_budget.json`.

    uv run python -m name_that_llm.modeling.v27_ws07_time_budget
"""

import json

from name_that_llm.config import REPORTS_DIR

N = 4000  # hidden test rows
DEADLINE_MIN = 8.5 * 60
HARD_MIN = 9 * 60
GLM_FIXED_S, GLM_PER_S, GLM_SAFETY = 1330.0, 5.94, 1.25


def glm_min(cover: float, n: int = N, fixed: float = GLM_FIXED_S, per: float = GLM_PER_S):
    """(raw minutes, reserved minutes with the notebook's 1.25 safety) of the GLM stage."""
    raw = fixed + per * round(cover * n)
    return raw / 60.0, GLM_SAFETY * raw / 60.0


# ATLAS-4B: 5 fold adapters, each scoring every selected row x top-k candidates. The pilot and the
# 5-fold runs scored 540 passages x 18 classes in 622-635 s under 2-rank DDP, so 0.128 s a
# row-forward on one T4. V25 splits folds 3 + 2 over the two GPUs, so wall = 3 folds.
ATLAS_S_FWD_4B = 2 * 0.0656  # 0.131 s per (passage, class) on one T4
ATLAS_START_MIN = 2.5  # V25 log: 1 row x 4 classes took 150 s for 5 folds (load + 5 s a fold)


def atlas_min(cover=0.40, topk=4.0, scale=1.0, folds_on_slowest_gpu=3, n=N):
    """Wall minutes of a fold-parallel ATLAS stage; ``topk`` may be a mean (A3b: 1.35 / 0.4)."""
    fwd = round(cover * n) * topk
    return folds_on_slowest_gpu * fwd * ATLAS_S_FWD_4B * scale / 60.0 + ATLAS_START_MIN


def stages(n: int = N) -> dict:
    k = n / 4000
    st = {}
    # name: (low, mid, high, source)
    st["setup_and_data"] = (0.6, 0.6, 1.0, "V25 log: 35 s to the SVM")
    st["svm_tfidf_fit_and_score"] = (
        13.0,
        14.0,
        15.0,
        "V25/V26 logs: fit 760/768 s; +1 min to score 4k",
    )
    st["q14_lora_soup_pipe"] = (
        7.0,
        8.0 + 0.0 * k,
        10.0,
        "bench: load 74 s + soup merge ~1 min + 4000 x 0.0859 s (pipelined soup) = 5.7 min",
    )
    st["modernbert_5fold"] = (17.0 * k, 20.0 * k, 22.0 * k, "README ~17 min; SPECS 4.4 ~22 min")
    st["q8_embedding_expert"] = (
        69.0 * k,
        85.0 * k,
        95.0 * k,
        "V25 log 17.0 / V26 19.0 min a fold x 5 (linear, load included); fold rate 0.2 s/row gives 69",
    )
    st["wemm4_expert_2gpu"] = (
        39.0 * k,
        50.0 * k,
        53.0 * k,
        "V25 10.0 / V26 10.6 min a fold x 5 (linear); 3 folds on cuda:0 at 0.19 s/row gives 39",
    )
    st["gemma4_12b_late_soup_pipe"] = (
        6.5 * k,
        7.5 * k,
        9.0 * k,
        "bench: load 124 s (33 s in V22) + 4000 x 0.0836 s = 5.6 min; proj 6.47 min at cov 1.0",
    )
    a_mid = atlas_min(n=n)
    st["atlas_4b_top4_budget40_V25"] = (
        atlas_min(n=n, folds_on_slowest_gpu=2.5),
        a_mid,
        a_mid * 1.2,
        (
            "0.131 s/row-forward x 6,400 forwards x 3 folds on the slowest T4 + 2.5 min start-up; "
            "low = perfectly balanced 2.5 folds; high = +20% for test length drift"
        ),
    )
    return st


def option_table(pre_mid: float, headroom_mid: float, glm_raw30: float) -> list[dict]:
    rows = []

    def add(name, delta_pre, delta_reserve, note, measured="projected"):
        """delta_pre: extra minutes before the GLM stage; delta_reserve: extra GLM reserve."""
        used = delta_pre + delta_reserve
        rows.append(
            {
                "option": name,
                "extra_pre_glm_min": round(delta_pre, 1),
                "extra_glm_reserve_min": round(delta_reserve, 1),
                "headroom_left_planned_min": round(headroom_mid - used, 1),
                "slack_to_9h_hard_min": round(
                    HARD_MIN - (pre_mid + delta_pre + glm_raw30 + delta_reserve / GLM_SAFETY), 1
                ),
                "basis": measured,
                "note": note,
            }
        )

    a4 = atlas_min()
    # ATLAS-8B: 2.03x the 4B forward (8.2B vs 4.0B params), 16.4 GB of fp16 weights do not fit a 15 GB T4
    r8 = 2.03
    n_fwd = round(0.40 * N) * 4
    seq = 5 * n_fwd * ATLAS_S_FWD_4B * r8 / 60 + 3.0  # split over both T4s, one active at a time
    pipe_ping = (5 * n_fwd * ATLAS_S_FWD_4B * r8 / 2) / 60 + 3.0  # ideal ping-pong, both T4s busy
    pipe_meas = (5 * n_fwd * ATLAS_S_FWD_4B * r8 / 1.6) / 60 + 3.0  # 1.6x measured on the 14B
    add(
        "ATLAS-8B replaces ATLAS-4B, naive 2-GPU split, folds in series",
        seq - a4,
        0,
        "weights need both T4s; no fold parallelism",
    )
    add(
        "ATLAS-8B replaces ATLAS-4B, ping-pong pipelined (1.6x as measured for the 14B)",
        pipe_meas - a4,
        0,
        "needs a pipelined atlas worker; none exists yet",
    )
    add("ATLAS-8B replaces ATLAS-4B, ideal pipelined", pipe_ping - a4, 0, "lower bound")
    add("ATLAS-8B in addition to ATLAS-4B (ping-pong 1.6x)", pipe_meas, 0, "both rerankers")
    # A3b adaptive top-k: 1.33-1.35 passes a row instead of 1.6 (0.4 x 4)
    add(
        "A3b adaptive top-k saving on ATLAS-4B (V26)",
        atlas_min(topk=1.35 / 0.40) - a4,
        0,
        "V26 cap 1.35 mean passes a row; saves ~16% of the scoring minutes",
    )
    a3 = atlas_min(scale=0.75)
    add(
        "Llama-3B ATLAS second reranker (Llama-3.2-3B, 0.75x of Qwen3-4B)",
        a3,
        0,
        "5-fold training fold 2,390 s vs 3,305 s for the 4B (0.72x); fits one T4, fold-parallel",
    )
    add(
        "Llama-3B ATLAS second reranker, A3b budget on both",
        atlas_min(scale=0.75, topk=1.35 / 0.40),
        0,
        "if both rerankers use the 1.35 passes/row budget",
    )
    # LoRA un-souped
    q14_soup = 8.0
    q14_ens = 74.45 / 60 + 6 * 0.0892 * N / 60 + 0.5
    g4_soup = 7.5
    g4_ens = 0.6 + 6 * 0.1014 * N / 60
    add(
        "Qwen3-14B unsouped ens6 (pipelined) instead of soup",
        q14_ens - q14_soup,
        0,
        "bench: 6 x 0.0892 s a passage; SPECS un-pipelined 0.167 s would be 67 min",
    )
    add(
        "Gemma-4 12B unsouped ens6 (pipelined) instead of soup",
        g4_ens - g4_soup,
        0,
        "bench: 6 x 0.1014 s a passage; v27_rank1_rank5_eval proj 41.5 min at coverage 1.0",
    )
    add("Both LoRA members unsouped ens6", q14_ens - q14_soup + g4_ens - g4_soup, 0, "")
    add(
        "Gemma-4 ens6 only on the least-confident 40% (cascade)",
        0.9 + 40.56 * 0.4 - g4_soup,
        0,
        "v27_rank1_rank5_eval proj_*_ens6 at cov 0.40 = 17.1 min",
    )
    # GLM cover
    base_raw, base_res = glm_min(0.30)
    for c in (0.35, 0.40, 0.50):
        raw, res = glm_min(c)
        add(
            f"GLM cover 30% -> {int(c * 100)}%",
            0,
            res - base_res,
            f"stage {raw:.0f} min raw vs {base_raw:.0f}; 5.94 s a passage x 1.25 reserve; "
            "the stage shrinks to what fits, so a late overrun costs cover, not the stage",
        )
    # Higher-precision GLM quant: the stored train features are IQ3_XXS; segments are 3.06 bpw
    for name, f in (("IQ4_XS-class (x1.39 bytes)", 1.39), ("Q5_K-class (x1.80 bytes)", 1.80)):
        raw, res = glm_min(0.30, fixed=GLM_FIXED_S * f, per=GLM_PER_S * f)
        add(
            f"GLM higher-precision quant, {name}",
            0,
            res - base_res,
            "not available as Kaggle segments (only jinghengwu's IQ3_XXS exist) and the 2,699 stored "
            "train features (3.9 h of GPU) would have to be recomputed; byte-proportional cost guess",
        )
    # drop a member
    add("Drop ModernBERT", -20.0, 0, "17-22 min; OOF BA 0.6157; weight loss not evaluated here")
    add("Drop Qwen3-14B soup", -8.0, 0, "7-10 min; the strongest single member, not a candidate")
    add("Drop WeMM4", -50.0, 0, "39-53 min; CHEN Han's expert")
    add("Drop Q8", -85.0, 0, "69-95 min; CHEN Han's expert")
    return rows


def main():
    st = stages()
    tot = {
        k: round(sum(v[i] for v in st.values()), 1)
        for k, i in (("low", 0), ("mid", 1), ("high", 2))
    }
    raw30, res30 = glm_min(0.30)
    glm_fixed_excess_min = (
        1703 - (1330 + 5.94)
    ) / 60  # V26 commit: 1,703 s vs formula for 1 passage
    glm_raw_expected = raw30 + glm_fixed_excess_min
    start_limit = DEADLINE_MIN - res30
    head = {k: round(start_limit - v, 1) for k, v in tot.items()}
    # break-even test size: scalable pre-GLM parts + reserve growth per +1,000 rows
    scal = [
        "modernbert_5fold",
        "q8_embedding_expert",
        "wemm4_expert_2gpu",
        "gemma4_12b_late_soup_pipe",
    ]
    d_pre = sum(st[s][1] for s in scal) / 4 + (atlas_min(n=5000) - atlas_min()) + 2.0
    d_res = GLM_SAFETY * GLM_PER_S * 0.3 * 1000 / 60
    per_1000 = d_pre + d_res
    row_break_mid = N + head["mid"] / per_1000 * 1000
    out = {
        "n_test": N,
        "deadline_min": DEADLINE_MIN,
        "stages_min_low_mid_high": {k: [round(x, 1) for x in v[:3]] for k, v in st.items()},
        "stage_sources": {k: v[3] for k, v in st.items()},
        "pre_glm_total_min": tot,
        "glm_stage": {
            "formula": "1,330 s + 5.94 s x n (PB-115, 512 tokens); reserve = 1.25 x that",
            "cover_30pct": {"n": 1200, "raw_min": round(raw30, 1), "reserve_min": round(res30, 1)},
            "measured_fixed_excess_min_V26_interactive": round(glm_fixed_excess_min, 1),
            "expected_raw_min_with_excess": round(glm_raw_expected, 1),
            "by_cover": {
                f"{int(c * 100)}%": {
                    "n": round(c * N),
                    "raw_min": round(glm_min(c)[0], 1),
                    "reserve_min": round(glm_min(c)[1], 1),
                }
                for c in (0.30, 0.35, 0.40, 0.50)
            },
        },
        "latest_start_of_glm_min": round(start_limit, 1),
        "free_headroom_planned_min": head,
        "slack_to_9h_with_expected_glm_min": {
            k: round(HARD_MIN - (v + glm_raw_expected), 1) for k, v in tot.items()
        },
        "rows_added_per_1000_test_rows_min": round(per_1000, 1),
        "break_even_test_rows_mid": round(row_break_mid, -2),
        "options": option_table(tot["mid"], head["mid"], glm_raw_expected),
    }
    path = REPORTS_DIR / "v27_ws07_time_budget.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: out[k]
                for k in (
                    "pre_glm_total_min",
                    "free_headroom_planned_min",
                    "slack_to_9h_with_expected_glm_min",
                    "break_even_test_rows_mid",
                )
            },
            indent=1,
        )
    )
    for o in out["options"]:
        print(
            f"{o['option'][:78]:78s} pre {o['extra_pre_glm_min']:7.1f} res {o['extra_glm_reserve_min']:6.1f}"
            f" head {o['headroom_left_planned_min']:7.1f} slack9h {o['slack_to_9h_hard_min']:7.1f}"
        )


if __name__ == "__main__":
    main()
