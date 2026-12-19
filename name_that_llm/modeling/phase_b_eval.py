"""Phase B quantitative evaluation: IPAD <100w GLM pilot and ATLAS-4B Fold-0 reranker pilot.

Reads downloaded Kaggle pilot outputs (never printing raw passage text):
  * ``data/interim/glm_ipad_pilot_out/glm_ll_ipad/`` -> ``reports/phase_b_ipad_pilot.json``
  * ``data/interim/atlas_4b_pilot_out/atlas_4b_pilot/`` -> ``reports/phase_b_atlas_pilot.json``

    uv run python -m name_that_llm.modeling.phase_b_eval --ipad-only
    uv run python -m name_that_llm.modeling.phase_b_eval --atlas-only
"""

import json
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, REPORTS_DIR
from name_that_llm.glm_member import GLM_LABELS, fit_glm_head, likelihood_frame
from name_that_llm.modeling.ambiguity_audit import (
    GEMMA4_RUN,
    V18_GLM_W3,
    V18_GLM_W18,
    _apply_glm_delta,
    _confusion_counts,
)
from name_that_llm.modeling.calibrated_blend import (
    calibrate_native_rows,
    fit_temperature,
    load_pb115_matrix,
    make_prompt_bootstrap,
    nll_score,
)
from name_that_llm.modeling.honest_readers import V18, V18Parts
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.step3_blend import load_run
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.modeling.two_stage import family_of

app = typer.Typer()


def _load_ipad_matrix(root: Path, ids: list[str]) -> tuple[np.ndarray, list[str]]:
    feats = {
        tag: pd.read_csv(root / f"{tag}_features.csv", dtype={"id": str}).set_index("id")
        for tag in ("flash", "glm53")
    }
    paired = pd.read_parquet(root / "paired_token_features.parquet")
    if "id" in paired.columns:
        paired = paired.set_index("id")
    paired.index = paired.index.astype(str)
    x = likelihood_frame(feats["flash"], feats["glm53"], ids)
    x = pd.concat([x, paired.reindex([str(i) for i in ids])], axis=1)
    return x.to_numpy(dtype=np.float64), list(x.columns)


def eval_ipad_pilot(draws: int = 2000) -> dict:
    """Paired 5-fold GroupKFold(5) evaluation on the 400 IPAD pilot passages vs lumibee/pb115."""
    ipad_dir = INTERIM_DATA_DIR / "glm_ipad_pilot_out" / "glm_ll_ipad"
    meta = pd.read_csv(ipad_dir / "pilot_meta.csv", dtype={"id": str})
    p_ids = meta["id"].tolist()

    v = V18Parts()
    id_to_v = {str(tid): i for i, tid in enumerate(v.ids)}
    v_rows = np.array([id_to_v[tid] for tid in p_ids], dtype=int)

    rows_all = np.arange(len(v.y))
    q8_plain = log_softmax(
        calibrate_native_rows(v.native["q8"], rows_all, rows_all, False) / V18["q8"][1]
    )
    wemm_plain = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows_all, rows_all, False) / V18["wemm4"][1]
    )
    base_all = log_softmax(
        sum(V18[m][0] * v.lp[m] for m in v.lp)
        + V18["q8"][0] * q8_plain
        + V18["wemm4"][0] * wemm_plain
    )

    y_sub = v.y[v_rows]
    pr_sub = v.prompt[v_rows]
    labels = v.labels
    str_y = np.asarray(labels)[y_sub]
    base_sub = base_all[v_rows]
    n_words = meta["n_words"].to_numpy()
    arches = meta["archetype"].to_numpy()

    x_base_full, base_cols = load_pb115_matrix(EXTERNAL_DATA_DIR / "pb115", v.ids)
    x_base = x_base_full[v_rows]
    x_ipad_raw, ipad_cols = _load_ipad_matrix(ipad_dir, p_ids)
    # Align x_ipad columns identically to x_base
    if ipad_cols != base_cols:
        idx_map = [ipad_cols.index(c) for c in base_cols]
        x_ipad = x_ipad_raw[:, idx_map]
    else:
        x_ipad = x_ipad_raw
    assert np.isfinite(x_base).all() and np.isfinite(x_ipad).all()
    x_both = np.hstack([x_base, x_ipad])
    both_cols = [f"b:{c}" for c in base_cols] + [f"i:{c}" for c in base_cols]

    # 5-fold GroupKFold(5) within the 400 pilot passages
    gkf = GroupKFold(n_splits=5)
    p_fold = np.zeros(len(p_ids), dtype=int)
    for fi, (_, va_i) in enumerate(gkf.split(x_base, y_sub, pr_sub)):
        p_fold[va_i] = fi

    g0 = labels.index(GLM_LABELS[0])
    g1 = labels.index(GLM_LABELS[1])
    is_glm = np.isin(y_sub, [g0, g1])
    fam_idx = family_of(labels)
    is_claude = fam_idx[y_sub] == "claude"
    short100 = n_words < 100
    gc_short = short100 & (is_glm | is_claude)
    y_gc_bin = is_glm[gc_short].astype(int)

    boot = make_prompt_bootstrap(pr_sub, draws)
    # Map prompt bootstrap on 400 rows to gc_short indices
    gc_flags = np.zeros(len(p_ids), dtype=bool)
    gc_flags[gc_short] = True

    def _run_x(x_mat: np.ndarray, cols: list[str], mode: str):
        p3 = np.zeros((len(p_ids), 3), dtype=np.float64)
        delta = np.zeros((len(p_ids), len(labels)), dtype=np.float64)
        y3 = np.zeros(len(p_ids), dtype=int)
        y3[y_sub == g0] = 1
        y3[y_sub == g1] = 2
        for f in range(5):
            fit, held = p_fold != f, p_fold == f
            head = fit_glm_head(
                x_mat[fit], str_y[fit], labels, mode=mode, C=1.0, C18=0.02, col_names=cols
            )
            p3[held] = np.clip(head["clf3"].predict_proba(x_mat[held]), 1e-12, 1.0)
            from name_that_llm.glm_member import glm_log_delta

            delta[held] = glm_log_delta(head, x_mat[held], weight=V18_GLM_W3, w18=V18_GLM_W18)
        return p3, y3, delta

    results = {}
    for mode in ("hybrid_rbf_svc",):
        p3_b, y3, d_b = _run_x(x_base, base_cols, mode)
        p3_i, _, d_i = _run_x(x_ipad, base_cols, mode)
        p3_c, _, d_c = _run_x(x_both, both_cols, mode)

        # GLM vs Claude score = log((P(g53)+P(flash)) / P(non_glm))
        def _gc_score(p3):
            return np.log(np.clip(p3[:, 1] + p3[:, 2], 1e-12, 1.0) / np.clip(p3[:, 0], 1e-12, 1.0))

        sc_b, sc_i, sc_c = _gc_score(p3_b), _gc_score(p3_i), _gc_score(p3_c)
        auc_b = float(roc_auc_score(y_gc_bin, sc_b[gc_short]))
        auc_i = float(roc_auc_score(y_gc_bin, sc_i[gc_short]))
        auc_c = float(roc_auc_score(y_gc_bin, sc_c[gc_short]))

        def _boot_auc_ci(s_cand, s_ref):
            diffs = []
            for idx_b in boot:
                m_gc = gc_flags[idx_b]
                if not m_gc.any():
                    continue
                sub_rows = idx_b[m_gc]
                yb = is_glm[sub_rows].astype(int)
                if yb.min() == yb.max():
                    continue
                diffs.append(
                    float(roc_auc_score(yb, s_cand[sub_rows]) - roc_auc_score(yb, s_ref[sub_rows]))
                )
            d_arr = np.asarray(diffs)
            return {
                "mean_diff": round(float(d_arr.mean()), 4),
                "ci95": [
                    round(float(np.quantile(d_arr, 0.025)), 4),
                    round(float(np.quantile(d_arr, 0.975)), 4),
                ],
                "win_rate": round(float((d_arr > 0).mean()), 4),
            }

        arch_auc = {}
        for a_name in sorted(set(arches)):
            m_a = gc_short & (arches == a_name)
            if m_a.sum() >= 10 and is_glm[m_a].sum() >= 3 and (~is_glm[m_a]).sum() >= 3:
                arch_auc[str(a_name)] = {
                    "n": int(m_a.sum()),
                    "base_auc": round(float(roc_auc_score(is_glm[m_a], sc_b[m_a])), 4),
                    "ipad_auc": round(float(roc_auc_score(is_glm[m_a], sc_i[m_a])), 4),
                    "both_auc": round(float(roc_auc_score(is_glm[m_a], sc_c[m_a])), 4),
                }

        # Apply V18 delta across all 400 pilot passages (note pilot is GLM/Claude enriched, so check errors & NLL)
        all_mask = np.ones(len(p_ids), dtype=bool)
        post_b = _apply_glm_delta(base_sub, d_b, all_mask)
        post_i = _apply_glm_delta(base_sub, d_i, all_mask)
        post_c = _apply_glm_delta(base_sub, d_c, all_mask)

        results[mode] = {
            "n_pilot": len(p_ids),
            "n_short100_glm_vs_claude": int(gc_short.sum()),
            "short100_glm_vs_claude_auc": {
                "base_pb115": round(auc_b, 4),
                "ipad_only": round(auc_i, 4),
                "base_plus_ipad": round(auc_c, 4),
                "ipad_vs_base_ci": _boot_auc_ci(sc_i, sc_b),
                "both_vs_base_ci": _boot_auc_ci(sc_c, sc_b),
            },
            "all_3way_nll": {
                "base_pb115": round(float(log_loss(y3, p3_b, labels=[0, 1, 2])), 4),
                "ipad_only": round(float(log_loss(y3, p3_i, labels=[0, 1, 2])), 4),
                "base_plus_ipad": round(float(log_loss(y3, p3_c, labels=[0, 1, 2])), 4),
            },
            "v18_pilot_short100": {
                "base_ba": round(
                    balanced_accuracy(y_sub[short100], post_b[short100].argmax(1), len(labels)), 4
                ),
                "ipad_ba": round(
                    balanced_accuracy(y_sub[short100], post_i[short100].argmax(1), len(labels)), 4
                ),
                "both_ba": round(
                    balanced_accuracy(y_sub[short100], post_c[short100].argmax(1), len(labels)), 4
                ),
                "base_nll": round(nll_score(post_b[short100], y_sub[short100]), 4),
                "ipad_nll": round(nll_score(post_i[short100], y_sub[short100]), 4),
                "both_nll": round(nll_score(post_c[short100], y_sub[short100]), 4),
                "claude_glm_errors": {
                    "base": _confusion_counts(
                        y_sub[short100], post_b[short100].argmax(1), fam_idx, labels
                    )["claude_glm_total"],
                    "ipad": _confusion_counts(
                        y_sub[short100], post_i[short100].argmax(1), fam_idx, labels
                    )["claude_glm_total"],
                    "both": _confusion_counts(
                        y_sub[short100], post_c[short100].argmax(1), fam_idx, labels
                    )["claude_glm_total"],
                },
            },
            "per_archetype_short100_auc": arch_auc,
        }

    r = results["hybrid_rbf_svc"]["short100_glm_vs_claude_auc"]
    passes = bool(r["ipad_vs_base_ci"]["ci95"][0] > 0 or r["both_vs_base_ci"]["ci95"][0] > 0)
    out = {
        "note": "Aggregate metrics only (no passage text). GroupKFold(5) within 400 IPAD pilot rows.",
        "pilot_summary": json.loads((ipad_dir / "pilot_summary.json").read_text()),
        "results": results,
        "passes_scale_gate_ci95_gt_0": passes,
    }
    out_path = REPORTS_DIR / "phase_b_ipad_pilot.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    logger.success(f"Wrote {out_path} (passes={passes})")
    return out


def eval_atlas_pilot() -> dict:
    """Evaluate ATLAS-4B Fold-0 held-out scores alongside V18 + Gemma 4 on GroupKFold(5) Fold 0."""
    at_dir = INTERIM_DATA_DIR / "atlas_4b_pilot_out" / "atlas_4b_pilot"
    meta = json.loads((at_dir / "meta.json").read_text())
    at_df = pd.read_parquet(at_dir / "fold0_atlas_scores.parquet")

    v = V18Parts()
    labels = v.labels
    id_to_v = {str(tid): i for i, tid in enumerate(v.ids)}
    va_rows = np.array([id_to_v[str(tid)] for tid in at_df["id"]], dtype=int)
    assert (v.fold[va_rows] == 0).all() and (
        v.y[va_rows] == np.array([labels.index(m) for m in at_df["model"]])
    ).all()

    y0 = v.y[va_rows]
    n_cls = len(labels)
    rows_all = np.arange(len(v.y))

    q8_plain = log_softmax(
        calibrate_native_rows(v.native["q8"], rows_all, rows_all, False) / V18["q8"][1]
    )
    wemm_plain = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows_all, rows_all, False) / V18["wemm4"][1]
    )
    v18_base_all = log_softmax(
        sum(V18[m][0] * v.lp[m] for m in v.lp)
        + V18["q8"][0] * q8_plain
        + V18["wemm4"][0] * wemm_plain
    )
    v18_fold0_base = v18_base_all[va_rows]

    # Pre-GLM Gemma 4 & V18 member Fold-0 LPs
    gemma_lp = load_run(v, GEMMA4_RUN)
    gemma_0 = gemma_lp[va_rows]
    q8_0 = q8_plain[va_rows]
    q14_0 = v.lp["q14"][va_rows]
    wemm_0 = wemm_plain[va_rows]

    # Fit Fold-0 GLM head (on fold != 0) to evaluate post-GLM Fold-0 blend cleanly
    x_pb, col_names = load_pb115_matrix(EXTERNAL_DATA_DIR / "pb115", v.ids)
    fit_m = v.fold != 0
    head0 = fit_glm_head(
        x_pb[fit_m],
        np.asarray(labels)[v.y[fit_m]],
        labels,
        mode="hybrid_rbf_svc",
        C=1.0,
        C18=0.02,
        col_names=col_names,
    )
    from name_that_llm.glm_member import glm_log_delta

    d_glm0 = glm_log_delta(head0, x_pb[va_rows], weight=V18_GLM_W3, w18=V18_GLM_W18)
    sel0 = np.argsort(
        -(np.exp(v18_fold0_base)[:, [labels.index(c) for c in GLM_LABELS]].sum(1)), kind="stable"
    )[: round(0.30 * len(va_rows))]
    mask0 = np.zeros(len(va_rows), dtype=bool)
    mask0[sel0] = True
    v18_post0 = _apply_glm_delta(v18_fold0_base, d_glm0, mask0)

    fam_idx = family_of(labels)
    is_gpt = fam_idx[y0] == "gpt"
    is_claude = fam_idx[y0] == "claude"
    gpt_or_kimi = is_gpt | (fam_idx[y0] == "kimi")
    short120 = np.array([len(v.text[r].split()) < 120 for r in va_rows])

    # Deterministic 2-split by Fold-0 prompt_id for honest nested alpha & w_opt checks
    uniq_p = np.unique(v.prompt[va_rows])
    h0_prompts = set(uniq_p[::2].tolist())
    split_h0 = np.array([p in h0_prompts for p in v.prompt[va_rows]], dtype=bool)
    split_halves = (split_h0, ~split_h0)

    gemma_cal_0 = log_softmax(gemma_0 / 1.7678)
    v24_fold0_base = log_softmax(v18_fold0_base - 0.16375 * q14_0 + 0.16375 * gemma_cal_0)
    sel0_g4 = np.argsort(
        -(np.exp(v24_fold0_base)[:, [labels.index(c) for c in GLM_LABELS]].sum(1)), kind="stable"
    )[: round(0.30 * len(va_rows))]
    mask0_g4 = np.zeros(len(va_rows), dtype=bool)
    mask0_g4[sel0_g4] = True

    def _apply_atlas_blend(
        base_m: np.ndarray,
        mask_m: np.ndarray,
        d_glm_m: np.ndarray,
        top4_m: np.ndarray,
        gate_m: np.ndarray,
        at_lp_m: np.ndarray,
        centered_m: np.ndarray,
        alpha_val: float,
        w_val: float,
        full_matrix: bool,
        use_gate: bool,
    ) -> np.ndarray:
        z = base_m.copy()
        if full_matrix:
            z = z + w_val * at_lp_m
        else:
            row_idx = np.flatnonzero(gate_m) if use_gate else np.arange(len(base_m))
            for r in row_idx:
                c4 = top4_m[r]
                sub_ll = alpha_val * centered_m[r, c4]
                z[r, c4] += w_val * (sub_ll - sub_ll.mean())
        return _apply_glm_delta(log_softmax(z), d_glm_m, mask_m)

    def _eval_against_base(
        base_full: np.ndarray,
        mask_full: np.ndarray,
        ref_post: np.ndarray,
        centered_ll: np.ndarray,
        at_lp_full: np.ndarray,
        alpha_full: float,
    ) -> dict:
        ref_pred = ref_post.argmax(1)
        ref_err = ref_pred != y0
        ref_ba = balanced_accuracy(y0, ref_pred, n_cls)
        ref_nll = nll_score(ref_post, y0)
        top1_p = np.exp(base_full).max(1)
        gate_u = (top1_p < 0.70) | short120
        gate_b40 = top1_p <= float(np.quantile(top1_p, 0.40))
        top4_full = np.argsort(-base_full, axis=1)[:, :4]

        def _fit_one(full_matrix: bool, use_gate: bool, gate_mask: np.ndarray) -> dict:
            res = minimize(
                lambda w: nll_score(
                    _apply_atlas_blend(
                        base_full,
                        mask_full,
                        d_glm0,
                        top4_full,
                        gate_mask,
                        at_lp_full,
                        centered_ll,
                        alpha_full,
                        float(w[0]),
                        full_matrix,
                        use_gate,
                    ),
                    y0,
                ),
                np.array([0.15]),
                method="L-BFGS-B",
                bounds=[(0.0, 1.5)],
            )
            w_opt = float(res.x[0])
            post = _apply_atlas_blend(
                base_full,
                mask_full,
                d_glm0,
                top4_full,
                gate_mask,
                at_lp_full,
                centered_ll,
                alpha_full,
                w_opt,
                full_matrix,
                use_gate,
            )
            pred = post.argmax(1)

            # 2-split-by-prompt nested check on Fold 0
            nested_post = np.zeros_like(base_full)
            w_splits = []
            for fit_m, eval_m in (
                (split_halves[0], split_halves[1]),
                (split_halves[1], split_halves[0]),
            ):
                alpha_s = fit_temperature(centered_ll[fit_m], y0[fit_m], lo=0.01, hi=200.0)
                lp_s = log_softmax(alpha_s * centered_ll)
                res_s = minimize(
                    lambda w, _a=alpha_s, _lp=lp_s, _fm=fit_m: nll_score(
                        _apply_atlas_blend(
                            base_full[_fm],
                            mask_full[_fm],
                            d_glm0[_fm],
                            top4_full[_fm],
                            gate_mask[_fm],
                            _lp[_fm],
                            centered_ll[_fm],
                            _a,
                            float(w[0]),
                            full_matrix,
                            use_gate,
                        ),
                        y0[_fm],
                    ),
                    np.array([0.15]),
                    method="L-BFGS-B",
                    bounds=[(0.0, 1.5)],
                )
                w_s = float(res_s.x[0])
                w_splits.append(w_s)
                nested_post[eval_m] = _apply_atlas_blend(
                    base_full[eval_m],
                    mask_full[eval_m],
                    d_glm0[eval_m],
                    top4_full[eval_m],
                    gate_mask[eval_m],
                    lp_s[eval_m],
                    centered_ll[eval_m],
                    alpha_s,
                    w_s,
                    full_matrix,
                    use_gate,
                )

            nested_pred = nested_post.argmax(1)
            nested_ba = balanced_accuracy(y0, nested_pred, n_cls)
            nested_nll = nll_score(nested_post, y0)
            return {
                "w_opt": round(w_opt, 4),
                "post_ba": round(balanced_accuracy(y0, pred, n_cls), 4),
                "delta_ba": round(balanced_accuracy(y0, pred, n_cls) - ref_ba, 4),
                "post_nll": round(nll_score(post, y0), 4),
                "delta_nll": round(nll_score(post, y0) - ref_nll, 4),
                "nested_2split_ba": round(nested_ba, 4),
                "nested_2split_delta_ba": round(nested_ba - ref_ba, 4),
                "nested_2split_nll": round(nested_nll, 4),
                "nested_2split_delta_nll": round(nested_nll - ref_nll, 4),
                "nested_w_mean": round(float(np.mean(w_splits)), 4),
                "gpt_acc": round(float((pred[is_gpt] == y0[is_gpt]).mean()), 4),
                "claude_acc": round(float((pred[is_claude] == y0[is_claude]).mean()), 4),
                "gpt_kimi_acc": round(float((pred[gpt_or_kimi] == y0[gpt_or_kimi]).mean()), 4),
                "flips_r_to_w": int((~ref_err & (pred != y0)).sum()),
                "flips_w_to_r": int((ref_err & (pred == y0)).sum()),
            }

        return {
            "ref": {
                "post_ba": round(ref_ba, 4),
                "post_nll": round(ref_nll, 4),
                "gpt_acc": round(float((ref_pred[is_gpt] == y0[is_gpt]).mean()), 4),
                "claude_acc": round(float((ref_pred[is_claude] == y0[is_claude]).mean()), 4),
                "gpt_kimi_acc": round(float((ref_pred[gpt_or_kimi] == y0[gpt_or_kimi]).mean()), 4),
            },
            "gate_uncertain_or_short120_frac": round(float(gate_u.mean()), 4),
            "gate_budget40_frac": round(float(gate_b40.mean()), 4),
            "full18": _fit_one(True, False, gate_u),
            "top4_gated": _fit_one(False, True, gate_u),
            "top4_budget40": _fit_one(False, True, gate_b40),
        }

    v24_post0 = _apply_glm_delta(v24_fold0_base, d_glm0, mask0_g4)
    standalone = {}
    blend_eval = {}
    v24_blend_eval = {}
    for variant in ("mean_ll", "clipped_ll", "sum_ll"):
        raw_ll = at_df[[f"{variant}__{c}" for c in labels]].to_numpy(dtype=np.float64)
        # Row-center raw generative LL so passage baseline difficulty cancels out
        centered_ll = raw_ll - raw_ll.mean(axis=1, keepdims=True)
        alpha = fit_temperature(centered_ll, y0, lo=0.01, hi=200.0)
        at_lp = log_softmax(alpha * centered_ll)
        pred_at = at_lp.argmax(1)
        at_err = pred_at != y0

        # Error correlation with existing members
        corr = {}
        for mname, mlp in (
            ("q8", q8_0),
            ("q14", q14_0),
            ("wemm4", wemm_0),
            ("gemma4", gemma_0),
            ("v18_post", v18_post0),
        ):
            m_err = (mlp.argmax(1) != y0).astype(float)
            corr[mname] = round(float(np.corrcoef(at_err.astype(float), m_err)[0, 1]), 4)

        standalone[variant] = {
            "alpha": round(float(alpha), 4),
            "ba": round(balanced_accuracy(y0, pred_at, n_cls), 4),
            "nll": round(nll_score(at_lp, y0), 4),
            "err_corr": corr,
        }

        blend_eval[variant] = _eval_against_base(
            v18_fold0_base, mask0, v18_post0, centered_ll, at_lp, alpha
        )
        v24_blend_eval[variant] = _eval_against_base(
            v24_fold0_base, mask0_g4, v24_post0, centered_ll, at_lp, alpha
        )

    out = {
        "note": "Aggregate Fold-0 metrics only (no passage text).",
        "pilot_meta": meta,
        "standalone": standalone,
        "v18_fold0_blend": blend_eval,
        "v18_plus_gemma4_fold0_blend": v24_blend_eval,
        "gate_uncertain_or_short120_frac": blend_eval["sum_ll"]["gate_uncertain_or_short120_frac"],
        "gate_budget40_frac": blend_eval["sum_ll"]["gate_budget40_frac"],
    }
    out_path = REPORTS_DIR / "phase_b_atlas_pilot.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    logger.success(f"Wrote {out_path}")
    return out


@app.command()
def main(ipad_only: bool = False, atlas_only: bool = False, draws: int = 2000):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if not atlas_only:
        eval_ipad_pilot(draws=draws)
    if not ipad_only:
        eval_atlas_pilot()


if __name__ == "__main__":
    app()
