"""5-fold nested-CV and 115-col drifted test-like evaluation for 5-fold ATLAS-4B.

Evaluates `data/interim/atlas_4b_5fold_out/atlas_4b_5fold/oof_atlas_scores.parquet` on top of
V18 and V24 (`V18 + Gemma 4 12B late + PB-115 hybrid_rbf_svc llr_cap=2.0`) across variants
(`clipped_ll`, `mean_ll`, `sum_ll`), placements (`pre_glm`, `post_glm`), and Top-k / budget gates.

    uv run python -m name_that_llm.modeling.atlas_blend
"""

import json
import time

from loguru import logger
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, REPORTS_DIR
from name_that_llm.glm_member import fit_glm_head, glm_log_delta
from name_that_llm.modeling.ambiguity_audit import (
    GEMMA4_RUN,
    V18_GLM_W3,
    V18_GLM_W18,
    _apply_glm_delta,
    _glm_top_mask,
)
from name_that_llm.modeling.calibrated_blend import (
    STRESS_STRUCTURES,
    apply_drift,
    calibrate_native_rows,
    fit_temperature,
    load_pb115_matrix,
    make_prompt_bootstrap,
    nll_score,
    paired_ci,
)
from name_that_llm.modeling.honest_readers import V18, V18Parts
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.step3_blend import load_run
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.modeling.two_stage import family_of
from name_that_llm.native_member import prompt_groups

app = typer.Typer()

VARIANTS = ("clipped_ll", "mean_ll", "sum_ll")
PLACEMENTS = ("pre_glm", "post_glm")
GATES = (
    ("full18", 18, 1.0),
    ("top4_budget40", 4, 0.40),
    ("top4_budget60", 4, 0.60),
    ("top4_budget100", 4, 1.0),
    ("top6_budget60", 6, 0.60),
)
FAMILIES = ("gpt", "claude", "gemini", "glm", "kimi", "qwen")


def apply_atlas_update(
    base_lp: np.ndarray,
    cen_ll: np.ndarray,
    alpha: float,
    w: float,
    topk: int,
    cover: float,
    thr: float | None,
) -> np.ndarray:
    """Add row-centered / temperature-scaled ATLAS log-likelihood to top-k candidates."""
    out = base_lp.copy()
    if topk >= base_lp.shape[1] and cover >= 1.0:
        return log_softmax(out + w * log_softmax(alpha * cen_ll))

    if cover < 1.0:
        assert thr is not None
        top1_p = np.exp(base_lp).max(axis=1)
        row_idx = np.flatnonzero(top1_p <= thr)
    else:
        row_idx = np.arange(len(base_lp))

    if len(row_idx):
        top_cols = np.argsort(-base_lp[row_idx], axis=1, kind="stable")[:, :topk]
        sub_ll = alpha * cen_ll[row_idx[:, None], top_cols]
        sub_ll = sub_ll - sub_ll.mean(axis=1, keepdims=True)
        out[row_idx[:, None], top_cols] += w * sub_ll
    return log_softmax(out)


def _topk_recall(
    lp: np.ndarray, y: np.ndarray, short_m: np.ndarray | None = None
) -> dict[str, float]:
    top1_p = np.exp(lp).max(axis=1)
    q40 = float(np.quantile(top1_p, 0.40))
    q60 = float(np.quantile(top1_p, 0.60))
    order = np.argsort(-lp, axis=1, kind="stable")
    hit4 = np.any(order[:, :4] == y[:, None], axis=1)
    hit6 = np.any(order[:, :6] == y[:, None], axis=1)
    out = {
        "all_top4": round(float(hit4.mean()), 4),
        "all_top6": round(float(hit6.mean()), 4),
        "bot40_top4": round(float(hit4[top1_p <= q40].mean()), 4),
        "bot40_top6": round(float(hit6[top1_p <= q40].mean()), 4),
        "bot60_top4": round(float(hit4[top1_p <= q60].mean()), 4),
        "bot60_top6": round(float(hit6[top1_p <= q60].mean()), 4),
    }
    if short_m is not None:
        out["short60_top4"] = round(float(hit4[short_m].mean()), 4)
        out["short60_top6"] = round(float(hit6[short_m].mean()), 4)
    return out


def _eval_nested_combo(
    base: np.ndarray,
    d_glm: np.ndarray,
    ref_post: np.ndarray,
    cen: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    fam_idx: np.ndarray,
    short60: np.ndarray,
    long200: np.ndarray,
    boot: list,
    placement: str,
    topk: int,
    cover: float,
) -> tuple[dict, float, float, float]:
    n_cls = len(labels)
    ref_pred = ref_post.argmax(1)
    ref_err = ref_pred != y
    ref_nll = nll_score(ref_post, y)

    uncert_ref = np.exp(base if placement == "pre_glm" else ref_post).max(1)
    nested = np.zeros_like(base)
    alphas, ws, thrs = [], [], []

    for f in range(5):
        tr, va = fold != f, fold == f
        tr_rows, va_rows = np.flatnonzero(tr), np.flatnonzero(va)
        a = fit_temperature(cen[tr_rows], y[tr_rows], lo=0.01, hi=200.0)
        thr = float(np.quantile(uncert_ref[tr_rows], cover)) if cover < 1.0 else 1.0

        def _predict_rows(rows: np.ndarray, w_val: float, _a=a, _thr=thr) -> np.ndarray:
            if placement == "pre_glm":
                lp_pre = apply_atlas_update(
                    base[rows], cen[rows], _a, w_val, topk, cover, _thr if cover < 1.0 else None
                )
                return _apply_glm_delta(lp_pre, d_glm[rows], _glm_top_mask(lp_pre, labels, 0.30))
            return apply_atlas_update(
                ref_post[rows], cen[rows], _a, w_val, topk, cover, _thr if cover < 1.0 else None
            )

        res = minimize(
            lambda w, _tr=tr_rows, _pr=_predict_rows: nll_score(_pr(_tr, float(w[0])), y[_tr]),
            np.array([0.20]),
            method="L-BFGS-B",
            bounds=[(0.0, 1.5)],
        )
        w_opt = float(res.x[0])
        nested[va_rows] = _predict_rows(va_rows, w_opt)
        alphas.append(a)
        ws.append(w_opt)
        thrs.append(thr)

    pred = nested.argmax(1)
    row_r = np.arange(len(y))
    nll_diff_vec = -nested[row_r, y] + ref_post[row_r, y]
    nll_boots = np.array([float(nll_diff_vec[idx].mean()) for idx in boot])
    fam_acc = {
        fam: round(float((pred[fam_idx == fam] == y[fam_idx == fam]).mean()), 4)
        for fam in FAMILIES
    }

    mean_a, mean_w, mean_thr = float(np.mean(alphas)), float(np.mean(ws)), float(np.mean(thrs))
    ba_v = balanced_accuracy(y, pred, n_cls)
    nll_v = nll_score(nested, y)
    metrics = {
        "ba": round(ba_v, 4),
        "paired_ci": paired_ci(y, pred, ref_pred, n_cls, boot),
        "nll": round(nll_v, 4),
        "delta_nll": round(nll_v - ref_nll, 4),
        "nll_ci95": [
            round(float(np.mean(nll_boots)), 4),
            round(float(np.quantile(nll_boots, 0.025)), 4),
            round(float(np.quantile(nll_boots, 0.975)), 4),
        ],
        "mean_alpha": round(mean_a, 4),
        "mean_w": round(mean_w, 4),
        "std_w": round(float(np.std(ws)), 4),
        "mean_thr": round(mean_thr, 4) if cover < 1.0 else None,
        "short60_ba": round(balanced_accuracy(y[short60], pred[short60], n_cls), 4),
        "long200_ba": round(balanced_accuracy(y[long200], pred[long200], n_cls), 4),
        "family_acc": fam_acc,
        "flips_r_to_w": int((~ref_err & (pred != y)).sum()),
        "flips_w_to_r": int((ref_err & (pred == y)).sum()),
    }
    return metrics, mean_a, mean_w, mean_thr


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    t0 = time.time()
    v = V18Parts()
    labels = v.labels
    n, n_cls = len(v.y), len(labels)
    rows_all = np.arange(n)
    words = np.array([len(t.split()) for t in v.text])
    short60 = words < 60
    long200 = words > 200
    fam_idx = family_of(labels)[v.y]
    boot = make_prompt_bootstrap(v.prompt, draws)
    tfidf_groups = prompt_groups(v.text)

    at_path = (
        INTERIM_DATA_DIR / "atlas_4b_5fold_out" / "atlas_4b_5fold" / "oof_atlas_scores.parquet"
    )
    oof_at = pd.read_parquet(at_path).set_index("id").loc[v.ids]
    assert np.array_equal(oof_at["fold"].to_numpy(), v.fold), "Fold mismatch with V18Parts"

    centered = {}
    for var in VARIANTS:
        raw = oof_at[[f"{var}__{c}" for c in labels]].to_numpy(dtype=np.float64)
        centered[var] = raw - raw.mean(axis=1, keepdims=True)

    q8_p = log_softmax(
        calibrate_native_rows(v.native["q8"], rows_all, rows_all, False) / V18["q8"][1]
    )
    wm_p = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows_all, rows_all, False) / V18["wemm4"][1]
    )
    q8_tf = log_softmax(
        calibrate_native_rows(v.native["q8"], rows_all, tfidf_groups, True) / V18["q8"][1]
    )
    wm_tf = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows_all, tfidf_groups, True) / V18["wemm4"][1]
    )

    v18_plain = log_softmax(
        sum(V18[m][0] * v.lp[m] for m in v.lp) + V18["q8"][0] * q8_p + V18["wemm4"][0] * wm_p
    )
    v18_tfidf = log_softmax(
        sum(V18[m][0] * v.lp[m] for m in v.lp) + V18["q8"][0] * q8_tf + V18["wemm4"][0] * wm_tf
    )

    gemma_cal = log_softmax(load_run(v, GEMMA4_RUN) / 1.7678)
    v24_plain = log_softmax(v18_plain - 0.16375 * v.lp["q14"] + 0.16375 * gemma_cal)
    v24_tfidf = log_softmax(v18_tfidf - 0.16375 * v.lp["q14"] + 0.16375 * gemma_cal)

    x_pb, col_names = load_pb115_matrix(EXTERNAL_DATA_DIR / "pb115", v.ids)
    drift115 = pd.read_csv(REPORTS_DIR / "glm_drift_columns_115.csv")
    x_drift = [
        apply_drift(x_pb, col_names, drift115, np.random.default_rng(42 + i)) for i in range(3)
    ]
    d_glm = np.zeros_like(v18_plain)
    d_glm_drift = [np.zeros_like(v18_plain) for _ in range(3)]
    str_y = np.asarray(labels)[v.y]
    for f in range(5):
        fit_m, held_m = v.fold != f, v.fold == f
        hd = fit_glm_head(
            x_pb[fit_m],
            str_y[fit_m],
            labels,
            mode="hybrid_rbf_svc",
            C=1.0,
            C18=0.02,
            col_names=col_names,
        )
        d_glm[held_m] = glm_log_delta(
            hd, x_pb[held_m], weight=V18_GLM_W3, w18=V18_GLM_W18, llr_cap=2.0
        )
        for di in range(3):
            d_glm_drift[di][held_m] = glm_log_delta(
                hd, x_drift[di][held_m], weight=V18_GLM_W3, w18=V18_GLM_W18, llr_cap=2.0
            )

    v24_post_ref = _apply_glm_delta(v24_plain, d_glm, _glm_top_mask(v24_plain, labels, 0.30))
    oracle_topk = {
        "v24_plain_pre_glm": _topk_recall(v24_plain, v.y, short60),
        "v24_plain_post_glm": _topk_recall(v24_post_ref, v.y, short60),
    }

    bases = {"v18_plain": v18_plain, "v24_plain": v24_plain, "v24_tfidf": v24_tfidf}
    nested_res = {}
    v24_plain_params = {}

    for bname, base in bases.items():
        ref_post = _apply_glm_delta(base, d_glm, _glm_top_mask(base, labels, 0.30))
        ref_pred = ref_post.argmax(1)
        b_out = {
            "ref": {
                "ba": round(balanced_accuracy(v.y, ref_pred, n_cls), 4),
                "nll": round(nll_score(ref_post, v.y), 4),
                "short60_ba": round(balanced_accuracy(v.y[short60], ref_pred[short60], n_cls), 4),
                "long200_ba": round(balanced_accuracy(v.y[long200], ref_pred[long200], n_cls), 4),
                "family_acc": {
                    fam: round(float((ref_pred[fam_idx == fam] == v.y[fam_idx == fam]).mean()), 4)
                    for fam in FAMILIES
                },
            }
        }
        for placement in PLACEMENTS:
            p_out = {}
            for var in VARIANTS:
                v_out = {}
                for gname, topk, cover in GATES:
                    m, mean_a, mean_w, mean_thr = _eval_nested_combo(
                        base,
                        d_glm,
                        ref_post,
                        centered[var],
                        v.y,
                        v.fold,
                        labels,
                        fam_idx,
                        short60,
                        long200,
                        boot,
                        placement,
                        topk,
                        cover,
                    )
                    v_out[gname] = m
                    if bname == "v24_plain":
                        v24_plain_params[(placement, var, gname)] = (
                            mean_a,
                            mean_w,
                            mean_thr,
                            topk,
                            cover,
                        )
                p_out[var] = v_out
            b_out[placement] = p_out
        nested_res[bname] = b_out
        logger.info(f"Finished nested CV for {bname} (ref BA={b_out['ref']['ba']})")

    # Build cached 200 draws per StressStructure for V24 dynamic base with 115-col GLM drift
    rng_s = np.random.default_rng(7)
    stress_draws_cache = {}
    for s in STRESS_STRUCTURES[:3]:
        items = []
        r_ba, r_nll = [], []
        for di in range(stress_draws):
            idx_s, grp_s = s.draw(v.y, v.prompt, v.text, n_cls, rng_s)
            q8_s = log_softmax(
                calibrate_native_rows(v.native["q8"], idx_s, grp_s, s.native_cent) / V18["q8"][1]
            )
            wm_s = log_softmax(
                calibrate_native_rows(v.native["wemm4"], idx_s, grp_s, s.native_cent)
                / V18["wemm4"][1]
            )
            v18_s = log_softmax(
                sum(V18[m][0] * v.lp[m][idx_s] for m in v.lp)
                + V18["q8"][0] * q8_s
                + V18["wemm4"][0] * wm_s
            )
            v24_s = log_softmax(v18_s - 0.16375 * v.lp["q14"][idx_s] + 0.16375 * gemma_cal[idx_s])
            d_s = d_glm_drift[di % 3][idx_s]
            ref_s = _apply_glm_delta(v24_s, d_s, _glm_top_mask(v24_s, labels, 0.30))
            r_ba.append(balanced_accuracy(v.y[idx_s], ref_s.argmax(1), n_cls))
            r_nll.append(nll_score(ref_s, v.y[idx_s]))
            items.append((idx_s, v24_s, d_s, ref_s))
        stress_draws_cache[s.name] = (items, np.asarray(r_ba), np.asarray(r_nll))

    drifted_v24 = {}
    for placement in PLACEMENTS:
        p_out = {}
        for var in VARIANTS:
            v_out = {}
            for gname, topk, cover in GATES:
                mean_a, mean_w, mean_thr, _, _ = v24_plain_params[(placement, var, gname)]
                thr_arg = mean_thr if cover < 1.0 else None
                s_res = {}
                for s in STRESS_STRUCTURES[:3]:
                    items, r_ba, r_nll = stress_draws_cache[s.name]
                    bas, nlls, fire_fracs = [], [], []
                    for idx_s, v24_s, d_s, ref_s in items:
                        cen_s = centered[var][idx_s]
                        if placement == "pre_glm":
                            ref_u = v24_s
                            lp1 = apply_atlas_update(
                                v24_s, cen_s, mean_a, mean_w, topk, cover, thr_arg
                            )
                            ps = _apply_glm_delta(lp1, d_s, _glm_top_mask(lp1, labels, 0.30))
                        else:
                            ref_u = ref_s
                            ps = apply_atlas_update(
                                ref_s, cen_s, mean_a, mean_w, topk, cover, thr_arg
                            )
                        if cover < 1.0:
                            fire_fracs.append(float((np.exp(ref_u).max(1) <= thr_arg).mean()))
                        else:
                            fire_fracs.append(1.0)
                        bas.append(balanced_accuracy(v.y[idx_s], ps.argmax(1), n_cls))
                        nlls.append(nll_score(ps, v.y[idx_s]))
                    dba = np.asarray(bas) - r_ba
                    dnll = np.asarray(nlls) - r_nll
                    s_res[s.name] = {
                        "ba_delta": round(float(dba.mean()), 4),
                        "ba_se": round(float(dba.std(ddof=1) / np.sqrt(len(dba))), 4),
                        "nll_delta": round(float(dnll.mean()), 4),
                        "nll_se": round(float(dnll.std(ddof=1) / np.sqrt(len(dnll))), 4),
                        "mean_gate_frac": round(float(np.mean(fire_fracs)), 4),
                    }
                v_out[gname] = s_res
            p_out[var] = v_out
        drifted_v24[placement] = p_out

    out = {
        "note": "Aggregate 5-fold ATLAS-4B metrics only (no passage text). GroupKFold(5) by prompt_id.",
        "elapsed_s": round(time.time() - t0, 2),
        "oracle_topk_recall_v24_plain": oracle_topk,
        "nested_cv": nested_res,
        "v24_drifted_115col_testlike": drifted_v24,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "atlas_5fold_blend.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    logger.success(f"Wrote {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    app()
