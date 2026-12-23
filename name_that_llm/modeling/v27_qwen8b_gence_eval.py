"""V27 Rank 2 evaluation: 5-fold Qwen3-8B-Base GenCE ATLAS on clean V25 (0.712 LB).

Evaluates strictly under ``GroupKFold(5)`` by ``prompt_id``, 2,000-prompt bootstraps,
exact dynamic 115-col drifted ``STRESS_STRUCTURES[:3]`` (calling
``calibrate_native_rows(..., st.native_cent)`` per draw with ``default_rng(7)``),
and all 5 Dirichlet prior-shift concentrations — using V25's scale-invariant
quantile gating (NO A3b conformal thresholds, NO A3a length/group stacker).

    uv run python -m name_that_llm.modeling.v27_qwen8b_gence_eval
"""

import json
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import typer

from name_that_llm.config import INTERIM_DATA_DIR, REPORTS_DIR
from name_that_llm.modeling.ambiguity_audit import _glm_top_mask
from name_that_llm.modeling.calibrated_blend import (
    STRESS_STRUCTURES,
    calibrate_native_rows,
    fit_temperature,
    make_prompt_bootstrap,
    nll_score,
    paired_ci,
)
from name_that_llm.modeling.honest_readers import V18
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.modeling.tier_a_v25_eval import (
    CONCENTRATIONS,
    _apply_glm_delta,
    _build_v25_components,
    _draw_prior_shift_indices,
    _fit_glm_oof,
    _min_class_recall,
    _nll_paired_ci,
    _v25_pre_glm_and_post,
    apply_atlas_update,
)

app = typer.Typer()

QWEN8B_DIR = INTERIM_DATA_DIR / "atlas_qwen8b_gence_out" / "atlas_qwen8b_gence_5fold"
QWEN8B_OOF = QWEN8B_DIR / "oof_atlas_scores.parquet"
QWEN8B_META = QWEN8B_DIR / "meta.json"
OUT_PATH = REPORTS_DIR / "v27_qwen8b_gence_eval.json"

GPT_CORE4 = ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra")
GEMINI_4WAY = (
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
)
CLAUDE_5WAY = (
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
)


def _load_centered_ll(df: pd.DataFrame, prefix: str, labels: list[str]) -> np.ndarray:
    arr = df[[f"{prefix}__{c}" for c in labels]].to_numpy(dtype=np.float64)
    assert np.isfinite(arr).all(), f"Non-finite values in {prefix}"
    return arr - arr.mean(axis=1, keepdims=True)


def _clique_metrics(ll: np.ndarray, y: np.ndarray, labels: list[str]) -> dict:
    lab2idx = {c: i for i, c in enumerate(labels)}
    n_cls = len(labels)
    pred = ll.argmax(1)
    out = {
        "ba": round(float(balanced_accuracy(y, pred, n_cls)), 4),
        "nll": round(float(nll_score(log_softmax(ll), y)), 4),
    }
    k_idx = lab2idx["kimi-k3"]
    k_m = y == k_idx
    out["kimi_recall"] = round(float((pred[k_m] == k_idx).mean()), 4)
    for name, members in (
        ("gpt_core4", GPT_CORE4),
        ("gemini_4way", GEMINI_4WAY),
        ("claude_5way", CLAUDE_5WAY),
    ):
        cols = [lab2idx[m] for m in members]
        mask = np.isin(y, cols)
        sub_pred = np.array([cols[j] for j in ll[mask][:, cols].argmax(1)], dtype=np.int64)
        out[name] = round(float((sub_pred == y[mask]).mean()), 4)
    return out


def _apply_dual_atlas(
    base_lp: np.ndarray,
    c4: np.ndarray,
    c8: np.ndarray,
    a4: float,
    a8: float,
    w4: float,
    w8: float,
    w_diff: float,
    topk: int,
    thr: float,
) -> np.ndarray:
    """Apply dual ATLAS candidate-set updates with optional Smart Bayes difference term."""
    out = base_lp.copy()
    unc = np.exp(base_lp).max(axis=1)
    sel = np.flatnonzero(unc <= thr)
    if len(sel) == 0:
        return out
    sub_b = base_lp[sel]
    top_idx = np.argsort(-sub_b, axis=1, kind="stable")[:, :topk]
    rows = np.arange(len(sel))[:, None]
    s4 = a4 * (c4[sel][rows, top_idx] - c4[sel][rows, top_idx].mean(axis=1, keepdims=True))
    s8 = a8 * (c8[sel][rows, top_idx] - c8[sel][rows, top_idx].mean(axis=1, keepdims=True))
    upd = w4 * s4 + w8 * s8 + w_diff * (s8 - s4)
    sub_out = sub_b.copy()
    sub_out[rows, top_idx] += upd
    out[sel] = log_softmax(sub_out)
    return out


def _fit_single_nested(
    base_lp: np.ndarray,
    cen: np.ndarray,
    d_glm: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    topk: int,
    budget: float,
) -> tuple[np.ndarray, list[dict]]:
    unc_ref = np.exp(base_lp).max(axis=1)
    post = np.zeros_like(base_lp)
    fps = []
    for f in range(5):
        tr, va = fold != f, fold == f
        tr_r, va_r = np.flatnonzero(tr), np.flatnonzero(va)
        a = fit_temperature(cen[tr_r], y[tr_r], lo=0.01, hi=200.0)
        thr = float(np.quantile(unc_ref[tr_r], budget))

        def _pr(rows: np.ndarray, wv: float, _a=a, _t=thr) -> np.ndarray:
            lp_p = apply_atlas_update(base_lp[rows], cen[rows], _a, wv, topk, budget, _t)
            return _apply_glm_delta(lp_p, d_glm[rows], _glm_top_mask(lp_p, labels, 0.30))

        res = minimize(
            lambda w, _tr=tr_r, _fn=_pr: nll_score(_fn(_tr, float(w[0])), y[_tr]),
            np.array([0.25]),
            method="L-BFGS-B",
            bounds=[(0.0, 1.5)],
        )
        wo = float(res.x[0])
        post[va_r] = _pr(va_r, wo)
        fps.append({"alpha": round(a, 6), "w": round(wo, 6), "thr": round(thr, 6)})
    return post, fps


def _fit_dual_nested(
    base_lp: np.ndarray,
    c4: np.ndarray,
    c8: np.ndarray,
    d_glm: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    topk: int,
    budget: float,
    use_diff: bool,
    l2_diff: float = 0.05,
) -> tuple[np.ndarray, list[dict]]:
    unc_ref = np.exp(base_lp).max(axis=1)
    post = np.zeros_like(base_lp)
    fps = []
    for f in range(5):
        tr, va = fold != f, fold == f
        tr_r, va_r = np.flatnonzero(tr), np.flatnonzero(va)
        a4 = fit_temperature(c4[tr_r], y[tr_r], lo=0.01, hi=200.0)
        a8 = fit_temperature(c8[tr_r], y[tr_r], lo=0.01, hi=200.0)
        thr = float(np.quantile(unc_ref[tr_r], budget))

        def _pr(rows: np.ndarray, params: np.ndarray, _a4=a4, _a8=a8, _t=thr) -> np.ndarray:
            w4 = float(params[0])
            w8 = float(params[1])
            wd = float(params[2]) if use_diff else 0.0
            lp_p = _apply_dual_atlas(
                base_lp[rows], c4[rows], c8[rows], _a4, _a8, w4, w8, wd, topk, _t
            )
            return _apply_glm_delta(lp_p, d_glm[rows], _glm_top_mask(lp_p, labels, 0.30))

        def _obj(params: np.ndarray, _tr=tr_r, _fn=_pr) -> float:
            loss = nll_score(_fn(_tr, params), y[_tr])
            if use_diff:
                loss += l2_diff * float(params[2] ** 2)
            return loss

        x0 = np.array([0.15, 0.20, 0.0]) if use_diff else np.array([0.15, 0.20])
        bounds = [(0.0, 1.5), (0.0, 1.5), (-0.5, 0.5)] if use_diff else [(0.0, 1.5), (0.0, 1.5)]
        res = minimize(_obj, x0, method="L-BFGS-B", bounds=bounds)
        p_opt = res.x
        post[va_r] = _pr(va_r, p_opt)
        fps.append(
            {
                "a4": round(a4, 6),
                "a8": round(a8, 6),
                "w4": round(float(p_opt[0]), 6),
                "w8": round(float(p_opt[1]), 6),
                "w_diff": round(float(p_opt[2]), 6) if use_diff else 0.0,
                "thr": round(thr, 6),
            }
        )
    return post, fps


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    t0 = time.time()

    def _log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    meta8 = json.loads(QWEN8B_META.read_text())
    assert meta8["completed_folds"] == [0, 1, 2, 3, 4], meta8["completed_folds"]
    eval_s_list = [float(meta8["folds"][str(k)]["eval_s"]) for k in range(5)]
    mean_eval_s = float(np.mean(eval_s_list))
    # 540 val rows x 18 classes = 9720 passes (n_val=539 for fold 4 -> mean 9716.4)
    mean_passes_val = float(np.mean([meta8["folds"][str(k)]["n_val"] * 18 for k in range(5)]))
    sec_per_pass_8b = mean_eval_s / mean_passes_val
    _log(f"Loaded Qwen3-8B meta: mean_eval_s={mean_eval_s:.1f}s, s/pass={sec_per_pass_8b:.4f}")

    comp = _build_v25_components()
    v = comp["v"]
    labels = comp["labels"]
    n, n_cls = comp["n"], comp["n_cls"]
    c4 = comp["cen_at"]

    df8 = pd.read_parquet(QWEN8B_OOF)
    df8["id"] = df8["id"].astype(str)
    id_order = {str(tid): i for i, tid in enumerate(v.ids)}
    assert len(df8) == 2699 == n, len(df8)
    assert set(df8["id"]) == set(id_order), "Qwen8B IDs mismatch v.ids"
    df8["_ord"] = df8["id"].map(id_order)
    df8 = df8.sort_values("_ord", kind="stable").drop(columns=["_ord"]).reset_index(drop=True)
    assert np.array_equal(df8["fold"].to_numpy(dtype=np.int64), v.fold), "Qwen8B fold mismatch"

    c8_variants = {
        p: _load_centered_ll(df8, p, labels) for p in ("clipped_ll", "mean_ll", "sum_ll")
    }

    # ── Standalone diagnostics & complementarity vs ATLAS-4B ──
    standalone = {"atlas_4b_clipped_ll": _clique_metrics(c4, v.y, labels)}
    for p, arr in c8_variants.items():
        cm = _clique_metrics(arr, v.y, labels)
        err4 = c4.argmax(1) != v.y
        err8 = arr.argmax(1) != v.y
        cm["same_top_vs_4b"] = round(float((c4.argmax(1) == arr.argmax(1)).mean()), 4)
        cm["err_corr_vs_4b"] = round(
            float(np.corrcoef(err4.astype(float), err8.astype(float))[0, 1]), 4
        )
        cm["oracle_4b_or_8b"] = round(
            float(
                np.mean(
                    [
                        ((c4[v.y == c].argmax(1) == c) | (arr[v.y == c].argmax(1) == c)).mean()
                        for c in range(n_cls)
                    ]
                )
            ),
            4,
        )
        standalone[f"qwen8b_{p}"] = cm
        _log(
            f"Solo qwen8b_{p}: ba={cm['ba']:.4f}, nll={cm['nll']:.4f}, kimi={cm['kimi_recall']:.4f}, "
            f"gpt4={cm['gpt_core4']:.4f}, gem4={cm['gemini_4way']:.4f}, cl5={cm['claude_5way']:.4f}, "
            f"corr4b={cm['err_corr_vs_4b']:.3f}"
        )
    _log(f"Solo atlas_4b_clipped_ll: {standalone['atlas_4b_clipped_ll']}")

    # ── Exact V25 baseline (0.712 LB) ──
    d_glm_ref, d_glm_drift, _ = _fit_glm_oof(
        comp["x_pb"], comp["x_drift"], comp["col_names"], v.y, v.fold, labels
    )
    _, _, v25_tf, fp_tf = _v25_pre_glm_and_post(
        comp["v24_tfidf"], c4, d_glm_ref, v.y, v.fold, labels
    )
    _, _, v25_p, fp_p = _v25_pre_glm_and_post(
        comp["v24_plain"], c4, d_glm_ref, v.y, v.fold, labels
    )

    # Cache exact dynamic 115-col drifted STRESS_STRUCTURES[:3] draws (default_rng(7))
    rng_s = np.random.default_rng(7)
    stress_cache = {}
    for st in STRESS_STRUCTURES[:3]:
        items = []
        for di in range(stress_draws):
            idx_s, grp_s = st.draw(v.y, v.prompt, v.text, n_cls, rng_s)
            q8_s = log_softmax(
                calibrate_native_rows(v.native["q8"], idx_s, grp_s, st.native_cent) / V18["q8"][1]
            )
            wm_s = log_softmax(
                calibrate_native_rows(v.native["wemm4"], idx_s, grp_s, st.native_cent)
                / V18["wemm4"][1]
            )
            lp_map_s = {
                "svm": comp["lp_base_p"]["svm"][idx_s],
                "mbert": comp["lp_base_p"]["mbert"][idx_s],
                "q14": comp["lp_base_p"]["q14"][idx_s],
                "gemma4": comp["lp_base_p"]["gemma4"][idx_s],
                "q8": q8_s,
                "wemm4": wm_s,
            }
            base_s = log_softmax(sum(comp["base_weights"][m] * lp_map_s[m] for m in lp_map_s))
            items.append((idx_s, base_s, di % 3))
        stress_cache[st.name] = items

    rng_p = np.random.default_rng(2026)
    prior_draws = {
        ("uniform" if c is None else f"conc_{c:g}"): [
            _draw_prior_shift_indices(v.y, n_cls, c, 2000, rng_p) for _ in range(100)
        ]
        for c in CONCENTRATIONS
    }
    boot = make_prompt_bootstrap(v.prompt, draws, np.random.default_rng(0))

    def _eval_stress(apply_pre_fn) -> dict:
        out = {}
        for st in STRESS_STRUCTURES[:3]:
            bas, nlls = [], []
            for idx_s, base_s, di3 in stress_cache[st.name]:
                lp_pre_s = apply_pre_fn(st.native_cent, idx_s, base_s)
                gmask_s = _glm_top_mask(lp_pre_s, labels, 0.30)
                ps = _apply_glm_delta(lp_pre_s, d_glm_drift[di3][idx_s], gmask_s)
                bas.append(balanced_accuracy(v.y[idx_s], ps.argmax(1), n_cls))
                nlls.append(nll_score(ps, v.y[idx_s]))
            out[st.name] = {
                "mean_ba": round(float(np.mean(bas)), 4),
                "mean_nll": round(float(np.mean(nlls)), 4),
            }
        out["mean_drifted_ba"] = round(
            float(np.mean([out[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
        )
        out["mean_drifted_nll"] = round(
            float(np.mean([out[s.name]["mean_nll"] for s in STRESS_STRUCTURES[:3]])), 4
        )
        return out

    def _eval_prior(lp_eval: np.ndarray) -> dict:
        res = {}
        for pname, dlist in prior_draws.items():
            bas, mrs = [], []
            for idx_d in dlist:
                yd = v.y[idx_d]
                pd_ = lp_eval[idx_d].argmax(1)
                bas.append(balanced_accuracy(yd, pd_, n_cls))
                mrs.append(_min_class_recall(yd, pd_, n_cls))
            res[pname] = {
                "ba": round(float(np.mean(bas)), 4),
                "min_rec": round(float(np.mean(mrs)), 4),
            }
        return res

    def _summarize(
        tag: str, lp_tf: np.ndarray, lp_p: np.ndarray, stress_d: dict, extra: dict | None = None
    ) -> dict:
        r = {
            "tag": tag,
            "tfidf_ba": round(float(balanced_accuracy(v.y, lp_tf.argmax(1), n_cls)), 4),
            "tfidf_ba_ci": paired_ci(v.y, lp_tf.argmax(1), v25_tf.argmax(1), n_cls, boot),
            "tfidf_nll": round(float(nll_score(lp_tf, v.y)), 4),
            "tfidf_nll_ci": _nll_paired_ci(lp_tf, v25_tf, v.y, boot),
            "plain_ba": round(float(balanced_accuracy(v.y, lp_p.argmax(1), n_cls)), 4),
            "plain_ba_ci": paired_ci(v.y, lp_p.argmax(1), v25_p.argmax(1), n_cls, boot),
            "plain_nll": round(float(nll_score(lp_p, v.y)), 4),
            "stress": stress_d,
            "prior_shift": _eval_prior(lp_tf),
        }
        if extra:
            r.update(extra)
        return r

    def _make_single_pre_fn(
        cen: np.ndarray, f_tf: list[dict], f_p: list[dict], topk: int, budget: float
    ):
        def _fn(is_tf: bool, idx_s: np.ndarray, base_s: np.ndarray) -> np.ndarray:
            fps = f_tf if is_tf else f_p
            f_s = v.fold[idx_s]
            out = base_s.copy()
            for f in range(5):
                fm = f_s == f
                if fm.any():
                    out[fm] = apply_atlas_update(
                        base_s[fm],
                        cen[idx_s[fm]],
                        float(fps[f]["alpha"]),
                        float(fps[f]["w"]),
                        topk,
                        budget,
                        float(fps[f]["thr"]),
                    )
            return out

        return _fn

    def _make_dual_pre_fn(
        c8: np.ndarray, f_tf: list[dict], f_p: list[dict], topk: int, budget: float
    ):
        def _fn(is_tf: bool, idx_s: np.ndarray, base_s: np.ndarray) -> np.ndarray:
            fps = f_tf if is_tf else f_p
            f_s = v.fold[idx_s]
            out = base_s.copy()
            for f in range(5):
                fm = f_s == f
                if fm.any():
                    fp = fps[f]
                    out[fm] = _apply_dual_atlas(
                        base_s[fm],
                        c4[idx_s[fm]],
                        c8[idx_s[fm]],
                        float(fp["a4"]),
                        float(fp["a8"]),
                        float(fp["w4"]),
                        float(fp["w8"]),
                        float(fp["w_diff"]),
                        topk,
                        float(fp["thr"]),
                    )
            return out

        return _fn

    v25_stress = _eval_stress(_make_single_pre_fn(c4, fp_tf, fp_p, 4, 0.40))
    v25_summary = _summarize("v25_baseline", v25_tf, v25_p, v25_stress, {"fold_params_tf": fp_tf})
    _log(
        f"V25 parity: tfidf={v25_summary['tfidf_ba']:.4f} (nll={v25_summary['tfidf_nll']:.4f}), "
        f"plain={v25_summary['plain_ba']:.4f} (nll={v25_summary['plain_nll']:.4f}), "
        f"drifted={v25_stress['mean_drifted_ba']:.4f} (nll={v25_stress['mean_drifted_nll']:.4f})"
    )

    # ── Swap vs ATLAS-4B sweeps ──
    swaps = {}
    best_obj = None
    best_post_pair = None
    best_stress_fn = None
    for variant in ("clipped_ll", "mean_ll"):
        c8 = c8_variants[variant]
        for topk, budget in ((4, 0.40), (4, 0.30), (4, 0.50), (3, 0.40), (3, 0.30)):
            tag = f"swap_8b_{variant}_k{topk}_b{round(budget * 100)}"
            ptf, ftf = _fit_single_nested(
                comp["v24_tfidf"], c8, d_glm_ref, v.y, v.fold, labels, topk, budget
            )
            pp, fp = _fit_single_nested(
                comp["v24_plain"], c8, d_glm_ref, v.y, v.fold, labels, topk, budget
            )
            pfn = _make_single_pre_fn(c8, ftf, fp, topk, budget)
            sd = _eval_stress(pfn)
            t4_min = round(4000.0 * topk * budget * 5.0 * sec_per_pass_8b / 60.0, 1)
            summ = _summarize(
                tag, ptf, pp, sd, {"fold_params_tf": ftf, "proj_8b_only_min_4k": t4_min}
            )
            swaps[tag] = summ
            _log(
                f"{tag}: tfidf={summ['tfidf_ba']:.4f} (d={summ['tfidf_ba_ci']['delta']:+.4f}, win={summ['tfidf_ba_ci']['win_rate']:.3f}), "
                f"nll={summ['tfidf_nll']:.4f}, plain={summ['plain_ba']:.4f}, drifted={sd['mean_drifted_ba']:.4f}, 8b_min={t4_min}"
            )
            key = (sd["mean_drifted_ba"], summ["tfidf_ba"], -summ["tfidf_nll"])
            if best_obj is None or key > best_obj:
                best_obj = key
                best_post_pair = (tag, ptf, pp)
                best_stress_fn = pfn

    # ── Dual ATLAS-4B + Qwen3-8B GenCE ──
    duals = {}
    for variant in ("clipped_ll", "mean_ll"):
        c8 = c8_variants[variant]
        for topk, budget in ((4, 0.40), (4, 0.30), (3, 0.40)):
            for use_diff in (False, True):
                mode = "smartdiff" if use_diff else "indep"
                tag = f"dual_{mode}_{variant}_k{topk}_b{round(budget * 100)}"
                ptf, ftf = _fit_dual_nested(
                    comp["v24_tfidf"],
                    c4,
                    c8,
                    d_glm_ref,
                    v.y,
                    v.fold,
                    labels,
                    topk,
                    budget,
                    use_diff,
                )
                pp, fp = _fit_dual_nested(
                    comp["v24_plain"],
                    c4,
                    c8,
                    d_glm_ref,
                    v.y,
                    v.fold,
                    labels,
                    topk,
                    budget,
                    use_diff,
                )
                pfn = _make_dual_pre_fn(c8, ftf, fp, topk, budget)
                sd = _eval_stress(pfn)
                # ATLAS-4B ~21m at k4_b40, scales linearly with topk*budget
                t4b_min = round(21.0 * (topk * budget) / 1.60, 1)
                t8b_min = round(4000.0 * topk * budget * 5.0 * sec_per_pass_8b / 60.0, 1)
                summ = _summarize(
                    tag,
                    ptf,
                    pp,
                    sd,
                    {
                        "fold_params_tf": ftf,
                        "proj_4b_min_4k": t4b_min,
                        "proj_8b_min_4k": t8b_min,
                        "proj_both_min_4k": round(t4b_min + t8b_min, 1),
                    },
                )
                duals[tag] = summ
                _log(
                    f"{tag}: tfidf={summ['tfidf_ba']:.4f} (d={summ['tfidf_ba_ci']['delta']:+.4f}, win={summ['tfidf_ba_ci']['win_rate']:.3f}), "
                    f"nll={summ['tfidf_nll']:.4f}, plain={summ['plain_ba']:.4f}, drifted={sd['mean_drifted_ba']:.4f}, "
                    f"both_min={summ['proj_both_min_4k']}"
                )
                key = (sd["mean_drifted_ba"], summ["tfidf_ba"], -summ["tfidf_nll"])
                if best_obj is None or key > best_obj:
                    best_obj = key
                    best_post_pair = (tag, ptf, pp)
                    best_stress_fn = pfn

    # ── Best Rank 2 + DistPFN-T (lam=0.50, kl=0) ──
    b_tag, b_tf, b_p = best_post_pair
    flr_tf = [
        np.log(np.clip(np.exp(b_tf[v.fold != f]).mean(axis=0), 1e-9, 1.0) * n_cls)
        for f in range(5)
    ]
    flr_p = [
        np.log(np.clip(np.exp(b_p[v.fold != f]).mean(axis=0), 1e-9, 1.0) * n_cls) for f in range(5)
    ]
    mlr_tf, mlr_p = np.mean(flr_tf, axis=0), np.mean(flr_p, axis=0)
    d_tf, d_p = np.zeros_like(b_tf), np.zeros_like(b_p)
    for f in range(5):
        va = v.fold == f
        d_tf[va] = log_softmax(b_tf[va] - 0.50 * flr_tf[f][None, :])
        d_p[va] = log_softmax(b_p[va] - 0.50 * flr_p[f][None, :])
    d_stress_out = {}
    for st in STRESS_STRUCTURES[:3]:
        lr = mlr_tf if st.native_cent else mlr_p
        bas, nlls = [], []
        for idx_s, base_s, di3 in stress_cache[st.name]:
            lp_pre_s = best_stress_fn(st.native_cent, idx_s, base_s)
            gmask_s = _glm_top_mask(lp_pre_s, labels, 0.30)
            ps = _apply_glm_delta(lp_pre_s, d_glm_drift[di3][idx_s], gmask_s)
            ps = log_softmax(ps - 0.50 * lr[None, :])
            bas.append(balanced_accuracy(v.y[idx_s], ps.argmax(1), n_cls))
            nlls.append(nll_score(ps, v.y[idx_s]))
        d_stress_out[st.name] = {
            "mean_ba": round(float(np.mean(bas)), 4),
            "mean_nll": round(float(np.mean(nlls)), 4),
        }
    d_stress_out["mean_drifted_ba"] = round(
        float(np.mean([d_stress_out[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
    )
    d_stress_out["mean_drifted_nll"] = round(
        float(np.mean([d_stress_out[s.name]["mean_nll"] for s in STRESS_STRUCTURES[:3]])), 4
    )
    best_distpfn = _summarize(f"{b_tag}_distpfn_lam050", d_tf, d_p, d_stress_out)
    _log(
        f"{best_distpfn['tag']}: tfidf={best_distpfn['tfidf_ba']:.4f} (nll={best_distpfn['tfidf_nll']:.4f}), "
        f"plain={best_distpfn['plain_ba']:.4f}, drifted={d_stress_out['mean_drifted_ba']:.4f}, "
        f"conc_1_mr={best_distpfn['prior_shift']['conc_1']['min_rec']:.4f}"
    )

    payload = {
        "timing": {
            "eval_s_per_fold": eval_s_list,
            "mean_eval_s": round(mean_eval_s, 2),
            "sec_per_class_passage_pass_8b": round(sec_per_pass_8b, 5),
            "glm_reserve_note": "DEADLINE_S=510m; V24 base+experts+GLM ~215m (4k rows) -> ~295m headroom? verify vs live V25 timing",
        },
        "standalone": standalone,
        "v25_baseline": v25_summary,
        "swaps": swaps,
        "duals": duals,
        "best_tag": b_tag,
        "best_plus_distpfn_lam050": best_distpfn,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    _log(f"Wrote {OUT_PATH}; best_tag={b_tag}")


if __name__ == "__main__":
    app()
