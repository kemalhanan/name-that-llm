"""Combined Tier A nested-CV ablation + exact dynamic 115-col drifted testlike check.

Evaluates the incremental and combined stack of Tier A zero-GPU upgrades on top of V25:
  1. v25_ref: top4_budget40, static V24 weights, GLM (hybrid_rbf_svc, cap=2.0, w3=1.25)
  2. + A3b (Selection-Safe Conformal top-k budget_4800, ~32.3 min T4)
  3. + A3a (Anchored Bayesian hierarchical stacker sigma=0.05)
  4. + A3b + A3a
  5. + A3b + A3a + A2 (UOT tau=0.50, strength=0.05)
  6. + A3b + A3a + A2 (UOT tau=0.50, strength=0.10)
  7. + A3b + A3a + A2 (UOT tau=0.50, strength=0.10) + A1 (GLM cap=1.5, w3=1.0)

    uv run python -m name_that_llm.modeling.tier_a_combined_eval
"""

import json
import time

from loguru import logger
import numpy as np
from scipy.optimize import minimize
import typer

from name_that_llm.config import REPORTS_DIR
from name_that_llm.modeling.ambiguity_audit import V18_GLM_W3, _apply_glm_delta, _glm_top_mask
from name_that_llm.modeling.atlas_blend import apply_atlas_update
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
    _adaptive_ks,
    _apply_adaptive_atlas,
    _build_v25_components,
    _draw_prior_shift_indices,
    _fit_glm_oof,
    _min_class_recall,
    _nll_paired_ci,
    uot_uniform,
)

app = typer.Typer()


def _fit_atlas_nested(
    base_lp: np.ndarray,
    cen_at: np.ndarray,
    d_glm: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    *,
    adaptive_budget: float | None,
):
    """Fit ATLAS gate + weight per fold cleanly, returning deltas and mean fold params."""
    n = len(y)
    delta_at = np.zeros_like(base_lp)
    pre_lp = np.zeros_like(base_lp)
    post_lp = np.zeros_like(base_lp)
    params = []

    for f in range(5):
        tr, va = fold != f, fold == f
        tr_rows, va_rows = np.flatnonzero(tr), np.flatnonzero(va)
        a = fit_temperature(cen_at[tr_rows], y[tr_rows], lo=0.01, hi=200.0)
        top1_tr = np.exp(base_lp[tr_rows]).max(axis=1)

        if adaptive_budget is None:
            thr = float(np.quantile(top1_tr, 0.40))

            def _pred_fixed(w_val: float, _tr=tr_rows, _a=a, _thr=thr) -> np.ndarray:
                lp_p = apply_atlas_update(base_lp[_tr], cen_at[_tr], _a, w_val, 4, 0.40, _thr)
                return _apply_glm_delta(lp_p, d_glm[_tr], _glm_top_mask(lp_p, labels, 0.30))

            res = minimize(
                lambda w, _fn=_pred_fixed, _tr=tr_rows: nll_score(_fn(float(w[0])), y[_tr]),
                np.array([0.20]),
                method="L-BFGS-B",
                bounds=[(0.0, 1.5)],
            )
            w_opt = float(res.x[0])
            lp_va_pre = apply_atlas_update(
                base_lp[va_rows], cen_at[va_rows], a, w_opt, 4, 0.40, thr
            )
            params.append({"alpha": a, "w": w_opt, "thr": thr})
        else:
            best = None
            for easy_q in (0.35, 0.45, 0.55, 0.65, 0.72):
                thr_easy = float(np.quantile(top1_tr, easy_q))
                lo_q, hi_q = 0.50, 0.995
                for _ in range(18):
                    mid = 0.5 * (lo_q + hi_q)
                    if (
                        float(_adaptive_ks(base_lp[tr_rows], thr_easy, mid).mean())
                        > adaptive_budget
                    ):
                        hi_q = mid
                    else:
                        lo_q = mid
                q_aps = lo_q
                ks_tr = _adaptive_ks(base_lp[tr_rows], thr_easy, q_aps)

                def _pred_ad(w_val: float, _tr=tr_rows, _a=a, _ks=ks_tr) -> np.ndarray:
                    lp_p = _apply_adaptive_atlas(base_lp[_tr], cen_at[_tr], _a, w_val, _ks)
                    return _apply_glm_delta(lp_p, d_glm[_tr], _glm_top_mask(lp_p, labels, 0.30))

                res = minimize(
                    lambda w, _fn=_pred_ad, _tr=tr_rows: nll_score(_fn(float(w[0])), y[_tr]),
                    np.array([0.22]),
                    method="L-BFGS-B",
                    bounds=[(0.0, 1.5)],
                )
                cand = (float(res.fun), thr_easy, q_aps, float(res.x[0]))
                if best is None or cand[0] < best[0]:
                    best = cand
            _, thr_easy, q_aps, w_opt = best
            ks_va = _adaptive_ks(base_lp[va_rows], thr_easy, q_aps)
            lp_va_pre = _apply_adaptive_atlas(base_lp[va_rows], cen_at[va_rows], a, w_opt, ks_va)
            params.append({"alpha": a, "w": w_opt, "thr_easy": thr_easy, "q_aps": q_aps})

        delta_at[va_rows] = lp_va_pre - base_lp[va_rows]
        pre_lp[va_rows] = lp_va_pre
        post_lp[va_rows] = _apply_glm_delta(
            lp_va_pre, d_glm[va_rows], _glm_top_mask(lp_va_pre, labels, 0.30)
        )

    assert len(params) == 5 and n == len(y)
    mean_params = {k: float(np.mean([p[k] for p in params])) for k in params[0]}
    return delta_at, pre_lp, post_lp, mean_params


def _fit_stacker_nested(
    lp_map: dict,
    base_weights: dict[str, float],
    at_delta: np.ndarray,
    d_glm: np.ndarray,
    words: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    sigma: float = 0.05,
):
    names = list(base_weights.keys())
    w_prior = np.array([base_weights[m] for m in names], dtype=np.float64)
    lp_stack = np.stack([lp_map[m] for m in names], axis=0)  # (6, N, 18)
    base_lp = log_softmax(np.tensordot(w_prior, lp_stack, axes=(0, 0)))
    pre_lp = log_softmax(base_lp + at_delta)
    mask_glm = _glm_top_mask(pre_lp, labels, 0.30)
    glm_eff = np.where(mask_glm[:, None], d_glm, 0.0)

    p_base = np.exp(base_lp)
    ent_raw = -(p_base * base_lp).sum(axis=1)
    top2 = -np.partition(-p_base, 1, axis=1)[:, :2]
    margin_raw = top2[:, 0] - top2[:, 1]
    feats_raw = np.column_stack([np.log(words), ent_raw, margin_raw])

    n_terms = len(names) + 2
    nested = np.zeros_like(base_lp)
    betas, los, his, mus, sds = [], [], [], [], []
    for f in range(5):
        tr, va = fold != f, fold == f
        tr_rows, va_rows = np.flatnonzero(tr), np.flatnonzero(va)
        lo = np.quantile(feats_raw[tr_rows], 0.01, axis=0)
        hi = np.quantile(feats_raw[tr_rows], 0.99, axis=0)
        f_tr = np.clip(feats_raw[tr_rows], lo, hi)
        mu, sd = f_tr.mean(axis=0), np.clip(f_tr.std(axis=0), 1e-6, None)
        z_all = (np.clip(feats_raw, lo, hi) - mu) / sd

        def _predict(rows: np.ndarray, b_flat: np.ndarray, _z=z_all) -> np.ndarray:
            b = b_flat.reshape(n_terms, 4)
            x4 = np.column_stack([np.ones(len(rows)), _z[rows]])
            scales = np.exp(np.clip(x4 @ b.T, -2.0, 2.0))
            s_base = scales[:, :6] * w_prior[None, :]
            out = (s_base.T[:, :, None] * lp_stack[:, rows, :]).sum(axis=0)
            out = out + scales[:, 6:7] * at_delta[rows]
            out = out + scales[:, 7:8] * glm_eff[rows]
            return log_softmax(out)

        reg = 0.5 / ((sigma**2) * len(tr_rows))
        res = minimize(
            lambda bf, _tr=tr_rows, _reg=reg, _pr=_predict: (
                nll_score(_pr(_tr, bf), y[_tr]) + _reg * float(np.sum(bf * bf))
            ),
            np.zeros(n_terms * 4, dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(-1.5, 1.5)] * (n_terms * 4),
        )
        nested[va_rows] = _predict(va_rows, res.x)
        betas.append(res.x)
        los.append(lo)
        his.append(hi)
        mus.append(mu)
        sds.append(sd)

    mean_stacker = {
        "w_prior": w_prior,
        "names": names,
        "b": np.mean(betas, axis=0).reshape(n_terms, 4),
        "lo": np.mean(los, axis=0),
        "hi": np.mean(his, axis=0),
        "mu": np.mean(mus, axis=0),
        "sd": np.mean(sds, axis=0),
    }
    return nested, mean_stacker


def _apply_dynamic_config(
    lp_base_s: np.ndarray,
    lp_map_s: dict[str, np.ndarray],
    cen_s: np.ndarray,
    d_s: np.ndarray,
    words_s: np.ndarray,
    labels: list[str],
    *,
    atlas_params: dict,
    adaptive: bool,
    stacker: dict | None,
    uot: tuple[float, float] | None,
) -> np.ndarray:
    """Apply full V25 / Tier A inference pipeline identically on a dynamic stress draw."""
    if adaptive:
        ks = _adaptive_ks(lp_base_s, atlas_params["thr_easy"], atlas_params["q_aps"])
        pre = _apply_adaptive_atlas(lp_base_s, cen_s, atlas_params["alpha"], atlas_params["w"], ks)
    else:
        pre = apply_atlas_update(
            lp_base_s,
            cen_s,
            atlas_params["alpha"],
            atlas_params["w"],
            4,
            0.40,
            atlas_params["thr"],
        )
    at_delta = pre - lp_base_s
    mask_glm = _glm_top_mask(pre, labels, 0.30)
    glm_eff = np.where(mask_glm[:, None], d_s, 0.0)

    if stacker is None:
        post = _apply_glm_delta(pre, d_s, mask_glm)
    else:
        p_b = np.exp(lp_base_s)
        ent = -(p_b * lp_base_s).sum(axis=1)
        top2 = -np.partition(-p_b, 1, axis=1)[:, :2]
        feats = np.column_stack([np.log(words_s), ent, top2[:, 0] - top2[:, 1]])
        z = (np.clip(feats, stacker["lo"], stacker["hi"]) - stacker["mu"]) / stacker["sd"]
        x4 = np.column_stack([np.ones(len(words_s)), z])
        scales = np.exp(np.clip(x4 @ stacker["b"].T, -2.0, 2.0))
        s_base = scales[:, :6] * stacker["w_prior"][None, :]
        lp_stack = np.stack([lp_map_s[m] for m in stacker["names"]], axis=0)
        out = (s_base.T[:, :, None] * lp_stack).sum(axis=0)
        out = out + scales[:, 6:7] * at_delta + scales[:, 7:8] * glm_eff
        post = log_softmax(out)

    if uot is not None:
        tau, strg = uot
        post = np.log(np.clip(uot_uniform(np.exp(post), tau_ratio=tau, strength=strg), 1e-12, 1.0))
    return post


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    t0 = time.time()
    comp = _build_v25_components()
    v = comp["v"]
    labels = comp["labels"]
    n_cls = comp["n_cls"]
    words = comp["words"]
    short60 = words < 60
    boot = make_prompt_bootstrap(v.prompt, draws)

    d_glm_ref, d_drift_ref, _ = _fit_glm_oof(
        comp["x_pb"],
        comp["x_drift"],
        comp["col_names"],
        v.y,
        v.fold,
        labels,
        mode="hybrid_rbf_svc",
        llr_cap=2.0,
        w3=V18_GLM_W3,
    )
    d_glm_a1, d_drift_a1, _ = _fit_glm_oof(
        comp["x_pb"],
        comp["x_drift"],
        comp["col_names"],
        v.y,
        v.fold,
        labels,
        mode="hybrid_rbf_svc",
        llr_cap=1.5,
        w3=1.0,
    )

    # Pre-build exact dynamic StressStructure draws matching atlas_blend.py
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
            base_s = log_softmax(
                sum(comp["base_weights"][m] * lp_map_s[m] for m in comp["base_weights"])
            )
            items.append((idx_s, lp_map_s, base_s, comp["cen_at"][idx_s], words[idx_s], di % 3))
        stress_cache[st.name] = items

    # Fit nested TF-IDF & Plain variants for all 4 base combinations
    fit_specs = {
        ("fixed", "ref"): (None, d_glm_ref, d_drift_ref),
        ("ad4800", "ref"): (1.20, d_glm_ref, d_drift_ref),
        ("ad4800", "a1"): (1.20, d_glm_a1, d_drift_a1),
    }
    fitted = {}
    for key, (budget, d_g, d_dr) in fit_specs.items():
        at_d_tf, _, post_tf, ap_tf = _fit_atlas_nested(
            comp["v24_tfidf"], comp["cen_at"], d_g, v.y, v.fold, labels, adaptive_budget=budget
        )
        at_d_p, _, post_p, ap_p = _fit_atlas_nested(
            comp["v24_plain"], comp["cen_at"], d_g, v.y, v.fold, labels, adaptive_budget=budget
        )
        st_tf, ms_tf = _fit_stacker_nested(
            comp["lp_base_tf"],
            comp["base_weights"],
            at_d_tf,
            d_g,
            words,
            v.y,
            v.fold,
            labels,
            0.05,
        )
        st_p, ms_p = _fit_stacker_nested(
            comp["lp_base_p"], comp["base_weights"], at_d_p, d_g, words, v.y, v.fold, labels, 0.05
        )
        fitted[key] = {
            "d_drift": d_dr,
            "post_tf": post_tf,
            "post_p": post_p,
            "ap_tf": ap_tf,
            "ap_p": ap_p,
            "stack_tf": st_tf,
            "stack_p": st_p,
            "ms_tf": ms_tf,
            "ms_p": ms_p,
        }

    # Pre-draw prior-shift index sets
    rng_p = np.random.default_rng(2026)
    prior_draws = {
        ("uniform" if c is None else f"conc_{c:g}"): [
            _draw_prior_shift_indices(v.y, n_cls, c, 2000, rng_p) for _ in range(100)
        ]
        for c in CONCENTRATIONS
    }

    configs = [
        ("1_v25_ref", ("fixed", "ref"), False, None),
        ("2_v25_a3b_b4800", ("ad4800", "ref"), False, None),
        ("3_v25_a3a_s005", ("fixed", "ref"), True, None),
        ("4_v25_a3b_a3a", ("ad4800", "ref"), True, None),
        ("5_v25_a3b_a3a_uot005", ("ad4800", "ref"), True, (0.50, 0.05)),
        ("6_v25_a3b_a3a_uot010", ("ad4800", "ref"), True, (0.50, 0.10)),
        ("7_v25_a3b_a3a_uot010_a1", ("ad4800", "a1"), True, (0.50, 0.10)),
    ]
    ref_tf = fitted[("fixed", "ref")]["post_tf"]
    ref_p = fitted[("fixed", "ref")]["post_p"]

    results = {}
    for cname, fkey, use_stack, uot in configs:
        fd = fitted[fkey]
        adaptive = fkey[0] == "ad4800"
        lp_tf = fd["stack_tf"] if use_stack else fd["post_tf"]
        lp_p = fd["stack_p"] if use_stack else fd["post_p"]
        if uot is not None:
            tau, strg = uot
            lp_tf = np.log(np.clip(uot_uniform(np.exp(lp_tf), tau, strg), 1e-12, 1.0))
            lp_p = np.log(np.clip(uot_uniform(np.exp(lp_p), tau, strg), 1e-12, 1.0))

        # Dynamic stress structures
        stress_res = {}
        for st in STRESS_STRUCTURES[:3]:
            ap = fd["ap_tf"] if st.native_cent else fd["ap_p"]
            ms = (fd["ms_tf"] if st.native_cent else fd["ms_p"]) if use_stack else None
            bas, nlls = [], []
            for idx_s, lp_map_s, base_s, cen_s, w_s, di3 in stress_cache[st.name]:
                post_s = _apply_dynamic_config(
                    base_s,
                    lp_map_s,
                    cen_s,
                    fd["d_drift"][di3][idx_s],
                    w_s,
                    labels,
                    atlas_params=ap,
                    adaptive=adaptive,
                    stacker=ms,
                    uot=uot,
                )
                bas.append(balanced_accuracy(v.y[idx_s], post_s.argmax(1), n_cls))
                nlls.append(nll_score(post_s, v.y[idx_s]))
            stress_res[st.name] = {
                "mean_ba": round(float(np.mean(bas)), 4),
                "se_ba": round(float(np.std(bas, ddof=1) / np.sqrt(len(bas))), 4),
                "mean_nll": round(float(np.mean(nlls)), 4),
            }
        stress_res["mean_drifted_ba"] = round(
            float(np.mean([stress_res[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
        )

        # Prior shift check
        p25_tf_probs = np.exp(fd["stack_tf"] if use_stack else fd["post_tf"])
        prior_res = {}
        for pk, dlist in prior_draws.items():
            bas, mins = [], []
            for idx in dlist:
                q = p25_tf_probs[idx]
                if uot is not None:
                    q = uot_uniform(q, uot[0], uot[1])
                pr = q.argmax(1)
                bas.append(balanced_accuracy(v.y[idx], pr, n_cls))
                mins.append(_min_class_recall(v.y[idx], pr, n_cls))
            prior_res[pk] = {
                "ba": round(float(np.mean(bas)), 4),
                "min_rec": round(float(np.mean(mins)), 4),
            }

        pred_tf, pred_p = lp_tf.argmax(1), lp_p.argmax(1)
        results[cname] = {
            "tfidf_ba": round(balanced_accuracy(v.y, pred_tf, n_cls), 4),
            "tfidf_ba_ci": paired_ci(v.y, pred_tf, ref_tf.argmax(1), n_cls, boot),
            "tfidf_min_rec": round(_min_class_recall(v.y, pred_tf, n_cls), 4),
            "tfidf_nll": round(nll_score(lp_tf, v.y), 4),
            "tfidf_nll_ci": _nll_paired_ci(lp_tf, ref_tf, v.y, boot),
            "plain_ba": round(balanced_accuracy(v.y, pred_p, n_cls), 4),
            "plain_ba_ci": paired_ci(v.y, pred_p, ref_p.argmax(1), n_cls, boot),
            "plain_nll": round(nll_score(lp_p, v.y), 4),
            "plain_nll_ci": _nll_paired_ci(lp_p, ref_p, v.y, boot),
            "short60_ba": round(balanced_accuracy(v.y[short60], pred_tf[short60], n_cls), 4),
            "stress": stress_res,
            "prior_shift": prior_res,
        }
        logger.info(
            f"[{cname}] tfidf={results[cname]['tfidf_ba']:.4f} (nll={results[cname]['tfidf_nll']:.4f}) "
            f"| plain={results[cname]['plain_ba']:.4f} | drifted={stress_res['mean_drifted_ba']:.4f}"
        )

    out = {"configs": results, "elapsed_s": round(time.time() - t0, 1)}
    out_path = REPORTS_DIR / "tier_a_combined_eval.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    logger.info(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    app()
