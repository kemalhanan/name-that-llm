"""Tier B3 evaluation: 5-fold DeBERTa-v3-large within-clique verifiers on V25 + Tier A.

Evaluates ``gpt_core4`` and ``claude_5way`` OOF clique logits from
``data/interim/deberta_clique_5fold_out/deberta_clique_5fold`` under strict
``GroupKFold(5)`` nesting, 2,000-prompt bootstrap CIs, and exact dynamic 115-col
drifted ``testlike`` structures. Updates ONLY within-clique relative log-odds while
preserving total clique probability mass ``sum_{c in C} P(c)`` untouched.

    uv run python -m name_that_llm.modeling.tier_b3_clique_eval
"""

import json
import time

from loguru import logger
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
import typer

from name_that_llm.clique_verifier import CLIQUE_SPECS
from name_that_llm.config import INTERIM_DATA_DIR, REPORTS_DIR
from name_that_llm.modeling.ambiguity_audit import V18_GLM_W3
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
from name_that_llm.modeling.tier_a_combined_eval import (
    _apply_dynamic_config,
    _fit_atlas_nested,
    _fit_stacker_nested,
)
from name_that_llm.modeling.tier_a_v25_eval import (
    _build_v25_components,
    _fit_glm_oof,
    _min_class_recall,
    _nll_paired_ci,
    _v25_pre_glm_and_post,
)

app = typer.Typer()


def clique_gate_mask(lp: np.ndarray, clique_cols: list[int], gate_mode: str) -> np.ndarray:
    """Boolean mask of rows selected for within-clique verification."""
    if gate_mode == "all":
        return np.ones(len(lp), dtype=bool)
    c_set = np.asarray(clique_cols, dtype=np.int64)
    order = np.argsort(-lp, axis=1, kind="stable")
    if gate_mode == "top1":
        return np.isin(order[:, 0], c_set)
    if gate_mode == "top2_in_clique":
        return np.isin(order[:, 0], c_set) & np.isin(order[:, 1], c_set)
    if gate_mode.startswith("mass_"):
        thr = float(gate_mode.split("_", 1)[1])
        probs = np.exp(lp)
        cmass = probs[:, c_set].sum(axis=1)
        return cmass >= thr
    raise ValueError(f"Unknown gate_mode: {gate_mode}")


def apply_clique_update(
    lp: np.ndarray,
    cen_clique: np.ndarray,
    clique_cols: list[int],
    alpha_cl: float,
    w_cl: float,
    gate_mode: str,
) -> np.ndarray:
    """Update only within-clique log-odds, preserving total mass sum_{c in C} exp(lp[c])."""
    out = lp.copy()
    mask = clique_gate_mask(lp, clique_cols, gate_mode)
    rows = np.flatnonzero(mask)
    if not len(rows):
        return out
    c_idx = np.asarray(clique_cols, dtype=np.int64)
    sub_base = lp[rows[:, None], c_idx[None, :]]
    total_mass_lp = logsumexp(sub_base, axis=1, keepdims=True)
    sub_upd = sub_base + w_cl * (alpha_cl * cen_clique[rows])
    sub_upd = sub_upd - logsumexp(sub_upd, axis=1, keepdims=True)
    out[rows[:, None], c_idx[None, :]] = total_mass_lp + sub_upd
    return log_softmax(out)


def _load_clique_oof(name: str, ids: list[str], labels: list[str]):
    p = (
        INTERIM_DATA_DIR
        / "deberta_clique_5fold_out"
        / "deberta_clique_5fold"
        / name
        / "oof_clique_logits.parquet"
    )
    df = pd.read_parquet(p).set_index("id").loc[ids]
    cl_labels = list(CLIQUE_SPECS[name])
    cols = [labels.index(c) for c in cl_labels]
    raw = df[[f"logit__{c}" for c in cl_labels]].to_numpy(dtype=np.float64)
    assert np.isfinite(raw).all(), f"Non-finite OOF logits for {name}"
    cen = raw - raw.mean(axis=1, keepdims=True)
    return cl_labels, cols, cen


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    t0 = time.time()
    comp = _build_v25_components()
    v = comp["v"]
    labels = comp["labels"]
    n_cls = comp["n_cls"]
    words = comp["words"]
    boot = make_prompt_bootstrap(v.prompt, draws)

    d_glm, d_drift, _ = _fit_glm_oof(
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
    # Build both V25_ref and V25 + Tier A (A3b + A3a) bases
    _, _, v25_tf, _ = _v25_pre_glm_and_post(
        comp["v24_tfidf"], comp["cen_at"], d_glm, v.y, v.fold, labels
    )
    _, _, v25_p, _ = _v25_pre_glm_and_post(
        comp["v24_plain"], comp["cen_at"], d_glm, v.y, v.fold, labels
    )

    at_d_tf, _, _, ap_tf = _fit_atlas_nested(
        comp["v24_tfidf"], comp["cen_at"], d_glm, v.y, v.fold, labels, adaptive_budget=1.20
    )
    at_d_p, _, _, ap_p = _fit_atlas_nested(
        comp["v24_plain"], comp["cen_at"], d_glm, v.y, v.fold, labels, adaptive_budget=1.20
    )
    ta_tf, ms_tf = _fit_stacker_nested(
        comp["lp_base_tf"], comp["base_weights"], at_d_tf, d_glm, words, v.y, v.fold, labels, 0.05
    )
    ta_p, ms_p = _fit_stacker_nested(
        comp["lp_base_p"], comp["base_weights"], at_d_p, d_glm, words, v.y, v.fold, labels, 0.05
    )

    # Also need V25 fixed ap_tf/ap_p for dynamic stress
    _, _, _, v25_ap_tf = _fit_atlas_nested(
        comp["v24_tfidf"], comp["cen_at"], d_glm, v.y, v.fold, labels, adaptive_budget=None
    )
    _, _, _, v25_ap_p = _fit_atlas_nested(
        comp["v24_plain"], comp["cen_at"], d_glm, v.y, v.fold, labels, adaptive_budget=None
    )

    cliques = {
        cname: _load_clique_oof(cname, v.ids, labels) for cname in ("gpt_core4", "claude_5way")
    }

    # Standalone clique comparison against V25 inside each clique
    solo_summary = {}
    for cname, (cl_labels, cols, cen) in cliques.items():
        in_cl = np.isin(v.y, cols)
        y_cl = np.array([cols.index(int(yi)) for yi in v.y[in_cl]], dtype=np.int64)
        p_deb = cen[in_cl].argmax(1)
        p_v25 = v25_tf[in_cl][:, cols].argmax(1)
        p_ta = ta_tf[in_cl][:, cols].argmax(1)
        agree = float((p_deb == p_v25).mean())
        solo_summary[cname] = {
            "n_rows_in_clique": int(in_cl.sum()),
            "deberta_in_clique_ba": round(balanced_accuracy(y_cl, p_deb, len(cols)), 4),
            "v25_in_clique_ba": round(balanced_accuracy(y_cl, p_v25, len(cols)), 4),
            "tier_a_in_clique_ba": round(balanced_accuracy(y_cl, p_ta, len(cols)), 4),
            "agree_with_v25": round(agree, 4),
            "deberta_rescues_on_v25_cl_errs": int(((p_v25 != y_cl) & (p_deb == y_cl)).sum()),
            "deberta_regressions_on_v25_cl_ok": int(((p_v25 == y_cl) & (p_deb != y_cl)).sum()),
        }
        logger.info(f"[solo:{cname}] {solo_summary[cname]}")

    # Cache exact dynamic stress structures once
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
            post_v25_s = _apply_dynamic_config(
                base_s,
                lp_map_s,
                comp["cen_at"][idx_s],
                d_drift[di % 3][idx_s],
                words[idx_s],
                labels,
                atlas_params=v25_ap_tf if st.native_cent else v25_ap_p,
                adaptive=False,
                stacker=None,
                uot=None,
            )
            post_ta_s = _apply_dynamic_config(
                base_s,
                lp_map_s,
                comp["cen_at"][idx_s],
                d_drift[di % 3][idx_s],
                words[idx_s],
                labels,
                atlas_params=ap_tf if st.native_cent else ap_p,
                adaptive=True,
                stacker=ms_tf if st.native_cent else ms_p,
                uot=None,
            )
            items.append((idx_s, post_v25_s, post_ta_s))
        stress_cache[st.name] = items

    def _fit_nested_clique(base_lp: np.ndarray, active_cliques: list[str], gate_mode: str):
        nested = np.zeros_like(base_lp)
        mean_alphas = {c: [] for c in active_cliques}
        mean_ws = {c: [] for c in active_cliques}
        gate_fracs = {c: [] for c in active_cliques}
        for f in range(5):
            tr, va = v.fold != f, v.fold == f
            tr_rows, va_rows = np.flatnonzero(tr), np.flatnonzero(va)
            cur_tr = base_lp[tr_rows]
            cur_va = base_lp[va_rows]
            for cname in active_cliques:
                _, cols, cen = cliques[cname]
                in_cl_tr = tr_rows[np.isin(v.y[tr_rows], cols)]
                y_sub_tr = np.array([cols.index(int(yi)) for yi in v.y[in_cl_tr]], dtype=np.int64)
                a_cl = fit_temperature(cen[in_cl_tr], y_sub_tr, lo=0.05, hi=10.0)

                def _obj(w_arr, _c=cur_tr, _cen=cen[tr_rows], _cols=cols, _a=a_cl, _tr=tr_rows):
                    upd = apply_clique_update(_c, _cen, _cols, _a, float(w_arr[0]), gate_mode)
                    return nll_score(upd, v.y[_tr])

                res = minimize(_obj, np.array([0.25]), method="L-BFGS-B", bounds=[(0.0, 2.0)])
                w_cl = float(res.x[0])
                mean_alphas[cname].append(a_cl)
                mean_ws[cname].append(w_cl)
                gate_fracs[cname].append(float(clique_gate_mask(cur_va, cols, gate_mode).mean()))
                cur_tr = apply_clique_update(cur_tr, cen[tr_rows], cols, a_cl, w_cl, gate_mode)
                cur_va = apply_clique_update(cur_va, cen[va_rows], cols, a_cl, w_cl, gate_mode)
            nested[va_rows] = cur_va
        params = {
            c: {
                "alpha": float(np.mean(mean_alphas[c])),
                "w": float(np.mean(mean_ws[c])),
                "gate_frac": round(float(np.mean(gate_fracs[c])), 4),
            }
            for c in active_cliques
        }
        return nested, params

    specs = [
        ("gpt_core4", ["gpt_core4"], "top2_in_clique"),
        ("gpt_core4", ["gpt_core4"], "mass_0.60"),
        ("gpt_core4", ["gpt_core4"], "all"),
        ("claude_5way", ["claude_5way"], "top2_in_clique"),
        ("claude_5way", ["claude_5way"], "mass_0.60"),
        ("claude_5way", ["claude_5way"], "all"),
        ("both", ["gpt_core4", "claude_5way"], "top2_in_clique"),
        ("both", ["gpt_core4", "claude_5way"], "mass_0.60"),
        ("both", ["gpt_core4", "claude_5way"], "all"),
    ]

    out_evals = {}
    for base_tag, ref_tf, ref_p, cache_idx in (
        ("on_v25", v25_tf, v25_p, 1),
        ("on_v25_tier_a", ta_tf, ta_p, 2),
    ):
        b_res = {}
        for sname, active_c, gmode in specs:
            nest_tf, par_tf = _fit_nested_clique(ref_tf, active_c, gmode)
            nest_p, par_p = _fit_nested_clique(ref_p, active_c, gmode)

            # Dynamic drifted testlike evaluation
            stress = {}
            for st in STRESS_STRUCTURES[:3]:
                par = par_tf if st.native_cent else par_p
                bas, r_bas = [], []
                for item in stress_cache[st.name]:
                    idx_s = item[0]
                    base_s = item[cache_idx]
                    r_bas.append(balanced_accuracy(v.y[idx_s], base_s.argmax(1), n_cls))
                    cur = base_s
                    for c in active_c:
                        _, cols, cen = cliques[c]
                        cur = apply_clique_update(
                            cur, cen[idx_s], cols, par[c]["alpha"], par[c]["w"], gmode
                        )
                    bas.append(balanced_accuracy(v.y[idx_s], cur.argmax(1), n_cls))
                dba = np.asarray(bas) - np.asarray(r_bas)
                stress[st.name] = {
                    "mean_ba": round(float(np.mean(bas)), 4),
                    "delta_ba": round(float(dba.mean()), 4),
                    "se": round(float(dba.std(ddof=1) / np.sqrt(len(dba))), 4),
                }
            stress["mean_drifted_delta"] = round(
                float(np.mean([stress[s.name]["delta_ba"] for s in STRESS_STRUCTURES[:3]])), 4
            )

            pred_tf, pred_p = nest_tf.argmax(1), nest_p.argmax(1)
            k_name = f"{sname}__{gmode}"
            b_res[k_name] = {
                "params_tfidf": par_tf,
                "params_plain": par_p,
                "tfidf_ba": round(balanced_accuracy(v.y, pred_tf, n_cls), 4),
                "tfidf_ba_ci": paired_ci(v.y, pred_tf, ref_tf.argmax(1), n_cls, boot),
                "tfidf_nll": round(nll_score(nest_tf, v.y), 4),
                "tfidf_nll_ci": _nll_paired_ci(nest_tf, ref_tf, v.y, boot),
                "plain_ba": round(balanced_accuracy(v.y, pred_p, n_cls), 4),
                "plain_ba_ci": paired_ci(v.y, pred_p, ref_p.argmax(1), n_cls, boot),
                "plain_nll": round(nll_score(nest_p, v.y), 4),
                "plain_nll_ci": _nll_paired_ci(nest_p, ref_p, v.y, boot),
                "tfidf_min_rec": round(_min_class_recall(v.y, pred_tf, n_cls), 4),
                "stress": stress,
            }
            logger.info(
                f"[{base_tag}:{k_name}] tfidf={b_res[k_name]['tfidf_ba']:.4f} "
                f"(Δ={b_res[k_name]['tfidf_ba_ci']['delta']:+.4f}) "
                f"| plain={b_res[k_name]['plain_ba']:.4f} "
                f"| drifted_Δ={stress['mean_drifted_delta']:+.4f}"
            )
        out_evals[base_tag] = b_res

    out = {
        "solo_clique_summary": solo_summary,
        "refs": {
            "v25_tfidf_ba": round(balanced_accuracy(v.y, v25_tf.argmax(1), n_cls), 4),
            "v25_plain_ba": round(balanced_accuracy(v.y, v25_p.argmax(1), n_cls), 4),
            "v25_tier_a_tfidf_ba": round(balanced_accuracy(v.y, ta_tf.argmax(1), n_cls), 4),
            "v25_tier_a_plain_ba": round(balanced_accuracy(v.y, ta_p.argmax(1), n_cls), 4),
        },
        "evals": out_evals,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = REPORTS_DIR / "tier_b3_clique_eval.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    logger.info(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    app()
