"""V27 Rank 1 + Rank 5 zero-retraining benchmarks on top of V26 (`ap_p / routed`).

Tests strictly under ``GroupKFold(5)`` by ``prompt_id``, 2,000-prompt bootstraps,
exact dynamic 115-col drifted ``STRESS_STRUCTURES[:3]`` (calling
``calibrate_native_rows(..., st.native_cent)`` per draw with ``default_rng(7)``),
all 5 Dirichlet prior-shift concentrations, and ``<10``-token OOD clamping:

  * Rank 1a: ``Gemma-4`` early-abstention cascade + Monte Carlo soup-noise bound
  * Rank 1b: GLM ``w18`` log-prob cap fix (``#22``)
  * Rank 5a: ``DistPFN-T`` source-prior decoupling (arXiv:2605.04363)
  * Rank 5b: ``DPL`` + ``LATTA`` anchored prototype TTA (arXiv:2401.08703, WACV 2026)

    uv run python -m name_that_llm.modeling.v27_rank1_rank5_eval
"""

import json
import time

from loguru import logger
import numpy as np
import typer

from name_that_llm.config import REPORTS_DIR
from name_that_llm.glm_member import _prepare_x_for_head, _x3_for_head, fit_glm_head
from name_that_llm.modeling.ambiguity_audit import V18_GLM_W3, V18_GLM_W18, _glm_top_mask
from name_that_llm.modeling.calibrated_blend import (
    STRESS_STRUCTURES,
    calibrate_native_rows,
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
)
from name_that_llm.modeling.v26_verify import _apply_stacker_mode

app = typer.Typer()


def _glm_delta_cap18(
    head: dict,
    x: np.ndarray,
    weight: float,
    w18: float,
    llr_cap: float,
    cap18: float | None,
) -> np.ndarray:
    """Match ``glm_log_delta`` with optional tanh capping on centered 18-class log-probs."""
    x_arr = _prepare_x_for_head(head, np.asarray(x, dtype=np.float64))
    probs = np.clip(head["clf3"].predict_proba(_x3_for_head(head, x_arr)), 1e-12, 1.0)
    llr = np.log(probs) - head["log_prior"][None, :]
    delta = np.empty((len(x_arr), len(head["classes"])), dtype=np.float64)
    delta[:, head["non_cols"]] = llr[:, 0:1]
    delta[:, head["g0"]] = llr[:, 1]
    delta[:, head["g1"]] = llr[:, 2]
    delta = llr_cap * np.tanh(delta / llr_cap)
    lp18 = head["model18"].predict_log_proba(x_arr)
    if cap18 is not None and cap18 > 0:
        lp18_c = lp18 - lp18.mean(axis=1, keepdims=True)
        lp18 = cap18 * np.tanh(lp18_c / cap18)
    return weight * delta + w18 * lp18


def _fit_glm_cap18_oof(
    x_pb: np.ndarray,
    x_drift: list[np.ndarray],
    col_names: list[str],
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    cap18: float | None,
):
    str_y = np.asarray(labels)[y]
    n, n_cls = len(y), len(labels)
    d_glm = np.zeros((n, n_cls), dtype=np.float64)
    d_drift = [np.zeros((n, n_cls), dtype=np.float64) for _ in range(len(x_drift))]
    for f in range(5):
        fit_m, held_m = fold != f, fold == f
        hd = fit_glm_head(
            x_pb[fit_m],
            str_y[fit_m],
            labels,
            mode="hybrid_rbf_svc",
            C=1.0,
            C18=0.02,
            col_names=col_names,
        )
        d_glm[held_m] = _glm_delta_cap18(hd, x_pb[held_m], V18_GLM_W3, V18_GLM_W18, 2.0, cap18)
        for di, xd in enumerate(x_drift):
            d_drift[di][held_m] = _glm_delta_cap18(
                hd, xd[held_m], V18_GLM_W3, V18_GLM_W18, 2.0, cap18
            )
    return d_glm, d_drift


def _v26_post(
    lp_base: np.ndarray,
    lp_map: dict[str, np.ndarray],
    cen_at: np.ndarray,
    d_glm: np.ndarray,
    words: np.ndarray,
    grp: np.ndarray | None,
    labels: list[str],
    ap: dict,
    ms_tf: dict,
    ms_p: dict,
    mode: str,
) -> np.ndarray:
    ks = _adaptive_ks(lp_base, ap["thr_easy"], ap["q_aps"])
    pre = _apply_adaptive_atlas(lp_base, cen_at, ap["alpha"], ap["w"], ks)
    at_delta = pre - lp_base
    glm_eff = np.where(_glm_top_mask(pre, labels, 0.30)[:, None], d_glm, 0.0)
    return _apply_stacker_mode(
        lp_base, lp_map, at_delta, glm_eff, words, grp, mode=mode, ms_tf=ms_tf, ms_p=ms_p
    )


def _eval_post_summary(
    name: str,
    lp_tf: np.ndarray,
    lp_p: np.ndarray,
    ref_tf: np.ndarray,
    ref_p: np.ndarray,
    y: np.ndarray,
    boot: list,
    n_cls: int,
    stress_res: dict,
    prior_res: dict | None = None,
) -> dict:
    ptf, pp = lp_tf.argmax(1), lp_p.argmax(1)
    out = {
        "name": name,
        "tfidf_ba": round(balanced_accuracy(y, ptf, n_cls), 4),
        "tfidf_ba_ci": paired_ci(y, ptf, ref_tf.argmax(1), n_cls, boot),
        "tfidf_nll": round(nll_score(lp_tf, y), 4),
        "tfidf_nll_ci": _nll_paired_ci(lp_tf, ref_tf, y, boot),
        "tfidf_min_rec": round(_min_class_recall(y, ptf, n_cls), 4),
        "plain_ba": round(balanced_accuracy(y, pp, n_cls), 4),
        "plain_ba_ci": paired_ci(y, pp, ref_p.argmax(1), n_cls, boot),
        "plain_nll": round(nll_score(lp_p, y), 4),
        "plain_nll_ci": _nll_paired_ci(lp_p, ref_p, y, boot),
        "stress": stress_res,
    }
    if prior_res is not None:
        out["prior_shift"] = prior_res
    return out


def _apply_distpfn_t(lp: np.ndarray, log_ratio: np.ndarray, lam: float, use_kl_temp: bool):
    """DistPFN-T source-prior decoupling with optional KL-adaptive temperature."""
    adj = lp - lam * log_ratio[None, :]
    if use_kl_temp:
        p_t = np.exp(log_softmax(lp)).mean(axis=0)
        p_s = np.exp(log_ratio) / len(log_ratio)
        p_s = np.clip(p_s, 1e-9, 1.0)
        p_t = np.clip(p_t, 1e-9, 1.0)
        kl = float(np.sum(p_t * np.log(p_t / p_s)))
        tau = 1.0 + 0.5 * min(kl, 1.0)
        adj = adj / tau
    return log_softmax(adj)


def _l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8, None)


def _fit_proto_bank(
    feat: np.ndarray, y: np.ndarray, n_cls: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = feat.mean(axis=0)
    sd = np.clip(feat.std(axis=0), 1e-6, None)
    z = _l2norm((feat - mu) / sd)
    protos = np.zeros((n_cls, z.shape[1]), dtype=np.float64)
    for c in range(n_cls):
        m = y == c
        if m.any():
            protos[c] = z[m].mean(axis=0)
    return mu, sd, _l2norm(protos)


def _dpl_latta_update(
    lp_base_post: np.ndarray,
    feat_eval: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    proto0: np.ndarray,
    log_pi_src: np.ndarray,
    *,
    tau_conf: float,
    beta_anchor: float,
    w_proto: float,
    temp_proto: float,
) -> np.ndarray:
    """Zero-marginal-forcing DPL+LATTA prototype adaptation on high-confidence test points."""
    z = _l2norm((feat_eval - mu) / sd)
    # Logit-adjusted posterior for pseudo-label gating (prevents majority collapse)
    p_adj = np.exp(log_softmax(lp_base_post - 0.5 * log_pi_src[None, :]))
    conf = p_adj.max(axis=1)
    pred = p_adj.argmax(axis=1)
    protos = proto0.copy()
    n_cls = proto0.shape[0]
    for c in range(n_cls):
        m = (pred == c) & (conf >= tau_conf)
        n_c = int(m.sum())
        if n_c == 0:
            continue
        w_c = p_adj[m, c][:, None]
        p_test = (w_c * z[m]).sum(axis=0) / np.clip(w_c.sum(), 1e-8, None)
        # Shrink more strongly toward anchor when class has few confident test points
        eff_beta = beta_anchor + (1.0 - beta_anchor) * (1.0 / (1.0 + n_c / 5.0))
        protos[c] = eff_beta * proto0[c] + (1.0 - eff_beta) * _l2norm(p_test[None, :])[0]
    protos = _l2norm(protos)
    sim = (z @ protos.T) * temp_proto
    return log_softmax(lp_base_post + w_proto * log_softmax(sim))


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    t0 = time.time()
    v26_rep = json.loads((REPORTS_DIR / "v26_verify.json").read_text())
    fp = v26_rep["fitted_params"]
    ap_p = fp["atlas_p"]
    names = fp["names"]
    w_prior = np.asarray(fp["w_prior"], dtype=np.float64)
    ms_tf = {
        "names": names,
        "w_prior": w_prior,
        "b": np.asarray(fp["stacker_tfidf"]["b"], dtype=np.float64),
        "lo": np.asarray(fp["stacker_tfidf"]["lo"], dtype=np.float64),
        "hi": np.asarray(fp["stacker_tfidf"]["hi"], dtype=np.float64),
        "mu": np.asarray(fp["stacker_tfidf"]["mu"], dtype=np.float64),
        "sd": np.asarray(fp["stacker_tfidf"]["sd"], dtype=np.float64),
    }
    ms_p = {
        "names": names,
        "w_prior": w_prior,
        "b": np.asarray(fp["stacker_plain"]["b"], dtype=np.float64),
        "lo": np.asarray(fp["stacker_plain"]["lo"], dtype=np.float64),
        "hi": np.asarray(fp["stacker_plain"]["hi"], dtype=np.float64),
        "mu": np.asarray(fp["stacker_plain"]["mu"], dtype=np.float64),
        "sd": np.asarray(fp["stacker_plain"]["sd"], dtype=np.float64),
    }

    comp = _build_v25_components()
    v = comp["v"]
    labels = comp["labels"]
    n_cls = comp["n_cls"]
    words = comp["words"]
    tfidf_groups = comp["tfidf_groups"]
    rows_all = comp["rows_all"]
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

    # Exact V26 baseline (ap_p / routed)
    v26_tf = _v26_post(
        comp["v24_tfidf"],
        comp["lp_base_tf"],
        comp["cen_at"],
        d_glm_ref,
        words,
        tfidf_groups,
        labels,
        ap_p,
        ms_tf,
        ms_p,
        "routed",
    )
    v26_p = _v26_post(
        comp["v24_plain"],
        comp["lp_base_p"],
        comp["cen_at"],
        d_glm_ref,
        words,
        rows_all,
        labels,
        ap_p,
        ms_tf,
        ms_p,
        "routed",
    )

    # Cache exact dynamic 115-col drifted STRESS_STRUCTURES[:3] draws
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
            base_s = log_softmax(sum(comp["base_weights"][m] * lp_map_s[m] for m in names))
            items.append((idx_s, grp_s, lp_map_s, base_s, words[idx_s], di % 3))
        stress_cache[st.name] = items

    rng_p = np.random.default_rng(2026)
    prior_draws = {
        ("uniform" if c is None else f"conc_{c:g}"): [
            _draw_prior_shift_indices(v.y, n_cls, c, 2000, rng_p) for _ in range(100)
        ]
        for c in CONCENTRATIONS
    }

    def _stress_fn(post_builder) -> dict:
        out = {}
        for st in STRESS_STRUCTURES[:3]:
            bas, nlls = [], []
            for item in stress_cache[st.name]:
                idx_s = item[0]
                ps = post_builder(st, item)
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

    base_stress_posts = {}
    for st in STRESS_STRUCTURES[:3]:
        base_stress_posts[st.name] = [
            _v26_post(
                base_s,
                lp_map_s,
                comp["cen_at"][idx_s],
                d_drift_ref[di3][idx_s],
                w_s,
                grp_s,
                labels,
                ap_p,
                ms_tf,
                ms_p,
                "routed",
            )
            for idx_s, grp_s, lp_map_s, base_s, w_s, di3 in stress_cache[st.name]
        ]

    # Build indexed mapping for fast reuse in Rank 5
    base_stress = {}
    for st in STRESS_STRUCTURES[:3]:
        bas, nlls = [], []
        for i, item in enumerate(stress_cache[st.name]):
            idx_s = item[0]
            ps = base_stress_posts[st.name][i]
            bas.append(balanced_accuracy(v.y[idx_s], ps.argmax(1), n_cls))
            nlls.append(nll_score(ps, v.y[idx_s]))
        base_stress[st.name] = {
            "mean_ba": round(float(np.mean(bas)), 4),
            "mean_nll": round(float(np.mean(nlls)), 4),
        }
    base_stress["mean_drifted_ba"] = round(
        float(np.mean([base_stress[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
    )
    base_stress["mean_drifted_nll"] = round(
        float(np.mean([base_stress[s.name]["mean_nll"] for s in STRESS_STRUCTURES[:3]])), 4
    )

    logger.info(
        f"[V26 ref] tfidf={balanced_accuracy(v.y, v26_tf.argmax(1), n_cls):.4f} "
        f"({nll_score(v26_tf, v.y):.4f}) | plain={balanced_accuracy(v.y, v26_p.argmax(1), n_cls):.4f} "
        f"| drifted={base_stress['mean_drifted_ba']:.4f} ({base_stress['mean_drifted_nll']:.4f})"
    )

    def _prior_eval(post_fn) -> dict:
        pr = {}
        for pk, dlist in prior_draws.items():
            bas, mins = [], []
            for idx in dlist:
                pred = post_fn(idx).argmax(1)
                bas.append(balanced_accuracy(v.y[idx], pred, n_cls))
                mins.append(_min_class_recall(v.y[idx], pred, n_cls))
            pr[pk] = {
                "ba": round(float(np.mean(bas)), 4),
                "min_rec": round(float(np.mean(mins)), 4),
            }
        return pr

    # ── Rank 1a: Gemma-4 early-abstention cascade + MC soup noise bound ──
    logger.info("Running Rank 1a: Gemma-4 conformal cascade & soup-perturbation bound...")
    rank1a = {}
    w_q14_full = float(V18["q14"][0])
    w_g4 = 0.16375
    for cov in (0.25, 0.35, 0.40, 0.50, 0.60, 0.80, 1.00):
        for gate in ("top1_p", "entropy"):

            def _apply_g4_gate(
                lp_map_in: dict,
                cen_in: np.ndarray,
                dg_in: np.ndarray,
                w_in: np.ndarray,
                grp_in,
                _gate=gate,
                _cov=cov,
            ):
                # Prefix without Gemma-4 (Q14 carries full 0.3275 weight when Gemma-4 abstains)
                pref_no_g4 = log_softmax(
                    comp["base_weights"]["svm"] * lp_map_in["svm"]
                    + comp["base_weights"]["mbert"] * lp_map_in["mbert"]
                    + w_q14_full * lp_map_in["q14"]
                    + comp["base_weights"]["q8"] * lp_map_in["q8"]
                    + comp["base_weights"]["wemm4"] * lp_map_in["wemm4"]
                )
                p0 = np.exp(pref_no_g4)
                unc = (
                    (1.0 - p0.max(axis=1)) if _gate == "top1_p" else -(p0 * pref_no_g4).sum(axis=1)
                )
                n_sel = len(unc) if _cov >= 1.0 else max(1, round(_cov * len(unc)))
                sel = np.zeros(len(unc), dtype=bool)
                sel[np.argsort(-unc, kind="stable")[:n_sel]] = True
                # When Gemma-4 abstains, replace its slot with Q14 so total weight is preserved
                g4_eff = np.where(sel[:, None], lp_map_in["gemma4"], lp_map_in["q14"])
                lp_m = {**lp_map_in, "gemma4": g4_eff}
                base_eff = log_softmax(sum(comp["base_weights"][m] * lp_m[m] for m in names))
                return _v26_post(
                    base_eff,
                    lp_m,
                    cen_in,
                    dg_in,
                    w_in,
                    grp_in,
                    labels,
                    ap_p,
                    ms_tf,
                    ms_p,
                    "routed",
                )

            ltf = _apply_g4_gate(
                comp["lp_base_tf"], comp["cen_at"], d_glm_ref, words, tfidf_groups
            )
            lp = _apply_g4_gate(comp["lp_base_p"], comp["cen_at"], d_glm_ref, words, rows_all)
            s_res = {}
            for st in STRESS_STRUCTURES[:3]:
                bas, nlls = [], []
                for idx_s, grp_s, lp_map_s, _, w_s, di3 in stress_cache[st.name]:
                    ps = _apply_g4_gate(
                        lp_map_s, comp["cen_at"][idx_s], d_drift_ref[di3][idx_s], w_s, grp_s
                    )
                    bas.append(balanced_accuracy(v.y[idx_s], ps.argmax(1), n_cls))
                    nlls.append(nll_score(ps, v.y[idx_s]))
                s_res[st.name] = {
                    "mean_ba": round(float(np.mean(bas)), 4),
                    "mean_nll": round(float(np.mean(nlls)), 4),
                }
            s_res["mean_drifted_ba"] = round(
                float(np.mean([s_res[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
            )
            s_res["mean_drifted_nll"] = round(
                float(np.mean([s_res[s.name]["mean_nll"] for s in STRESS_STRUCTURES[:3]])), 4
            )
            tag = f"{gate}_cov{cov:.2f}"
            rank1a[tag] = {
                **_eval_post_summary(tag, ltf, lp, v26_tf, v26_p, v.y, boot, n_cls, s_res),
                "proj_gemma4_min_4k_soup_pipe": round(0.9 + 5.57 * cov, 2),
                "proj_gemma4_min_4k_ens6_pipe": round(0.9 + 40.56 * cov, 2),
            }

    # Monte Carlo soup perturbation sensitivity bound (calibrated to lora_t4_speed_bench.json mean_prob_diff~0.011)
    rng_mc = np.random.default_rng(123)
    mc_deltas_tf, mc_deltas_p = [], []
    q14_prob = np.exp(comp["lp_base_tf"]["q14"])
    g4_prob = np.exp(comp["lp_base_tf"]["gemma4"])
    for _ in range(100):
        # Match mean L1/2 prob shift ~0.011 -> Gaussian noise sigma in logit space ~0.08
        n14 = rng_mc.normal(0.0, 0.08, size=q14_prob.shape)
        n4 = rng_mc.normal(0.0, 0.08, size=g4_prob.shape)
        lp_m_tf = {
            **comp["lp_base_tf"],
            "q14": log_softmax(comp["lp_base_tf"]["q14"] + n14),
            "gemma4": log_softmax(comp["lp_base_tf"]["gemma4"] + n4),
        }
        lp_m_p = {
            **comp["lp_base_p"],
            "q14": log_softmax(comp["lp_base_p"]["q14"] + n14),
            "gemma4": log_softmax(comp["lp_base_p"]["gemma4"] + n4),
        }
        btf = log_softmax(sum(comp["base_weights"][m] * lp_m_tf[m] for m in names))
        bp = log_softmax(sum(comp["base_weights"][m] * lp_m_p[m] for m in names))
        ptf = _v26_post(
            btf,
            lp_m_tf,
            comp["cen_at"],
            d_glm_ref,
            words,
            tfidf_groups,
            labels,
            ap_p,
            ms_tf,
            ms_p,
            "routed",
        )
        pp = _v26_post(
            bp,
            lp_m_p,
            comp["cen_at"],
            d_glm_ref,
            words,
            rows_all,
            labels,
            ap_p,
            ms_tf,
            ms_p,
            "routed",
        )
        mc_deltas_tf.append(
            balanced_accuracy(v.y, ptf.argmax(1), n_cls)
            - balanced_accuracy(v.y, v26_tf.argmax(1), n_cls)
        )
        mc_deltas_p.append(
            balanced_accuracy(v.y, pp.argmax(1), n_cls)
            - balanced_accuracy(v.y, v26_p.argmax(1), n_cls)
        )
    soup_bound = {
        "logit_sigma": 0.08,
        "q14_mean_abs_prob_diff": round(
            float(
                np.mean(
                    np.abs(
                        np.exp(
                            log_softmax(
                                comp["lp_base_tf"]["q14"] + rng_mc.normal(0, 0.08, q14_prob.shape)
                            )
                        )
                        - q14_prob
                    )
                )
            ),
            5,
        ),
        "tfidf_ba_delta_mean": round(float(np.mean(mc_deltas_tf)), 4),
        "tfidf_ba_delta_std": round(float(np.std(mc_deltas_tf)), 4),
        "tfidf_ba_delta_p05_p95": [
            round(float(np.quantile(mc_deltas_tf, 0.05)), 4),
            round(float(np.quantile(mc_deltas_tf, 0.95)), 4),
        ],
        "plain_ba_delta_mean": round(float(np.mean(mc_deltas_p)), 4),
        "plain_ba_delta_std": round(float(np.std(mc_deltas_p)), 4),
        "w_g4_share": w_g4,
    }

    # ── Rank 1b: GLM w18 log-prob cap fix ──
    logger.info("Running Rank 1b: GLM w18 cap sweep...")
    rank1b = {}
    for cap18 in (None, 1.0, 1.5, 2.0, 3.0):
        dg, ddr = _fit_glm_cap18_oof(
            comp["x_pb"], comp["x_drift"], comp["col_names"], v.y, v.fold, labels, cap18
        )
        ltf = _v26_post(
            comp["v24_tfidf"],
            comp["lp_base_tf"],
            comp["cen_at"],
            dg,
            words,
            tfidf_groups,
            labels,
            ap_p,
            ms_tf,
            ms_p,
            "routed",
        )
        lp = _v26_post(
            comp["v24_plain"],
            comp["lp_base_p"],
            comp["cen_at"],
            dg,
            words,
            rows_all,
            labels,
            ap_p,
            ms_tf,
            ms_p,
            "routed",
        )
        s_res = {}
        for st in STRESS_STRUCTURES[:3]:
            bas, nlls = [], []
            for idx_s, grp_s, lp_map_s, base_s, w_s, di3 in stress_cache[st.name]:
                ps = _v26_post(
                    base_s,
                    lp_map_s,
                    comp["cen_at"][idx_s],
                    ddr[di3][idx_s],
                    w_s,
                    grp_s,
                    labels,
                    ap_p,
                    ms_tf,
                    ms_p,
                    "routed",
                )
                bas.append(balanced_accuracy(v.y[idx_s], ps.argmax(1), n_cls))
                nlls.append(nll_score(ps, v.y[idx_s]))
            s_res[st.name] = {
                "mean_ba": round(float(np.mean(bas)), 4),
                "mean_nll": round(float(np.mean(nlls)), 4),
            }
        s_res["mean_drifted_ba"] = round(
            float(np.mean([s_res[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
        )
        s_res["mean_drifted_nll"] = round(
            float(np.mean([s_res[s.name]["mean_nll"] for s in STRESS_STRUCTURES[:3]])), 4
        )
        tag = "cap18_none" if cap18 is None else f"cap18_{cap18:g}"
        rank1b[tag] = _eval_post_summary(tag, ltf, lp, v26_tf, v26_p, v.y, boot, n_cls, s_res)

    # ── Rank 5a: DistPFN-T source-prior decoupling ──
    logger.info("Running Rank 5a: DistPFN-T source-prior decoupling...")
    fold_log_ratio_tf = {}
    fold_log_ratio_p = {}
    for f in range(5):
        tr = v.fold != f
        pi_tf = np.clip(np.exp(v26_tf[tr]).mean(axis=0), 1e-9, 1.0)
        pi_p = np.clip(np.exp(v26_p[tr]).mean(axis=0), 1e-9, 1.0)
        fold_log_ratio_tf[f] = np.log(pi_tf * n_cls)
        fold_log_ratio_p[f] = np.log(pi_p * n_cls)
    mean_lr_tf = np.mean(list(fold_log_ratio_tf.values()), axis=0)
    mean_lr_p = np.mean(list(fold_log_ratio_p.values()), axis=0)

    rank5a = {}
    for lam in (0.25, 0.50, 0.75, 1.00):
        for use_kl in (False, True):
            ltf = np.zeros_like(v26_tf)
            lp = np.zeros_like(v26_p)
            for f in range(5):
                va = v.fold == f
                ltf[va] = _apply_distpfn_t(v26_tf[va], fold_log_ratio_tf[f], lam, use_kl)
                lp[va] = _apply_distpfn_t(v26_p[va], fold_log_ratio_p[f], lam, use_kl)
            s_res = {}
            for st in STRESS_STRUCTURES[:3]:
                lr = mean_lr_tf if st.native_cent else mean_lr_p
                bas, nlls = [], []
                for i, item in enumerate(stress_cache[st.name]):
                    idx_s = item[0]
                    ps = _apply_distpfn_t(base_stress_posts[st.name][i], lr, lam, use_kl)
                    bas.append(balanced_accuracy(v.y[idx_s], ps.argmax(1), n_cls))
                    nlls.append(nll_score(ps, v.y[idx_s]))
                s_res[st.name] = {
                    "mean_ba": round(float(np.mean(bas)), 4),
                    "mean_nll": round(float(np.mean(nlls)), 4),
                }
            s_res["mean_drifted_ba"] = round(
                float(np.mean([s_res[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
            )
            s_res["mean_drifted_nll"] = round(
                float(np.mean([s_res[s.name]["mean_nll"] for s in STRESS_STRUCTURES[:3]])), 4
            )
            prior_r = _prior_eval(
                lambda idx, _lam=lam, _kl=use_kl: _apply_distpfn_t(
                    v26_tf[idx], mean_lr_tf, _lam, _kl
                )
            )
            tag = f"distpfn_lam{lam:.2f}_kl{int(use_kl)}"
            rank5a[tag] = _eval_post_summary(
                tag, ltf, lp, v26_tf, v26_p, v.y, boot, n_cls, s_res, prior_r
            )

    # ── Rank 5b: DPL + LATTA anchored high-confidence prototypes ──
    logger.info("Running Rank 5b: DPL + LATTA anchored prototypes...")
    feat108_tf = np.hstack([comp["lp_base_tf"][m] for m in names])
    feat108_p = np.hstack([comp["lp_base_p"][m] for m in names])

    # Fit per-fold prototype banks + mean bank for stress draws
    rank5b = {}
    for space, f_tf, f_p in (("v26_18d", v26_tf, v26_p), ("members_108d", feat108_tf, feat108_p)):
        banks_tf = [_fit_proto_bank(f_tf[v.fold != f], v.y[v.fold != f], n_cls) for f in range(5)]
        banks_p = [_fit_proto_bank(f_p[v.fold != f], v.y[v.fold != f], n_cls) for f in range(5)]
        full_bank_tf = _fit_proto_bank(f_tf, v.y, n_cls)
        full_bank_p = _fit_proto_bank(f_p, v.y, n_cls)

        for tau_conf in (0.65, 0.75, 0.85):
            for beta in (0.5, 0.75, 0.9):
                # Nested fit of (w_proto, temp_proto) on OOF tr folds (small grid to prevent overfitting)
                ltf = np.zeros_like(v26_tf)
                lp = np.zeros_like(v26_p)
                best_ws = []
                for f in range(5):
                    tr, va = v.fold != f, v.fold == f
                    mu_t, sd_t, pr_t = banks_tf[f]
                    best = None
                    for wp in (0.0, 0.05, 0.10, 0.20, 0.35):
                        for tp in (4.0, 8.0):
                            cand_tr = _dpl_latta_update(
                                v26_tf[tr],
                                f_tf[tr],
                                mu_t,
                                sd_t,
                                pr_t,
                                fold_log_ratio_tf[f],
                                tau_conf=tau_conf,
                                beta_anchor=beta,
                                w_proto=wp,
                                temp_proto=tp,
                            )
                            sc = nll_score(cand_tr, v.y[tr])
                            if best is None or sc < best[0]:
                                best = (sc, wp, tp)
                    _, wp_opt, tp_opt = best
                    best_ws.append((wp_opt, tp_opt))
                    ltf[va] = _dpl_latta_update(
                        v26_tf[va],
                        f_tf[va],
                        mu_t,
                        sd_t,
                        pr_t,
                        fold_log_ratio_tf[f],
                        tau_conf=tau_conf,
                        beta_anchor=beta,
                        w_proto=wp_opt,
                        temp_proto=tp_opt,
                    )
                    mu_pl, sd_pl, pr_pl = banks_p[f]
                    lp[va] = _dpl_latta_update(
                        v26_p[va],
                        f_p[va],
                        mu_pl,
                        sd_pl,
                        pr_pl,
                        fold_log_ratio_p[f],
                        tau_conf=tau_conf,
                        beta_anchor=beta,
                        w_proto=wp_opt,
                        temp_proto=tp_opt,
                    )
                mw = float(np.mean([x[0] for x in best_ws]))
                mt = float(np.mean([x[1] for x in best_ws]))

                s_res = {}
                for st in STRESS_STRUCTURES[:3]:
                    mu_s, sd_s, pr_s = full_bank_tf if st.native_cent else full_bank_p
                    lr_s = mean_lr_tf if st.native_cent else mean_lr_p
                    bas, nlls = [], []
                    for i, item in enumerate(stress_cache[st.name]):
                        idx_s, _, lp_map_s, _, _, _ = item
                        ps0 = base_stress_posts[st.name][i]
                        fe = ps0 if space == "v26_18d" else np.hstack([lp_map_s[m] for m in names])
                        ps = _dpl_latta_update(
                            ps0,
                            fe,
                            mu_s,
                            sd_s,
                            pr_s,
                            lr_s,
                            tau_conf=tau_conf,
                            beta_anchor=beta,
                            w_proto=mw,
                            temp_proto=mt,
                        )
                        bas.append(balanced_accuracy(v.y[idx_s], ps.argmax(1), n_cls))
                        nlls.append(nll_score(ps, v.y[idx_s]))
                    s_res[st.name] = {
                        "mean_ba": round(float(np.mean(bas)), 4),
                        "mean_nll": round(float(np.mean(nlls)), 4),
                    }
                s_res["mean_drifted_ba"] = round(
                    float(np.mean([s_res[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
                )
                s_res["mean_drifted_nll"] = round(
                    float(np.mean([s_res[s.name]["mean_nll"] for s in STRESS_STRUCTURES[:3]])), 4
                )

                prior_r = _prior_eval(
                    lambda idx, _f=f_tf, _b=full_bank_tf, _lr=mean_lr_tf, _tc=tau_conf, _bt=beta, _w=mw, _t=mt: (
                        _dpl_latta_update(
                            v26_tf[idx],
                            _f[idx],
                            _b[0],
                            _b[1],
                            _b[2],
                            _lr,
                            tau_conf=_tc,
                            beta_anchor=_bt,
                            w_proto=_w,
                            temp_proto=_t,
                        )
                    )
                )
                tag = f"{space}_tau{tau_conf:.2f}_beta{beta:.2f}"
                rank5b[tag] = {
                    **_eval_post_summary(
                        tag, ltf, lp, v26_tf, v26_p, v.y, boot, n_cls, s_res, prior_r
                    ),
                    "mean_w_proto": round(mw, 4),
                    "mean_temp_proto": round(mt, 4),
                }

    out = {
        "v26_ref": {
            "tfidf_ba": round(balanced_accuracy(v.y, v26_tf.argmax(1), n_cls), 4),
            "tfidf_nll": round(nll_score(v26_tf, v.y), 4),
            "plain_ba": round(balanced_accuracy(v.y, v26_p.argmax(1), n_cls), 4),
            "plain_nll": round(nll_score(v26_p, v.y), 4),
            "stress": base_stress,
            "prior_shift": _prior_eval(lambda idx: v26_tf[idx]),
        },
        "rank1a_gemma4_cascade": rank1a,
        "rank1a_soup_perturbation_bound": soup_bound,
        "rank1b_glm_cap18": rank1b,
        "rank5a_distpfn_t": rank5a,
        "rank5b_dpl_latta": rank5b,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = REPORTS_DIR / "v27_rank1_rank5_eval.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    logger.info(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    app()
