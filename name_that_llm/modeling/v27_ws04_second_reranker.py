"""V27 ws04: second-reranker combinations on top of V25 (Llama-3B ATLAS, DeBERTa clique verifier).

Tier B judged both members one way only (B1: a free-weight additive dual ATLAS; B3: an
unconditional within-clique update gated on V25's top-2 only) and neither passed. This script
tests combinations Tier B did not:

  * ``poe_tied``: one weight on a lam-mixed Qwen-4B / Llama-3B ATLAS score inside V25's top-4
    (product of experts with per-model temperature, one fewer free weight than B1);
  * ``agree_add`` / ``agree_only`` / ``agree_tied``: the Llama term (or the whole ATLAS term)
    is applied only on rows where both rerankers pick the same class inside the top-4;
  * ``clq_top2_conf`` / ``clq_clique_conf``: the DeBERTa verifier reweights V25's post-GLM
    output only where V25's top-2 both lie in the clique AND the verifier's clique softmax
    has max >= tau (soft update, top-2 mass or clique mass preserved).

Everything is judged against V25 (``pre_glm clipped_ll top-4 at the 40% quantile``) under the
V27 gate: GroupKFold(5) by prompt, every tuned parameter (temperatures, weights, lam, tau)
re-fit on the training folds only, 2,000-prompt paired bootstrap, exact dynamic drifted
``STRESS_STRUCTURES[:3]`` with 115-col GLM drift, Dirichlet prior shifts, short-passage /
``<10``-token GLM clamp. Also writes Kaggle test-time costs from the logged run times.

    uv run python -m name_that_llm.modeling.v27_ws04_second_reranker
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
from name_that_llm.modeling.ambiguity_audit import V18_GLM_W3, _apply_glm_delta, _glm_top_mask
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
    _build_v25_components,
    _draw_prior_shift_indices,
    _fit_glm_oof,
    _min_class_recall,
    _nll_paired_ci,
)

app = typer.Typer()

K = 4  # V25 candidate-set size
COVER = 0.40  # V25 gates the 40% least confident rows
TAUS = (0.5, 0.7, 0.85)
LAMS = (0.25, 0.5, 0.75)


# ---------------------------------------------------------------- ATLAS stage
def atlas_stage(base_lp, cq, cl, P):
    """V25 top-4 candidate update with Qwen (cq) and optional Llama (cl) centred scores."""
    out = base_lp.copy()
    kind = P["kind"]
    rows = np.flatnonzero(np.exp(base_lp).max(axis=1) <= P["thr"])
    if len(rows) == 0:
        return log_softmax(out)
    cols = np.argsort(-base_lp[rows], axis=1, kind="stable")[:, :K]
    ix = rows[:, None]
    sq = P["a"] * cq[ix, cols]
    sq = sq - sq.mean(axis=1, keepdims=True)
    if kind == "ref":
        d = P["w_a"] * sq
    else:
        sl = P["b"] * cl[ix, cols]
        sl = sl - sl.mean(axis=1, keepdims=True)
        agree = (sq.argmax(1) == sl.argmax(1))[:, None].astype(np.float64)
        if kind == "poe":
            d = P["w_a"] * sq + P["w_b"] * sl
        elif kind == "poe_tied":
            d = P["w"] * ((1.0 - P["lam"]) * sq + P["lam"] * sl)
        elif kind == "agree_add":
            d = P["w_a"] * sq + P["w_b"] * sl * agree
        elif kind == "agree_only":
            d = agree * (P["w_a"] * sq + P["w_b"] * sl)
        elif kind == "agree_tied":
            d = agree * P["w"] * ((1.0 - P["lam"]) * sq + P["lam"] * sl)
        else:
            raise ValueError(kind)
    out[ix, cols] += d
    return log_softmax(out)


def v25_post(base_lp, cq, cl, d_glm, labels, P):
    lp = atlas_stage(base_lp, cq, cl, P)
    return _apply_glm_delta(lp, d_glm, _glm_top_mask(lp, labels, 0.30))


ATLAS_KINDS = {
    "poe": (["w_a", "w_b"], [(0, 1.5), (0, 1.5)], [0.2, 0.05], None),
    "poe_tied": (["w"], [(0, 1.5)], [0.2], LAMS),
    "agree_add": (["w_a", "w_b"], [(0, 1.5), (0, 1.5)], [0.2, 0.1], None),
    "agree_only": (["w_a", "w_b"], [(0, 1.5), (0, 1.5)], [0.25, 0.1], None),
    "agree_tied": (["w"], [(0, 1.5)], [0.25], LAMS),
    "ref": (["w_a"], [(0, 1.5)], [0.2], None),
}


def fit_atlas_kind(kind, base_lp, cq, cl, d_glm, y, fold, labels):
    """Nested fit: temperatures, thr, weights and lam on the training folds only."""
    names, bounds, w0, lams = ATLAS_KINDS[kind]
    post = np.zeros_like(base_lp)
    params = []
    for f in range(5):
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        a = fit_temperature(cq[tr], y[tr], lo=0.01, hi=200.0)
        b = fit_temperature(cl[tr], y[tr], lo=0.01, hi=200.0)
        thr = float(np.quantile(np.exp(base_lp[tr]).max(axis=1), COVER))
        best = None
        for lam in lams or (None,):
            P0 = {"kind": kind, "a": a, "b": b, "thr": thr}
            if lam is not None:
                P0["lam"] = lam

            def obj(w, _P0=P0, _tr=tr):
                P = {**_P0, **dict(zip(names, map(float, w), strict=True))}
                return nll_score(
                    v25_post(base_lp[_tr], cq[_tr], cl[_tr], d_glm[_tr], labels, P), y[_tr]
                )

            r = minimize(obj, np.array(w0), method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best[0]:
                best = (float(r.fun), {**P0, **dict(zip(names, map(float, r.x), strict=True))})
        P = best[1]
        post[va] = v25_post(base_lp[va], cq[va], cl[va], d_glm[va], labels, P)
        params.append(P)
    return post, params


# ---------------------------------------------------------------- clique stage
def clique_conf_stage(lp, cen, cols, a_cl, w, tau, scope):
    """Soft within-clique reweight where V25's top-2 is inside the clique and verifier is sure."""
    out = lp.copy()
    c = np.asarray(cols)
    top2 = np.argsort(-lp, axis=1, kind="stable")[:, :2]
    inside = np.isin(top2, c).all(axis=1)
    conf = np.exp(log_softmax(a_cl * cen)).max(axis=1)
    rows = np.flatnonzero(inside & (conf >= tau))
    if len(rows) == 0:
        return out
    if scope == "clique":
        base = lp[rows[:, None], c[None, :]]
        mass = logsumexp(base, axis=1, keepdims=True)
        upd = base + w * a_cl * cen[rows]
        upd = upd - logsumexp(upd, axis=1, keepdims=True)
        out[rows[:, None], c[None, :]] = mass + upd
    else:  # top2: only the two V25 candidates move; their joint mass is preserved
        t2 = top2[rows]
        pos = np.searchsorted(np.sort(c), t2)  # map class id -> column in cen
        order = np.argsort(c)
        pos = order[pos]
        s = a_cl * cen[rows[:, None], pos]
        s = s - s.mean(axis=1, keepdims=True)
        base = lp[rows[:, None], t2]
        mass = logsumexp(base, axis=1, keepdims=True)
        upd = base + w * s
        upd = upd - logsumexp(upd, axis=1, keepdims=True)
        out[rows[:, None], t2] = mass + upd
    return log_softmax(out)


def load_clique(name, ids, labels):
    p = (
        INTERIM_DATA_DIR
        / "deberta_clique_5fold_out"
        / "deberta_clique_5fold"
        / name
        / "oof_clique_logits.parquet"
    )
    df = pd.read_parquet(p).set_index("id").loc[ids]
    cl = list(CLIQUE_SPECS[name])
    raw = df[[f"logit__{c}" for c in cl]].to_numpy(dtype=np.float64)
    assert np.isfinite(raw).all()
    return [labels.index(c) for c in cl], raw - raw.mean(axis=1, keepdims=True)


def apply_cliques(lp, cliques, active, plist, scope, idx=None):
    cur = lp
    for c in active:
        cols, cen = cliques[c]
        cen_u = cen if idx is None else cen[idx]
        p = plist[c]
        cur = clique_conf_stage(cur, cen_u, cols, p["a"], p["w"], p["tau"], scope)
    return cur


def fit_clique_conf(ref_lp, cliques, active, y, fold, scope):
    nested = np.zeros_like(ref_lp)
    per_fold = []
    for f in range(5):
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        cur_tr, cur_va = ref_lp[tr], ref_lp[va]
        plist = {}
        for c in active:
            cols, cen = cliques[c]
            in_cl = tr[np.isin(y[tr], cols)]
            y_sub = np.array([cols.index(int(t)) for t in y[in_cl]])
            a_cl = fit_temperature(cen[in_cl], y_sub, lo=0.05, hi=10.0)
            best = None
            for tau in TAUS:

                def obj(w, _t=tau, _c=cur_tr, _cen=cen[tr], _cols=cols, _a=a_cl, _y=y[tr]):
                    return nll_score(
                        clique_conf_stage(_c, _cen, _cols, _a, float(w[0]), _t, scope), _y
                    )

                r = minimize(obj, np.array([0.3]), method="L-BFGS-B", bounds=[(0, 2.0)])
                if best is None or r.fun < best[0]:
                    best = (float(r.fun), tau, float(r.x[0]))
            plist[c] = {"a": a_cl, "tau": best[1], "w": best[2]}
            cur_tr = clique_conf_stage(cur_tr, cen[tr], cols, a_cl, best[2], best[1], scope)
            cur_va = clique_conf_stage(cur_va, cen[va], cols, a_cl, best[2], best[1], scope)
        nested[va] = cur_va
        per_fold.append(plist)
    return nested, per_fold


def mean_params(plist_folds):
    """Average numeric params over folds; categorical (kind/lam/tau) take the modal value."""
    out = {}
    for k in plist_folds[0]:
        vals = [p[k] for p in plist_folds]
        if isinstance(vals[0], str):
            out[k] = vals[0]
        elif k in ("lam", "tau"):
            out[k] = max(set(vals), key=vals.count)
        else:
            out[k] = float(np.mean(vals))
    return out


# ---------------------------------------------------------------- reporting helpers
def runtime_costs():
    ll3 = json.loads(
        (
            INTERIM_DATA_DIR
            / "atlas_llama3b_simpo_out"
            / "atlas_llama3b_simpo_5fold"
            / "meta.json"
        ).read_text()
    )
    q4 = json.loads(
        (INTERIM_DATA_DIR / "atlas_4b_5fold_out" / "atlas_4b_5fold" / "meta.json").read_text()
    )
    q4_eval = float(np.mean([q4["folds"][str(k)]["eval_s"] for k in range(5)]))
    l3_eval = float(np.mean([ll3["folds"][str(k)]["eval_s"] for k in range(5)]))
    passes = 540.0 * 18.0 / 2.0
    q_pp, l_pp = q4_eval / passes, l3_eval / passes
    # Same convention as tier_b1 _proj_min: 110 s load per model, x3 for the T4 test-time
    # factor already used by B1, 4,000 rows, avg candidate passes per row = COVER * K = 1.6.
    budget = COVER * K

    def mins(load, rate):
        return round((load + 3.0 * 4000.0 * budget * rate) / 60.0, 1)

    # DeBERTa: stage-2 train time is logged per fold (~171 s); fold wall time minus train time
    # leaves ~10 s to score one fold's 540 held-out rows. 4,000 test rows, one model per clique.
    deb_row_s = 10.0 / 540.0
    deb_one = 4000.0 * deb_row_s
    return {
        "v25_qwen4b_atlas_min": mins(110.0, q_pp),
        "llama3b_second_pass_extra_min": mins(110.0, l_pp),
        "poe_or_agree_total_atlas_min": mins(220.0, q_pp + l_pp),
        "agree_gated_note": (
            "agreement needs both scores on the same rows, so cost equals the dual; there is no "
            "saving unless Qwen is scored first and Llama only where Qwen's top-2 margin is small"
        ),
        "deberta_clique_one_model_min_per_clique": round((deb_one + 60.0) / 60.0, 1),
        "deberta_clique_two_cliques_single_model_min": round(2 * (deb_one + 60.0) / 60.0, 1),
        "deberta_clique_two_cliques_5fold_avg_min": round((10 * deb_one + 2 * 5 * 30.0) / 60.0, 1),
        "assumptions": {
            "qwen4b_s_per_pass": round(q_pp, 4),
            "llama3b_s_per_pass": round(l_pp, 4),
            "deberta_scoring_s_per_540_rows": 10.0,
            "deberta_model_load_s": 60.0,
            "note": "DeBERTa scoring time inferred from log wall time minus logged train seconds",
        },
    }


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    t0 = time.time()
    comp = _build_v25_components()
    v = comp["v"]
    labels, n_cls, words = comp["labels"], comp["n_cls"], comp["words"]
    y, fold = v.y, v.fold
    boot = make_prompt_bootstrap(v.prompt, draws)
    short60 = words < 60

    ll3_dir = INTERIM_DATA_DIR / "atlas_llama3b_simpo_out" / "atlas_llama3b_simpo_5fold"
    oof = pd.read_parquet(ll3_dir / "oof_atlas_scores.parquet").set_index("id").loc[v.ids]
    assert np.array_equal(oof["fold"].to_numpy(), fold)
    raw = oof[[f"clipped_ll__{c}" for c in labels]].to_numpy(dtype=np.float64)
    cl3 = raw - raw.mean(axis=1, keepdims=True)
    cq = comp["cen_at"]
    cliques = {n: load_clique(n, v.ids, labels) for n in ("gpt_core4", "claude_5way")}

    d_glm, d_drift, d_short10 = _fit_glm_oof(
        comp["x_pb"],
        comp["x_drift"],
        comp["col_names"],
        y,
        fold,
        labels,
        mode="hybrid_rbf_svc",
        llr_cap=2.0,
        w3=V18_GLM_W3,
    )

    bases = {"tfidf": comp["v24_tfidf"], "plain": comp["v24_plain"]}

    # stress cache (same construction as tier_b1)
    rng_s = np.random.default_rng(7)
    stress_cache = {}
    for st in STRESS_STRUCTURES[:3]:
        items = []
        for di in range(stress_draws):
            idx_s, grp_s = st.draw(y, v.prompt, v.text, n_cls, rng_s)
            q8_s = log_softmax(
                calibrate_native_rows(v.native["q8"], idx_s, grp_s, st.native_cent) / V18["q8"][1]
            )
            wm_s = log_softmax(
                calibrate_native_rows(v.native["wemm4"], idx_s, grp_s, st.native_cent)
                / V18["wemm4"][1]
            )
            lp_map_s = {
                **{m: comp["lp_base_p"][m][idx_s] for m in ("svm", "mbert", "q14", "gemma4")},
                "q8": q8_s,
                "wemm4": wm_s,
            }
            base_s = log_softmax(
                sum(comp["base_weights"][m] * lp_map_s[m] for m in comp["base_weights"])
            )
            items.append((idx_s, base_s, di % 3))
        stress_cache[st.name] = items

    rng_p = np.random.default_rng(2026)
    prior_draws = {
        ("uniform" if c is None else f"conc_{c:g}"): [
            _draw_prior_shift_indices(y, n_cls, c, 2000, rng_p) for _ in range(100)
        ]
        for c in CONCENTRATIONS
    }

    # ---- build every candidate as a "pipeline": fit -> oof, stress fn, short10 fn
    def make_atlas_pipeline(kind):
        res = {}
        for sp, base in bases.items():
            post, params = fit_atlas_kind(kind, base, cq, cl3, d_glm, y, fold, labels)
            res[sp] = {"oof": post, "P": mean_params(params), "folds": params}

        def stress_fn(st, idx_s, base_s, di3):
            P = res["tfidf" if st.native_cent else "plain"]["P"]
            return v25_post(base_s, cq[idx_s], cl3[idx_s], d_drift[di3][idx_s], labels, P)

        def short10_fn():
            P = res["tfidf"]["P"]
            return v25_post(bases["tfidf"], cq, cl3, d_short10, labels, P)

        return res, stress_fn, short10_fn

    def make_clique_pipeline(active, scope, ref_res):
        res = {}
        for sp in bases:
            nested, pf = fit_clique_conf(ref_res[sp]["oof"], cliques, active, y, fold, scope)
            mp = {c: mean_params([p[c] for p in pf]) for c in active}
            res[sp] = {"oof": nested, "P": mp, "folds": pf}

        def stress_fn(st, idx_s, base_s, di3, ref_post):
            mp = res["tfidf" if st.native_cent else "plain"]["P"]
            return apply_cliques(ref_post, cliques, active, mp, scope, idx_s)

        return res, stress_fn

    def evaluate(name, res, stress_post_fn, short10_post, ref):
        out = {}
        for sp in ("tfidf", "plain"):
            lp = res[sp]["oof"]
            pr = lp.argmax(1)
            rf = ref["res"][sp]["oof"]
            out[f"{sp}_ba"] = round(balanced_accuracy(y, pr, n_cls), 4)
            out[f"{sp}_ba_ci"] = paired_ci(y, pr, rf.argmax(1), n_cls, boot)
            out[f"{sp}_nll"] = round(nll_score(lp, y), 4)
            out[f"{sp}_nll_ci"] = _nll_paired_ci(lp, rf, y, boot)
        out["tfidf_min_rec"] = round(_min_class_recall(y, res["tfidf"]["oof"].argmax(1), n_cls), 4)
        # stress
        stress = {}
        for st in STRESS_STRUCTURES[:3]:
            dba = []
            bas = []
            for i, (idx_s, base_s, di3) in enumerate(stress_cache[st.name]):
                ps = stress_post_fn(st, i, idx_s, base_s, di3)
                rs = ref["stress_posts"][st.name][i]
                b1 = balanced_accuracy(y[idx_s], ps.argmax(1), n_cls)
                b0 = balanced_accuracy(y[idx_s], rs.argmax(1), n_cls)
                bas.append(b1)
                dba.append(b1 - b0)
            dba = np.asarray(dba)
            stress[st.name] = {
                "mean_ba": round(float(np.mean(bas)), 4),
                "delta_ba": round(float(dba.mean()), 4),
                "se": round(float(dba.std(ddof=1) / np.sqrt(len(dba))), 4),
            }
        stress["mean_drifted_ba"] = round(
            float(np.mean([stress[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
        )
        stress["mean_drifted_delta"] = round(
            float(np.mean([stress[s.name]["delta_ba"] for s in STRESS_STRUCTURES[:3]])), 4
        )
        out["stress"] = stress
        # prior shift (tfidf oof)
        pshift = {}
        pr_t = res["tfidf"]["oof"].argmax(1)
        pr_r = ref["res"]["tfidf"]["oof"].argmax(1)
        for pk, dlist in prior_draws.items():
            b, m, br, mr = [], [], [], []
            for idx in dlist:
                b.append(balanced_accuracy(y[idx], pr_t[idx], n_cls))
                m.append(_min_class_recall(y[idx], pr_t[idx], n_cls))
                br.append(balanced_accuracy(y[idx], pr_r[idx], n_cls))
                mr.append(_min_class_recall(y[idx], pr_r[idx], n_cls))
            pshift[pk] = {
                "ba": round(float(np.mean(b)), 4),
                "d_ba": round(float(np.mean(b) - np.mean(br)), 4),
                "min_rec": round(float(np.mean(m)), 4),
                "d_min_rec": round(float(np.mean(m) - np.mean(mr)), 4),
            }
        out["prior_shift"] = pshift
        # short passages
        p10 = short10_post.argmax(1)
        r10 = ref["short10"].argmax(1)
        out["short60_ba"] = round(balanced_accuracy(y[short60], pr_t[short60], n_cls), 4)
        out["short60_d_ba"] = round(
            balanced_accuracy(y[short60], pr_t[short60], n_cls)
            - balanced_accuracy(y[short60], pr_r[short60], n_cls),
            4,
        )
        out["ood_short10_ba"] = round(balanced_accuracy(y, p10, n_cls), 4)
        out["ood_short10_d_ba"] = round(
            balanced_accuracy(y, p10, n_cls) - balanced_accuracy(y, r10, n_cls), 4
        )
        out["params_tfidf"] = res["tfidf"]["P"]
        out["params_plain"] = res["plain"]["P"]
        return out

    results = {}

    # reference: V25
    ref_res, ref_stress_fn, ref_short10_fn = make_atlas_pipeline("ref")
    ref = {
        "res": ref_res,
        "short10": ref_short10_fn(),
        "stress_posts": {
            st.name: [ref_stress_fn(st, idx_s, base_s, di3) for idx_s, base_s, di3 in items]
            for st, items in ((s, stress_cache[s.name]) for s in STRESS_STRUCTURES[:3])
        },
    }
    logger.info(
        f"[V25 ref] tfidf={balanced_accuracy(y, ref_res['tfidf']['oof'].argmax(1), n_cls):.4f} "
        f"plain={balanced_accuracy(y, ref_res['plain']['oof'].argmax(1), n_cls):.4f} "
        "(expect 0.7572 / 0.7424)"
    )
    results["v25_ref"] = {
        "tfidf_ba": round(balanced_accuracy(y, ref_res["tfidf"]["oof"].argmax(1), n_cls), 4),
        "plain_ba": round(balanced_accuracy(y, ref_res["plain"]["oof"].argmax(1), n_cls), 4),
        "tfidf_nll": round(nll_score(ref_res["tfidf"]["oof"], y), 4),
        "params_tfidf": ref_res["tfidf"]["P"],
    }

    def log_res(n, r):
        logger.info(
            f"[{n}] tfidf={r['tfidf_ba']:.4f} ({r['tfidf_ba_ci']['delta']:+.4f}) "
            f"plain={r['plain_ba']:.4f} ({r['plain_ba_ci']['delta']:+.4f}) "
            f"nll_d={r['tfidf_nll_ci']['delta']:+.4f} drift_d={r['stress']['mean_drifted_delta']:+.4f}"
        )

    cand = {}
    for kind in ("poe", "poe_tied", "agree_add", "agree_only", "agree_tied"):
        res, sfn, s10 = make_atlas_pipeline(kind)

        def spf(st, i, idx_s, base_s, di3, _f=sfn):
            return _f(st, idx_s, base_s, di3)

        r = evaluate(kind, res, spf, s10(), ref)
        results[kind] = r
        cand[kind] = (res, sfn)
        log_res(kind, r)

    # clique variants on V25
    for scope in ("top2", "clique"):
        for tag, active in (
            ("gpt", ["gpt_core4"]),
            ("claude", ["claude_5way"]),
            ("both", ["gpt_core4", "claude_5way"]),
        ):
            if scope == "clique" and tag != "both":
                continue
            res, sfn = make_clique_pipeline(active, scope, ref_res)

            def spf(st, i, idx_s, base_s, di3, _f=sfn):
                return _f(st, idx_s, base_s, di3, ref["stress_posts"][st.name][i])

            mp = res["tfidf"]["P"]
            s10 = apply_cliques(ref["short10"], cliques, active, mp, scope)
            name = f"clq_{scope}_conf_{tag}"
            r = evaluate(name, res, spf, s10, ref)
            results[name] = r
            log_res(name, r)

    results["runtime_min_4000_rows"] = runtime_costs()
    results["elapsed_s"] = round(time.time() - t0, 1)
    out_path = REPORTS_DIR / "v27_ws04_second_reranker.json"
    out_path.write_text(json.dumps(results, indent=2, default=float) + "\n")
    logger.info(f"Wrote {out_path} in {results['elapsed_s']}s")


if __name__ == "__main__":
    app()
