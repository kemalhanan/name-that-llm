"""V27 ws03: does a different ATLAS-4B operating point beat V25's (top4, 40% budget) robustly?

V25's ATLAS-4B stage (`clipped_ll`, `pre_glm`, top-4 candidates on the 40% least-confident passages,
w=0.25, alpha=41.96) was the only real public gain (+0.006). The stored 5-fold output
`data/interim/atlas_4b_5fold_out/atlas_4b_5fold/oof_atlas_scores.parquet` holds ATLAS scores for
**all 18 classes of all 2,699 OOF passages**, so any k, budget, weight, alpha, placement and routing
criterion is simulable offline. What is not simulable: the test-time 5-model average (each passage
is scored by five fold models there, once per OOF row here), and ATLAS on truncated text.

Method, all under `GroupKFold(5)` by `prompt_id` with the existing folds:

* Stage A: a grid of (placement, k, criterion, budget fraction) is run with nested CV. In each outer
  fold alpha comes from `fit_temperature` and w from NLL on the training folds only. Routing
  thresholds are training-fold quantiles, as in V25.
* Stage A2: the discrete config is chosen per outer fold by training-fold NLL, within a test-time
  cost cap (passes per row), so the choice never sees the held-out fold.
* Stage B: a shortlist is run through the V25 gate: paired 2,000-prompt bootstrap CIs, three
  drifted `STRESS_STRUCTURES` (rank-based routing inside each draw, as the notebook routes), five
  Dirichlet prior shifts, four length/confidence shifts, and the <10-token GLM clamp.

Anything marked `same_oof_selected` was picked on the OOF it is scored on: treat it as optimistic.

    uv run python -m name_that_llm.modeling.v27_ws03_atlas_budget
"""

from collections import Counter
import json
import time

from joblib import Parallel, delayed
from loguru import logger
import numpy as np
from scipy.optimize import minimize
import typer

from name_that_llm.config import REPORTS_DIR
from name_that_llm.modeling.ambiguity_audit import (
    V18_GLM_W3,
    _apply_glm_delta,
    _glm_top_mask,
)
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
    _v25_pre_glm_and_post,
)

app = typer.Typer()

KS = (2, 3, 4, 5, 6)
COVERS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8)
CRITS = ("top1", "margin", "entropy")
PLACEMENTS = ("pre_glm", "post_glm")
# V25 measured estimate: 1.60 passes/row on 4,000 rows = 43 min on 2xT4 (tier_a_v25_eval A3b).
MIN_PER_PASS_ROW_4K = 43.0 / 1.60
V25_KEY = ("pre_glm", 4, "top1", 0.4)
BUDGETS = {"le_1.2": 1.2, "le_1.6_v25": 1.6, "le_2.4": 2.4, "le_3.2": 3.2}


# ---------------------------------------------------------------------------------------------
# ATLAS update
# ---------------------------------------------------------------------------------------------
def route_score(lp: np.ndarray, crit: str) -> np.ndarray:
    """Lower = harder = more likely to be routed to ATLAS."""
    p = np.exp(lp)
    if crit == "top1":
        return p.max(axis=1)
    if crit == "margin":
        s = -np.sort(-p, axis=1)
        return s[:, 0] - s[:, 1]
    if crit == "entropy":
        return (p * lp).sum(axis=1)
    raise ValueError(crit)


def route_mask(score: np.ndarray, cover: float, thr: float | None) -> np.ndarray:
    """Train-fold threshold when `thr` is given, else rank-based on this batch (the notebook)."""
    if cover >= 1.0:
        return np.ones(len(score), dtype=bool)
    if thr is not None:
        return score <= thr
    n_sel = max(1, round(cover * len(score)))
    m = np.zeros(len(score), dtype=bool)
    m[np.argsort(score, kind="stable")[:n_sel]] = True
    return m


def atlas_topk(
    lp: np.ndarray, cen: np.ndarray, alpha: float, w: float, k: int, sel: np.ndarray
) -> np.ndarray:
    if k >= lp.shape[1]:
        return log_softmax(lp + w * log_softmax(alpha * cen))
    out = lp.copy()
    rows = np.flatnonzero(sel)
    if len(rows):
        cols = np.argsort(-lp[rows], axis=1, kind="stable")[:, :k]
        sub = alpha * cen[rows[:, None], cols]
        sub = sub - sub.mean(axis=1, keepdims=True)
        out[rows[:, None], cols] += w * sub
    return log_softmax(out)


def final_lp(
    base: np.ndarray,
    cen: np.ndarray,
    d: np.ndarray,
    labels: list[str],
    key: tuple,
    alpha: float,
    w: float,
    thr: float | None,
) -> np.ndarray:
    placement, k, crit, cover = key
    if placement == "pre_glm":
        sel = route_mask(route_score(base, crit), cover, thr)
        lp = atlas_topk(base, cen, alpha, w, k, sel)
        return _apply_glm_delta(lp, d, _glm_top_mask(lp, labels, 0.30))
    ref = _apply_glm_delta(base, d, _glm_top_mask(base, labels, 0.30))
    sel = route_mask(route_score(ref, crit), cover, thr)
    return atlas_topk(ref, cen, alpha, w, k, sel)


def nested_fit(
    base: np.ndarray,
    cen: np.ndarray,
    d: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    key: tuple,
    alphas: list[float],
) -> dict:
    """Nested outer-fold fit of w (and thr) for one config; alpha comes from `alphas`."""
    placement, _k, crit, cover = key
    ref_basis = base
    if placement == "post_glm":
        ref_basis = _apply_glm_delta(base, d, _glm_top_mask(base, labels, 0.30))
    score = route_score(ref_basis, crit)
    nested = np.zeros(base.shape, dtype=np.float32)
    params = []
    for f in range(5):
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        a = alphas[f]
        thr = float(np.quantile(score[tr], cover)) if cover < 1.0 else None

        def _pred(rows, wv, _a=a, _thr=thr):
            return final_lp(base[rows], cen[rows], d[rows], labels, key, _a, wv, _thr)

        res = minimize(
            lambda wv, _tr=tr, _p=_pred: nll_score(_p(_tr, float(wv[0])), y[_tr]),
            np.array([0.2]),
            method="L-BFGS-B",
            bounds=[(0.0, 1.5)],
        )
        w_opt = float(res.x[0])
        nested[va] = _pred(va, w_opt)
        params.append({"alpha": a, "w": w_opt, "thr": thr, "train_nll": float(res.fun)})
    return {"key": key, "nested": nested, "params": params}


def passes_per_row(key: tuple) -> float:
    _, k, _, cover = key
    return float(min(k, 18) * cover)


def key_name(key: tuple) -> str:
    return f"{key[0]}|k{key[1]}|{key[2]}|b{key[3]:g}"


def ba(y, lp, n_cls):
    return balanced_accuracy(y, lp.argmax(1), n_cls)


def gate_vs_ref(y, cand, ref, n_cls, boot) -> dict:
    return {
        "ba": round(ba(y, cand, n_cls), 4),
        "ba_ci": paired_ci(y, cand.argmax(1), ref.argmax(1), n_cls, boot),
        "nll": round(nll_score(cand, y), 4),
        "nll_ci": _nll_paired_ci(cand, ref, y, boot),
    }


def _mean_params(res: dict) -> tuple[float, float]:
    return (
        float(np.mean([p["alpha"] for p in res["params"]])),
        float(np.mean([p["w"] for p in res["params"]])),
    )


def _draw_shift_indices(y, weight, n_cls, n_draw, rng):
    """Class-balanced draw where rows within a class are sampled with probability ~ weight."""
    per = n_draw // n_cls
    out = []
    for c in range(n_cls):
        idx = np.flatnonzero(y == c)
        p = weight[idx] / weight[idx].sum()
        out.append(rng.choice(idx, size=per, replace=True, p=p))
    return np.concatenate(out)


# ---------------------------------------------------------------------------------------------
@app.command()
def main(draws: int = 2000, stress_draws: int = 200, n_jobs: int = 4):
    t0 = time.time()
    comp = _build_v25_components()
    v = comp["v"]
    labels, n_cls, words = comp["labels"], comp["n_cls"], comp["words"]
    y, fold = v.y, v.fold
    cen = comp["cen_at"]
    boot = make_prompt_bootstrap(v.prompt, draws)
    d_glm, d_drift, d_s10 = _fit_glm_oof(
        comp["x_pb"], comp["x_drift"], comp["col_names"], y, fold, labels, w3=V18_GLM_W3
    )
    bases = {"plain": comp["v24_plain"], "tfidf": comp["v24_tfidf"]}
    alphas = [fit_temperature(cen[fold != f], y[fold != f], lo=0.01, hi=200.0) for f in range(5)]

    refs, ref_params = {}, {}
    for bn, base in bases.items():
        _, _, nested_post, fp = _v25_pre_glm_and_post(base, cen, d_glm, y, fold, labels)
        refs[bn], ref_params[bn] = nested_post, fp
    assert abs(ba(y, refs["tfidf"], n_cls) - 0.7572) <= 0.0005
    assert abs(ba(y, refs["plain"], n_cls) - 0.7424) <= 0.0005
    logger.info(
        f"V25 parity ok: tfidf {ba(y, refs['tfidf'], n_cls):.4f} plain {ba(y, refs['plain'], n_cls):.4f}"
    )

    # ---------------- Stage A: nested grid ----------------
    keys = []
    for pl in PLACEMENTS:
        for k in KS:
            keys.append((pl, k, "top1", 1.0))
            for crit in CRITS:
                for cv in COVERS:
                    keys.append((pl, k, crit, cv))
        keys.append((pl, 18, "top1", 1.0))
    logger.info(f"Stage A: {len(keys)} configs x 2 bases")
    grid = {}
    for bn, base in bases.items():
        outs = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(nested_fit)(base, cen, d_glm, y, fold, labels, kk, alphas) for kk in keys
        )
        grid[bn] = {o["key"]: o for o in outs}
        logger.info(f"  {bn} grid done at {time.time() - t0:.0f}s")
    # parity: grid V25 config reproduces the reference
    for bn in bases:
        assert abs(ba(y, grid[bn][V25_KEY]["nested"], n_cls) - ba(y, refs[bn], n_cls)) < 0.0015, bn

    def row_summary(bn: str, key: tuple) -> dict:
        r = grid[bn][key]
        lp = r["nested"].astype(np.float64)
        al, wm = _mean_params(r)
        return {
            "config": key_name(key),
            "passes_per_row": round(passes_per_row(key), 3),
            "est_min_4k": round(passes_per_row(key) * MIN_PER_PASS_ROW_4K, 1),
            "mean_alpha": round(al, 2),
            "mean_w": round(wm, 3),
            "ba": round(ba(y, lp, n_cls), 4),
            "d_ba_vs_v25": round(ba(y, lp, n_cls) - ba(y, refs[bn], n_cls), 4),
            "nll": round(nll_score(lp, y), 4),
            "d_nll_vs_v25": round(nll_score(lp, y) - nll_score(refs[bn], y), 4),
        }

    full_table = {bn: [row_summary(bn, kk) for kk in keys] for bn in bases}

    # ---------------- Stage A2: nested config selection under a cost cap ----------------
    selection = {}
    selected_lp = {}
    for bname_b, cap in BUDGETS.items():
        for bn in bases:
            allowed = [kk for kk in keys if passes_per_row(kk) <= cap + 1e-9]
            nested = np.zeros_like(refs[bn])
            chosen = []
            for f in range(5):
                best = min(allowed, key=lambda kk, _f=f: grid[bn][kk]["params"][_f]["train_nll"])
                chosen.append(best)
                va = fold == f
                nested[va] = grid[bn][best]["nested"][va]
            selected_lp[(bname_b, bn)] = nested
            selection.setdefault(bname_b, {})[bn] = {
                "chosen_per_fold": [key_name(c) for c in chosen],
                "est_min_4k_max": round(
                    max(passes_per_row(c) for c in chosen) * MIN_PER_PASS_ROW_4K, 1
                ),
                **gate_vs_ref(y, nested, refs[bn], n_cls, boot),
            }
            logger.info(
                f"  select {bname_b} {bn}: BA {selection[bname_b][bn]['ba']:.4f} "
                f"d={selection[bname_b][bn]['ba_ci']['delta']:+.4f} {chosen[0]}"
            )

    # ---------------- Shortlist ----------------
    short = {V25_KEY: "v25"}
    for pl in PLACEMENTS:
        for k in KS:
            short.setdefault((pl, k, "top1", 0.4), f"onefactor_k{k}_{pl}")
    for cv in COVERS:
        short.setdefault(("pre_glm", 4, "top1", cv), f"onefactor_cover{cv:g}")
    for crit in CRITS:
        short.setdefault(("pre_glm", 4, crit, 0.4), f"onefactor_crit_{crit}")
    short.setdefault(("pre_glm", 18, "top1", 1.0), "full18_cost_infeasible")
    for bname_b, sel in selection.items():
        modal = Counter(sel["plain"]["chosen_per_fold"] + sel["tfidf"]["chosen_per_fold"])
        name = modal.most_common(1)[0][0]
        kk = next(k_ for k_ in keys if key_name(k_) == name)
        short.setdefault(kk, f"nested_modal_{bname_b}")
    # same-OOF best by NLL gain under the V25 cost cap, both bases summed
    capped = [kk for kk in keys if passes_per_row(kk) <= 1.6 + 1e-9 and kk != V25_KEY]
    capped.sort(
        key=lambda kk: sum(nll_score(grid[bn][kk]["nested"].astype(np.float64), y) for bn in bases)
    )
    for i, kk in enumerate(capped[:3]):
        short.setdefault(kk, f"same_oof_selected_nll_rank{i + 1}_cap1.6")
    capped.sort(key=lambda kk: -sum(ba(y, grid[bn][kk]["nested"], n_cls) for bn in bases))
    for i, kk in enumerate(capped[:3]):
        short.setdefault(kk, f"same_oof_selected_ba_rank{i + 1}_cap1.6")
    logger.info(f"Stage B shortlist: {len(short)} configs")

    # ---------------- Stage B caches ----------------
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
            lp_map = {m: comp["lp_base_p"][m][idx_s] for m in comp["base_weights"]}
            lp_map["q8"], lp_map["wemm4"] = q8_s, wm_s
            base_s = log_softmax(sum(comp["base_weights"][m] * lp_map[m] for m in lp_map))
            items.append((idx_s, base_s, d_drift[di % 3][idx_s], cen[idx_s]))
        stress_cache[st.name] = items

    rng_p = np.random.default_rng(2026)
    prior_draws = {
        ("uniform" if c is None else f"conc_{c:g}"): [
            _draw_prior_shift_indices(y, n_cls, c, 2000, rng_p) for _ in range(100)
        ]
        for c in CONCENTRATIONS
    }
    rng_l = np.random.default_rng(99)
    lw = (np.log(words) - np.log(words).mean()) / np.log(words).std()
    conf = np.exp(comp["v24_plain"]).max(1)
    cz = (conf - conf.mean()) / conf.std()
    shift_w = {
        "short_heavy": np.exp(-1.5 * lw),
        "long_heavy": np.exp(1.5 * lw),
        "low_conf_heavy": np.exp(-1.5 * cz),
        "high_conf_heavy": np.exp(1.5 * cz),
    }
    shift_draws = {
        nm: [_draw_shift_indices(y, w_, n_cls, 2000, rng_l) for _ in range(100)]
        for nm, w_ in shift_w.items()
    }

    def stress_ba(key: tuple, al: float, wv: float) -> dict:
        out = {}
        for st in STRESS_STRUCTURES[:3]:
            bas = []
            for idx_s, base_s, d_s, cen_s in stress_cache[st.name]:
                lp = final_lp(base_s, cen_s, d_s, labels, key, al, wv, None)
                bas.append(balanced_accuracy(y[idx_s], lp.argmax(1), n_cls))
            out[st.name] = np.asarray(bas)
        return out

    ref_al, ref_w = _mean_params(grid["plain"][V25_KEY])
    ref_stress = stress_ba(V25_KEY, ref_al, ref_w)

    def eval_cfg(key: tuple, tag: str) -> dict:
        res = {"tag": tag, "config": key_name(key)}
        res["passes_per_row"] = round(passes_per_row(key), 3)
        res["est_min_4k"] = round(passes_per_row(key) * MIN_PER_PASS_ROW_4K, 1)
        for bn in bases:
            r = grid[bn][key]
            res[f"oof_{bn}"] = {
                **gate_vs_ref(y, r["nested"].astype(np.float64), refs[bn], n_cls, boot),
                "mean_alpha": round(_mean_params(r)[0], 2),
                "mean_w": round(_mean_params(r)[1], 3),
                "std_w": round(float(np.std([p["w"] for p in r["params"]])), 3),
            }
        al, wv = _mean_params(grid["plain"][key])
        st_res = stress_ba(key, al, wv)
        stress = {}
        for nm, arr in st_res.items():
            dl = arr - ref_stress[nm]
            stress[nm] = {
                "ba": round(float(arr.mean()), 4),
                "delta": round(float(dl.mean()), 4),
                "se": round(float(dl.std(ddof=1) / np.sqrt(len(dl))), 4),
            }
        stress["mean_drifted_delta"] = round(
            float(np.mean([stress[nm]["delta"] for nm in st_res])), 4
        )
        res["stress_vs_v25"] = stress
        # prior shift and length/confidence shift on the nested OOF predictions
        for bn in bases:
            cand, ref = grid[bn][key]["nested"].astype(np.float64), refs[bn]
            pr = {}
            for pk, dl_ in prior_draws.items():
                db, mr = [], []
                for idx in dl_:
                    pc, pr_ = cand[idx].argmax(1), ref[idx].argmax(1)
                    db.append(
                        balanced_accuracy(y[idx], pc, n_cls)
                        - balanced_accuracy(y[idx], pr_, n_cls)
                    )
                    mr.append(
                        _min_class_recall(y[idx], pc, n_cls)
                        - _min_class_recall(y[idx], pr_, n_cls)
                    )
                pr[pk] = {
                    "d_ba": round(float(np.mean(db)), 4),
                    "se": round(float(np.std(db, ddof=1) / np.sqrt(len(db))), 4),
                    "d_min_recall": round(float(np.mean(mr)), 4),
                }
            res[f"prior_shift_{bn}"] = pr
            sh = {}
            for nm, dl_ in shift_draws.items():
                db = [
                    balanced_accuracy(y[idx], cand[idx].argmax(1), n_cls)
                    - balanced_accuracy(y[idx], ref[idx].argmax(1), n_cls)
                    for idx in dl_
                ]
                sh[nm] = {
                    "d_ba": round(float(np.mean(db)), 4),
                    "se": round(float(np.std(db, ddof=1) / np.sqrt(len(db))), 4),
                }
            res[f"length_conf_shift_{bn}"] = sh
        # <10-token OOD clamp: GLM sees the clamp, ATLAS scores stay (cannot be re-scored offline)
        s10 = {}
        for bn in bases:
            r = grid[bn][key]
            lp_c = np.zeros_like(refs[bn])
            lp_r = np.zeros_like(refs[bn])
            for f in range(5):
                va = np.flatnonzero(fold == f)
                p = r["params"][f]
                lp_c[va] = final_lp(
                    bases[bn][va], cen[va], d_s10[va], labels, key, p["alpha"], p["w"], p["thr"]
                )
                pv = grid[bn][V25_KEY]["params"][f]
                lp_r[va] = final_lp(
                    bases[bn][va],
                    cen[va],
                    d_s10[va],
                    labels,
                    V25_KEY,
                    pv["alpha"],
                    pv["w"],
                    pv["thr"],
                )
            s10[bn] = round(ba(y, lp_c, n_cls) - ba(y, lp_r, n_cls), 4)
        res["ood_short10_d_ba_vs_v25"] = s10
        # gate flags
        d_plain = res["oof_plain"]["ba_ci"]
        d_tf = res["oof_tfidf"]["ba_ci"]
        gain_ok = d_plain["delta"] >= 0.005 and d_tf["delta"] >= 0.005
        ci_ok = d_plain["lo"] > 0 or d_tf["lo"] > 0
        losses = [stress[nm]["delta"] < -stress[nm]["se"] for nm in st_res]
        for bn in bases:
            losses += [x["d_ba"] < -x["se"] for x in res[f"prior_shift_{bn}"].values()]
            losses += [x["d_ba"] < -x["se"] for x in res[f"length_conf_shift_{bn}"].values()]
        res["gate"] = {
            "plain_and_tfidf_gain_ge_0.005": bool(gain_ok),
            "ci_lo_above_0_on_one": bool(ci_ok),
            "no_shift_loses_more_than_1se": bool(not any(losses)),
            "promotable_vs_v25": bool(gain_ok and ci_ok and not any(losses)),
        }
        return res

    shortlist_out = []
    for kk, tag in short.items():
        shortlist_out.append(eval_cfg(kk, tag))
        g = shortlist_out[-1]
        logger.info(
            f"  {tag:40s} {g['config']:24s} dplain {g['oof_plain']['ba_ci']['delta']:+.4f} "
            f"dtf {g['oof_tfidf']['ba_ci']['delta']:+.4f} drift {g['stress_vs_v25']['mean_drifted_delta']:+.4f}"
        )

    # fixed-weight sensitivity on V25's config (alpha per fold, w fixed; strength = w*alpha)
    wsweep = []
    for wf in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.60):
        row = {"w_fixed": wf}
        for bn, base in bases.items():
            lp = np.zeros_like(refs[bn])
            for f in range(5):
                va = np.flatnonzero(fold == f)
                p = grid[bn][V25_KEY]["params"][f]
                lp[va] = final_lp(
                    base[va], cen[va], d_glm[va], labels, V25_KEY, p["alpha"], wf, p["thr"]
                )
            row[f"{bn}_ba"] = round(ba(y, lp, n_cls), 4)
            row[f"{bn}_d_ba"] = round(ba(y, lp, n_cls) - ba(y, refs[bn], n_cls), 4)
            row[f"{bn}_nll"] = round(nll_score(lp, y), 4)
        wsweep.append(row)

    out = {
        "note": (
            "ATLAS-4B OOF scores exist for all 18 classes of all 2,699 passages, so every k/budget "
            "is simulable. Not simulable: the test-time 5-model average and ATLAS on truncated text. "
            "est_min_4k assumes 43 min per 1.6 passes/row on 4,000 rows (V25 estimate)."
        ),
        "v25_reference": {
            "tfidf_ba": round(ba(y, refs["tfidf"], n_cls), 4),
            "plain_ba": round(ba(y, refs["plain"], n_cls), 4),
            "fold_params_plain": ref_params["plain"],
        },
        "selection_nested_under_cost_cap": selection,
        "shortlist_gate": shortlist_out,
        "fixed_weight_sweep_v25_config": wsweep,
        "stage_a_grid_nested": full_table,
        "elapsed_s": round(time.time() - t0, 1),
    }
    p = REPORTS_DIR / "v27_ws03_atlas_budget.json"
    p.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    logger.success(f"Wrote {p} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    app()
