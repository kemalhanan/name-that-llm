"""V27 ws01: judge the 5-fold ATLAS-8B GenCE reranker against V25 in three roles.

ATLAS-8B (``Qwen3-8B-Base`` soft-prompt generative likelihood, GenCE stage 2; trained by
``kaggle_atlas_train.py --variant qwen8b-gence``) is the bigger sibling of V25's ATLAS-4B
(``clipped_ll``, ``pre_glm``, ``top4_budget40``). This script fits each role 5-fold nested on
the existing ``GroupKFold(5)`` by ``prompt_id`` folds, exactly as V25 fits ATLAS-4B (per-fold
``alpha`` by NLL, ``thr`` = 40% top-1 quantile, ``w`` by post-GLM NLL), then runs the V27 gate
from ``references/2026-12-19-v27-agent-brief.md``:

* ``replace``: ATLAS-8B instead of ATLAS-4B (top-4 of the 40% least confident rows).
* ``average``: one top-4 update from ``0.5 * (a4 * cen4 + a8 * cen8)`` (same candidate rows).
* ``second_k2`` / ``second_k4``: V25's ATLAS-4B update first, then ATLAS-8B on the top-2 / top-4
  of the 40% least confident rows of that updated blend, with its own nested weight.

Every role is reported against the nested V25 (0.7572 TF-IDF / 0.7424 plain, asserted): BA with
paired 2,000-prompt bootstrap CIs, post-blend NLL CIs, the three drifted ``STRESS_STRUCTURES``
(native rows recalibrated per draw), Dirichlet prior shifts (BA, minimum recall), and length
shift (GLM columns clamped to ``<10`` tokens; ``<100`` / ``>=100``-word batches).

``--dry-run`` scores the ATLAS-4B OOF in the 8B slot: ``replace`` and ``average`` must then equal
V25 exactly, which proves the harness. Collect the real OOF first (see the module docstring of
``kaggle_atlas_train.py``) into ``data/interim/atlas_qwen8b_gence_5fold_out/``.

    uv run python -m name_that_llm.modeling.v27_ws01_atlas8b_eval --dry-run
    uv run python -m name_that_llm.modeling.v27_ws01_atlas8b_eval
"""

import json
from pathlib import Path
import time

from loguru import logger
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import typer

from name_that_llm.config import INTERIM_DATA_DIR, REPORTS_DIR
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
    _build_v25_components,
    _draw_prior_shift_indices,
    _fit_glm_oof,
    _min_class_recall,
    _nll_paired_ci,
)

app = typer.Typer()

ATLAS8B_DIR = INTERIM_DATA_DIR / "atlas_qwen8b_gence_5fold_out" / "atlas_qwen8b_gence_5fold"
ATLAS4B_DIR = INTERIM_DATA_DIR / "atlas_4b_5fold_out" / "atlas_4b_5fold"
TOPK, COVER = 4, 0.40  # V25 top4_budget40
ROLES = ("replace", "average", "second_k2", "second_k4")

# Test-time model, 4,000 hidden-test rows. V25's ATLAS-4B: 0.40 x 4 = 1.60 passes/row/fold, folds
# 0-2 on GPU 0 and 3-4 on GPU 1 -> 3 x 6,400 passes on one T4 ~= 43 min (tier_a_v25_eval A3b).
# Measured wall seconds per (passage, class) pass on 2x T4: ATLAS-4B OOF scoring 622 s for
# 540 x 18 passes (DDP, both GPUs) = 0.064 s. Qwen3-8B does not fit one T4 in fp16, so it runs
# layer-split over both GPUs as ONE worker scoring all 5 folds; its per-pass wall cost is taken
# from the 8B fold meta (eval_s) when present, else from the stage-1 step-time ratio
# 11.65 s / 3.20 s = 3.64 x the 4B rate (both global_bs 16 on 2x T4).
TEST_ROWS = 4000
T4B_PASS_S = 622.3 / (540 * 18)
STEP_RATIO_8B = 11.65 / 3.20
LOAD_MIN_8B = 3.0
ATLAS8B_DIR_OPT = typer.Option(ATLAS8B_DIR, help="Folder holding oof_atlas_scores.parquet.")


def _load_cen(path: Path, v) -> np.ndarray:
    df = pd.read_parquet(path)
    df["id"] = df["id"].astype(str)
    missing = set(map(str, v.ids)) - set(df["id"])
    assert not missing, f"{path} lacks {len(missing)} OOF rows (folds {sorted(df.fold.unique())})"
    df = df.set_index("id").loc[[str(i) for i in v.ids]]
    assert np.array_equal(df["fold"].to_numpy(), v.fold), f"Fold mismatch in {path}"
    raw = df[[f"clipped_ll__{c}" for c in v.labels]].to_numpy(dtype=np.float64)
    assert np.isfinite(raw).all(), f"Non-finite clipped_ll in {path}"
    return raw - raw.mean(axis=1, keepdims=True)


def _fit_w(pred_fn, rows: np.ndarray, y: np.ndarray, w0: float = 0.20) -> float:
    res = minimize(
        lambda w: nll_score(pred_fn(rows, float(w[0])), y[rows]),
        np.array([w0]),
        method="L-BFGS-B",
        bounds=[(0.0, 1.5)],
    )
    return float(res.x[0])


def fit_role(role: str, base_lp, cen4, cen8, d_glm, y, fold, labels) -> list[dict]:
    """Nested per-fold parameters for ``role`` (``ref`` reproduces V25)."""
    uncert = np.exp(base_lp).max(axis=1)
    params = []
    for f in range(5):
        tr = np.flatnonzero(fold != f)
        thr = float(np.quantile(uncert[tr], COVER))
        a4 = fit_temperature(cen4[tr], y[tr], lo=0.01, hi=200.0)
        p = {"thr": thr, "a4": a4}
        if role in ("ref", "replace", "average"):
            if role == "ref":
                comb = cen4
            elif role == "replace":
                comb = cen8
            else:
                p["a8"] = fit_temperature(cen8[tr], y[tr], lo=0.01, hi=200.0)
                comb = 0.5 * (a4 * cen4 + p["a8"] * cen8)
            a = fit_temperature(comb[tr], y[tr], lo=0.01, hi=200.0)

            def _pred(rows, w, _a=a, _c=comb, _t=thr):
                lp = apply_atlas_update(base_lp[rows], _c[rows], _a, w, TOPK, COVER, _t)
                return _apply_glm_delta(lp, d_glm[rows], _glm_top_mask(lp, labels, 0.30))

            p.update(a=a, w=_fit_w(_pred, tr, y))
        else:
            # Stage A: V25's own fold parameters for ATLAS-4B.
            ref = fit_role_single_fold("ref", base_lp, cen4, d_glm, y, tr, labels, thr, a4)
            lp_a = apply_atlas_update(base_lp, cen4, a4, ref, TOPK, COVER, thr)
            k2 = 2 if role == "second_k2" else 4
            thr2 = float(np.quantile(np.exp(lp_a[tr]).max(axis=1), COVER))
            a8 = fit_temperature(cen8[tr], y[tr], lo=0.01, hi=200.0)

            def _pred2(rows, w, _a=a8, _t=thr2, _k=k2, _lp=lp_a):
                lp = apply_atlas_update(_lp[rows], cen8[rows], _a, w, _k, COVER, _t)
                return _apply_glm_delta(lp, d_glm[rows], _glm_top_mask(lp, labels, 0.30))

            p.update(a=a4, w=ref, thr2=thr2, a8=a8, k2=k2, w8=_fit_w(_pred2, tr, y, 0.10))
        params.append(p)
    return params


def fit_role_single_fold(role, base_lp, cen4, d_glm, y, tr, labels, thr, a4) -> float:
    """V25's nested ATLAS-4B weight on training rows ``tr``."""
    del role

    def _pred(rows, w):
        lp = apply_atlas_update(base_lp[rows], cen4[rows], a4, w, TOPK, COVER, thr)
        return _apply_glm_delta(lp, d_glm[rows], _glm_top_mask(lp, labels, 0.30))

    return _fit_w(_pred, tr, y)


def apply_role(role, params, base_lp, cen4, cen8, d_glm, fold_rows, labels) -> np.ndarray:
    """Pre-GLM ATLAS update per row fold, then the GLM top-30% delta on this batch."""
    pre = np.empty_like(base_lp)
    for f in range(5):
        r = np.flatnonzero(fold_rows == f)
        if not len(r):
            continue
        p = params[f]
        if role in ("ref", "replace", "average"):
            if role == "ref":
                comb = cen4[r]
            elif role == "replace":
                comb = cen8[r]
            else:
                comb = 0.5 * (p["a4"] * cen4[r] + p["a8"] * cen8[r])
            pre[r] = apply_atlas_update(base_lp[r], comb, p["a"], p["w"], TOPK, COVER, p["thr"])
        else:
            lp_a = apply_atlas_update(base_lp[r], cen4[r], p["a"], p["w"], TOPK, COVER, p["thr"])
            pre[r] = apply_atlas_update(lp_a, cen8[r], p["a8"], p["w8"], p["k2"], COVER, p["thr2"])
    return _apply_glm_delta(pre, d_glm, _glm_top_mask(pre, labels, 0.30))


def _ba(y, lp, k) -> float:
    return float(balanced_accuracy(y, lp.argmax(1), k))


def _delta_stats(cand: list[float], ref: list[float]) -> dict:
    c, r = np.asarray(cand), np.asarray(ref)
    d = c - r
    return {
        "ba": round(float(c.mean()), 4),
        "ref_ba": round(float(r.mean()), 4),
        "delta": round(float(d.mean()), 4),
        "se": round(float(c.std(ddof=1) / np.sqrt(len(c))), 4),
        "delta_se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4),
    }


def test_minutes(role: str, pass_s_8b: float) -> dict:
    passes_fold = TEST_ROWS * COVER * TOPK
    m4 = 3 * passes_fold * (2 * T4B_PASS_S) / 60.0  # slowest GPU: 3 folds, full 4B per GPU
    m8 = {
        "replace": 5 * passes_fold * pass_s_8b / 60.0,
        "average": 5 * passes_fold * pass_s_8b / 60.0,
        "second_k2": 5 * passes_fold / 2 * pass_s_8b / 60.0,
        "second_k4": 5 * passes_fold * pass_s_8b / 60.0,
    }[role] + LOAD_MIN_8B
    total = m8 if role == "replace" else m4 + m8
    return {
        "atlas4b_min": round(m4, 1),
        "atlas8b_min": round(m8, 1),
        "role_total_min": round(total, 1),
        "delta_vs_v25_min": round(total - m4, 1),
    }


@app.command()
def main(
    dry_run: bool = typer.Option(False, help="Use the ATLAS-4B OOF as ATLAS-8B (parity check)."),
    atlas8b_dir: Path = ATLAS8B_DIR_OPT,
    draws: int = 2000,
    stress_draws: int = 200,
    prior_draws: int = 100,
):
    t0 = time.time()
    comp = _build_v25_components()
    v, labels, k = comp["v"], comp["labels"], comp["n_cls"]
    y, fold, words = v.y, v.fold, comp["words"]
    cen4 = comp["cen_at"]
    src8 = ATLAS4B_DIR if dry_run else atlas8b_dir
    cen8 = _load_cen(src8 / "oof_atlas_scores.parquet", v)
    boot = make_prompt_bootstrap(v.prompt, draws)
    d_glm, d_drift, d_s10 = _fit_glm_oof(
        comp["x_pb"], comp["x_drift"], comp["col_names"], y, fold, labels, w3=V18_GLM_W3
    )
    views = {"tfidf": comp["v24_tfidf"], "plain": comp["v24_plain"]}

    params = {
        (role, view): fit_role(role, base, cen4, cen8, d_glm, y, fold, labels)
        for role in ("ref", *ROLES)
        for view, base in views.items()
    }

    def post(role, view, base=None, rows=None, dg=None):
        rows = np.arange(len(y)) if rows is None else rows
        base = views[view][rows] if base is None else base
        dg = d_glm[rows] if dg is None else dg
        return apply_role(
            role, params[(role, view)], base, cen4[rows], cen8[rows], dg, fold[rows], labels
        )

    oof = {(r, vw): post(r, vw) for r in ("ref", *ROLES) for vw in views}
    ref_tf, ref_p = _ba(y, oof[("ref", "tfidf")], k), _ba(y, oof[("ref", "plain")], k)
    logger.info(f"V25 parity: tfidf={ref_tf:.4f} plain={ref_p:.4f}")
    assert abs(ref_tf - 0.7572) <= 0.0005 and abs(ref_p - 0.7424) <= 0.0005, (ref_tf, ref_p)
    if dry_run:
        for r in ("replace", "average"):
            for vw in views:
                assert np.allclose(oof[(r, vw)], oof[("ref", vw)], atol=1e-6), (r, vw)
        logger.info("Dry run: replace and average reproduce V25 exactly")

    # Drifted stress draws (native rows recalibrated per draw, as v27_rank1_rank5_eval).
    rng_s = np.random.default_rng(7)
    stress_items = {}
    for st in STRESS_STRUCTURES[:3]:
        items = []
        for di in range(stress_draws):
            idx, grp = st.draw(y, v.prompt, v.text, k, rng_s)
            nat = {
                m: log_softmax(
                    calibrate_native_rows(v.native[m], idx, grp, st.native_cent) / V18[m][1]
                )
                for m in ("q8", "wemm4")
            }
            lp_map = {m: comp["lp_base_p"][m][idx] for m in ("svm", "mbert", "q14", "gemma4")}
            lp_map.update(nat)
            base = log_softmax(sum(comp["base_weights"][m] * lp_map[m] for m in lp_map))
            items.append((idx, base, d_drift[di % len(d_drift)][idx]))
        stress_items[st.name] = items
    view_of = {st.name: ("tfidf" if st.native_cent else "plain") for st in STRESS_STRUCTURES[:3]}

    rng_p = np.random.default_rng(2026)
    prior_idx = {
        ("uniform" if c is None else f"conc_{c:g}"): [
            _draw_prior_shift_indices(y, k, c, 2000, rng_p) for _ in range(prior_draws)
        ]
        for c in CONCENTRATIONS
    }

    def stress_scores(role):
        out = {}
        for st in STRESS_STRUCTURES[:3]:
            vw = view_of[st.name]
            bas = [
                _ba(y[idx], post(role, vw, base=b, rows=idx, dg=dg), k)
                for idx, b, dg in stress_items[st.name]
            ]
            out[st.name] = bas
        return out

    def prior_scores(role):
        out = {}
        for pk, lst in prior_idx.items():
            bas, mins = [], []
            for idx in lst:
                p = post(role, "tfidf", rows=idx).argmax(1)
                bas.append(balanced_accuracy(y[idx], p, k))
                mins.append(_min_class_recall(y[idx], p, k))
            out[pk] = (bas, mins)
        return out

    def length_scores(role):
        s10 = post(role, "tfidf", dg=d_s10)
        out = {"short10": s10}
        for tag, m in (("lt100w", words < 100), ("ge100w", words >= 100)):
            out[tag] = (np.flatnonzero(m), post(role, "tfidf", rows=np.flatnonzero(m)))
        return out

    ref_stress, ref_prior, ref_len = (
        stress_scores("ref"),
        prior_scores("ref"),
        length_scores("ref"),
    )

    meta8_p = src8 / "meta.json"
    pass_s_8b, pass_src = T4B_PASS_S * STEP_RATIO_8B, "stage-1 step ratio 3.64 x 4B"
    if not dry_run and meta8_p.exists():
        m8 = json.loads(meta8_p.read_text())
        ev = [f["eval_s"] / (f["n_val"] * k) for f in m8.get("folds", {}).values()]
        if ev:
            pass_s_8b, pass_src = float(np.mean(ev)), "measured 8B OOF eval_s"

    results = {}
    for role in ROLES:
        r = {}
        for vw in views:
            lp, lp_ref = oof[(role, vw)], oof[("ref", vw)]
            r[f"{vw}_ba"] = round(_ba(y, lp, k), 4)
            r[f"{vw}_ba_ci"] = paired_ci(y, lp.argmax(1), lp_ref.argmax(1), k, boot)
            r[f"{vw}_nll"] = round(nll_score(lp, y), 4)
            r[f"{vw}_nll_ci"] = _nll_paired_ci(lp, lp_ref, y, boot)
        st_c = stress_scores(role)
        r["stress"] = {s: _delta_stats(st_c[s], ref_stress[s]) for s in st_c}
        r["stress"]["mean_drifted_ba"] = round(float(np.mean([np.mean(st_c[s]) for s in st_c])), 4)
        r["stress"]["ref_mean_drifted_ba"] = round(
            float(np.mean([np.mean(ref_stress[s]) for s in ref_stress])), 4
        )
        pr_c = prior_scores(role)
        r["prior_shift"] = {
            pk: {
                "ba": _delta_stats(pr_c[pk][0], ref_prior[pk][0]),
                "min_rec": _delta_stats(pr_c[pk][1], ref_prior[pk][1]),
            }
            for pk in pr_c
        }
        ln = length_scores(role)
        r["length_shift"] = {
            "ood_short10_ba": round(_ba(y, ln["short10"], k), 4),
            "ood_short10_ci": paired_ci(
                y, ln["short10"].argmax(1), ref_len["short10"].argmax(1), k, boot
            ),
        }
        for tag in ("lt100w", "ge100w"):
            idx, lp = ln[tag]
            ref_lp = ref_len[tag][1]
            r["length_shift"][f"{tag}_ba"] = round(_ba(y[idx], lp, k), 4)
            r["length_shift"][f"{tag}_delta"] = round(
                _ba(y[idx], lp, k) - _ba(y[idx], ref_lp, k), 4
            )
            r["length_shift"][f"{tag}_min_rec"] = round(
                _min_class_recall(y[idx], lp.argmax(1), k), 4
            )
        r["test_time"] = test_minutes(role, pass_s_8b)
        r["fold_params_tfidf"] = [
            {kk: round(float(vv), 4) for kk, vv in p.items()} for p in params[(role, "tfidf")]
        ]
        r["verdict"] = verdict(r)
        results[role] = r
        logger.info(
            f"{role}: tfidf {r['tfidf_ba']:.4f} ({r['tfidf_ba_ci']['delta']:+.4f}) "
            f"plain {r['plain_ba']:.4f} ({r['plain_ba_ci']['delta']:+.4f}) "
            f"drifted {r['stress']['mean_drifted_ba']:.4f} -> {r['verdict']['promotable']}"
        )

    out = {
        "dry_run": dry_run,
        "atlas8b_source": str(src8),
        "reference_v25": {
            "tfidf_ba": round(ref_tf, 4),
            "plain_ba": round(ref_p, 4),
            "tfidf_nll": round(nll_score(oof[("ref", "tfidf")], y), 4),
            "plain_nll": round(nll_score(oof[("ref", "plain")], y), 4),
            "mean_drifted_ba": round(float(np.mean([np.mean(b) for b in ref_stress.values()])), 4),
        },
        "pass_s_8b": round(pass_s_8b, 4),
        "pass_s_8b_source": pass_src,
        "roles": results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    tag = "dryrun" if dry_run else "eval"
    out_p = REPORTS_DIR / f"v27_ws01_atlas8b_{tag}.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    logger.info(f"Wrote {out_p} in {out['elapsed_s']}s")


def verdict(r: dict) -> dict:
    """The V27 promotion gate (brief section 'Evaluation gate')."""
    why = []
    g_tf, g_p = r["tfidf_ba_ci"]["delta"], r["plain_ba_ci"]["delta"]
    if min(g_tf, g_p) < 0.005:
        why.append(f"BA gain tfidf {g_tf:+.4f} / plain {g_p:+.4f} below +0.005")
    if r["tfidf_ba_ci"]["lo"] <= 0 and r["plain_ba_ci"]["lo"] <= 0:
        why.append("no BA CI lower bound above 0")
    for s, d in r["stress"].items():
        if isinstance(d, dict) and d["delta"] < -d["se"]:
            why.append(f"stress {s} {d['delta']:+.4f} < -1 SE ({d['se']})")
    for pk, d in r["prior_shift"].items():
        for m in ("ba", "min_rec"):
            if d[m]["delta"] < -d[m]["se"]:
                why.append(f"prior {pk} {m} {d[m]['delta']:+.4f} < -1 SE")
    ls = r["length_shift"]
    if ls["ood_short10_ci"]["delta"] < 0 and ls["ood_short10_ci"]["hi"] < 0:
        why.append(f"short10 OOD {ls['ood_short10_ci']['delta']:+.4f} (CI below 0)")
    return {"promotable": not why, "reasons": why}


if __name__ == "__main__":
    app()
