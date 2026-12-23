"""V27 ws05: what sharper GLM-5.3 likelihoods on short passages could buy V25, measured offline.

Track 2 of ``references/2026-12-14-major-error-clusters-plan.md``: Claude <-> GLM is V18's third
largest error cluster, mostly passages under 100 words. Before spending GPU time on a higher-precision
GLM-5.3 quant (UD-IQ4_XS, ``v27_ws05_glm_pilot.py``) this script answers, from stored features only:

1. **Error accounting.** How many of V25's Claude <-> GLM errors are under 100 words, and how many
   of them sit inside the 30% GLM cover (scored, yet still wrong).
2. **Separation.** The AUC of the GLM head's 3-way log-likelihood ratio ``d3`` (glm-5.3 minus
   non-GLM) for claude-fable-5 against glm-5.3, by length.
3. **Ceilings.** (a) an oracle that fixes every in-cover <100w Claude <-> GLM error; (b) a
   dose-response that adds ``beta`` to the true 3-way column of ``d3`` on <100w passages, mapping an
   AUC gain to a balanced-accuracy gain under V25's exact nested pipeline; (c) the cover sweep, i.e.
   what a slower quant costs when it must shrink the cover to fit the 2.9 h GLM reserve.
4. **Dual prefix, offline.** Train features under a second prefix already exist for all 2,699
   passages (the 'max' prefix, ``data/interim/glm_ll``, 160 tokens). Adding them to PB-115 is the
   dual-prefix head; it is scored at the time-free cover (0.30) and at the cover its extra scoring
   time leaves inside the reserve, through the full V27 gate (TF-IDF / plain BA and NLL with paired
   prompt-bootstrap CIs, three drifted stress structures with per-draw native recalibration,
   Dirichlet prior shifts, <10-token OOD clamp, short-passage BA).

Writes aggregates only to ``reports/v27_ws05_glm_offline.json``.

    uv run python -m name_that_llm.modeling.v27_ws05_glm_offline
"""

import json
import time

from loguru import logger
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
import typer

from name_that_llm.config import INTERIM_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from name_that_llm.glm_member import fit_glm_head, glm_log_delta, likelihood_frame
from name_that_llm.modeling.ambiguity_audit import (
    V18_GLM_W3,
    V18_GLM_W18,
    _apply_glm_delta,
    _glm_top_mask,
)
from name_that_llm.modeling.atlas_blend import apply_atlas_update
from name_that_llm.modeling.calibrated_blend import (
    STRESS_STRUCTURES,
    apply_drift,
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
    _min_class_recall,
    _nll_paired_ci,
)

app = typer.Typer()

LLR_CAP = 2.0
COVER_V25 = 0.30
# test-time GLM cost model of kaggle_notebook.py (V25): fixed 1,330 s, 4.75 s a passage at the
# 160-token cut, x1.25 at PB-115's 512 tokens, x1.25 safety; 4,000 test passages
GLM_FIXED_S, GLM_PER_PASSAGE_S, GLM_SAFETY, PB115_TOKENS = 1330.0, 4.75, 1.25, 1.25
N_TEST = 4000
FABLE, G53 = "claude-fable-5", "glm-5.3"
WORD_BINS = ((0, 60), (60, 100), (100, 150), (150, 10_000))


def glm53_share() -> float:
    """GLM-5.3's share of the two models' scoring time, from the full train run's segment times."""
    t = {
        tag: sum(
            json.loads((INTERIM_DATA_DIR / "glm_ll" / f"{tag}_timing.json").read_text())["chunks"][
                0
            ]["seg_seconds"]
        )
        for tag in ("flash", "glm53")
    }
    return t["glm53"] / (t["flash"] + t["glm53"])


def reserve_s(cover: float = COVER_V25) -> float:
    per = GLM_PER_PASSAGE_S * PB115_TOKENS
    return GLM_SAFETY * (GLM_FIXED_S + per * round(cover * N_TEST))


def cover_in_reserve(per_passage_s: float, fixed_s: float = GLM_FIXED_S) -> float:
    """Largest cover whose GLM stage fits V25's reserve, for a given cost per passage."""
    n = (reserve_s() / GLM_SAFETY - fixed_s) / per_passage_s
    return float(np.clip(n / N_TEST, 0.0, 1.0))


def max_prefix_block(ids: np.ndarray, which: str) -> tuple[np.ndarray, list[str]]:
    """The 'max'-prefix likelihood features (160 tokens) as a second block, renamed ``mx_*``."""
    fr = {
        tag: pd.read_csv(INTERIM_DATA_DIR / "glm_ll" / f"{tag}_features.csv", dtype={"id": str})
        .set_index("id")
        .drop(columns=[], errors="ignore")
        for tag in ("flash", "glm53")
    }
    x = likelihood_frame(fr["flash"], fr["glm53"], ids)
    if which == "flash":
        x = x[[c for c in x.columns if c.startswith("flash:")]]
    elif which == "glm53":
        x = x[[c for c in x.columns if c.startswith("glm53:")]]
    return x.to_numpy(dtype=np.float64), [f"mx_{c}" for c in x.columns]


def drift_block(x: np.ndarray, cols: list[str], seed: int) -> np.ndarray:
    """Drift for the 'max' block: the 54-column drift table, matched by the un-prefixed name."""
    d54 = pd.read_csv(REPORTS_DIR / "glm_drift_columns.csv")
    d54 = d54.assign(col="mx_" + d54["col"])
    return apply_drift(x, cols, d54, np.random.default_rng(seed))


def oof_head(x, x_drift, x_s10, col_names, y, fold, labels):
    """OOF ``hybrid_rbf_svc`` head (V25: C=1, C18=0.02): raw 3-way LLR and 18-class log-probs,
    plus the capped V25 deltas on the clean, drifted and <10-token inputs."""
    str_y = np.asarray(labels)[y]
    n, k = len(y), len(labels)
    raw = np.zeros((n, k))
    lp18 = np.zeros((n, k))
    d_glm = np.zeros((n, k))
    d_s10 = np.zeros((n, k))
    d_drift = [np.zeros((n, k)) for _ in x_drift]
    for f in range(5):
        fit_m, held = fold != f, fold == f
        hd = fit_glm_head(
            x[fit_m],
            str_y[fit_m],
            labels,
            mode="hybrid_rbf_svc",
            C=1.0,
            C18=0.02,
            col_names=col_names,
        )
        raw[held] = glm_log_delta(hd, x[held], weight=1.0, w18=0.0, llr_cap=None)
        lp18[held] = hd["model18"].predict_log_proba(x[held])
        kw = {"weight": V18_GLM_W3, "w18": V18_GLM_W18, "llr_cap": LLR_CAP}
        d_glm[held] = glm_log_delta(hd, x[held], **kw)
        d_s10[held] = glm_log_delta(hd, x_s10[held], **kw)
        for di, xd in enumerate(x_drift):
            d_drift[di][held] = glm_log_delta(hd, xd[held], **kw)
    return {"raw": raw, "lp18": lp18, "d_glm": d_glm, "d_s10": d_s10, "d_drift": d_drift}


def delta_from_raw(raw: np.ndarray, lp18: np.ndarray) -> np.ndarray:
    return V18_GLM_W3 * LLR_CAP * np.tanh(raw / LLR_CAP) + V18_GLM_W18 * lp18


def v25_post(base_lp, cen_at, d_glm, y, fold, labels, cover):
    """V25's nested pre-GLM ATLAS update (``_v25_pre_glm_and_post``) with the GLM cover as a
    parameter; returns pre-GLM, post-GLM and the per-fold (alpha, w, thr)."""
    uncert = np.exp(base_lp).max(axis=1)
    pre, post = np.zeros_like(base_lp), np.zeros_like(base_lp)
    params = []
    for f in range(5):
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        a = fit_temperature(cen_at[tr], y[tr], lo=0.01, hi=200.0)
        thr = float(np.quantile(uncert[tr], 0.40))

        def _pred(rows, w, _a=a, _thr=thr):
            lp = apply_atlas_update(base_lp[rows], cen_at[rows], _a, w, 4, 0.40, _thr)
            return _apply_glm_delta(lp, d_glm[rows], _glm_top_mask(lp, labels, cover))

        w = float(
            minimize(
                lambda p, _tr=tr, _p=_pred: nll_score(_p(_tr, float(p[0])), y[_tr]),
                np.array([0.20]),
                method="L-BFGS-B",
                bounds=[(0.0, 1.5)],
            ).x[0]
        )
        pre[va] = apply_atlas_update(base_lp[va], cen_at[va], a, w, 4, 0.40, thr)
        post[va] = _pred(va, w)
        params.append((a, w, thr))
    return pre, post, params


def post_rows(base_s, cen_s, d_s, fold_s, params, labels, cover):
    """Apply fixed per-fold ATLAS parameters, then the GLM step at ``cover`` within a draw."""
    pre = np.zeros_like(base_s)
    for f, (a, w, thr) in enumerate(params):
        r = np.flatnonzero(fold_s == f)
        if len(r):
            pre[r] = apply_atlas_update(base_s[r], cen_s[r], a, w, 4, 0.40, thr)
    return _apply_glm_delta(pre, d_s, _glm_top_mask(pre, labels, cover))


def auc_d3(raw, y, labels, rows, pos_lab, neg_labs):
    g0, non = labels.index(G53), next(i for i, c in enumerate(labels) if not c.startswith("glm"))
    s = raw[:, g0] - raw[:, non]
    pos = rows & (y == labels.index(pos_lab))
    neg = rows & np.isin(y, [labels.index(c) for c in neg_labs])
    if pos.sum() < 3 or neg.sum() < 3:
        return None
    yy = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]
    return float(roc_auc_score(yy, np.r_[s[pos], s[neg]]))


def separation(raw, y, labels, words, boot=None, raw_ref=None):
    claude = [c for c in labels if c.startswith("claude-")]
    out = {}
    for name, rows in (
        ("lt60", words < 60),
        ("lt100", words < 100),
        ("ge100", words >= 100),
        ("all", np.ones(len(y), bool)),
    ):
        out[name] = {
            "fable_vs_glm53": round(auc_d3(raw, y, labels, rows, G53, [FABLE]), 4),
            "claude_vs_glm53": round(auc_d3(raw, y, labels, rows, G53, claude), 4),
        }
    if boot is not None and raw_ref is not None:
        rows = words < 100
        diffs = []
        for idx in boot:
            m = np.zeros(len(y), bool)
            m[idx] = True  # presence bootstrap: AUC is rank-based, repeats only reweight ties
            a = auc_d3(raw, y, labels, rows & m, G53, [FABLE])
            b = auc_d3(raw_ref, y, labels, rows & m, G53, [FABLE])
            if a is not None and b is not None:
                diffs.append(a - b)
        out["lt100_fable_vs_glm53_diff_ci"] = [
            round(float(np.quantile(diffs, 0.025)), 4),
            round(float(np.quantile(diffs, 0.975)), 4),
        ]
    return out


def claude_glm_errors(pred, y, labels, words, cover_mask):
    fam = np.array([c.split("-")[0] for c in labels])
    fy, fp = fam[y], fam[pred]
    out = {}
    for a, b in (("claude", "glm"), ("glm", "claude")):
        err = (fy == a) & (fp == b)
        out[f"{a}_to_{b}"] = {
            "total": int(err.sum()),
            "lt100": int((err & (words < 100)).sum()),
            "lt100_in_cover": int((err & (words < 100) & cover_mask).sum()),
            "fable_glm53": int(
                (
                    err
                    & np.isin(y, [labels.index(FABLE), labels.index(G53)])
                    & np.isin(pred, [labels.index(FABLE), labels.index(G53)])
                ).sum()
            ),
            "by_words": {
                f"{lo}-{hi}": int((err & (words >= lo) & (words < hi)).sum())
                for lo, hi in WORD_BINS
            },
        }
    return out


@app.command()
def main(draws: int = 2000, stress_draws: int = 200, prior_draws: int = 100):
    t0 = time.time()
    comp = _build_v25_components()
    v, labels, k = comp["v"], comp["labels"], comp["n_cls"]
    y, fold, words = v.y, v.fold, comp["words"]
    boot = make_prompt_bootstrap(v.prompt, draws)
    boot_auc = boot[:300]
    x_pb, cols_pb = comp["x_pb"], comp["col_names"]

    def s10(x, cols):
        xs = x.copy()
        for c in ("flash:n_tok", "glm53:n_tok", "mx_flash:n_tok", "mx_glm53:n_tok"):
            if c in cols:
                xs[:, cols.index(c)] = 8.0
        return xs

    # ---- candidate GLM inputs: PB-115 (V25) and PB-115 + a 'max'-prefix block ----
    inputs = {"pb115": (x_pb, cols_pb, comp["x_drift"])}
    for which in ("both", "flash", "glm53"):
        xb, cb = max_prefix_block(v.ids, which)
        x = np.hstack([x_pb, xb])
        xd = [np.hstack([comp["x_drift"][i], drift_block(xb, cb, 900 + i)]) for i in range(3)]
        inputs[f"dual_{which}"] = (x, cols_pb + cb, xd)
    heads = {}
    for name, (x, cols, xd) in inputs.items():
        logger.info(f"OOF GLM head on {name}: {x.shape[1]} columns")
        assert np.isfinite(x).all(), name
        heads[name] = oof_head(x, xd, s10(x, cols), cols, y, fold, labels)

    # ---- V25 reference (parity with tier_a_v25_eval) ----
    ref = heads["pb115"]
    pre_tf, v25_tf, _ = v25_post(
        comp["v24_tfidf"], comp["cen_at"], ref["d_glm"], y, fold, labels, COVER_V25
    )
    pre_p, v25_p, _ = v25_post(
        comp["v24_plain"], comp["cen_at"], ref["d_glm"], y, fold, labels, COVER_V25
    )
    ba_tf, ba_p = (
        balanced_accuracy(y, v25_tf.argmax(1), k),
        balanced_accuracy(y, v25_p.argmax(1), k),
    )
    logger.info(f"V25 parity: tfidf {ba_tf:.4f} plain {ba_p:.4f}")
    assert abs(ba_tf - 0.7572) <= 0.0005 and abs(ba_p - 0.7424) <= 0.0005

    # ---- stress draws (per-draw native recalibration) and prior-shift draws, cached ----
    rng_s = np.random.default_rng(7)
    stress_cache = {}
    for st in STRESS_STRUCTURES[:3]:
        items = []
        for di in range(stress_draws):
            idx, grp = st.draw(y, v.prompt, v.text, k, rng_s)
            lp_map = {
                **{m: comp["lp_base_p"][m][idx] for m in ("svm", "mbert", "q14", "gemma4")},
                "q8": log_softmax(
                    calibrate_native_rows(v.native["q8"], idx, grp, st.native_cent) / V18["q8"][1]
                ),
                "wemm4": log_softmax(
                    calibrate_native_rows(v.native["wemm4"], idx, grp, st.native_cent)
                    / V18["wemm4"][1]
                ),
            }
            base = log_softmax(sum(comp["base_weights"][m] * lp_map[m] for m in lp_map))
            items.append((idx, base, di % 3))
        stress_cache[st.name] = items
    rng_p = np.random.default_rng(2026)
    prior_idx = {
        ("uniform" if c is None else f"conc_{c:g}"): [
            _draw_prior_shift_indices(y, k, c, 2000, rng_p) for _ in range(prior_draws)
        ]
        for c in CONCENTRATIONS
    }

    def gate(name, head, cover, ref_tf=v25_tf, ref_p=v25_p):
        p_tf_pre, p_tf, ptf = v25_post(
            comp["v24_tfidf"], comp["cen_at"], head["d_glm"], y, fold, labels, cover
        )
        _, p_p, pp = v25_post(
            comp["v24_plain"], comp["cen_at"], head["d_glm"], y, fold, labels, cover
        )
        stress = {}
        for st in STRESS_STRUCTURES[:3]:
            bas = []
            prm = ptf if st.native_cent else pp
            for idx, base, d3i in stress_cache[st.name]:
                ps = post_rows(
                    base,
                    comp["cen_at"][idx],
                    head["d_drift"][d3i][idx],
                    fold[idx],
                    prm,
                    labels,
                    cover,
                )
                bas.append(balanced_accuracy(y[idx], ps.argmax(1), k))
            stress[st.name] = {
                "mean_ba": round(float(np.mean(bas)), 4),
                "se": round(float(np.std(bas, ddof=1) / np.sqrt(len(bas))), 4),
            }
        stress["mean_drifted_ba"] = round(
            float(np.mean([stress[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
        )
        prior = {}
        for pk, dl in prior_idx.items():
            bas = [balanced_accuracy(y[i], p_tf[i].argmax(1), k) for i in dl]
            mins = [_min_class_recall(y[i], p_tf[i].argmax(1), k) for i in dl]
            prior[pk] = {
                "ba": round(float(np.mean(bas)), 4),
                "min_rec": round(float(np.mean(mins)), 4),
            }
        s10 = _apply_glm_delta(p_tf_pre, head["d_s10"], _glm_top_mask(p_tf_pre, labels, cover))
        pred_tf, pred_p = p_tf.argmax(1), p_p.argmax(1)
        lt100, lt60 = words < 100, words < 60
        mask = _glm_top_mask(p_tf_pre, labels, cover)
        return {
            "name": name,
            "cover": round(cover, 4),
            "tfidf_ba": round(balanced_accuracy(y, pred_tf, k), 4),
            "tfidf_ba_ci": paired_ci(y, pred_tf, ref_tf.argmax(1), k, boot),
            "plain_ba": round(balanced_accuracy(y, pred_p, k), 4),
            "plain_ba_ci": paired_ci(y, pred_p, ref_p.argmax(1), k, boot),
            "tfidf_nll": round(nll_score(p_tf, y), 4),
            "tfidf_nll_ci": _nll_paired_ci(p_tf, ref_tf, y, boot),
            "plain_nll": round(nll_score(p_p, y), 4),
            "plain_nll_ci": _nll_paired_ci(p_p, ref_p, y, boot),
            "stress": stress,
            "prior_shift": prior,
            "ood_short10_ba": round(balanced_accuracy(y, s10.argmax(1), k), 4),
            "short100_ba": round(balanced_accuracy(y[lt100], pred_tf[lt100], k), 4),
            "short60_ba": round(balanced_accuracy(y[lt60], pred_tf[lt60], k), 4),
            "claude_glm_errors_tfidf": claude_glm_errors(pred_tf, y, labels, words, mask),
            "separation": separation(head["raw"], y, labels, words, boot_auc, ref["raw"]),
        }

    # ---- 1. error accounting and 2. separation on V25 ----
    mask_tf = _glm_top_mask(pre_tf, labels, COVER_V25)
    mask_p = _glm_top_mask(pre_p, labels, COVER_V25)
    accounting = {
        "v25_tfidf": claude_glm_errors(v25_tf.argmax(1), y, labels, words, mask_tf),
        "v25_plain": claude_glm_errors(v25_p.argmax(1), y, labels, words, mask_p),
        "pre_glm_tfidf": claude_glm_errors(pre_tf.argmax(1), y, labels, words, mask_tf),
        "n_lt100_by_family": {
            fam: int(((words < 100) & np.char.startswith(np.asarray(labels)[y], fam)).sum())
            for fam in ("claude-", "glm-")
        },
        "true_glm_in_cover_tfidf": int(
            (mask_tf & np.char.startswith(np.asarray(labels)[y], "glm-")).sum()
        ),
    }
    sep_ref = separation(ref["raw"], y, labels, words)

    # ---- 3a. oracle fix: every in-cover <100w Claude <-> GLM error corrected ----
    fam = np.array([c.split("-")[0] for c in labels])
    oracle = {}
    for nm, post, msk in (("tfidf", v25_tf, mask_tf), ("plain", v25_p, mask_p)):
        pred = post.argmax(1)
        cg = np.isin(fam[y], ["claude", "glm"]) & np.isin(fam[pred], ["claude", "glm"])
        cross = cg & (fam[y] != fam[pred])
        fb = (
            np.isin(y, [labels.index(FABLE), labels.index(G53)])
            & np.isin(pred, [labels.index(FABLE), labels.index(G53)])
            & (y != pred)
        )
        for tag, fix in (
            ("lt100_in_cover_cross_family", cross & (words < 100) & msk),
            ("all_in_cover_cross_family", cross & msk),
            ("lt100_in_cover_fable_glm53", fb & (words < 100) & msk),
        ):
            p2 = pred.copy()
            p2[fix] = y[fix]
            oracle[f"{nm}:{tag}"] = {
                "n_fixed": int(fix.sum()),
                "ba": round(balanced_accuracy(y, p2, k), 4),
                "gain": round(balanced_accuracy(y, p2, k) - balanced_accuracy(y, pred, k), 4),
            }

    # ---- 3b. dose-response: beta added to the true 3-way column of d3, <100w passages only ----
    g0, g1 = labels.index("glm-5.3"), labels.index("glm-5.3-flash")
    non_cols = [i for i in range(k) if i not in (g0, g1)]
    dose = []
    for beta in (0.0, 0.25, 0.5, 1.0, 2.0):
        raw = ref["raw"].copy()
        sh = (words < 100) & np.isfinite(raw).all(1)
        true_col = np.where(np.isin(y, [g0, g1]), y, -1)
        for r in np.flatnonzero(sh):
            if true_col[r] >= 0:
                raw[r, true_col[r]] += beta
            else:
                raw[r, non_cols] += beta
        d = delta_from_raw(raw, ref["lp18"])
        _, ptf, _ = v25_post(comp["v24_tfidf"], comp["cen_at"], d, y, fold, labels, COVER_V25)
        _, pp, _ = v25_post(comp["v24_plain"], comp["cen_at"], d, y, fold, labels, COVER_V25)
        sep = separation(raw, y, labels, words)
        dose.append(
            {
                "beta": beta,
                "auc_lt100_fable_vs_glm53": sep["lt100"]["fable_vs_glm53"],
                "auc_lt100_claude_vs_glm53": sep["lt100"]["claude_vs_glm53"],
                "tfidf_ba_ci": paired_ci(y, ptf.argmax(1), v25_tf.argmax(1), k, boot),
                "plain_ba_ci": paired_ci(y, pp.argmax(1), v25_p.argmax(1), k, boot),
                "claude_glm_errors_tfidf": {
                    kk: vv["total"]
                    for kk, vv in claude_glm_errors(
                        ptf.argmax(1), y, labels, words, _glm_top_mask(ptf, labels, COVER_V25)
                    ).items()
                },
            }
        )
        logger.info(
            f"dose beta={beta}: {dose[-1]['auc_lt100_fable_vs_glm53']} {dose[-1]['tfidf_ba_ci']}"
        )

    # ---- 3c + 4. time budget, cover sweep, dual-prefix heads through the gate ----
    share = glm53_share()
    per_pb = GLM_PER_PASSAGE_S * PB115_TOKENS
    budget = {
        "reserve_s_at_cover_0.30": round(reserve_s(), 0),
        "per_passage_s_v25": per_pb,
        "glm53_share_of_scoring": round(share, 3),
        # a second prefix in the same pass, at the 'max' features' 160-token cut
        "cover_dual_both": round(cover_in_reserve(per_pb + GLM_PER_PASSAGE_S), 4),
        "cover_dual_flash": round(cover_in_reserve(per_pb + GLM_PER_PASSAGE_S * (1 - share)), 4),
        "cover_dual_glm53": round(cover_in_reserve(per_pb + GLM_PER_PASSAGE_S * share), 4),
        # IQ4_XS GLM-5.3: compute x m on its share; 358 GB instead of 278 GB to load (~450 MB/s,
        # measured in the IPAD pilot) and 39 instead of 19 segment launches (~6 s each)
        "iq4xs_cover_by_compute_multiplier": {
            f"{m:.1f}": round(
                cover_in_reserve(
                    per_pb * ((1 - share) + share * m), GLM_FIXED_S + 80e9 / 450e6 + 120
                ),
                4,
            )
            for m in (1.0, 1.2, 1.4, 1.6, 1.8, 2.0)
        },
    }
    logger.info(f"budget: {budget}")
    cands = [("v25_ref", "pb115", COVER_V25)]
    cands += [(f"v25_cover_{c:.2f}", "pb115", c) for c in (0.15, 0.17, 0.20, 0.23, 0.25)]
    for which in ("both", "flash", "glm53"):
        cands.append((f"dual_{which}_cover_0.30_timefree", f"dual_{which}", COVER_V25))
        cb = budget[f"cover_dual_{which}"]
        cands.append((f"dual_{which}_cover_{cb:.3f}_in_reserve", f"dual_{which}", cb))
    results = []
    for name, hk, cov in cands:
        r = gate(name, heads[hk], cov)
        results.append(r)
        logger.info(
            f"{name}: tfidf {r['tfidf_ba_ci']} plain {r['plain_ba_ci']} "
            f"drifted {r['stress']['mean_drifted_ba']} sep {r['separation']['lt100']}"
        )

    out = {
        "note": "Aggregates only. GroupKFold(5) by prompt_id (V18Parts folds); V25 harness.",
        "n_test_assumed": N_TEST,
        "reference_v25": {"tfidf_ba": round(ba_tf, 4), "plain_ba": round(ba_p, 4)},
        "error_accounting": accounting,
        "separation_v25": sep_ref,
        "oracle_fix_ceiling": oracle,
        "dose_response_lt100": dose,
        "time_budget": budget,
        "gate": results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    path = REPORTS_DIR / "v27_ws05_glm_offline.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    logger.info(f"wrote {path} in {out['elapsed_s']} s")


if __name__ == "__main__":
    assert RAW_DATA_DIR.exists()
    app()
