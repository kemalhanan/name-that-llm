"""V27 ws02: which offline number predicts the public leaderboard, and what V27 must show.

Rebuilds the out-of-fold predictions of every scored submission from V18 to V26 under one
harness (the V25 one: ``_build_v25_components``, the same GLM heads, nested ATLAS and stacker
fits, the 3 drifted 115-column ``STRESS_STRUCTURES``, Dirichlet prior shifts, the ``<10``-token
GLM clamp), adds two shift tests (passage-length and confidence reweighting, and a member
temperature shift), and then asks three questions:

1. How noisy is the public board? It simulates public samples of 800 / 1,200 / 2,000 passages
   (the hidden test has ~4,000 rows, the public fraction is not published) with unequal class
   counts, and gives the SE of one score and the paired SE of a difference between two
   submissions scored on the same public rows.
2. Which offline delta best predicts the public delta between a submission and its parent?
3. What offline gain gives V27 a 50 / 70 / 90% chance of showing >= 0.720 (V25 = 0.712)?

Versions rebuilt (all on V18's folds; members that changed only their pool sample, such as the
V22/V24 SVM, keep V18's SVM logits, and V19/V21's dense Qwen grouping is replaced by TF-IDF
groups, so those parts of the changes are not measured):

    V18  SVM + 14B + ModernBERT + Q8 + WeMM4, GLM hybrid_rbf_svc (no cap)
    V19  V18 + DocSVC-07nov (w 0.10, alpha 2.8707)
    V21  V18 + Llama-3.1-8B prompt-centred head (w 0.18, T 0.7996; grouped rows only)
    V22  V18 with half the 14B weight on Gemma 4 (T 1.7678)
    V23  V18 with GLM hybrid_rbf_svc_len
    V24  V22 with GLM llr_cap 2.0
    V25  V24 + nested ATLAS-4B (clipped_ll, pre_glm, top4_budget40)
    V26  V25 + A3b conformal top-k (budget 1.20) + A3a stacker (sigma 0.05), nested

    uv run python -m name_that_llm.modeling.v27_ws02_lb_transfer

Writes ``reports/v27_ws02_lb_transfer.json`` and saves the rebuilt out-of-fold log-probs in
``data/interim/v27_ws02_cache.npz``.
"""

import json
import time

from loguru import logger
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, REPORTS_DIR
from name_that_llm.modeling.ambiguity_audit import V18_GLM_W3, _apply_glm_delta, _glm_top_mask
from name_that_llm.modeling.calibrated_blend import (
    STRESS_STRUCTURES,
    calibrate_native_rows,
    make_prompt_bootstrap,
    nll_score,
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
    CONCENTRATIONS,
    _build_v25_components,
    _draw_prior_shift_indices,
    _fit_glm_oof,
    _min_class_recall,
)

app = typer.Typer()

CACHE = INTERIM_DATA_DIR / "v27_ws02_cache.npz"
LLAMA_DIR = INTERIM_DATA_DIR / "lora_out_llama8b_full32_s3" / "lora_out_llama8b_full32"
DOCSVC_NPZ = (
    EXTERNAL_DATA_DIR
    / "tier2_oofs"
    / "document-svc-07nov"
    / "document-svc-07nov"
    / "external-only-official.npz"
)

V18_W = {m: float(V18[m][0]) for m in ("svm", "mbert", "q14", "q8", "wemm4")}
V24_W = {**V18_W, "q14": V18_W["q14"] - 0.16375, "gemma4": 0.16375}

# parent, public LB, base weights, GLM config, extras, post-processing
VERSIONS = {
    "V18": ("Tier1", 0.705, V18_W, "nocap", {}, None),
    "V19": ("V18", 0.701, V18_W, "nocap", {"docsvc": 0.10}, None),
    "V21": ("V18", 0.704, V18_W, "nocap", {"llama_cent": 0.18}, None),
    "V22": ("V18", 0.704, V24_W, "nocap", {}, None),
    "V23": ("V18", 0.696, V18_W, "len", {}, None),
    "V24": ("V18", 0.706, V24_W, "cap2", {}, None),
    "V25": ("V24", 0.712, V24_W, "cap2", {}, "atlas"),
    "V26": ("V25", 0.704, V24_W, "cap2", {}, "atlas_ad_stack"),
}
GLM_CFG = {
    "nocap": ("hybrid_rbf_svc", None),
    "cap2": ("hybrid_rbf_svc", 2.0),
    "len": ("hybrid_rbf_svc_len", None),
}

# Every scored submission (`kaggle competitions submissions -c name-that-llm`, 2026-12-19) with
# the offline numbers recorded at the time (README, reports/, references/2026-12-02-oof-lb-gap.md).
# plain = plain OOF BA (no prompt groups); tfidf = OOF BA with TF-IDF groups.
SUBMISSIONS = [
    ("SVM baseline", 0.414, {"plain": 0.451}),
    ("SVM + LoRA 4B", 0.537, {"fold0": 0.576}),
    ("SVM + 4B + 8B", 0.544, {"holdout": 0.585}),
    ("+ 4B big pool", 0.563, {"holdout": 0.619}),
    ("+ 8B big pool", 0.569, {"holdout": 0.6185}),
    ("+ 5-fold 4B 186k", 0.589, {"holdout": 0.6241}),
    ("SVM + 5-fold 4B + 8B", 0.607, {"plain": 0.6305}),
    ("+ Mistral-7B", 0.611, {"plain": 0.6361}),
    ("+ Qwen3-14B", 0.629, {"plain": 0.6531}),
    ("+ GLM-5.3 member", 0.655, {"plain": 0.6831}),
    ("+ user-turn prefix", 0.662, {"plain": 0.6916}),
    ("v7 groups + Q8 + assignment", 0.663, {"tfidf": 0.8495}),
    ("v8 groups + Q8 + centring", 0.684, {"tfidf": 0.7391}),
    ("v9 groups + Q8 (no centring)", 0.690, {"tfidf": 0.7217, "plain": 0.7098}),
    ("v10 test-like reweight", 0.689, {}),
    ("v12 8B on its real base", 0.687, {}),
    ("Tier 1", 0.704, {"tfidf": 0.7491, "plain": 0.7305, "testlike4_old": 0.7378}),
    ("V18", 0.705, {"tfidf": 0.7517, "plain": 0.7335, "drifted4_old": 0.7418}),
    ("V19", 0.701, {"drifted4_old": 0.7424, "tfidf": 0.7495}),
    ("V21", 0.704, {"tfidf": 0.7554, "drifted4_old": 0.7439}),
    ("V22", 0.704, {}),
    ("V23", 0.696, {}),
    ("V24", 0.706, {}),
    ("V25", 0.712, {"tfidf": 0.7572, "plain": 0.7424, "drifted3": 0.7453}),
    ("V26", 0.704, {"tfidf": 0.7602, "plain": 0.7424, "drifted3": 0.7462}),
    ("anchor: public 0.716 GLM notebook", 0.716, {}),
]


# ---------------------------------------------------------------------------------------------
# Rebuilding the versions
# ---------------------------------------------------------------------------------------------


def _llama_cent_raw(ids: np.ndarray, fold: np.ndarray):
    raw = pd.read_parquet(LLAMA_DIR / "oof_centered_raw.parquet").set_index("id").loc[ids]
    assert np.array_equal(raw["fold"].to_numpy(), fold), "Llama-8B folds differ from V18's"
    labels = [c for c in raw.columns if c not in ("model", "fold")]
    bias = np.load(LLAMA_DIR / "centered_bias.npy")
    return raw[labels].to_numpy(np.float64), bias[fold], labels


def _llama_cent_term(raw: np.ndarray, bias: np.ndarray, groups: np.ndarray, temp: float):
    """The V20/V21 notebook's centred head: only rows in groups of 2..18 passages get it."""
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    elig = (cnt[inv] >= 2) & (cnt[inv] <= 18)
    out = np.zeros_like(raw)
    if elig.any():
        means = np.zeros((len(cnt), raw.shape[1]))
        np.add.at(means, inv, raw)
        means /= cnt[:, None]
        out[elig] = log_softmax((raw[elig] - means[inv[elig]] + bias[elig]) / temp)
    return out


def _base(spec, lp_map, rows, grp, ext):
    """Pre-GLM blend log-probabilities of one version on ``rows`` (``grp`` = test groups)."""
    _, _, w, _, extras, _ = spec
    z = sum(w[m] * lp_map[m] for m in w)
    if "docsvc" in extras:
        z = z + extras["docsvc"] * ext["docsvc"][rows]
    if "llama_cent" in extras:
        z = z + extras["llama_cent"] * _llama_cent_term(
            ext["llama_raw"][rows], ext["llama_bias"][rows], grp, 0.7996
        )
    return log_softmax(z)


def _post_fixed(spec, base, lp_map, d, words, cen, labels, params):
    """Post-GLM log-probs with fixed (mean-fold) ATLAS / stacker parameters."""
    post_kind = spec[5]
    if post_kind is None:
        return _apply_glm_delta(base, d, _glm_top_mask(base, labels, 0.30))
    return _apply_dynamic_config(
        base,
        lp_map,
        cen,
        d,
        words,
        labels,
        atlas_params=params["ap"],
        adaptive=post_kind == "atlas_ad_stack",
        stacker=params.get("ms"),
        uot=None,
    )


def rebuild(stress_draws: int) -> dict:
    """Out-of-fold, stress-draw and shift-test predictions for every version."""
    comp = _build_v25_components()
    v, labels, n_cls = comp["v"], comp["labels"], comp["n_cls"]
    words, rows_all, tf_groups = comp["words"], comp["rows_all"], comp["tfidf_groups"]
    llama_raw, llama_bias, llama_labels = _llama_cent_raw(v.ids, v.fold)
    assert llama_labels == labels
    z = np.load(DOCSVC_NPZ, allow_pickle=False)
    pos = pd.Series(np.arange(len(z["ids"])), index=z["ids"].astype(str)).loc[v.ids].to_numpy()
    assert list(z["labels"]) == labels
    ext = {
        "docsvc": log_softmax(2.8707 * z["logits"][pos]),
        "llama_raw": llama_raw,
        "llama_bias": llama_bias,
    }
    cent_ba = balanced_accuracy(
        v.y, _llama_cent_term(llama_raw, llama_bias, v.prompt, 1.0).argmax(1), n_cls
    )
    logger.info(f"Llama-8B centred head on true prompts: {cent_ba:.4f} (meta.json 0.6275)")

    glm = {}
    for key, (mode, cap) in GLM_CFG.items():
        glm[key] = _fit_glm_oof(
            comp["x_pb"],
            comp["x_drift"],
            comp["col_names"],
            v.y,
            v.fold,
            labels,
            mode=mode,
            llr_cap=cap,
            w3=V18_GLM_W3,
        )
        logger.info(f"GLM head {key} fitted")

    lp_p = {**comp["lp_base_p"]}
    lp_tf = {**comp["lp_base_tf"]}
    out = {"plain": {}, "tfidf": {}, "params": {}}
    for name, spec in VERSIONS.items():
        d_glm = glm[spec[3]][0]
        b_p = _base(spec, lp_p, rows_all, rows_all, ext)
        b_tf = _base(spec, lp_tf, rows_all, tf_groups, ext)
        if spec[5] is None:
            post_p = _apply_glm_delta(b_p, d_glm, _glm_top_mask(b_p, labels, 0.30))
            post_tf = _apply_glm_delta(b_tf, d_glm, _glm_top_mask(b_tf, labels, 0.30))
            params = {"p": {}, "tf": {}}
        else:
            budget = None if spec[5] == "atlas" else 1.20
            at_tf, _, post_tf, ap_tf = _fit_atlas_nested(
                b_tf, comp["cen_at"], d_glm, v.y, v.fold, labels, adaptive_budget=budget
            )
            at_p, _, post_p, ap_p = _fit_atlas_nested(
                b_p, comp["cen_at"], d_glm, v.y, v.fold, labels, adaptive_budget=budget
            )
            params = {"p": {"ap": ap_p}, "tf": {"ap": ap_tf}}
            if spec[5] == "atlas_ad_stack":
                post_tf, ms_tf = _fit_stacker_nested(
                    lp_tf, V24_W, at_tf, d_glm, words, v.y, v.fold, labels, 0.05
                )
                post_p, ms_p = _fit_stacker_nested(
                    lp_p, V24_W, at_p, d_glm, words, v.y, v.fold, labels, 0.05
                )
                params["p"]["ms"], params["tf"]["ms"] = ms_p, ms_tf
        out["plain"][name], out["tfidf"][name], out["params"][name] = post_p, post_tf, params
        logger.info(
            f"{name}: plain {balanced_accuracy(v.y, post_p.argmax(1), n_cls):.4f} "
            f"tfidf {balanced_accuracy(v.y, post_tf.argmax(1), n_cls):.4f}"
        )

    # Fixed-parameter shift tests on all rows (plain): the reference uses the same parameters.
    shift = {}
    for name, spec in VERSIONS.items():
        d_glm, _, d_s10 = glm[spec[3]]
        prm = out["params"][name]["p"]
        res = {}
        for tag, scale in (("ref", 1.0), ("conf_x0.75", 0.75), ("conf_x1.33", 1.33)):
            lp_s = {m: log_softmax(scale * lp_p[m]) for m in lp_p}
            b = _base(spec, lp_s, rows_all, rows_all, ext)
            res[tag] = _post_fixed(spec, b, lp_s, d_glm, words, comp["cen_at"], labels, prm)
        b = _base(spec, lp_p, rows_all, rows_all, ext)
        res["short10"] = _post_fixed(
            spec, b, lp_p, d_s10, np.full(len(words), 7.0), comp["cen_at"], labels, prm
        )
        shift[name] = res
    out["shift"] = shift

    # Dynamic drifted test-like draws, identical for every version.
    rng_s = np.random.default_rng(7)
    stress = {name: {} for name in VERSIONS}
    stress_idx = {}
    for st in STRESS_STRUCTURES[:3]:
        bas = {name: [] for name in VERSIONS}
        idx_list = []
        for di in range(stress_draws):
            idx_s, grp_s = st.draw(v.y, v.prompt, v.text, n_cls, rng_s)
            idx_list.append(idx_s)
            lp_s = {
                **{m: comp["lp_base_p"][m][idx_s] for m in ("svm", "mbert", "q14", "gemma4")},
                "q8": log_softmax(
                    calibrate_native_rows(v.native["q8"], idx_s, grp_s, st.native_cent)
                    / V18["q8"][1]
                ),
                "wemm4": log_softmax(
                    calibrate_native_rows(v.native["wemm4"], idx_s, grp_s, st.native_cent)
                    / V18["wemm4"][1]
                ),
            }
            for name, spec in VERSIONS.items():
                d_dr = glm[spec[3]][1][di % 3][idx_s]
                prm = out["params"][name]["tf" if st.native_cent else "p"]
                b = _base(spec, lp_s, idx_s, grp_s, ext)
                ps = _post_fixed(
                    spec, b, lp_s, d_dr, words[idx_s], comp["cen_at"][idx_s], labels, prm
                )
                bas[name].append(balanced_accuracy(v.y[idx_s], ps.argmax(1), n_cls))
        for name in VERSIONS:
            stress[name][st.name] = np.asarray(bas[name])
        stress_idx[st.name] = idx_list
    out["stress"] = stress
    out["comp"] = comp
    return out


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------


def weighted_ba(y, pred, k, w):
    hit = np.bincount(y, weights=w * (pred == y), minlength=k)
    tot = np.bincount(y, weights=w, minlength=k)
    m = tot > 0
    return float(np.mean(hit[m] / tot[m]))


def tilt(x: np.ndarray, lam: float) -> np.ndarray:
    zx = (x - x.mean()) / x.std()
    w = np.exp(lam * zx)
    return w / w.mean()


def offline_metrics(reb: dict, boot: list, prior_draws: dict) -> tuple[dict, dict]:
    """Per-version metrics and per-bootstrap-draw vectors (for paired deltas)."""
    comp = reb["comp"]
    v, n_cls = comp["v"], comp["n_cls"]
    y = v.y
    words = comp["words"]
    conf = np.exp(comp["v24_plain"]).max(1)  # one fixed confidence score for every version
    w_short, w_long = tilt(np.log(words), -1.0), tilt(np.log(words), 1.0)
    w_lowconf = tilt(conf, -1.0)
    hard = conf < np.median(conf)
    short60 = words < 60

    def full_metrics(pp, pt, rows):
        yy, a, b = y[rows], pp.argmax(1)[rows], pt.argmax(1)[rows]
        return {
            "plain_ba": balanced_accuracy(yy, a, n_cls),
            "tfidf_ba": balanced_accuracy(yy, b, n_cls),
            "plain_nll": nll_score(pp[rows], yy),
            "tfidf_nll": nll_score(pt[rows], yy),
            "len_short_tilt_ba": weighted_ba(yy, a, n_cls, w_short[rows]),
            "len_long_tilt_ba": weighted_ba(yy, a, n_cls, w_long[rows]),
            "short60_ba": balanced_accuracy(yy[short60[rows]], a[short60[rows]], n_cls),
            "lowconf_tilt_ba": weighted_ba(yy, a, n_cls, w_lowconf[rows]),
            "hard_half_ba": balanced_accuracy(yy[hard[rows]], a[hard[rows]], n_cls),
        }

    met, per_draw = {}, {}
    for name in VERSIONS:
        pp, pt = reb["plain"][name], reb["tfidf"][name]
        m = full_metrics(pp, pt, np.arange(len(y)))
        sh = reb["shift"][name]
        ref_ba = balanced_accuracy(y, sh["ref"].argmax(1), n_cls)
        m["fixed_param_ref_ba"] = ref_ba
        m["short10_ba"] = balanced_accuracy(y, sh["short10"].argmax(1), n_cls)
        m["short10_shift"] = m["short10_ba"] - ref_ba
        for tag in ("conf_x0.75", "conf_x1.33"):
            m[f"{tag}_ba"] = balanced_accuracy(y, sh[tag].argmax(1), n_cls)
            m[f"{tag}_shift"] = m[f"{tag}_ba"] - ref_ba
        for st_name, arr in reb["stress"][name].items():
            m[f"stress_{st_name}"] = float(arr.mean())
        m["drifted_mean_ba"] = float(np.mean([a.mean() for a in reb["stress"][name].values()]))
        pr_pred = pp.argmax(1)
        for pk, dl in prior_draws.items():
            m[f"prior_{pk}_ba"] = float(
                np.mean([balanced_accuracy(y[i], pr_pred[i], n_cls) for i in dl])
            )
            m[f"prior_{pk}_minrec"] = float(
                np.mean([_min_class_recall(y[i], pr_pred[i], n_cls) for i in dl])
            )
        met[name] = m
        per_draw[name] = [full_metrics(pp, pt, i) for i in boot]
    return met, per_draw


# ---------------------------------------------------------------------------------------------
# Public-board noise
# ---------------------------------------------------------------------------------------------


def public_noise(y, preds: dict, pairs, n_pub_list, sims, conc, seed=0):
    """SE of a public score, and paired SE of a public difference, by simulation.

    A public set is ``n_pub`` OOF passages, drawn within class from a Dirichlet(conc) class mix
    (the public class counts are unequal), scored for every submission on the same rows.
    """
    k = int(y.max()) + 1
    by_c = [np.flatnonzero(y == c) for c in range(k)]
    out = {}
    for n_pub in n_pub_list:
        rng = np.random.default_rng(seed + n_pub)
        draws = []
        for _ in range(sims):
            pi = rng.dirichlet(np.full(k, conc)) if conc else np.full(k, 1.0 / k)
            cnt = np.maximum(rng.multinomial(n_pub, pi), 1)
            draws.append(np.concatenate([rng.choice(by_c[c], cnt[c]) for c in range(k)]))
        ba = {
            nm: np.array([balanced_accuracy(y[i], p[i], k) for i in draws])
            for nm, p in preds.items()
        }
        res = {"abs_se": {nm: round(float(b.std(ddof=1)), 4) for nm, b in ba.items()}}
        res["pair_se"] = {
            f"{a}->{b}": round(float((ba[b] - ba[a]).std(ddof=1)), 4) for a, b in pairs
        }
        out[str(n_pub)] = res
    return out


# ---------------------------------------------------------------------------------------------
# Transfer model
# ---------------------------------------------------------------------------------------------


def fit_through_origin(x: np.ndarray, yv: np.ndarray) -> dict:
    beta = float((x @ yv) / (x @ x)) if (x @ x) > 0 else 0.0
    resid = yv - beta * x
    loo = []
    for i in range(len(x)):
        m = np.arange(len(x)) != i
        b = float((x[m] @ yv[m]) / (x[m] @ x[m])) if (x[m] @ x[m]) > 0 else 0.0
        loo.append(yv[i] - b * x[i])
    sign = float(np.mean(np.sign(x) == np.sign(yv))) if len(x) else 0.0
    rho = spearmanr(x, yv).statistic if np.ptp(x) > 0 else float("nan")
    return {
        "beta": round(beta, 3),
        "resid_sd": round(float(np.sqrt(np.mean(resid**2))), 4),
        "loo_rmse": round(float(np.sqrt(np.mean(np.square(loo)))), 4),
        "null_rmse": round(float(np.sqrt(np.mean(yv**2))), 4),
        "sign_agree": round(sign, 3),
        "spearman": round(float(rho), 3),
    }


def p_reach(gain, beta, sigma, need_lo=0.0070, need_hi=0.0080, n=2001):
    """P(public >= target): default target 0.720 with V25's 0.712 uniform on [0.7115, 0.7125).

    ``need_lo``/``need_hi`` bound the true public gain that a displayed target needs."""
    need = np.linspace(need_lo, need_hi, n)
    return float(np.mean(norm.sf((need - beta * gain) / sigma)))


def min_gain(target, beta, sigma, need=(0.0070, 0.0080)):
    lo, hi = -0.05, 0.20
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if p_reach(mid, beta, sigma, *need) < target:
            lo = mid
        else:
            hi = mid
    return round(hi, 4)


def _r(x, nd=4):
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return round(float(x), nd)
    return x


@app.command()
def main(
    stress_draws: int = 100,
    boot_draws: int = 1000,
    sims: int = 2000,
):
    t0 = time.time()
    reb = rebuild(stress_draws)
    comp = reb["comp"]
    v, n_cls = comp["v"], comp["n_cls"]
    y = v.y
    np.savez_compressed(
        CACHE,
        **{f"plain_{k}": a for k, a in reb["plain"].items()},
        **{f"tfidf_{k}": a for k, a in reb["tfidf"].items()},
    )

    boot = make_prompt_bootstrap(v.prompt, boot_draws)
    rng_p = np.random.default_rng(2026)
    prior_draws = {
        ("uniform" if c is None else f"conc_{c:g}"): [
            _draw_prior_shift_indices(y, n_cls, c, 2000, rng_p) for _ in range(60)
        ]
        for c in CONCENTRATIONS
    }
    met, per_draw = offline_metrics(reb, boot, prior_draws)

    # Paired deltas child - parent (and - V25), with prompt-bootstrap SD for full-row metrics
    # and the across-draw SE for stress structures (same draws for every version).
    pairs = [(spec[0], name) for name, spec in VERSIONS.items() if spec[0] in VERSIONS]
    lb = {name: spec[1] for name, spec in VERSIONS.items()}

    def delta_block(a, b):
        out = {}
        for key in met[b]:
            d = met[b][key] - met[a][key]
            if key in per_draw[b][0]:
                dd = np.array([pb[key] - pa[key] for pa, pb in zip(per_draw[a], per_draw[b])])
                out[key] = {
                    "delta": d,
                    "sd": float(dd.std(ddof=1)),
                    "lo": float(np.quantile(dd, 0.025)),
                    "hi": float(np.quantile(dd, 0.975)),
                }
            elif key.startswith("stress_"):
                st = key.removeprefix("stress_")
                dd = reb["stress"][b][st] - reb["stress"][a][st]
                out[key] = {"delta": d, "sd": float(dd.std(ddof=1) / np.sqrt(len(dd)))}
            else:
                out[key] = {"delta": d}
        disc = float(np.mean(reb["plain"][a].argmax(1) != reb["plain"][b].argmax(1)))
        out["discordance_plain"] = {"delta": disc}
        return out

    deltas = {f"{a}->{b}": delta_block(a, b) for a, b in pairs}
    deltas_vs_v25 = {f"V25->{b}": delta_block("V25", b) for b in VERSIONS if b != "V25"}

    # Public-board noise (the same public rows score every submission).
    # Plain predictions miss changes that only act on grouped rows (V21, V26's routed stacker),
    # and the hidden test is grouped, so the TF-IDF-mode pair SE is computed too and the larger
    # of the two is used.
    preds = {name: reb["plain"][name].argmax(1) for name in VERSIONS}
    preds_tf = {name: reb["tfidf"][name].argmax(1) for name in VERSIONS}
    noise, noise_tf = {}, {}
    for conc_tag, conc in (("dirichlet5", 5.0), ("uniform", None)):
        noise[conc_tag] = public_noise(y, preds, pairs, (800, 1200, 2000), sims, conc)
    noise_tf["dirichlet5"] = public_noise(y, preds_tf, pairs, (800, 1200, 2000), sims, 5.0)
    disc_tf = {f"{a}->{b}": round(float(np.mean(preds_tf[a] != preds_tf[b])), 4) for a, b in pairs}

    # Transfer fits: Delta LB on Delta offline metric across parent -> child pairs.
    d_lb = np.array([lb[b] - lb[a] for a, b in pairs])
    cand = [
        "plain_ba",
        "tfidf_ba",
        "plain_nll",
        "drifted_mean_ba",
        "stress_sparse-unequal-nogroup",
        "stress_testlike-bestfit",
        "stress_testlike-flat",
        "prior_conc_1_ba",
        "prior_conc_1_minrec",
        "short10_ba",
        "short60_ba",
        "len_short_tilt_ba",
        "lowconf_tilt_ba",
        "hard_half_ba",
        "conf_x0.75_ba",
        "conf_x1.33_ba",
    ]
    fits = {}
    for key in cand:
        x = np.array([deltas[f"{a}->{b}"][key]["delta"] for a, b in pairs])
        if key.endswith("_nll"):
            x = -x  # lower NLL is better
        fits[key] = fit_through_origin(x, d_lb)
        fits[key]["x"] = [round(float(t), 4) for t in x]
    # composite: the worst of plain, drifted and the confidence / length shifts
    comp_keys = ["plain_ba", "drifted_mean_ba", "conf_x0.75_ba", "len_short_tilt_ba"]
    xw = np.array([min(deltas[f"{a}->{b}"][k]["delta"] for k in comp_keys) for a, b in pairs])
    fits["min(plain, drifted, conf_x0.75, len_short)"] = {
        **fit_through_origin(xw, d_lb),
        "x": [round(float(t), 4) for t in xw],
    }

    # Noise-normalised public deltas: which board moves are larger than the board's own noise?
    pair_se = {
        k: max(se, noise_tf["dirichlet5"]["1200"]["pair_se"][k])
        for k, se in noise["dirichlet5"]["1200"]["pair_se"].items()
    }
    rounding_sd = 0.001 / np.sqrt(6.0)  # two scores each rounded to 3 decimals
    z_lb = {
        f"{a}->{b}": {
            "d_lb": round(lb[b] - lb[a], 3),
            "pair_se_public": pair_se[f"{a}->{b}"],
            "z": round((lb[b] - lb[a]) / np.sqrt(pair_se[f"{a}->{b}"] ** 2 + rounding_sd**2), 2),
            "discordance_plain": round(deltas[f"{a}->{b}"]["discordance_plain"]["delta"], 4),
            "discordance_tfidf": disc_tf[f"{a}->{b}"],
        }
        for a, b in pairs
    }

    # Gate model. Public delta = beta * offline delta + transfer error + public noise.
    # Transfer error = what is left of (Delta LB - Delta plain) after public noise. V23 is shown
    # apart: its loss is a GLM length-feature failure that the <10-token check flags directly.
    ps2 = np.array([pair_se[f"{a}->{b}"] ** 2 + rounding_sd**2 for a, b in pairs])
    resid_pl = d_lb - np.array(fits["plain_ba"]["x"])
    keep = np.array([b != "V23" for _, b in pairs])
    sig_transfer_all = float(np.sqrt(max(0.0, np.mean(resid_pl**2) - np.mean(ps2))))
    sig_transfer = float(np.sqrt(max(0.0, np.mean(resid_pl[keep] ** 2) - np.mean(ps2[keep]))))
    chi2_noise_only = {
        "all_pairs": round(float(np.sum(resid_pl**2 / ps2)), 2),
        "without_V23": round(float(np.sum(resid_pl[keep] ** 2 / ps2[keep])), 2),
        "dof": [len(ps2), int(keep.sum())],
    }
    # A V27 that gains ~+0.008 changes about as many predictions as V25 did over V24.
    disc_v25 = deltas["V24->V25"]["discordance_plain"]["delta"]
    gate, gate_hi = {}, {}
    for n_pub in ("800", "1200", "2000"):
        se_pair = noise["dirichlet5"][n_pub]["pair_se"]["V24->V25"]
        # A bigger change flips more passages: scale the paired SE by sqrt(discordance).
        se_big = se_pair * float(np.sqrt(0.08 / disc_v25))
        sig_hi = float(np.sqrt(se_big**2 + sig_transfer**2))
        gate_hi[n_pub] = {
            f"beta{beta:g}": {
                "to_0.752": {
                    f"p{int(t * 100)}": min_gain(t, beta, sig_hi, (0.0395, 0.0405))
                    for t in (0.5, 0.7, 0.9)
                },
                "to_0.754": {
                    f"p{int(t * 100)}": min_gain(t, beta, sig_hi, (0.0415, 0.0425))
                    for t in (0.5, 0.7, 0.9)
                },
            }
            for beta in (1.0, 0.75, 0.5)
        }
        gate_hi[n_pub]["sigma_at_8pct_discordance"] = round(sig_hi, 4)
        scen = {}
        for tag, beta, sig_t, se_use in (
            ("beta1_no_transfer_error", 1.0, 0.0, se_pair),
            ("beta1_fitted_transfer_error", 1.0, sig_transfer, se_pair),
            ("beta0.75_fitted_transfer_error", 0.75, sig_transfer, se_pair),
            ("beta0.5_fitted_transfer_error", 0.5, sig_transfer, se_pair),
            ("beta1_fitted_transfer_error_8pct_discordance", 1.0, sig_transfer, se_big),
            ("beta0.75_fitted_transfer_error_8pct_discordance", 0.75, sig_transfer, se_big),
        ):
            sig = float(np.sqrt(se_use**2 + sig_t**2 + (0.001 / np.sqrt(12)) ** 2))
            scen[tag] = {
                "sigma": round(sig, 4),
                "min_gain_p50": min_gain(0.5, beta, sig),
                "min_gain_p70": min_gain(0.7, beta, sig),
                "min_gain_p90": min_gain(0.9, beta, sig),
                "p_at_gain": {
                    f"{g:+.3f}": round(p_reach(g, beta, sig), 3)
                    for g in (0.005, 0.008, 0.010, 0.012, 0.015, 0.020)
                },
            }
        gate[n_pub] = {"pair_se_public": se_pair, "scenarios": scen}

    # Level model over all submissions with a plain OOF number.
    lvl = [(s[2]["plain"], s[1]) for s in SUBMISSIONS if "plain" in s[2] and s[1] > 0.6]
    lvl += [(met[nm]["plain_ba"], lb[nm]) for nm in ("V19", "V21", "V22", "V23", "V24")]
    xs, ys = np.array([a for a, _ in lvl]), np.array([b for _, b in lvl])
    slope, icpt = np.polyfit(xs, ys, 1)
    level = {
        "n": len(xs),
        "slope": round(float(slope), 3),
        "intercept": round(float(icpt), 4),
        "mean_gap_plain_minus_lb": round(float(np.mean(xs - ys)), 4),
        "sd_gap": round(float(np.std(xs - ys, ddof=1)), 4),
        "points": [[round(float(a), 4), b] for a, b in lvl],
    }

    report = {
        "note": (
            "Aggregate metrics only. GroupKFold(5) by prompt_id; one harness for V18-V26. "
            "Public fraction of the ~4,000-row hidden test is not published; 800/1200/2000 "
            "public rows bracket 20-50%."
        ),
        "submissions": [{"name": s[0], "public_lb": s[1], **s[2]} for s in SUBMISSIONS],
        "rebuilt_metrics": {k: _r(m) for k, m in met.items()},
        "parity_check": {
            "V25_plain": round(met["V25"]["plain_ba"], 4),
            "V25_tfidf": round(met["V25"]["tfidf_ba"], 4),
            "V26_plain": round(met["V26"]["plain_ba"], 4),
            "V26_tfidf": round(met["V26"]["tfidf_ba"], 4),
            "reference": "tier_a_combined_eval.json: V25 0.7424/0.7572, V26 0.7424/0.7602",
        },
        "deltas_parent_child": {k: _r(d) for k, d in deltas.items()},
        "deltas_vs_v25": {k: _r(d) for k, d in deltas_vs_v25.items()},
        "public_noise": noise,
        "public_delta_z": z_lb,
        "transfer_fits": fits,
        "public_noise_tfidf_mode": noise_tf,
        "transfer_error_sd_beyond_noise": {
            "without_V23": round(sig_transfer, 4),
            "all_pairs": round(sig_transfer_all, 4),
        },
        "chi2_plain_residual_vs_public_noise": chi2_noise_only,
        "level_model": level,
        "gate": gate,
        "gate_public_notebook_levels": gate_hi,
        "discordance_v24_v25": round(disc_v25, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = REPORTS_DIR / "v27_ws02_lb_transfer.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    logger.info(f"Wrote {out_path} in {report['elapsed_s']} s")


if __name__ == "__main__":
    app()
