"""V27 ws06: re-fit V25's existing blend parameters for robustness instead of mean OOF.

V25's member weights and temperatures, its GLM cover/weight and its ATLAS weight were each tuned
on mean out-of-fold NLL. V26 gained +0.003 OOF and lost 0.008 public because it broke under a
length/confidence shift. This module keeps V25's members (no new ones) and re-fits its
parameters (6 member weights, ATLAS weight, GLM 3-way / 18-class weights, GLM cover (may only
shrink, for the time budget), GLM LLR cap; ``--temps`` also frees the 6 member temperatures)
under nested ``GroupKFold(5)`` by ``prompt_id`` against robust objectives:

* scenario units: OOF TF-IDF and plain, short-heavy / long-heavy / low-confidence-heavy
  re-weightings, the ``<10``-token GLM clamp, the ws02 confidence shift (all members' log-probs
  x0.75 / x1.33) and the three drifted ``STRESS_STRUCTURES[:3]`` (fit draws use their own seed,
  disjoint from the evaluation draws, restricted to the outer-training rows);
* unit loss: class-balanced NLL (``cbnll``) or a sharpened class-balanced true-class probability
  (``softba``, a smooth stand-in for balanced accuracy);
* objectives: ``mean_plain`` (control), ``cvar_abs``, smooth ``minimax_regret`` against V25, and
  ``cvar_regret_draws`` (CVaR of per-draw regret); each with L2 shrinkage toward V25.

It then evaluates every fit with the V27 ws02 gate against V25 (plain / TF-IDF OOF with paired
prompt-bootstrap CIs, NLL CIs, the three drifted structures, Dirichlet prior shifts, length and
confidence resamples, the ``<10``-token clamp and the x0.75 / x1.33 confidence shift), and runs a
leave-one-member-out / weight-perturbation fragility audit of V25 under the same shifts. V25 is
reproduced exactly first (0.7572 / 0.7424 / drifted 0.7451).

    uv run python -m name_that_llm.modeling.v27_ws06_robust_blend cache
    uv run python -m name_that_llm.modeling.v27_ws06_robust_blend fit \\
        --variant minimax_regret --metric softba --lam 0.03
    uv run python -m name_that_llm.modeling.v27_ws06_robust_blend report

``cache`` takes about 4-10 min (V18Parts fits the GLM heads); each ``fit`` runs 6 optimisations
(5 outer folds + all rows, about 5-10 min each on a shared CPU); ``report`` writes
``reports/v27_ws06_robust_blend.json`` and ``reports/v27_ws06_params.json``.
"""

import json
import time

import joblib
from loguru import logger
import numpy as np
from scipy.optimize import minimize
import typer

from name_that_llm.config import INTERIM_DATA_DIR, REPORTS_DIR
from name_that_llm.glm_member import _prepare_x_for_head, _x3_for_head, fit_glm_head, glm_mass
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
    _build_v25_components,
    _draw_prior_shift_indices,
    _min_class_recall,
    _nll_paired_ci,
    _v25_pre_glm_and_post,
)

app = typer.Typer()

CACHE_DIR = INTERIM_DATA_DIR / "v27_ws06_robust_blend"
FIT_DIR = CACHE_DIR / "fits"
REPORT_PATH = REPORTS_DIR / "v27_ws06_robust_blend.json"
PARAMS_PATH = REPORTS_DIR / "v27_ws06_params.json"

MEMBERS = ("svm", "mbert", "q14", "gemma4", "q8", "wemm4")
GLM_VARIANTS = ("clean", "drift0", "drift1", "drift2", "short10")
ATLAS_COVER, ATLAS_TOPK = 0.40, 4
V25_GLM = {"w3": 1.25, "w18": 0.35, "cap": 2.0, "cover": 0.30}
V25_ATLAS_W, V25_ATLAS_ALPHA = 0.25, 41.96  # test-time values in the V25 notebook
STRESS = STRESS_STRUCTURES[:3]
N_EVAL_DRAWS = 200  # per structure, default_rng(7) as in v27_spo_diveye_eval
N_FIT_DRAWS = 16  # per structure, default_rng(1000): disjoint from the evaluation draws
N_FIT_USED = 10  # of those, used by the fits (CPU: each L-BFGS trial is a full FD gradient)
SHIFT_BETA = 1.0
SOFTBA_T = 0.3
CONF_SCALES = (
    0.75,
    1.33,
)  # ws02 gate: every member's log-probs x0.75 / x1.33, plain rows  # within-class tilt exp(beta * z) for the length / confidence re-weightings
N_SHIFT_DRAWS, SHIFT_SIZE = 100, 2000

# theta layout: 6 log weight multipliers, 6 log inverse-temperature multipliers, log ATLAS-w
# multiplier, log GLM w3 multiplier, log GLM w18 multiplier, cover offset, log llr-cap multiplier
N_THETA = 17
I_A, I_B, I_ATL, I_G3, I_G18, I_COV, I_CAP = 0, 6, 12, 13, 14, 15, 16
BOUNDS = (
    [(-2.5, 1.0)] * 6
    + [(-0.7, 0.7)] * 6
    + [(-1.5, 1.0), (-1.5, 0.7), (-1.5, 0.7)]
    # cover may only shrink: each GLM passage costs about 5.9 s on the 2xT4 budget
    + [(-0.10, 0.0), (-1.0, 0.7)]
)
THETA_NAMES = (
    [f"logw_{m}" for m in MEMBERS]
    + [f"loginvT_{m}" for m in MEMBERS]
    + ["log_atlas_w", "log_glm_w3", "log_glm_w18", "glm_cover_offset", "log_glm_cap"]
)


# ── Pipeline pieces ─────────────────────────────────────────────────────────────────────────────


def theta_to_params(theta: np.ndarray, base_w: np.ndarray) -> dict:
    t = np.asarray(theta, dtype=np.float64)
    return {
        "w": base_w * np.exp(t[I_A : I_A + 6]),
        "invT": np.exp(t[I_B : I_B + 6]),
        "atlas_mult": float(np.exp(t[I_ATL])),
        "w3": V25_GLM["w3"] * float(np.exp(t[I_G3])),
        "w18": V25_GLM["w18"] * float(np.exp(t[I_G18])),
        "cover": V25_GLM["cover"] + float(t[I_COV]),
        "cap": V25_GLM["cap"] * float(np.exp(t[I_CAP])),
    }


def penalty(theta: np.ndarray) -> float:
    t = np.asarray(theta, dtype=np.float64)
    return float(np.sum(t[:I_COV] ** 2) + (t[I_COV] / 0.10) ** 2 + t[I_CAP] ** 2)


def blend_base(lp: np.ndarray, p: dict) -> np.ndarray:
    """lp (6, R, K) V25 member log-probs -> log_softmax(sum w_m log_softmax(invT_m * lp_m))."""
    z = np.zeros(lp.shape[1:], dtype=np.float64)
    for m in range(lp.shape[0]):
        if p["w"][m] == 0.0:
            continue
        z += p["w"][m] * (lp[m] if p["invT"][m] == 1.0 else log_softmax(p["invT"][m] * lp[m]))
    return log_softmax(z)


def atlas_pre(
    base: np.ndarray, cen: np.ndarray, alpha: np.ndarray, w: np.ndarray, thr: np.ndarray
) -> np.ndarray:
    """V25 ``pre_glm clipped_ll top4``: row-wise ``apply_atlas_update`` with per-row params."""
    out = base.copy()
    top1 = np.exp(base).max(axis=1)
    rows = np.flatnonzero((top1 <= thr) & (w > 0))
    if len(rows):
        cols = np.argsort(-base[rows], axis=1, kind="stable")[:, :ATLAS_TOPK]
        sub = alpha[rows, None] * cen[rows[:, None], cols]
        sub = sub - sub.mean(axis=1, keepdims=True)
        out[rows[:, None], cols] += w[rows, None] * sub
    return log_softmax(out)


def glm_post(
    pre: np.ndarray,
    raw3: np.ndarray,
    lp18: np.ndarray,
    seg: np.ndarray,
    cover_row: np.ndarray,
    w3_row: np.ndarray,
    w18_row: np.ndarray,
    cap_row: np.ndarray,
    labels: list[str],
) -> np.ndarray:
    """GLM step: top ``cover`` share of each segment by GLM mass gets the capped hybrid delta."""
    mass = glm_mass(pre, labels)
    order = np.lexsort((-mass, seg))
    n_seg = np.bincount(seg)
    start = np.concatenate([[0], np.cumsum(n_seg)[:-1]])
    rank = np.empty(len(seg), dtype=np.int64)
    rank[order] = np.arange(len(seg)) - start[seg[order]]
    n_sel = np.round(cover_row * n_seg[seg]).astype(np.int64)
    sel = rank < n_sel
    cap = cap_row[:, None]
    d = w3_row[:, None] * cap * np.tanh(raw3 / cap) + w18_row[:, None] * lp18
    return log_softmax(pre + np.where(sel[:, None], d, 0.0))


def class_balanced_nll(
    post: np.ndarray,
    y: np.ndarray,
    unit: np.ndarray,
    n_units: int,
    k: int,
    wt=None,
    metric: str = "cbnll",
) -> np.ndarray:
    """Class-balanced loss per unit: NLL, or ``softba`` = minus the sharpened (T=0.3)
    probability of the true class, a smooth stand-in for balanced accuracy."""
    if metric == "softba":
        z = post / SOFTBA_T
        z = z - z.max(axis=1, keepdims=True)
        lz = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        nll = -np.exp(lz[np.arange(len(y)), y])
    else:
        nll = -post[np.arange(len(y)), y]
    wt = np.ones(len(y)) if wt is None else wt
    key = unit * k + y
    s = np.bincount(key, weights=wt * nll, minlength=n_units * k).reshape(n_units, k)
    c = np.bincount(key, weights=wt, minlength=n_units * k).reshape(n_units, k)
    present = c > 0
    per = np.where(present, s / np.where(present, c, 1.0), 0.0)
    return per.sum(axis=1) / np.maximum(present.sum(axis=1), 1)


# ── Cache ───────────────────────────────────────────────────────────────────────────────────────


def _glm_parts_oof(x_pb, x_variants, col_names, y, fold, labels):
    """Per-fold PB-115 hybrid_rbf_svc heads -> raw (pre-cap) 3-way LLR delta and 18c log-probs."""
    str_y = np.asarray(labels)[y]
    n, k = len(y), len(labels)
    raw3 = {name: np.zeros((n, k)) for name in x_variants}
    lp18 = {name: np.zeros((n, k)) for name in x_variants}
    for f in range(5):
        fit_m, held = fold != f, fold == f
        hd = fit_glm_head(
            x_pb[fit_m],
            str_y[fit_m],
            labels,
            mode="hybrid_rbf_svc",
            C=1.0,
            C18=0.02,
            col_names=col_names,
        )
        for name, x in x_variants.items():
            xa = _prepare_x_for_head(hd, np.asarray(x[held], dtype=np.float64))
            probs = np.clip(hd["clf3"].predict_proba(_x3_for_head(hd, xa)), 1e-12, 1.0)
            llr = np.log(probs) - hd["log_prior"][None, :]
            dl = np.empty((len(xa), k))
            dl[:, hd["non_cols"]] = llr[:, 0:1]
            dl[:, hd["g0"]] = llr[:, 1]
            dl[:, hd["g1"]] = llr[:, 2]
            raw3[name][held] = dl
            lp18[name][held] = hd["model18"].predict_log_proba(xa)
    return raw3, lp18


def _native_draw(v, idx, grp, cent):
    q8 = log_softmax(calibrate_native_rows(v.native["q8"], idx, grp, cent) / V18["q8"][1])
    wm = log_softmax(calibrate_native_rows(v.native["wemm4"], idx, grp, cent) / V18["wemm4"][1])
    return q8, wm


@app.command()
def cache():
    """Build V25's components once, reproduce V25 and store every array the fits need."""
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    comp = _build_v25_components()
    v, labels, n_cls = comp["v"], comp["labels"], comp["n_cls"]
    logger.info(f"components built in {time.time() - t0:.0f}s")

    x_pb, col_names = comp["x_pb"], comp["col_names"]
    x_short10 = x_pb.copy()
    x_short10[:, col_names.index("flash:n_tok")] = 8.0
    if "glm53:n_tok" in col_names:
        x_short10[:, col_names.index("glm53:n_tok")] = 8.0
    x_var = {
        "clean": x_pb,
        "drift0": comp["x_drift"][0],
        "drift1": comp["x_drift"][1],
        "drift2": comp["x_drift"][2],
        "short10": x_short10,
    }
    raw3, lp18 = _glm_parts_oof(x_pb, x_var, col_names, v.y, v.fold, labels)
    cap = V25_GLM["cap"]
    d_clean = V25_GLM["w3"] * cap * np.tanh(raw3["clean"] / cap) + V25_GLM["w18"] * lp18["clean"]

    _, _, v25_tf, fp_tf = _v25_pre_glm_and_post(
        comp["v24_tfidf"], comp["cen_at"], d_clean, v.y, v.fold, labels
    )
    _, _, v25_p, fp_p = _v25_pre_glm_and_post(
        comp["v24_plain"], comp["cen_at"], d_clean, v.y, v.fold, labels
    )
    ba_tf = balanced_accuracy(v.y, v25_tf.argmax(1), n_cls)
    ba_p = balanced_accuracy(v.y, v25_p.argmax(1), n_cls)
    logger.info(f"V25 parity: tfidf={ba_tf:.4f} plain={ba_p:.4f}")
    assert abs(ba_tf - 0.7572) <= 0.0005 and abs(ba_p - 0.7424) <= 0.0005

    def _stress_draws(seed, n_draws):
        rng = np.random.default_rng(seed)
        out = {}
        for st in STRESS:
            out[st.name] = [st.draw(v.y, v.prompt, v.text, n_cls, rng) for _ in range(n_draws)]
        return out

    # Evaluation draws: exactly v27_spo_diveye_eval's default_rng(7) stream
    eval_draws = _stress_draws(7, N_EVAL_DRAWS)
    eval_native = {
        st.name: [_native_draw(v, i, g, st.native_cent) for i, g in eval_draws[st.name]]
        for st in STRESS
    }
    # Fit draws: own stream, restricted per outer fold to the training rows, natives re-centred
    fit_draws = _stress_draws(1000, N_FIT_DRAWS)
    fit_native = {}
    for outer in ("all", 0, 1, 2, 3, 4):
        for st in STRESS:
            items = []
            for idx, grp in fit_draws[st.name]:
                keep = np.ones(len(idx), bool) if outer == "all" else v.fold[idx] != outer
                i2 = idx[keep]
                g2 = np.unique(grp[keep], return_inverse=True)[1]
                items.append((i2, g2, *_native_draw(v, i2, g2, st.native_cent)))
            fit_native[(outer, st.name)] = items
    logger.info(f"stress natives cached at {time.time() - t0:.0f}s")

    lp_tf = np.stack([comp["lp_base_tf"][m] for m in MEMBERS])
    lp_p = np.stack([comp["lp_base_p"][m] for m in MEMBERS])
    base_w = np.array([comp["base_weights"][m] for m in MEMBERS])
    data = {
        "labels": labels,
        "y": v.y,
        "fold": v.fold,
        "prompt": v.prompt,
        "words": comp["words"],
        "lp_tf": lp_tf,
        "lp_p": lp_p,
        "base_w": base_w,
        "cen_at": comp["cen_at"],
        "raw3": raw3,
        "lp18": lp18,
        "fp_tf": fp_tf,
        "fp_p": fp_p,
        "v25_tf": v25_tf,
        "v25_p": v25_p,
        "eval_draws": {k: [d[0] for d in val] for k, val in eval_draws.items()},
        "eval_native": eval_native,
        "fit_native": fit_native,
    }
    joblib.dump(data, CACHE_DIR / "cache.joblib", compress=3)
    logger.info(f"cache written in {time.time() - t0:.0f}s")


def load_cache() -> dict:
    return joblib.load(CACHE_DIR / "cache.joblib")


# ── Batched V25 pipeline with per-fold parameters ───────────────────────────────────────────────


class Batch:
    """Concatenated rows of several segments (each segment = one GLM-cover batch)."""

    def __init__(self, d: dict, parts: list[dict]):
        self.lp = np.concatenate([p["lp"] for p in parts], axis=1)
        self.rows = np.concatenate([p["rows"] for p in parts])
        self.mode = np.concatenate([np.full(len(p["rows"]), p["mode"]) for p in parts])
        seg = []
        for si, p in enumerate(parts):
            seg.append(np.full(len(p["rows"]), si) if p.get("seg") is None else p["seg"])
        self.seg = np.concatenate(seg).astype(np.int64)
        self.raw3 = np.concatenate([d["raw3"][p["glm"]][p["rows"]] for p in parts])
        self.lp18 = np.concatenate([d["lp18"][p["glm"]][p["rows"]] for p in parts])
        self.y = d["y"][self.rows]
        self.fold = d["fold"][self.rows]
        self.cen = d["cen_at"][self.rows]
        fp = {0: d["fp_tf"], 1: d["fp_p"]}
        self.alpha = np.array([fp[m][f]["alpha"] for m, f in zip(self.mode, self.fold)])
        self.w_atl = np.array([fp[m][f]["w"] for m, f in zip(self.mode, self.fold)])


def fold_thresholds(d: dict, params: list[dict]) -> np.ndarray:
    """thr[f, mode]: 0.40 quantile of top-1 prob of fold f's base over the rows outside fold f."""
    thr = np.zeros((5, 2))
    cache_base = {}
    for f in range(5):
        key = id(params[f])
        if key not in cache_base:
            cache_base[key] = [
                np.exp(blend_base(d[k], params[f])).max(1) for k in ("lp_tf", "lp_p")
            ]
        for mi in range(2):
            thr[f, mi] = np.quantile(cache_base[key][mi][d["fold"] != f], ATLAS_COVER)
    return thr


def predict(
    d: dict, b: Batch, params: list[dict], thr: np.ndarray, base: np.ndarray | None = None
) -> np.ndarray:
    """Post-GLM log-probs of a batch; row r uses params[fold[r]]."""
    if base is None:
        k = b.lp.shape[2]
        base = np.zeros((len(b.y), k))
        groups: dict[int, list[int]] = {}
        for f in range(5):
            groups.setdefault(id(params[f]), []).append(f)
        for fs in groups.values():
            m = np.isin(b.fold, fs)
            if m.any():
                base[m] = blend_base(b.lp[:, m], params[fs[0]])
    mult = np.array([params[f]["atlas_mult"] for f in range(5)])[b.fold]
    pre = atlas_pre(base, b.cen, b.alpha, b.w_atl * mult, thr[b.fold, b.mode])
    pick = lambda key: np.array([params[f][key] for f in range(5)])[b.fold]
    return glm_post(
        pre,
        b.raw3,
        b.lp18,
        b.seg,
        pick("cover"),
        pick("w3"),
        pick("w18"),
        pick("cap"),
        d["labels"],
    )


def oof_parts(d: dict, mode: int, glm: str = "clean") -> list[dict]:
    """Full OOF rows, one GLM segment per fold as in ``_v25_pre_glm_and_post``."""
    key = "lp_tf" if mode == 0 else "lp_p"
    rows = np.concatenate([np.flatnonzero(d["fold"] == f) for f in range(5)])
    return [
        {
            "lp": d[key][:, rows],
            "rows": rows,
            "mode": mode,
            "glm": glm,
            "seg": d["fold"][rows].astype(np.int64),
        }
    ]


def stress_lp(d: dict, rows: np.ndarray, q8: np.ndarray, wm: np.ndarray) -> np.ndarray:
    lp = d["lp_p"][:, rows].copy()
    lp[MEMBERS.index("q8")] = q8
    lp[MEMBERS.index("wemm4")] = wm
    return lp


def shift_weights(d: dict) -> dict[str, np.ndarray]:
    """Within-class tilts used both as fit re-weightings and as evaluation resampling weights."""
    lw = np.log(d["words"])
    z_len = (lw - lw.mean()) / lw.std()
    top1 = np.exp(d["v25_tf"]).max(1)
    z_conf = (top1 - top1.mean()) / top1.std()
    return {
        "short_heavy": np.exp(-SHIFT_BETA * z_len),
        "long_heavy": np.exp(SHIFT_BETA * z_len),
        "lowconf_heavy": np.exp(-SHIFT_BETA * z_conf),
    }


# ── Fitting ─────────────────────────────────────────────────────────────────────────────────────


class FitProblem:
    """All scenario units of one outer fold (``outer='all'`` uses every row)."""

    def __init__(self, d: dict, outer, metric: str = "cbnll"):
        self.d = d
        self.metric = metric
        self.b_conf = Batch(d, oof_parts(d, 1))
        self.k = len(d["labels"])
        train = np.ones(len(d["y"]), bool) if outer == "all" else d["fold"] != outer
        parts = []
        parts += [{**oof_parts(d, 0)[0]}]
        parts += [{**oof_parts(d, 1)[0], "seg": d["fold"][oof_parts(d, 1)[0]["rows"]] + 5}]
        tf_rows = oof_parts(d, 0)[0]["rows"]
        parts += [{**oof_parts(d, 0, "short10")[0], "seg": d["fold"][tf_rows] + 10}]
        self.n_oof = len(tf_rows)
        unit_names = ["base_tf", "base_p", "short10"]
        self.draw_units = []
        seg_next = 15
        for st in STRESS:
            fit_items = d["fit_native"][(outer, st.name)][:N_FIT_USED]
            for di, (rows, _, q8, wm) in enumerate(fit_items):
                mode = 0 if st.native_cent else 1
                parts.append(
                    {
                        "lp": stress_lp(d, rows, q8, wm),
                        "rows": rows,
                        "mode": mode,
                        "glm": f"drift{di % 3}",
                        "seg": np.full(len(rows), seg_next),
                    }
                )
                seg_next += 1
                self.draw_units.append(st.name)
        self.b = Batch(d, parts)
        n = self.n_oof
        # unit id per batch row: OOF rows outside the training set are dropped (-1)
        unit = np.full(len(self.b.y), -1, dtype=np.int64)
        unit[:n] = np.where(train[tf_rows], 0, -1)
        unit[n : 2 * n] = np.where(train[tf_rows], 1, -1)
        unit[2 * n : 3 * n] = np.where(train[tf_rows], 2, -1)
        unit[3 * n :] = 3 + (self.b.seg[3 * n :] - 15)
        self.unit = unit
        self.n_units = 3 + len(self.draw_units)
        self.unit_names = unit_names
        self.keep = unit >= 0
        tilts = shift_weights(d)
        self.tilts = {k: w[tf_rows] for k, w in tilts.items()}
        self.train_tf = train[tf_rows]
        # fast path: members other than q8/wemm4 are identical in every scenario -> temper them
        # once on the 2,699 rows and gather; only the natives are re-tempered on stress rows
        self.tf_rows = tf_rows
        st_parts = parts[3:]
        self.st_rows = np.concatenate([p["rows"] for p in st_parts])
        self.st_q8 = np.concatenate([p["lp"][MEMBERS.index("q8")] for p in st_parts])
        self.st_wm = np.concatenate([p["lp"][MEMBERS.index("wemm4")] for p in st_parts])
        self.not_f = [d["fold"] != f for f in range(5)]

    def _base(self, p: dict) -> tuple[np.ndarray, np.ndarray]:
        d, w, it = self.d, p["w"], p["invT"]

        def ls(m: int, x: np.ndarray) -> np.ndarray:
            return x if it[m] == 1.0 else log_softmax(it[m] * x)

        iq, iw = MEMBERS.index("q8"), MEMBERS.index("wemm4")
        shared = sum(w[m] * ls(m, d["lp_p"][m]) for m in range(6) if m not in (iq, iw))
        base_tf = log_softmax(
            shared + w[iq] * ls(iq, d["lp_tf"][iq]) + w[iw] * ls(iw, d["lp_tf"][iw])
        )
        base_p = log_softmax(
            shared + w[iq] * ls(iq, d["lp_p"][iq]) + w[iw] * ls(iw, d["lp_p"][iw])
        )
        base_st = log_softmax(
            shared[self.st_rows] + w[iq] * ls(iq, self.st_q8) + w[iw] * ls(iw, self.st_wm)
        )
        thr = np.zeros((5, 2))
        t_tf, t_p = np.exp(base_tf).max(1), np.exp(base_p).max(1)
        for f in range(5):
            thr[f, 0] = np.quantile(t_tf[self.not_f[f]], ATLAS_COVER)
            thr[f, 1] = np.quantile(t_p[self.not_f[f]], ATLAS_COVER)
        r = self.tf_rows
        return np.concatenate([base_tf[r], base_p[r], base_tf[r], base_st]), thr

    def unit_losses(self, theta: np.ndarray) -> dict:
        p = theta_to_params(theta, self.d["base_w"])
        params = [p] * 5
        base, thr = self._base(p)
        post = predict(self.d, self.b, params, thr, base)
        keep = self.keep
        mt = self.metric
        per_unit = class_balanced_nll(
            post[keep], self.b.y[keep], self.unit[keep], self.n_units, self.k, metric=mt
        )
        n = self.n_oof
        tr = self.train_tf
        post_tf, y_tf = post[:n][tr], self.b.y[:n][tr]
        tilt = {
            name: class_balanced_nll(post_tf, y_tf, np.zeros(tr.sum(), int), 1, self.k, w[tr], mt)[
                0
            ]
            for name, w in self.tilts.items()
        }
        # confidence shift: all members' log-probs scaled (= inverse temperatures scaled)
        conf = {}
        for sc in CONF_SCALES:
            p_s = {**p, "invT": p["invT"] * sc}
            base_s = blend_base(self.d["lp_p"], p_s)
            t1 = np.exp(base_s).max(1)
            thr_s = np.zeros((5, 2))
            for f in range(5):
                thr_s[f, :] = np.quantile(t1[self.not_f[f]], ATLAS_COVER)
            post_s = predict(self.d, self.b_conf, [p_s] * 5, thr_s, base_s[self.tf_rows])
            conf[f"conf_x{sc:g}"] = class_balanced_nll(
                post_s[tr], self.b_conf.y[tr], np.zeros(tr.sum(), int), 1, self.k, None, mt
            )[0]
        draws = per_unit[3:]
        stress = {
            st.name: float(np.mean(draws[[u == st.name for u in self.draw_units]]))
            for st in STRESS
        }
        units = {
            "base_tf": per_unit[0],
            "base_p": per_unit[1],
            "short10": per_unit[2],
            **tilt,
            **conf,
            **stress,
        }
        return {"units": units, "draws": draws}


VARIANTS = ("mean_plain", "cvar_abs", "minimax_regret", "cvar_regret_draws")


def _cvar(x: np.ndarray, alpha: float) -> float:
    m = max(1, int(np.ceil(alpha * len(x))))
    return float(np.mean(np.sort(x)[-m:]))


def objective(prob: FitProblem, variant: str, lam: float, ref: dict):
    def f(theta):
        out = prob.unit_losses(theta)
        u = out["units"]
        names = list(u)
        vals = np.array([u[k] for k in names])
        if variant == "mean_plain":
            core = u["base_p"]
        elif variant == "cvar_abs":
            core = _cvar(vals, 1 / 3)
        elif variant == "minimax_regret":
            r = vals - np.array([ref["units"][k] for k in names])
            tau = 0.001
            core = tau * np.log(np.sum(np.exp((r - r.max()) / tau))) + r.max() + 0.5 * r.mean()
        elif variant == "cvar_regret_draws":
            r_units = np.array([u[k] - ref["units"][k] for k in names if k not in STRESS_NAMES])
            r_draws = out["draws"] - ref["draws"]
            core = _cvar(np.concatenate([r_units, r_draws]), 0.2)
        else:
            raise ValueError(variant)
        return core + lam * penalty(theta)

    return f


STRESS_NAMES = tuple(st.name for st in STRESS)


TEMP_IDX = tuple(range(I_B, I_B + 6))


def fit_one(
    prob: FitProblem, variant: str, lam: float, temps: bool = False
) -> tuple[np.ndarray, dict]:
    """L-BFGS-B from V25 (theta = 0). Without ``temps`` the six per-member temperatures stay at
    V25's: in a log-linear pool they are nearly confounded with the weights."""
    theta0 = np.zeros(N_THETA)
    ref = prob.unit_losses(theta0)
    fobj = objective(prob, variant, lam, ref)
    free = np.array([i for i in range(N_THETA) if temps or i not in TEMP_IDX])

    def f_free(x):
        t = theta0.copy()
        t[free] = x
        return fobj(t)

    res = minimize(
        f_free,
        theta0[free],
        method="L-BFGS-B",
        bounds=[BOUNDS[i] for i in free],
        options={"eps": 5e-3, "maxiter": 25, "maxfun": 700},
    )
    theta = theta0.copy()
    theta[free] = res.x
    res.x = theta
    after = prob.unit_losses(res.x)
    info = {
        "fun0": round(float(fobj(theta0)), 6),
        "fun": round(float(res.fun), 6),
        "nfev": int(res.nfev),
        "units_v25": {k: round(float(x), 5) for k, x in ref["units"].items()},
        "units_fit": {k: round(float(x), 5) for k, x in after["units"].items()},
    }
    return res.x, info


@app.command()
def fit(
    variant: str = "minimax_regret",
    lam: float = 0.03,
    metric: str = "cbnll",
    temps: bool = False,
    outers: str = "0,1,2,3,4,all",
):
    """Fit one objective variant per outer fold (nested) and on all rows (for the builder)."""
    assert variant in VARIANTS, variant
    FIT_DIR.mkdir(parents=True, exist_ok=True)
    d = load_cache()
    tag = f"{variant}_{metric}_lam{lam:g}" + ("_temps" if temps else "")
    path = FIT_DIR / f"{tag}.json"
    out = (
        json.loads(path.read_text())
        if path.exists()
        else {"variant": variant, "lam": lam, "metric": metric}
    )
    for o in outers.split(","):
        outer = "all" if o == "all" else int(o)
        t0 = time.time()
        prob = FitProblem(d, outer, metric)
        theta, info = fit_one(prob, variant, lam, temps)
        out[str(outer)] = {"theta": [round(float(x), 6) for x in theta], **info}
        path.write_text(json.dumps(out, indent=1) + "\n")
        logger.info(
            f"{tag} outer={outer}: {info['fun0']} -> {info['fun']} in {time.time() - t0:.0f}s"
        )


# ── Evaluation (full gate) ──────────────────────────────────────────────────────────────────────


class Evaluator:
    def __init__(self, d: dict, draws: int = 2000):
        self.d = d
        self.k = len(d["labels"])
        y = d["y"]
        self.boot = make_prompt_bootstrap(d["prompt"], draws, 0)
        self.b_tf = Batch(d, oof_parts(d, 0))
        self.b_p = Batch(d, oof_parts(d, 1))
        self.b_s10 = Batch(d, oof_parts(d, 0, "short10"))
        self.b_p_s10 = Batch(d, oof_parts(d, 1, "short10"))
        self.rows = self.b_tf.rows  # fold-sorted order -> map back to train order
        self.inv = np.argsort(self.rows)
        # stress: one concatenated batch per structure, each draw its own GLM segment
        self.b_st = {}
        for st in STRESS:
            parts = []
            for di, (rows, (q8, wm)) in enumerate(
                zip(d["eval_draws"][st.name], d["eval_native"][st.name])
            ):
                parts.append(
                    {
                        "lp": stress_lp(d, rows, q8, wm),
                        "rows": rows,
                        "mode": 0 if st.native_cent else 1,
                        "glm": f"drift{di % 3}",
                    }
                )
            self.b_st[st.name] = Batch(d, parts)
        rng_p = np.random.default_rng(2026)
        self.prior_draws = {
            ("uniform" if c is None else f"conc_{c:g}"): [
                _draw_prior_shift_indices(y, self.k, c, 2000, rng_p) for _ in range(100)
            ]
            for c in CONCENTRATIONS
        }
        rng_l = np.random.default_rng(31)
        tilts = shift_weights(d)
        by_c = [np.flatnonzero(y == c) for c in range(self.k)]
        self.shift_draws = {}
        for name, w in tilts.items():
            lst = []
            for _ in range(N_SHIFT_DRAWS):
                counts = rng_l.multinomial(SHIFT_SIZE, np.full(self.k, 1 / self.k))
                idx = [
                    rng_l.choice(by_c[c], size=int(counts[c]), p=w[by_c[c]] / w[by_c[c]].sum())
                    for c in range(self.k)
                    if counts[c]
                ]
                lst.append(np.concatenate(idx))
            self.shift_draws[name] = lst
        self.short60 = d["words"] < 60
        self.long150 = d["words"] >= 150

    def posts(self, params: list[dict]) -> dict:
        d = self.d
        thr = fold_thresholds(d, params)
        out = {
            "tf": predict(d, self.b_tf, params, thr)[self.inv],
            "p": predict(d, self.b_p, params, thr)[self.inv],
            "s10": predict(d, self.b_s10, params, thr)[self.inv],
        }
        for st in STRESS:
            out[st.name] = predict(d, self.b_st[st.name], params, thr)
        # ws02 shift tests on plain rows with fixed (fold) parameters
        out["p_s10"] = predict(d, self.b_p_s10, params, thr)[self.inv]
        for sc in CONF_SCALES:
            ps = [{**q, "invT": q["invT"] * sc} for q in params]
            uniq = {id(q): q2 for q, q2 in zip(params, ps)}
            ps = [uniq[id(q)] for q in params]  # keep shared objects shared
            out[f"p_conf{sc:g}"] = predict(d, self.b_p, ps, fold_thresholds(d, ps))[self.inv]
        return out

    def metrics(self, po: dict) -> dict:
        """Raw per-draw arrays for paired comparisons."""
        y, k = self.d["y"], self.k
        m = {"pred_tf": po["tf"].argmax(1), "pred_p": po["p"].argmax(1)}
        for st in STRESS:
            b = self.b_st[st.name]
            pred = po[st.name].argmax(1)
            bas, nlls = [], []
            for s in range(b.seg.max() + 1):
                sm = b.seg == s
                bas.append(balanced_accuracy(b.y[sm], pred[sm], k))
                nlls.append(nll_score(po[st.name][sm], b.y[sm]))
            m[st.name] = (np.array(bas), np.array(nlls))
        for name, dl in {**self.prior_draws, **self.shift_draws}.items():
            bas, mins = [], []
            for idx in dl:
                pr = m["pred_tf"][idx]
                bas.append(balanced_accuracy(y[idx], pr, k))
                mins.append(_min_class_recall(y[idx], pr, k))
            m[name] = (np.array(bas), np.array(mins))
        m["pred_s10"] = po["s10"].argmax(1)
        m["pred_p_s10"] = po["p_s10"].argmax(1)
        for sc in CONF_SCALES:
            m[f"pred_p_conf{sc:g}"] = po[f"p_conf{sc:g}"].argmax(1)
        return m

    def summary(self, po: dict, m: dict, ref_po: dict, ref_m: dict) -> dict:
        y, k, boot = self.d["y"], self.k, self.boot
        out = {
            "tfidf_ba": round(balanced_accuracy(y, m["pred_tf"], k), 4),
            "tfidf_ba_ci": paired_ci(y, m["pred_tf"], ref_m["pred_tf"], k, boot),
            "plain_ba": round(balanced_accuracy(y, m["pred_p"], k), 4),
            "plain_ba_ci": paired_ci(y, m["pred_p"], ref_m["pred_p"], k, boot),
            "tfidf_nll": round(nll_score(po["tf"], y), 4),
            "tfidf_nll_ci": _nll_paired_ci(po["tf"], ref_po["tf"], y, boot),
            "plain_nll": round(nll_score(po["p"], y), 4),
            "plain_nll_ci": _nll_paired_ci(po["p"], ref_po["p"], y, boot),
        }
        stress = {}
        for st in STRESS:
            ba, nl = m[st.name]
            dba = ba - ref_m[st.name][0]
            stress[st.name] = {
                "mean_ba": round(float(ba.mean()), 4),
                "se": round(float(ba.std(ddof=1) / np.sqrt(len(ba))), 4),
                "mean_nll": round(float(nl.mean()), 4),
                "delta_ba": round(float(dba.mean()), 4),
                "delta_se_paired": round(float(dba.std(ddof=1) / np.sqrt(len(dba))), 4),
            }
        stress["mean_drifted_ba"] = round(
            float(np.mean([stress[s]["mean_ba"] for s in STRESS_NAMES])), 4
        )
        stress["mean_drifted_nll"] = round(
            float(np.mean([stress[s]["mean_nll"] for s in STRESS_NAMES])), 4
        )
        out["stress"] = stress
        for group, names in (
            ("prior_shift", self.prior_draws),
            ("length_conf_shift", self.shift_draws),
        ):
            g = {}
            for name in names:
                ba, mr = m[name]
                dba = ba - ref_m[name][0]
                g[name] = {
                    "ba": round(float(ba.mean()), 4),
                    "se": round(float(ba.std(ddof=1) / np.sqrt(len(ba))), 4),
                    "min_rec": round(float(mr.mean()), 4),
                    "delta_ba": round(float(dba.mean()), 4),
                    "delta_se_paired": round(float(dba.std(ddof=1) / np.sqrt(len(dba))), 4),
                }
            out[group] = g
        ls = out["length_conf_shift"]
        for name, mask in (("short60_subset", self.short60), ("long150_subset", self.long150)):
            sub = np.flatnonzero(mask)
            pos = np.full(len(y), -1)
            pos[sub] = np.arange(len(sub))
            sboot = [pos[i[mask[i]]] for i in boot]
            ci = paired_ci(y[sub], m["pred_tf"][sub], ref_m["pred_tf"][sub], k, sboot)
            ls[name] = {
                "ba": round(balanced_accuracy(y[sub], m["pred_tf"][sub], k), 4),
                "delta_ba": ci["delta"],
                "ci": ci,
                "n": int(mask.sum()),
            }
        ls["ood_short10_tfidf"] = {
            "ba": round(balanced_accuracy(y, m["pred_s10"], k), 4),
            "ci": paired_ci(y, m["pred_s10"], ref_m["pred_s10"], k, boot),
        }
        # ws02 gate shifts: shift = BA(shifted) - BA(plain), compared with V25's own shift
        ba_p = balanced_accuracy(y, m["pred_p"], k)
        ba_p_ref = balanced_accuracy(y, ref_m["pred_p"], k)
        ws02 = {}
        for name, key in [("short10_plain", "pred_p_s10")] + [
            (f"conf_x{sc:g}", f"pred_p_conf{sc:g}") for sc in CONF_SCALES
        ]:
            sh = balanced_accuracy(y, m[key], k) - ba_p
            sh_ref = balanced_accuracy(y, ref_m[key], k) - ba_p_ref
            ws02[name] = {
                "ba": round(balanced_accuracy(y, m[key], k), 4),
                "shift": round(sh, 4),
                "v25_shift": round(sh_ref, 4),
                "extra_loss_vs_v25": round(sh - sh_ref, 4),
            }
        out["ws02_shifts"] = ws02
        return out


def gate(s: dict) -> dict:
    """V27 promotion gate against V25 (ws02 rule, 2026-12-19); other shifts are warnings."""
    fails, warns = [], []
    p = s["plain_ba_ci"]
    if not (p["delta"] >= 0.012 and p["lo"] > 0):
        fails.append("plain_oof_gain<0.012_or_ci_lo<=0")
    if s["stress"]["mean_drifted_ba"] - s["_v25_drifted"] < 0.006:
        fails.append("drifted_gain<0.006")
    for st in STRESS_NAMES:
        if s["stress"][st]["delta_ba"] < -s["stress"][st]["se"]:
            fails.append(f"stress:{st}")
    ws = s["ws02_shifts"]
    if ws["short10_plain"]["extra_loss_vs_v25"] < -0.005:
        fails.append("short10_clamp")
    for sc in CONF_SCALES:
        if ws[f"conf_x{sc:g}"]["extra_loss_vs_v25"] < -0.003:
            fails.append(f"conf_x{sc:g}")
    for grp in ("prior_shift", "length_conf_shift"):
        for name, r in s[grp].items():
            if "se" in r:
                se = r["se"]
                delta = r["delta_ba"]
            else:  # OOF subsets / <10-token clamp: bootstrap SE ~ CI width / 3.92
                ci = r["ci"]
                se = (ci["hi"] - ci["lo"]) / 3.92
                delta = ci["delta"]
            if delta < -se:
                warns.append(f"{grp}:{name}")
    return {
        "promotable": not fails,
        "fails": fails,
        "robust_only_fails": [f for f in fails if not f.startswith(("plain_oof", "drifted"))],
        "warnings_1se": warns,
    }


def builder_params(theta: np.ndarray, base_w: np.ndarray) -> dict:
    """Map theta to the ``kaggle_notebook.py`` flags V25 uses."""
    p = theta_to_params(theta, base_w)
    w = dict(zip(MEMBERS, p["w"]))
    t = dict(zip(MEMBERS, 1.0 / p["invT"]))
    # V25 temperatures: SVM is a multiplier on scores, the rest divide logits
    v25_t = {
        "svm": V18["svm"][1],
        "mbert": V18["mbert"][1],
        "q14": V18["q14"][1],
        "gemma4": 1.7678,
        "q8": V18["q8"][1],
        "wemm4": V18["wemm4"][1],
    }
    q14_total = w["q14"] + w["gemma4"]
    return {
        "t_svm": round(v25_t["svm"] / t["svm"], 4),
        "w_svm": round(w["svm"], 5),
        "modernbert_w": round(w["mbert"], 5),
        "modernbert_temp": round(v25_t["mbert"] * t["mbert"], 4),
        "lora": {"lora_out_14b_full": round(q14_total, 5)},
        "lora_temp": {
            "lora_out_14b_full": round(v25_t["q14"] * t["q14"], 4),
            "lora_out_gemma4_12b_step4": round(v25_t["gemma4"] * t["gemma4"], 4),
        },
        "late_lora": {"lora_out_gemma4_12b_step4": f"{w['gemma4']:.5f}:lora_out_14b_full"},
        "native_w": round(w["q8"], 5),
        "native_temp": round(v25_t["q8"] * t["q8"], 4),
        "wemm_w": round(w["wemm4"], 5),
        "wemm_temp": round(v25_t["wemm4"] * t["wemm4"], 4),
        "glm_cover": round(p["cover"], 4),
        "glm_weight": round(p["w3"], 4),
        "glm_w18": round(p["w18"], 4),
        "glm_llr_cap": round(p["cap"], 4),
        "atlas_w": round(V25_ATLAS_W * p["atlas_mult"], 4),
        "atlas_alpha": V25_ATLAS_ALPHA,
        "atlas_cover": ATLAS_COVER,
        "atlas_topk": ATLAS_TOPK,
        "note": (
            "late-lora share must be <= the 14B weight (it is the 14B's weight moved to Gemma-4); "
            "the q14 member keeps lora_out_14b_full - share."
        ),
    }


def _fragility_params(base_w: np.ndarray) -> dict[str, dict]:
    p0 = theta_to_params(np.zeros(N_THETA), base_w)
    cfgs = {}
    for i, m in enumerate(MEMBERS):
        for tag, mult in (("drop", 0.0), ("x0.5", 0.5), ("x1.5", 1.5)):
            p = {**p0, "w": p0["w"].copy()}
            p["w"][i] *= mult
            cfgs[f"{m}:{tag}"] = p
    p = {**p0, "w": p0["w"].copy()}
    gi, qi = MEMBERS.index("gemma4"), MEMBERS.index("q14")
    p["w"][qi] += p["w"][gi]
    p["w"][gi] = 0.0
    cfgs["gemma4:fallback_to_q14"] = p
    for tag, mult in (("drop", 0.0), ("x0.5", 0.5), ("x1.5", 1.5)):
        cfgs[f"atlas:{tag}"] = {**p0, "atlas_mult": mult}
        cfgs[f"pb115_glm:{tag}"] = {**p0, "w3": p0["w3"] * mult, "w18": p0["w18"] * mult}
    cfgs["pb115_glm:3way_only"] = {**p0, "w18": 0.0}
    cfgs["pb115_glm:18c_only"] = {**p0, "w3": 0.0}
    return cfgs


def _contrib_row(s: dict) -> dict:
    """Flatten a summary to scenario -> delta BA vs V25 (candidate minus V25)."""
    r = {"tfidf_oof": s["tfidf_ba_ci"]["delta"], "plain_oof": s["plain_ba_ci"]["delta"]}
    for st in STRESS_NAMES:
        r[st] = s["stress"][st]["delta_ba"]
    for name, x in s["prior_shift"].items():
        r[f"prior:{name}"] = x["delta_ba"]
    for name, x in s["length_conf_shift"].items():
        r[name] = x["ci"]["delta"] if name == "ood_short10_tfidf" else x["delta_ba"]
    for name, x in s["ws02_shifts"].items():
        r[f"ws02:{name}_extra"] = x["extra_loss_vs_v25"]
    return r


@app.command()
def report(draws: int = 2000, audit: bool = True):
    """Evaluate V25, every fitted variant and the fragility audit; write both report JSONs."""
    t0 = time.time()
    d = load_cache()
    ev = Evaluator(d, draws)
    base_w = d["base_w"]
    p0 = theta_to_params(np.zeros(N_THETA), base_w)
    ref_po = ev.posts([p0] * 5)
    ref_m = ev.metrics(ref_po)
    v25 = ev.summary(ref_po, ref_m, ref_po, ref_m)
    logger.info(
        f"V25 repro: tfidf={v25['tfidf_ba']} plain={v25['plain_ba']} "
        f"drifted={v25['stress']['mean_drifted_ba']} ({time.time() - t0:.0f}s)"
    )
    assert abs(v25["tfidf_ba"] - 0.7572) <= 0.0005 and abs(v25["plain_ba"] - 0.7424) <= 0.0005
    assert abs(v25["stress"]["mean_drifted_ba"] - 0.7451) <= 0.0005
    out = {"v25": v25, "variants": {}, "fragility": {}}

    for path in sorted(FIT_DIR.glob("*.json")):
        fr = json.loads(path.read_text())
        if not all(str(f) in fr for f in range(5)):
            continue
        thetas = [np.array(fr[str(f)]["theta"]) for f in range(5)]
        params = [theta_to_params(t, base_w) for t in thetas]
        po = ev.posts(params)
        s = ev.summary(po, ev.metrics(po), ref_po, ref_m)
        s["_v25_drifted"] = v25["stress"]["mean_drifted_ba"]
        s["gate"] = gate(s)
        s["theta_fold_mean"] = dict(zip(THETA_NAMES, np.round(np.mean(thetas, 0), 4).tolist()))
        s["theta_fold_sd"] = dict(zip(THETA_NAMES, np.round(np.std(thetas, 0), 4).tolist()))
        if "all" in fr:
            s["theta_all"] = dict(zip(THETA_NAMES, fr["all"]["theta"]))
            s["builder_params_all"] = builder_params(np.array(fr["all"]["theta"]), base_w)
        out["variants"][path.stem] = s
        logger.info(
            f"{path.stem}: tf {s['tfidf_ba_ci']} p {s['plain_ba_ci']} "
            f"drift {s['stress']['mean_drifted_ba']} fails {s['gate']['fails']}"
        )

    if audit:
        for name, p in _fragility_params(base_w).items():
            po = ev.posts([p] * 5)
            s = ev.summary(po, ev.metrics(po), ref_po, ref_m)
            row = _contrib_row(s)
            out["fragility"][name] = {k: round(float(x), 4) for k, x in row.items()}
        # sign flips: a member whose drop hurts mean OOF but helps (drop >= +0) under a shift
        flips = {}
        for name, row in out["fragility"].items():
            if not name.endswith(":drop"):
                continue
            contrib = {k: -x for k, x in row.items()}  # V25 minus drop = member's contribution
            pos_oof = contrib["tfidf_oof"] > 0
            neg = [k for k, x in contrib.items() if (x < 0) == pos_oof and k != "tfidf_oof"]
            flips[name.split(":")[0]] = {
                "contribution_tfidf_oof": round(contrib["tfidf_oof"], 4),
                "scenarios_with_opposite_sign": neg,
                "min_contribution": round(min(contrib.values()), 4),
                "argmin": min(contrib, key=contrib.get),
            }
        out["fragility_sign_flips"] = flips

    # Best robust configuration: highest worst-case delta over every scenario, then mean delta
    ranking = []
    for name, s in out["variants"].items():
        row = _contrib_row(s)
        ranking.append(
            {
                "variant": name,
                "worst_delta": round(min(row.values()), 4),
                "worst_scenario": min(row, key=row.get),
                "mean_delta": round(float(np.mean(list(row.values()))), 4),
                "plain_delta": s["plain_ba_ci"]["delta"],
                "plain_ci_lo": s["plain_ba_ci"]["lo"],
                "drifted_delta": round(s["stress"]["mean_drifted_ba"] - s["_v25_drifted"], 4),
                "robust_only_fails": s["gate"]["robust_only_fails"],
            }
        )
    # ws02: public tracks plain OOF -> among configs passing the shift checks, best plain gain
    ranking.sort(
        key=lambda r: (len(r["robust_only_fails"]) > 0, -r["plain_delta"], -r["worst_delta"])
    )
    out["ranking"] = ranking
    if ranking:
        best = ranking[0]["variant"]
        s = out["variants"][best]
        PARAMS_PATH.write_text(
            json.dumps(
                {
                    "best_variant": best,
                    "promotable": s["gate"]["promotable"],
                    "gate_fails": s["gate"]["fails"],
                    "v25_builder_params": builder_params(np.zeros(N_THETA), base_w),
                    "robust_builder_params": s.get("builder_params_all"),
                    "theta_all": s.get("theta_all"),
                    "theta_nested_fold_mean": s["theta_fold_mean"],
                    "theta_nested_fold_sd": s["theta_fold_sd"],
                    "summary_vs_v25": _contrib_row(s),
                },
                indent=1,
            )
            + "\n"
        )
    out["elapsed_s"] = round(time.time() - t0, 1)
    REPORT_PATH.write_text(json.dumps(out, indent=1) + "\n")
    logger.info(f"wrote {REPORT_PATH} in {out['elapsed_s']}s")


if __name__ == "__main__":
    app()
