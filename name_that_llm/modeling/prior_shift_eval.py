"""Prior-shift-safe post-processing benchmark: FMAPLS, LEIP, and DART vs Sinkhorn and strength=0.

Measures whether Dirichlet-hyperprior MAP-EM (``FMAPLS``, ``arXiv:2511.18615``), incremental prior
estimation (``LEIP``, ``arXiv:2604.01651``), and fold-isolated residual refinement (``DART``,
``arXiv:2411.15204``) can outperform ``strength=0`` (plain argmax) without triggering single-class
collapse under skewed Dirichlet test mixes or drifted ``STRESS_STRUCTURES`` on V18 post-GLM OOFs.

Writes aggregate metrics only to ``reports/prior_shift_eval_v18.json``.

    uv run python -m name_that_llm.modeling.prior_shift_eval
"""

import json

from loguru import logger
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
from torch import nn
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, REPORTS_DIR
from name_that_llm.glm_member import glm_mass
from name_that_llm.modeling.calibrated_blend import (
    DRIFT_CSV,
    STRESS_STRUCTURES,
    apply_drift,
    calibrate_native_rows,
    load_pb115_matrix,
    nested_cv_base_calibration,
    oof_glm_3way_llr_multi,
    oof_glm_18class_multi,
)
from name_that_llm.modeling.honest_readers import V18, V18Parts
from name_that_llm.modeling.postprocess import (
    balanced_accuracy,
    fmapls_prior,
    leip_prior,
    sinkhorn,
    sinkhorn_target,
)
from name_that_llm.modeling.step3_blend import V18_MEMBERS
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.native_member import prompt_groups

app = typer.Typer()

METHODS = (
    "strength_0",
    "sinkhorn_015",
    "sinkhorn_030",
    "static_oof_bias",
    "mlls_sinkhorn_015",
    "mlls_sinkhorn_030",
    "fmapls_sinkhorn_015",
    "fmapls_sinkhorn_030",
    "fmapls_sinkhorn_050",
    "fmapls_bayes_pos05",
    "fmapls_bayes_neg025",
    "leip_sinkhorn_015",
    "leip_sinkhorn_030",
    "dart",
    "dart_plus_fmapls_015",
)


class _DARTNet(nn.Module):
    """Permutation-invariant batch-prior residual logit refiner (starts at exact identity)."""

    def __init__(self, k: int):
        super().__init__()
        self.batch_net = nn.Sequential(nn.Linear(3 * k, 32), nn.SiLU(), nn.Linear(32, k))
        self.scale_res = nn.Parameter(torch.zeros(k))
        nn.init.zeros_(self.batch_net[-1].weight)
        nn.init.zeros_(self.batch_net[-1].bias)

    def forward(self, lp: torch.Tensor, fmapls_pi: torch.Tensor) -> torch.Tensor:
        p = torch.softmax(lp, dim=1)
        mean_p = p.mean(dim=0)
        log_p = torch.log(torch.clamp(mean_p, min=1e-4))
        log_p = log_p - log_p.mean()
        s = torch.cat([mean_p, log_p, fmapls_pi], dim=0).unsqueeze(0)
        bias = self.batch_net(s)
        return (1.0 + self.scale_res.unsqueeze(0)) * lp + bias


def _train_fold_dart(lp_fit: np.ndarray, y_fit: np.ndarray, k: int, fold_idx: int) -> _DARTNet:
    torch.manual_seed(1000 + fold_idx)
    rng = np.random.default_rng(1000 + fold_idx)
    model = _DARTNet(k)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    by_class = [np.flatnonzero(y_fit == c) for c in range(k)]
    concs = (None, 10.0, 5.0, 3.0, 1.0)  # None = uniform batch

    model.train()
    for step in range(180):
        conc = concs[step % len(concs)]
        props = np.full(k, 1.0 / k) if conc is None else rng.dirichlet(np.full(k, conc))
        counts = np.maximum(1, np.round(props * 400).astype(int))
        idx = np.concatenate([rng.choice(by_class[c], counts[c], replace=True) for c in range(k)])
        lp_b = lp_fit[idx]
        y_b = y_fit[idx]
        p_b = np.exp(lp_b - lp_b.max(axis=1, keepdims=True))
        p_b /= p_b.sum(axis=1, keepdims=True)
        pi_est = fmapls_prior(p_b, alpha=2.0)

        lp_t = torch.tensor(lp_b, dtype=torch.float32)
        y_t = torch.tensor(y_b, dtype=torch.long)
        pi_t = torch.tensor(pi_est, dtype=torch.float32)

        refined = model(lp_t, pi_t)
        lsm = torch.log_softmax(refined, dim=1)
        sup = torch.bincount(y_t, minlength=k).clamp(min=1).float()
        sample_w = (len(y_t) / k) / sup[y_t]
        ce = (-lsm[torch.arange(len(y_t)), y_t] * sample_w).mean()
        reg = 0.02 * torch.mean((refined - lp_t) ** 2)
        loss = ce + reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval()
    return model


@torch.no_grad()
def _apply_dart(model: _DARTNet, lp: np.ndarray) -> np.ndarray:
    p = np.exp(lp - lp.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    pi_est = fmapls_prior(p, alpha=2.0)
    out = model(torch.tensor(lp, dtype=torch.float32), torch.tensor(pi_est, dtype=torch.float32))
    return log_softmax(out.numpy().astype(np.float64))


def _fit_static_bias(lp_fit: np.ndarray, y_fit: np.ndarray, k: int) -> np.ndarray:
    sup = np.bincount(y_fit, minlength=k).clip(min=1)
    sample_w = (len(y_fit) / k) / sup[y_fit]

    def obj(b: np.ndarray) -> float:
        bc = b - b.mean()
        z = log_softmax(lp_fit + bc[None, :])
        ce = -float(np.mean(z[np.arange(len(y_fit)), y_fit] * sample_w))
        return ce + 0.05 * float(np.sum(bc**2))

    res = minimize(obj, np.zeros(k, dtype=np.float64), method="L-BFGS-B", bounds=[(-1.5, 1.5)] * k)
    return res.x - res.x.mean()


def _apply_method(
    method: str,
    lp: np.ndarray,
    dart_models: list[_DARTNet],
    static_biases: list[np.ndarray],
    folds: np.ndarray | None = None,
    single_fold: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(pred_idx, prob_matrix)`` for ``method`` on batch ``lp``."""
    p = np.exp(lp - lp.max(axis=1, keepdims=True))
    p = p / p.sum(axis=1, keepdims=True)
    k = lp.shape[1]

    if method == "strength_0":
        return lp.argmax(1), p
    if method == "sinkhorn_015":
        q = sinkhorn(p, 0.15)
        return q.argmax(1), q
    if method == "sinkhorn_030":
        q = sinkhorn(p, 0.30)
        return q.argmax(1), q
    if method == "static_oof_bias":
        if single_fold is not None:
            b = static_biases[single_fold][None, :]
        elif folds is not None:
            b = np.array([static_biases[f] for f in folds], dtype=np.float64)
        else:
            b = np.mean(static_biases, axis=0)[None, :]
        lp_b = log_softmax(lp + b)
        q = np.exp(lp_b)
        return lp_b.argmax(1), q
    if method == "mlls_sinkhorn_015":
        q = sinkhorn_target(p, fmapls_prior(p, alpha=1.0), 0.15)
        return q.argmax(1), q
    if method == "mlls_sinkhorn_030":
        q = sinkhorn_target(p, fmapls_prior(p, alpha=1.0), 0.30)
        return q.argmax(1), q
    if method == "fmapls_sinkhorn_015":
        q = sinkhorn_target(p, fmapls_prior(p, alpha=2.0), 0.15)
        return q.argmax(1), q
    if method == "fmapls_sinkhorn_030":
        q = sinkhorn_target(p, fmapls_prior(p, alpha=2.0), 0.30)
        return q.argmax(1), q
    if method == "fmapls_sinkhorn_050":
        q = sinkhorn_target(p, fmapls_prior(p, alpha=2.0), 0.50)
        return q.argmax(1), q
    if method in ("fmapls_bayes_pos05", "fmapls_bayes_neg025"):
        gamma = 0.5 if method == "fmapls_bayes_pos05" else -0.25
        pi_hat = np.clip(fmapls_prior(p, alpha=2.0), 1e-6, 1.0)
        adj = np.log(pi_hat * k)[None, :]
        lp_a = log_softmax(lp + gamma * adj)
        return lp_a.argmax(1), np.exp(lp_a)
    if method == "leip_sinkhorn_015":
        q = sinkhorn_target(p, leip_prior(p), 0.15)
        return q.argmax(1), q
    if method == "leip_sinkhorn_030":
        q = sinkhorn_target(p, leip_prior(p), 0.30)
        return q.argmax(1), q
    if method in ("dart", "dart_plus_fmapls_015"):
        if single_fold is not None:
            lp_d = _apply_dart(dart_models[single_fold], lp)
        elif folds is not None:
            # Score using each fold's held-out model so every sample only touches its held-out DART
            # weights while preserving batch-level feature invariance per fold group.
            lp_d = np.zeros_like(lp)
            p_all = np.exp(lp - lp.max(axis=1, keepdims=True))
            p_all /= p_all.sum(axis=1, keepdims=True)
            pi_est = fmapls_prior(p_all, alpha=2.0)
            lp_t = torch.tensor(lp, dtype=torch.float32)
            pi_t = torch.tensor(pi_est, dtype=torch.float32)
            for f in range(5):
                m = folds == f
                if m.any():
                    with torch.no_grad():
                        out_f = dart_models[f](lp_t, pi_t).numpy().astype(np.float64)
                        lp_d[m] = log_softmax(out_f[m])
        else:
            lp_d = np.mean([_apply_dart(dm, lp) for dm in dart_models], axis=0)
            lp_d = log_softmax(lp_d)
        q_d = np.exp(lp_d - lp_d.max(axis=1, keepdims=True))
        q_d /= q_d.sum(axis=1, keepdims=True)
        if method == "dart_plus_fmapls_015":
            q_d = sinkhorn_target(q_d, fmapls_prior(q_d, alpha=2.0), 0.15)
        return q_d.argmax(1), q_d
    raise ValueError(method)


def _min_class_recall(y: np.ndarray, pred: np.ndarray, k: int) -> float:
    sup = np.bincount(y, minlength=k)
    hits = np.bincount(y[pred == y], minlength=k)
    present = sup > 0
    return float(np.min(hits[present] / sup[present]))


def _prior_estimation_audit(lp: np.ndarray, y: np.ndarray, k: int, n_sims: int = 200) -> dict:
    p = np.exp(lp - lp.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    by_class = [np.flatnonzero(y == c) for c in range(k)]
    concs = ("uniform", 10.0, 5.0, 3.0, 1.0)
    estimators = {
        "raw_mean_p": lambda q: q.mean(axis=0),
        "mlls_a1": lambda q: fmapls_prior(q, alpha=1.0),
        "fmapls_a2": lambda q: fmapls_prior(q, alpha=2.0),
        "fmapls_a5": lambda q: fmapls_prior(q, alpha=5.0),
        "leip": lambda q: leip_prior(q),
    }
    res = {}
    for conc in concs:
        rng = np.random.default_rng(77)
        kls = {e: [] for e in estimators}
        l1s = {e: [] for e in estimators}
        for _ in range(n_sims):
            props = np.full(k, 1.0 / k) if conc == "uniform" else rng.dirichlet(np.full(k, conc))
            counts = np.maximum(1, np.round(props * 1200).astype(int))
            idx = np.concatenate([rng.choice(by_class[c], counts[c]) for c in range(k)])
            pi_true = np.bincount(y[idx], minlength=k) / len(idx)
            pi_true = np.clip(pi_true, 1e-12, None)
            q = p[idx]
            for e_name, fn in estimators.items():
                pi_hat = np.clip(fn(q), 1e-12, None)
                pi_hat = pi_hat / pi_hat.sum()
                kls[e_name].append(float(np.sum(pi_true * np.log(pi_true / pi_hat))))
                l1s[e_name].append(float(np.sum(np.abs(pi_true - pi_hat))))
        res[f"conc_{conc}"] = {
            e: {
                "mean_kl": round(float(np.mean(kls[e])), 5),
                "mean_l1": round(float(np.mean(l1s[e])), 4),
            }
            for e in estimators
        }
    return res


def _summarize_batches(records: dict[str, dict[str, list[float]]]) -> dict:
    s0_ba = np.asarray(records["strength_0"]["ba"], dtype=float)
    s0_nll = np.asarray(records["strength_0"]["nll"], dtype=float)
    out = {}
    for m, rec in records.items():
        ba = np.asarray(rec["ba"], dtype=float)
        nll = np.asarray(rec["nll"], dtype=float)
        min_r = np.asarray(rec["min_rec"], dtype=float)
        d_ba = ba - s0_ba
        d_nll = nll - s0_nll
        out[m] = {
            "mean_ba": round(float(ba.mean()), 4),
            "delta_vs_s0": round(float(d_ba.mean()), 4),
            "se_vs_s0": round(float(d_ba.std() / np.sqrt(len(d_ba))), 4),
            "win_rate": round(float((d_ba > 0).mean()), 3),
            "mean_nll": round(float(nll.mean()), 4),
            "nll_delta_vs_s0": round(float(d_nll.mean()), 4),
            "mean_min_class_recall": round(float(min_r.mean()), 4),
            "p05_min_class_recall": round(float(np.quantile(min_r, 0.05)), 4),
        }
    return out


def _eval_regime(
    name: str,
    lp_post: np.ndarray,
    v: V18Parts,
    base_member_raw: dict[str, np.ndarray] | None,
    base_weights: dict[str, float],
    base_temps: dict[str, float],
    d3_evals: list[np.ndarray],
    d18_evals: list[np.ndarray],
    is_refit: bool,
    cent_mode: bool,
    n_sims: int = 200,
) -> dict:
    k = v.k
    logger.info(f"[{name}] Training 5-fold DART & static OOF bias models")
    dart_models = [
        _train_fold_dart(lp_post[v.fold != f], v.y[v.fold != f], k, f) for f in range(5)
    ]
    static_biases = [_fit_static_bias(lp_post[v.fold != f], v.y[v.fold != f], k) for f in range(5)]

    prior_audit = _prior_estimation_audit(lp_post, v.y, k, n_sims=n_sims)

    # 1. Full OOF sanity
    full_res = {}
    rows_all = np.arange(len(v.y))
    for m in METHODS:
        pred, prob = _apply_method(m, lp_post, dart_models, static_biases, folds=v.fold)
        nll = float(-np.log(np.clip(prob[rows_all, v.y], 1e-12, 1.0)).mean())
        full_res[m] = {
            "ba": round(balanced_accuracy(v.y, pred, k), 4),
            "nll": round(nll, 4),
            "min_class_recall": round(_min_class_recall(v.y, pred, k), 4),
        }

    # 2. Dirichlet sweep (1200 passages per draw)
    by_class = [np.flatnonzero(v.y == c) for c in range(k)]
    dirichlet_res = {}
    for conc in ("uniform", 10.0, 5.0, 3.0, 1.0):
        rng = np.random.default_rng(12)
        recs = {m: {"ba": [], "nll": [], "min_rec": []} for m in METHODS}
        for _ in range(n_sims):
            props = np.full(k, 1.0 / k) if conc == "uniform" else rng.dirichlet(np.full(k, conc))
            counts = np.maximum(1, np.round(props * 1200).astype(int))
            idx = np.concatenate([rng.choice(by_class[c], counts[c]) for c in range(k)])
            yb = v.y[idx]
            fb = v.fold[idx]
            lpb = lp_post[idx]
            rb = np.arange(len(idx))
            for m in METHODS:
                pred, prob = _apply_method(m, lpb, dart_models, static_biases, folds=fb)
                recs[m]["ba"].append(balanced_accuracy(yb, pred, k))
                recs[m]["nll"].append(float(-np.log(np.clip(prob[rb, yb], 1e-12, 1.0)).mean()))
                recs[m]["min_rec"].append(_min_class_recall(yb, pred, k))
        dirichlet_res[f"conc_{conc}"] = _summarize_batches(recs)

    # 3. Strict within-fold Dirichlet check (zero cross-fold statistics in batch summary)
    within_fold_res = {}
    for conc in (5.0, 1.0):
        rng = np.random.default_rng(23)
        recs = {m: {"ba": [], "nll": [], "min_rec": []} for m in METHODS}
        for f in range(5):
            fold_mask = v.fold == f
            by_cf = [np.flatnonzero(fold_mask & (v.y == c)) for c in range(k)]
            for _ in range(40):
                props = rng.dirichlet(np.full(k, conc))
                counts = np.maximum(1, np.round(props * 400).astype(int))
                idx = np.concatenate(
                    [rng.choice(by_cf[c], counts[c], replace=True) for c in range(k)]
                )
                yb = v.y[idx]
                lpb = lp_post[idx]
                rb = np.arange(len(idx))
                for m in METHODS:
                    pred, prob = _apply_method(m, lpb, dart_models, static_biases, single_fold=f)
                    recs[m]["ba"].append(balanced_accuracy(yb, pred, k))
                    recs[m]["nll"].append(float(-np.log(np.clip(prob[rb, yb], 1e-12, 1.0)).mean()))
                    recs[m]["min_rec"].append(_min_class_recall(yb, pred, k))
        within_fold_res[f"conc_{conc}"] = _summarize_batches(recs)

    # 4. Drifted STRESS_STRUCTURES (clean base rebuilt per draw + drifted GLM step)
    stress_res = {}
    tfidf_groups = prompt_groups(v.text)
    rows = np.arange(len(v.y))
    for st in STRESS_STRUCTURES:
        is_full = st.base >= 1.0 and st.sigma == 0.0
        n_draws = 1 if is_full else n_sims
        rng = np.random.default_rng(0)
        recs = {m: {"ba": [], "nll": [], "min_rec": []} for m in METHODS}
        for draw_i in range(n_draws):
            rs, grp = (rows, tfidf_groups) if is_full else st.draw(v.y, v.prompt, v.text, k, rng)
            use_cent = cent_mode if is_full else st.native_cent
            lps = {
                "svm": v.lp["svm"][rs]
                if not is_refit
                else log_softmax(base_member_raw["svm"][rs] / base_temps["svm"]),
                "q14": v.lp["q14"][rs]
                if not is_refit
                else log_softmax(base_member_raw["q14"][rs] / base_temps["q14"]),
                "mbert": v.lp["mbert"][rs]
                if not is_refit
                else log_softmax(base_member_raw["mbert"][rs] / base_temps["mbert"]),
                "q8": log_softmax(
                    calibrate_native_rows(v.native["q8"], rs, grp, use_cent) / base_temps["q8"]
                ),
                "wemm4": log_softmax(
                    calibrate_native_rows(v.native["wemm4"], rs, grp, use_cent)
                    / base_temps["wemm4"]
                ),
            }
            b_rs = log_softmax(sum(base_weights[km] * lps[km] for km in V18_MEMBERS))
            mass = glm_mass(b_rs, v.labels)
            sel = np.argsort(-mass, kind="stable")[: round(0.30 * len(b_rs))]
            y_rs = v.y[rs]
            f_rs = v.fold[rs]
            r_rs = np.arange(len(rs))

            drift_indices = (1, 2, 3) if is_full else (1 + (draw_i % 3),)
            for d_idx in drift_indices:
                z_rs = b_rs.copy()
                delta_rs = 1.25 * d3_evals[d_idx][rs] + 0.35 * d18_evals[d_idx][rs]
                z_rs[sel] = log_softmax(z_rs[sel] + delta_rs[sel])
                lp_draw = log_softmax(z_rs)
                for m in METHODS:
                    pred, prob = _apply_method(m, lp_draw, dart_models, static_biases, folds=f_rs)
                    recs[m]["ba"].append(balanced_accuracy(y_rs, pred, k))
                    recs[m]["nll"].append(
                        float(-np.log(np.clip(prob[r_rs, y_rs], 1e-12, 1.0)).mean())
                    )
                    recs[m]["min_rec"].append(_min_class_recall(y_rs, pred, k))
        stress_res[st.name] = _summarize_batches(recs)

    logger.info(
        f"[{name}] full s0={full_res['strength_0']['ba']:.4f} "
        f"conc1 s0={dirichlet_res['conc_1.0']['strength_0']['mean_ba']:.4f} "
        f"sh030={dirichlet_res['conc_1.0']['sinkhorn_030']['mean_ba']:.4f} "
        f"fmapls030={dirichlet_res['conc_1.0']['fmapls_sinkhorn_030']['mean_ba']:.4f} "
        f"dart={dirichlet_res['conc_1.0']['dart']['mean_ba']:.4f}"
    )

    return {
        "prior_estimation_accuracy": prior_audit,
        "full_oof": full_res,
        "dirichlet_sweep": dirichlet_res,
        "within_fold_dirichlet": within_fold_res,
        "drifted_stress_structures": stress_res,
    }


@app.command()
def main(n_sims: int = 200):
    v = V18Parts()
    rows = np.arange(len(v.y))
    tfidf_groups = prompt_groups(v.text)
    x, col_names = load_pb115_matrix(EXTERNAL_DATA_DIR / "pb115", v.ids)

    drift_df = pd.read_csv(DRIFT_CSV)
    rng = np.random.default_rng(42)
    x_evals = [x] + [apply_drift(x, col_names, drift_df, rng) for _ in range(3)]
    d3_evals = oof_glm_3way_llr_multi(x, v.y, v.fold, v.labels, "rbf_svc", 1.0, x_evals)
    d18_evals = oof_glm_18class_multi(x, v.y, v.fold, v.k, 0.02, x_evals)
    delta0 = 1.25 * d3_evals[0] + 0.35 * d18_evals[0]

    def _apply_glm_clean(base_lp: np.ndarray) -> np.ndarray:
        z = base_lp.copy()
        sel = np.argsort(-glm_mass(base_lp, v.labels), kind="stable")[: round(0.30 * len(base_lp))]
        z[sel] = log_softmax(z[sel] + delta0[sel])
        return log_softmax(z)

    # Regime 1: V18 fixed plain
    fixed_weights = {m: V18[m][0] for m in V18_MEMBERS}
    fixed_temps = {m: V18[m][1] for m in V18_MEMBERS}
    q8_plain = log_softmax(calibrate_native_rows(v.native["q8"], rows, rows, False) / V18["q8"][1])
    wemm_plain = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows, rows, False) / V18["wemm4"][1]
    )
    base_fixed_plain = log_softmax(
        sum(V18[m][0] * v.lp[m] for m in v.lp)
        + V18["q8"][0] * q8_plain
        + V18["wemm4"][0] * wemm_plain
    )
    post_fixed_plain = _apply_glm_clean(base_fixed_plain)

    # Regime 2: V18 refitted TF-IDF centered
    raw_tfidf = dict(v.lp)
    raw_tfidf["q8"] = calibrate_native_rows(v.native["q8"], rows, tfidf_groups, True)
    raw_tfidf["wemm4"] = calibrate_native_rows(v.native["wemm4"], rows, tfidf_groups, True)
    refit_tfidf = nested_cv_base_calibration(raw_tfidf, V18_MEMBERS, v.y, v.fold)
    post_refit_tfidf = _apply_glm_clean(refit_tfidf["oof_lp"])

    out = {
        "note": "Aggregate metrics only (no passage text). Evaluated against strength=0 (plain argmax).",
        "v18_fixed_plain": _eval_regime(
            "v18_fixed_plain",
            post_fixed_plain,
            v,
            None,
            fixed_weights,
            fixed_temps,
            d3_evals,
            d18_evals,
            False,
            False,
            n_sims=n_sims,
        ),
        "v18_refit_tfidf": _eval_regime(
            "v18_refit_tfidf",
            post_refit_tfidf,
            v,
            raw_tfidf,
            refit_tfidf["mean_w_eff"],
            {m: float(refit_tfidf["mean_temps"][m]) for m in V18_MEMBERS},
            d3_evals,
            d18_evals,
            True,
            True,
            n_sims=n_sims,
        ),
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "prior_shift_eval_v18.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    logger.success(f"Wrote {out_path}")


if __name__ == "__main__":
    app()
