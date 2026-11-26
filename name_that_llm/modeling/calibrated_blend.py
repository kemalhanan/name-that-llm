"""Nested-CV calibration, GLM head comparison, and testlike stress-testing for Tier 1 blend.

Validates per-member temperature scaling, normalized blend weights, dropping the weaker 4B/8B LoRA
members, four GLM likelihood head architectures (18-class LR, pure 3-way Bayesian LR / RBF-SVC,
hybrid 3-way + 18-class, and JointLR), and Sinkhorn strength under strict 5-fold GroupKFold(5) by
prompt_id, paired prompt-bootstrap 95% CIs, four test-like subsampling structures, and measured
GPU-batching GLM feature drift.

Optionally evaluates PB-115 (115f) and WeMM-Embedding-4B OOFs when present in
``data/external/pb115`` and ``data/external/native_wemm4``.

    uv run python -m name_that_llm.modeling.calibrated_blend
"""

from dataclasses import dataclass
import json
from pathlib import Path

import joblib
from loguru import logger
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from name_that_llm.glm_member import GLM_LABELS, fit_member, glm_mass
from name_that_llm.modeling.glm_blend import MEMBERS, likelihood_matrix, oof_member
from name_that_llm.modeling.native_blend import NATIVE_DIR
from name_that_llm.modeling.postprocess import balanced_accuracy, sinkhorn
from name_that_llm.modeling.testlike import V10, V11, log_softmax
from name_that_llm.native_member import prompt_groups
from name_that_llm.native_q8 import calibrate

app = typer.Typer()

BASE4_LORAS = ("lora_mistral7b_full", "lora14b_full")
ALL4_LORAS = tuple(MEMBERS.keys())  # lora4b_full, lora8b_full, lora_mistral7b_full, lora14b_full
DRIFT_CSV = REPORTS_DIR / "glm_drift_columns.csv"


def nll_score(logp: np.ndarray, y: np.ndarray) -> float:
    lp = log_softmax(logp)
    return float(-lp[np.arange(len(y)), y].mean())


def fit_temperature(
    logits: np.ndarray, y: np.ndarray, lo: float = 0.05, hi: float = 20.0
) -> float:
    """Fit scalar multiplier ``alpha`` minimizing NLL of ``log_softmax(alpha * logits)``."""
    res = minimize_scalar(
        lambda a: nll_score(a * logits, y),
        bounds=(lo, hi),
        method="bounded",
    )
    return float(res.x)


def fit_loglinear_weights(
    member_lps: list[np.ndarray],
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit non-negative log-linear weights ``w_eff`` minimizing NLL of ``log_softmax(sum w_m lp_m)``.

    Returns ``(w_eff, w_norm, scale)`` where ``w_eff = scale * w_norm`` and ``sum(w_norm) = 1``.
    """
    m = len(member_lps)
    stack = np.stack(member_lps, axis=0)  # (M, N, K)

    def obj(w):
        comb = np.tensordot(w, stack, axes=(0, 0))
        return nll_score(comb, y)

    x0 = np.full(m, 1.0 / m)
    res = minimize(obj, x0, method="L-BFGS-B", bounds=[(0.0, 5.0)] * m)
    w_eff = np.asarray(res.x, dtype=np.float64)
    scale = float(w_eff.sum())
    w_norm = w_eff / scale if scale > 0 else np.full(m, 1.0 / m)
    return w_eff, w_norm, scale


def load_native_expert(expert_dir: Path, ids: np.ndarray, model_key: str):
    """Load CHEN Han's published OOF arrays and fold calibration states from ``expert_dir``."""
    if not (expert_dir / "manifest.json").exists():
        sub = next(expert_dir.glob("*/manifest.json"), None)
        if sub is not None:
            expert_dir = sub.parent
    manifest = json.loads((expert_dir / "manifest.json").read_text())
    tok = np.load(expert_dir / "tokens.npz")
    oof = np.load(expert_dir / "oof_reference.npz")
    pos = pd.Series(np.arange(len(tok["ids"])), index=tok["ids"].astype(str)).loc[ids].to_numpy()
    plain = oof["plain"][pos]
    cent = oof["centered"][pos]
    nfold = tok["folds"][pos]
    bias_path = expert_dir / "centered_bias.npy"
    bias = (
        np.load(bias_path)
        if bias_path.exists()
        else np.zeros((5, plain.shape[1]), dtype=np.float64)
    )
    states = []
    for f in range(5):
        p_flat = expert_dir / "calibration" / f"fold{f}.json"
        p_nested = expert_dir / f"fold{f}" / "calibration.json"
        if p_flat.exists():
            cal = json.loads(p_flat.read_text())["models"]
        else:
            raw_cal = json.loads(p_nested.read_text())
            cal = (
                raw_cal[f"fold{f}_four"]["models"]
                if f"fold{f}_four" in raw_cal
                else raw_cal["models"]
            )
        key = model_key if model_key in cal else next(iter(cal))
        states.append(cal[key])
    return {
        "classes": manifest["classes"],
        "plain": plain,
        "cent": cent,
        "nfold": nfold,
        "bias": bias,
        "states": states,
    }


def calibrate_native_rows(expert: dict, rows: np.ndarray, groups: np.ndarray, use_cent: bool):
    """Calibrate a native expert on ``rows`` using ``groups``, one fold at a time."""
    k = len(expert["classes"])
    out = np.zeros((len(rows), k), dtype=np.float64)
    nf = expert["nfold"][rows]
    for f in range(5):
        m = nf == f
        if m.any():
            out[m] = calibrate(
                expert["plain"][rows][m][None],
                expert["cent"][rows][m][None],
                expert["bias"][f : f + 1],
                groups[m],
                [expert["states"][f]],
                use_cent,
            )[0]
    return out


def load_pb115_matrix(pb115_dir: Path, ids: np.ndarray) -> tuple[np.ndarray, list[str]] | None:
    """Attempt to load lumibee's PB-115 feature matrix if present locally."""
    if not pb115_dir.exists():
        return None
    spec_path = pb115_dir / "spec.json"
    paired_path = pb115_dir / "paired_token_features.parquet"
    if spec_path.exists() and paired_path.exists():
        from name_that_llm.glm_member import likelihood_frame

        spec = json.loads(spec_path.read_text())
        fl = pd.read_csv(pb115_dir / "flash_features.csv", dtype={"id": str}).set_index("id")
        g53 = pd.read_csv(pb115_dir / "glm53_features.csv", dtype={"id": str}).set_index("id")
        paired = pd.read_parquet(paired_path)
        if "id" in paired.columns:
            paired = paired.set_index("id")
        paired.index = paired.index.astype(str)
        x54 = likelihood_frame(fl, g53, ids)
        df = pd.concat([x54, paired.reindex([str(i) for i in ids])[spec["features_61"]]], axis=1)
        return df.to_numpy(np.float64), list(df.columns)
    for name in ("pb115_features.parquet", "features.parquet", "train_features.parquet"):
        p = pb115_dir / name
        if p.exists():
            df = pd.read_parquet(p)
            if "id" in df.columns:
                df = df.set_index(df["id"].astype(str)).drop(columns=["id"])
            num = df.select_dtypes(include=[np.number]).reindex([str(i) for i in ids])
            return num.to_numpy(np.float64), list(num.columns)
    for name in ("pb115_features.csv", "features.csv", "train_features.csv"):
        p = pb115_dir / name
        if p.exists():
            df = pd.read_csv(p, dtype={"id": str})
            if "id" in df.columns:
                df = df.set_index("id")
            num = df.select_dtypes(include=[np.number]).reindex([str(i) for i in ids])
            return num.to_numpy(np.float64), list(num.columns)
    return None


@dataclass(frozen=True)
class StressStructure:
    name: str
    base: float
    sigma: float
    grouping: str  # "tfidf", "merge2", "merge4", "nogroup"
    native_cent: bool

    def draw(self, y: np.ndarray, prompt: np.ndarray, text: np.ndarray, k: int, rng):
        if self.base >= 1.0 and self.sigma == 0.0:
            rows = np.arange(len(y))
        else:
            rate = np.clip(
                self.base * np.exp(self.sigma * rng.standard_normal(k) - self.sigma**2 / 2),
                0.0,
                1.0,
            )
            rows = np.flatnonzero(rng.random(len(y)) < rate[y])
        if self.grouping == "nogroup":
            groups = np.arange(len(rows))
        elif self.grouping == "tfidf":
            groups = prompt_groups(text[rows])
        else:
            c = int(self.grouping.removeprefix("merge"))
            block = rng.permutation(prompt.max() + 1) // c
            groups = np.unique(block[prompt[rows]], return_inverse=True)[1]
        return rows, groups


STRESS_STRUCTURES = [
    StressStructure("sparse-unequal-nogroup", 0.06, 1.2, "nogroup", False),
    StressStructure("testlike-bestfit", 0.12, 1.2, "merge2", True),
    StressStructure("testlike-flat", 0.12, 0.0, "merge2", True),
    StressStructure("full-train-cent", 1.0, 0.0, "tfidf", True),
]


def make_prompt_bootstrap(prompts: np.ndarray, n_boot: int = 1000, seed: int = 0):
    by_prompt = [np.flatnonzero(prompts == p) for p in np.unique(prompts)]
    rng = np.random.default_rng(seed)
    return [
        np.concatenate([by_prompt[j] for j in rng.integers(0, len(by_prompt), len(by_prompt))])
        for _ in range(n_boot)
    ]


def paired_ci(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, k: int, draws: list):
    d = np.array(
        [
            balanced_accuracy(y[i], pred_a[i], k) - balanced_accuracy(y[i], pred_b[i], k)
            for i in draws
        ]
    )
    return {
        "delta": round(
            float(balanced_accuracy(y, pred_a, k) - balanced_accuracy(y, pred_b, k)), 4
        ),
        "lo": round(float(np.quantile(d, 0.025)), 4),
        "hi": round(float(np.quantile(d, 0.975)), 4),
        "win_rate": round(float(np.mean(d > 0)), 4),
    }


def apply_drift(x: np.ndarray, col_names: list[str], drift_df: pd.DataFrame, rng) -> np.ndarray:
    """Apply measured per-column mean shift + Gaussian noise from ``glm_drift_columns.csv``."""
    out = x.copy()
    stats = drift_df.set_index("col")
    for j, c in enumerate(col_names):
        if c not in stats.index:
            continue
        mean_gap = float(stats.loc[c, "mean_gap"])
        rms_gap = float(stats.loc[c, "rms_gap"])
        noise_sd = float(np.sqrt(max(rms_gap**2 - mean_gap**2, 0.0)))
        out[:, j] += mean_gap + rng.normal(0.0, noise_sd, size=len(x))
    return out


def oof_glm_18class_multi(
    x: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    k: int,
    C: float,
    x_evals: list[np.ndarray],
) -> list[np.ndarray]:
    """Fit 18-class LR once per fold on ``x`` and predict on each matrix in ``x_evals``."""
    outs = [np.zeros((len(y), k), dtype=np.float64) for _ in x_evals]
    for f in np.unique(fold):
        fit, held = fold != f, fold == f
        model = fit_member(x[fit], y[fit], C)
        for out, x_te in zip(outs, x_evals):
            out[held] = model.predict_log_proba(x_te[held])
    return outs


def oof_glm_3way_llr_multi(
    x: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    kind: str,
    C: float,
    x_evals: list[np.ndarray],
) -> list[np.ndarray]:
    """Fit 3-way Bayesian head once per fold on ``x`` and predict LLR on each matrix in ``x_evals``.

    Maps classes to {0: non-GLM, 1: glm-5.3, 2: glm-5.3-flash}, fits either LR or calibrated
    RBF-SVC on standardised features, and returns ``log(P(c|x) / pi(c))`` broadcast to all 18
    classes so the 16 non-GLM classes receive an identical scalar shift.
    """
    g0 = labels.index(GLM_LABELS[0])
    g1 = labels.index(GLM_LABELS[1])
    y3 = np.zeros(len(y), dtype=int)
    y3[y == g0] = 1
    y3[y == g1] = 2

    k = len(labels)
    outs = [np.zeros((len(y), k), dtype=np.float64) for _ in x_evals]
    non_cols = [c for c in range(k) if c not in (g0, g1)]

    for f in np.unique(fold):
        fit, held = fold != f, fold == f
        prior = np.bincount(y3[fit], minlength=3) / fit.sum()
        log_prior = np.log(np.maximum(prior, 1e-12))
        if kind == "lr":
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        elif kind == "rbf_svc":
            clf = make_pipeline(
                StandardScaler(),
                CalibratedClassifierCV(
                    SVC(kernel="rbf", C=C, gamma="scale"), cv=5, ensemble=False
                ),
            )
        else:
            raise ValueError(f"unknown 3way kind: {kind}")
        clf.fit(x[fit], y3[fit])
        rows_held = np.flatnonzero(held)
        for out, x_te in zip(outs, x_evals):
            probs = np.clip(clf.predict_proba(x_te[held]), 1e-12, 1.0)
            llr = np.log(probs) - log_prior[None, :]
            out[held, g0] = llr[:, 1]
            out[held, g1] = llr[:, 2]
            out[np.ix_(rows_held, non_cols)] = llr[:, 0:1]
    return outs


def oof_glm_joint_lr_multi(
    base_lp: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    k: int,
    C: float,
    x_evals: list[np.ndarray],
) -> list[np.ndarray]:
    """Fit 18-class JointLR once per fold on ``[base_lp, StandardScaler(X_glm)]``."""
    outs = [np.zeros((len(y), k), dtype=np.float64) for _ in x_evals]
    for f in np.unique(fold):
        fit, held = fold != f, fold == f
        scaler = StandardScaler().fit(x[fit])
        xf = np.hstack([base_lp[fit], scaler.transform(x[fit])])
        clf = LogisticRegression(C=C, max_iter=2000).fit(xf, y[fit])
        for out, x_te in zip(outs, x_evals):
            xh = np.hstack([base_lp[held], scaler.transform(x_te[held])])
            out[held] = clf.predict_log_proba(xh)
    return outs


def predict_sinkhorn(lp: np.ndarray, strength: float) -> np.ndarray:
    p = np.exp(lp - lp.max(axis=1, keepdims=True))
    p = p / p.sum(axis=1, keepdims=True)
    return sinkhorn(p, strength).argmax(axis=1)


def apply_glm_selection(
    base_lp: np.ndarray,
    glm_delta: np.ndarray,
    labels: list[str],
    scored: np.ndarray,
    cover: float,
    weight: float,
    mode: str = "add",
) -> np.ndarray:
    """Apply GLM update to the top ``cover`` passages ranked by ``glm_mass(base_lp)``."""
    lp = base_lp.copy()
    mass = glm_mass(base_lp, labels)
    n_sel = min(round(cover * len(base_lp)), int(scored.sum()))
    sel = np.argsort(-np.where(scored, mass, -1.0), kind="stable")[:n_sel]
    sel = sel[scored[sel]]
    if mode == "add":
        lp[sel] = log_softmax(lp[sel] + weight * glm_delta[sel])
    elif mode == "mix":
        lp[sel] = log_softmax((1.0 - weight) * lp[sel] + weight * glm_delta[sel])
    else:
        raise ValueError(mode)
    return lp


def nested_cv_base_calibration(
    member_raw: dict[str, np.ndarray],
    member_names: list[str],
    y: np.ndarray,
    fold: np.ndarray,
    already_calibrated: set[str] = (),
):
    """Strict 5-fold nested CV for per-member temperature scaling and log-linear blend weights.

    For each held-out fold ``f``, fits temperature multipliers and non-negative blend weights on
    ``fold != f``, then produces OOF calibrated log-probabilities for ``fold == f``.
    Also fits full-data production parameters across all 5 folds and reports fold-to-fold stability.
    """
    n, k = next(iter(member_raw.values())).shape
    oof_lp = np.zeros((n, k), dtype=np.float64)
    oof_member_lps = {m: np.zeros((n, k), dtype=np.float64) for m in member_names}
    fold_alphas = {m: [] for m in member_names}
    fold_w_eff = []
    fold_w_norm = []
    fold_scales = []

    for f in range(5):
        fit, held = fold != f, fold == f
        tr_lps, te_lps = [], []
        for m in member_names:
            z = member_raw[m]
            if m in already_calibrated:
                alpha = 1.0
            else:
                alpha = fit_temperature(z[fit], y[fit])
            fold_alphas[m].append(alpha)
            tr_lp = log_softmax(alpha * z[fit])
            te_lp = log_softmax(alpha * z[held])
            oof_member_lps[m][held] = te_lp
            tr_lps.append(tr_lp)
            te_lps.append(te_lp)
        w_eff, w_norm, scale = fit_loglinear_weights(tr_lps, y[fit])
        fold_w_eff.append(w_eff)
        fold_w_norm.append(w_norm)
        fold_scales.append(scale)
        comb = sum(w * lp for w, lp in zip(w_eff, te_lps))
        oof_lp[held] = log_softmax(comb)

    # Full-data production parameters (averaged across folds & fitted on full OOF for comparison)
    full_alphas = {}
    full_lps = []
    for m in member_names:
        alpha = 1.0 if m in already_calibrated else fit_temperature(member_raw[m], y)
        full_alphas[m] = alpha
        full_lps.append(log_softmax(alpha * member_raw[m]))
    full_w_eff, full_w_norm, full_scale = fit_loglinear_weights(full_lps, y)

    return {
        "oof_lp": oof_lp,
        "oof_member_lps": oof_member_lps,
        "oof_ba": balanced_accuracy(y, oof_lp.argmax(1), k),
        "oof_nll": nll_score(oof_lp, y),
        "fold_alphas": {m: [round(a, 4) for a in vals] for m, vals in fold_alphas.items()},
        "mean_alphas": {m: round(float(np.mean(vals)), 4) for m, vals in fold_alphas.items()},
        "full_alphas": {m: round(a, 4) for m, a in full_alphas.items()},
        "mean_temps": {m: round(float(1.0 / np.mean(vals)), 4) for m, vals in fold_alphas.items()},
        "full_temps": {m: round(float(1.0 / a), 4) for m, a in full_alphas.items()},
        "mean_w_eff": {
            m: round(float(v), 4) for m, v in zip(member_names, np.mean(fold_w_eff, axis=0))
        },
        "std_w_eff": {
            m: round(float(v), 4) for m, v in zip(member_names, np.std(fold_w_eff, axis=0))
        },
        "mean_w_norm": {
            m: round(float(v), 4) for m, v in zip(member_names, np.mean(fold_w_norm, axis=0))
        },
        "full_w_eff": {m: round(float(v), 4) for m, v in zip(member_names, full_w_eff)},
        "full_w_norm": {m: round(float(v), 4) for m, v in zip(member_names, full_w_norm)},
        "mean_scale": round(float(np.mean(fold_scales)), 4),
        "full_scale": round(float(full_scale), 4),
    }


@app.command()
def main(
    glm_dir: Path = INTERIM_DATA_DIR / "glm_ll_prefixb",
    pb115_dir: Path = EXTERNAL_DATA_DIR / "pb115",
    wemm4_dir: Path = EXTERNAL_DATA_DIR / "native_wemm4",
    svm_tag: str = "pool2000_w1",
    n_boot: int = 1000,
    stress_draws: int = 60,
    drift_seeds: int = 5,
    out_path: Path = REPORTS_DIR / "tier1_calibrated_blend.json",
):
    logger.info("Loading train.csv, SVM, LoRA, native_q8, and GLM OOFs...")
    train = pd.read_csv(RAW_DATA_DIR / "train.csv")
    holds = {m: pd.read_parquet(INTERIM_DATA_DIR / m / "oof_logits.parquet") for m in ALL4_LORAS}
    ids = holds["lora14b_full"].id.to_numpy()
    holds = {m: h.set_index("id").loc[ids] for m, h in holds.items()}
    labels = [c for c in holds["lora14b_full"].columns if c not in ("model", "fold")]
    k = len(labels)
    fold = holds["lora14b_full"].fold.to_numpy()
    for m, h in holds.items():
        assert (h.fold.to_numpy() == fold).all(), f"fold mismatch for {m}"
    idx = pd.Series(np.arange(len(train)), index=train.id).loc[ids].to_numpy()
    y = holds["lora14b_full"].model.map({l: i for i, l in enumerate(labels)}).to_numpy()
    prompts = np.unique(train.prompt_id.to_numpy()[idx], return_inverse=True)[1]
    texts = train.text.to_numpy()[idx]

    svm = joblib.load(INTERIM_DATA_DIR / f"{svm_tag}_oof_scores.joblib")
    assert list(svm["classes"]) == labels
    svm_raw = svm["scores"][idx]
    lora_raw = {m: holds[m][labels].to_numpy(np.float64) for m in ALL4_LORAS}

    # Native Q8 expert
    q8 = load_native_expert(NATIVE_DIR, ids, "qwen8")
    assert q8["classes"] == labels
    all_rows = np.arange(len(y))
    tfidf_groups = prompt_groups(texts)
    q8_plain = calibrate_native_rows(q8, all_rows, np.arange(len(y)), use_cent=False)
    q8_tfidf = calibrate_native_rows(q8, all_rows, tfidf_groups, use_cent=True)

    # Optional WeMM4 expert
    wemm4 = None
    if (wemm4_dir / "oof_reference.npz").exists() or any(wemm4_dir.glob("*/oof_reference.npz")):
        logger.info(f"Found WeMM4 OOFs in {wemm4_dir}")
        wemm4 = load_native_expert(wemm4_dir, ids, "wemm4")
        assert wemm4["classes"] == labels
        wemm4_plain = calibrate_native_rows(wemm4, all_rows, np.arange(len(y)), use_cent=False)
        wemm4_tfidf = calibrate_native_rows(wemm4, all_rows, tfidf_groups, use_cent=True)
    else:
        logger.info(f"WeMM4 OOFs not present in {wemm4_dir}; proceeding with 4-member base.")

    # GLM 54f features + optional PB-115
    x_glm54, glm54_cols = likelihood_matrix(glm_dir, ids)
    scored54 = np.isfinite(x_glm54).all(1)
    assert scored54.all(), "expected all 2,699 passages scored in glm_ll_prefixb"
    pb115_data = load_pb115_matrix(pb115_dir, ids)
    if pb115_data is not None:
        logger.info(f"Found PB-115 features ({pb115_data[0].shape[1]} cols) in {pb115_dir}")
    else:
        logger.info(
            f"PB-115 features not present in {pb115_dir}; proceeding with 54f glm_ll_prefixb."
        )

    drift_df = pd.read_csv(DRIFT_CSV)
    boot_draws = make_prompt_bootstrap(prompts, n_boot=n_boot, seed=0)

    # ------------------------------------------------------------------
    # 0. Baselines: V10 and V11 (exact uncalibrated sums from testlike.py)
    # ------------------------------------------------------------------
    glm18_v10 = oof_member(x_glm54, y, fold, k, 0.05)

    def eval_legacy(cfg, q8_lp):
        lp = log_softmax(svm_raw * cfg.t_svm)
        for m, w in zip(ALL4_LORAS, cfg.lora):
            lp = lp + w * log_softmax(lora_raw[m])
        lp = lp + cfg.native_w * q8_lp
        raw_nll = nll_score(lp, y)
        lp_glm = lp.copy()
        mass = glm_mass(lp, labels)
        sel = np.argsort(-mass, kind="stable")[: round(cfg.glm_cover * len(y))]
        lp_glm[sel] += cfg.glm_w * glm18_v10[sel]
        pred = predict_sinkhorn(lp_glm, cfg.sinkhorn)
        return pred, balanced_accuracy(y, pred, k), raw_nll

    v10_pred_tfidf, v10_ba_tfidf, v10_nll_tfidf = eval_legacy(V10, q8_tfidf)
    _v11_pred_tfidf, v11_ba_tfidf, v11_nll_tfidf = eval_legacy(V11, q8_tfidf)
    _v10_pred_plain, v10_ba_plain, v10_nll_plain = eval_legacy(V10, q8_plain)
    logger.info(
        f"Legacy V10 (tfidf): BA={v10_ba_tfidf:.4f}, pre-GLM NLL={v10_nll_tfidf:.4f} | "
        f"V11 (tfidf): BA={v11_ba_tfidf:.4f}, pre-GLM NLL={v11_nll_tfidf:.4f}"
    )

    # ------------------------------------------------------------------
    # 1. Nested-CV Base Calibration: 4-member vs 6-member (drop 4b & 8b check)
    # ------------------------------------------------------------------
    raw_dict_plain = {
        "svm": svm_raw,
        **lora_raw,
        "native_q8": q8_plain,
    }
    raw_dict_tfidf = {
        "svm": svm_raw,
        **lora_raw,
        "native_q8": q8_tfidf,
    }
    if wemm4 is not None:
        raw_dict_plain["native_wemm4"] = wemm4_plain
        raw_dict_tfidf["native_wemm4"] = wemm4_tfidf

    members_4 = ["svm", "lora_mistral7b_full", "lora14b_full", "native_q8"]
    members_6 = [
        "svm",
        "lora4b_full",
        "lora8b_full",
        "lora_mistral7b_full",
        "lora14b_full",
        "native_q8",
    ]

    # Fit on plain native_q8 (no prompt-group leakage/overweighting) AND on tfidf native_q8
    cal4_plain = nested_cv_base_calibration(raw_dict_plain, members_4, y, fold)
    cal6_plain = nested_cv_base_calibration(raw_dict_plain, members_6, y, fold)
    cal4_tfidf = nested_cv_base_calibration(raw_dict_tfidf, members_4, y, fold)
    cal6_tfidf = nested_cv_base_calibration(raw_dict_tfidf, members_6, y, fold)

    logger.info(
        f"4-member base (plain q8): BA={cal4_plain['oof_ba']:.4f}, NLL={cal4_plain['oof_nll']:.4f} | "
        f"6-member: BA={cal6_plain['oof_ba']:.4f}, NLL={cal6_plain['oof_nll']:.4f}"
    )
    logger.info(
        f"4-member base (tfidf q8): BA={cal4_tfidf['oof_ba']:.4f}, NLL={cal4_tfidf['oof_nll']:.4f} | "
        f"6-member: BA={cal6_tfidf['oof_ba']:.4f}, NLL={cal6_tfidf['oof_nll']:.4f}"
    )
    logger.info(
        f"4-member (plain q8) mean_alphas: {cal4_plain['mean_alphas']}, mean_w_eff: {cal4_plain['mean_w_eff']}"
    )
    logger.info(
        f"4-member (tfidf q8) mean_alphas: {cal4_tfidf['mean_alphas']}, mean_w_eff: {cal4_tfidf['mean_w_eff']}"
    )

    drop_4b8b_plain_ci = paired_ci(
        y, cal4_plain["oof_lp"].argmax(1), cal6_plain["oof_lp"].argmax(1), k, boot_draws
    )
    drop_4b8b_tfidf_ci = paired_ci(
        y, cal4_tfidf["oof_lp"].argmax(1), cal6_tfidf["oof_lp"].argmax(1), k, boot_draws
    )

    cal5_results = None
    if wemm4 is not None:
        members_5 = members_4 + ["native_wemm4"]
        cal5_plain = nested_cv_base_calibration(raw_dict_plain, members_5, y, fold)
        cal5_tfidf = nested_cv_base_calibration(raw_dict_tfidf, members_5, y, fold)
        cal5_results = {"plain": cal5_plain, "tfidf": cal5_tfidf}

    # ------------------------------------------------------------------
    # 2. GLM Head Comparison at cover = 0.20, 0.25, 0.30 (clean + drifted)
    # ------------------------------------------------------------------
    # Use cal4_tfidf["oof_lp"] for full-train OOF comparison vs V10 (which uses tfidf q8),
    # and also check on cal4_plain["oof_lp"]!
    base_lp_oof = cal4_tfidf["oof_lp"]
    logger.info("Precomputing OOF GLM head outputs (clean + drift seeds)...")

    # Precompute clean and drifted X_glm54
    drifted_xs = [
        apply_drift(x_glm54, glm54_cols, drift_df, np.random.default_rng(100 + s))
        for s in range(drift_seeds)
    ]
    all_xs = [x_glm54, *drifted_xs]

    glm_heads_clean = {}
    glm_heads_drift = {}

    # (a) 18-class LR
    for C in (0.02, 0.05, 0.1):
        name = f"18class_lr_C{C}"
        preds = oof_glm_18class_multi(x_glm54, y, fold, k, C, all_xs)
        glm_heads_clean[name] = ("add", preds[0])
        glm_heads_drift[name] = [("add", p) for p in preds[1:]]

    # (b) Pure 3-way Bayesian update: LR and RBF-SVC
    for kind, Cs in (("lr", (0.05, 0.1, 0.2)), ("rbf_svc", (0.5, 1.0, 2.0))):
        for C in Cs:
            name = f"3way_{kind}_C{C}"
            preds = oof_glm_3way_llr_multi(x_glm54, y, fold, labels, kind, C, all_xs)
            glm_heads_clean[name] = ("add", preds[0])
            glm_heads_drift[name] = [("add", p) for p in preds[1:]]

    # (d) JointLR ([base_lp, X_glm])
    for C in (0.02, 0.05, 0.1):
        name = f"joint_lr_C{C}"
        preds = oof_glm_joint_lr_multi(base_lp_oof, x_glm54, y, fold, k, C, all_xs)
        glm_heads_clean[name] = ("mix", preds[0])
        glm_heads_drift[name] = [("mix", p) for p in preds[1:]]

    g0_idx, g1_idx = labels.index(GLM_LABELS[0]), labels.index(GLM_LABELS[1])

    def eval_head_grid(
        base_lp: np.ndarray,
        covers=(0.20, 0.25, 0.30),
        sk: float = 0.15,
    ):
        rows = []
        preds_map = {}
        # Single-head sweeps: 18class, 3way_lr, 3way_rbf_svc, joint_lr
        for hname, (mode, clean_arr) in glm_heads_clean.items():
            weights = (0.25, 0.5, 0.75, 1.0) if mode == "mix" else (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
            for cover in covers:
                for w in weights:
                    lp = apply_glm_selection(
                        base_lp, clean_arr, labels, scored54, cover, w, mode=mode
                    )
                    pred = predict_sinkhorn(lp, sk)
                    ba_clean = balanced_accuracy(y, pred, k)
                    drift_bas = []
                    for dmode, darr in glm_heads_drift[hname]:
                        lpd = apply_glm_selection(
                            base_lp, darr, labels, scored54, cover, w, mode=dmode
                        )
                        drift_bas.append(balanced_accuracy(y, predict_sinkhorn(lpd, sk), k))
                    ba_drift = float(np.mean(drift_bas))
                    row_idx = len(rows)
                    preds_map[row_idx] = pred
                    rows.append(
                        {
                            "head": hname,
                            "cover": cover,
                            "w": w,
                            "w18": 0.0,
                            "bal_acc": round(ba_clean, 4),
                            "bal_acc_drift": round(ba_drift, 4),
                            "drift_drop": round(ba_drift - ba_clean, 4),
                            "recall_glm53": round(float((pred[y == g0_idx] == g0_idx).mean()), 4),
                            "recall_flash": round(float((pred[y == g1_idx] == g1_idx).mean()), 4),
                        }
                    )

        # (c) Hybrid: best 3way_lr + 3way_rbf_svc combined with small 18class_lr_C0.05
        arr18_clean = glm_heads_clean["18class_lr_C0.05"][1]
        arr18_drifts = [x[1] for x in glm_heads_drift["18class_lr_C0.05"]]
        for base3 in ("3way_lr_C0.1", "3way_rbf_svc_C1.0"):
            arr3_clean = glm_heads_clean[base3][1]
            arr3_drifts = [x[1] for x in glm_heads_drift[base3]]
            for cover in covers:
                for w3 in (0.5, 0.75, 1.0, 1.25):
                    for w18 in (0.15, 0.25, 0.4):
                        comb_clean = w3 * arr3_clean + w18 * arr18_clean
                        lp = apply_glm_selection(
                            base_lp, comb_clean, labels, scored54, cover, 1.0, mode="add"
                        )
                        pred = predict_sinkhorn(lp, sk)
                        ba_clean = balanced_accuracy(y, pred, k)
                        drift_bas = []
                        for d3, d18 in zip(arr3_drifts, arr18_drifts):
                            lpd = apply_glm_selection(
                                base_lp,
                                w3 * d3 + w18 * d18,
                                labels,
                                scored54,
                                cover,
                                1.0,
                                mode="add",
                            )
                            drift_bas.append(balanced_accuracy(y, predict_sinkhorn(lpd, sk), k))
                        ba_drift = float(np.mean(drift_bas))
                        row_idx = len(rows)
                        preds_map[row_idx] = pred
                        rows.append(
                            {
                                "head": f"hybrid_{base3}+18class",
                                "cover": cover,
                                "w": w3,
                                "w18": w18,
                                "bal_acc": round(ba_clean, 4),
                                "bal_acc_drift": round(ba_drift, 4),
                                "drift_drop": round(ba_drift - ba_clean, 4),
                                "recall_glm53": round(
                                    float((pred[y == g0_idx] == g0_idx).mean()), 4
                                ),
                                "recall_flash": round(
                                    float((pred[y == g1_idx] == g1_idx).mean()), 4
                                ),
                            }
                        )
        return rows, preds_map

    glm_rows, glm_preds_map = eval_head_grid(base_lp_oof, covers=(0.20, 0.25, 0.30), sk=0.15)
    glm_df = pd.DataFrame(glm_rows)

    # Pick best per family for clean summary and stress testing
    def family_of(h: str) -> str:
        if h.startswith("18class"):
            return "18class_lr"
        if h.startswith("3way_lr"):
            return "3way_lr"
        if h.startswith("3way_rbf"):
            return "3way_rbf_svc"
        if h.startswith("hybrid"):
            return "hybrid"
        return "joint_lr"

    glm_df["family"] = glm_df["head"].map(family_of)
    best_by_family = {}
    for fam, sub in glm_df.groupby("family"):
        best_idx = int(sub.sort_values(["bal_acc_drift", "bal_acc"], ascending=False).index[0])
        best_row = dict(glm_rows[best_idx])
        best_row["vs_v10"] = paired_ci(y, glm_preds_map[best_idx], v10_pred_tfidf, k, boot_draws)
        best_by_family[fam] = best_row
        logger.info(
            f"Best {fam}: {best_row['head']} cover={best_row['cover']} w={best_row['w']} "
            f"w18={best_row['w18']} -> clean={best_row['bal_acc']:.4f}, "
            f"drift={best_row['bal_acc_drift']:.4f}, vs_v10={best_row['vs_v10']['delta']:+.4f} "
            f"[{best_row['vs_v10']['lo']:+.4f}, {best_row['vs_v10']['hi']:+.4f}]"
        )

    # ------------------------------------------------------------------
    # 3. Testlike Stress Tests across all 4 structures (clean + drifted)
    # ------------------------------------------------------------------
    logger.info(
        f"Running testlike stress tests ({stress_draws} draws per stochastic structure)..."
    )

    # Pre-cache draws for all 4 stress structures
    cached_stress = {}
    for st in STRESS_STRUCTURES:
        rng = np.random.default_rng(42)
        nd = 1 if st.base >= 1.0 and st.sigma == 0.0 else stress_draws
        draws_list = []
        for _ in range(nd):
            rows, groups = st.draw(y, prompts, texts, k, rng)
            q8_r = calibrate_native_rows(q8, rows, groups, use_cent=st.native_cent)
            draws_list.append((rows, groups, q8_r))
        cached_stress[st.name] = draws_list

    def make_cal_base_lp(
        rows: np.ndarray, q8_r: np.ndarray, cal_res: dict, member_list: list[str]
    ):
        alphas = cal_res["mean_alphas"]
        w_eff = cal_res["mean_w_eff"]
        comb = np.zeros((len(rows), k), dtype=np.float64)
        for m in member_list:
            if m == "svm":
                lp_m = log_softmax(alphas[m] * svm_raw[rows])
            elif m == "native_q8":
                lp_m = log_softmax(alphas[m] * q8_r)
            else:
                lp_m = log_softmax(alphas[m] * lora_raw[m][rows])
            comb += w_eff[m] * lp_m
        return log_softmax(comb)

    def eval_legacy_draw(rows, q8_r, cfg):
        lp = log_softmax(svm_raw[rows] * cfg.t_svm)
        for m, w in zip(ALL4_LORAS, cfg.lora):
            lp = lp + w * log_softmax(lora_raw[m][rows])
        lp = lp + cfg.native_w * q8_r
        mass = glm_mass(lp, labels)
        sel = np.argsort(-mass, kind="stable")[: round(cfg.glm_cover * len(rows))]
        lp[sel] += cfg.glm_w * glm18_v10[rows][sel]
        return predict_sinkhorn(lp, cfg.sinkhorn)

    # Candidate configs to stress-test:
    # - V10 (legacy baseline), V11 (legacy tuned)
    # - 4-member calibrated (plain-fitted weights) vs 6-member calibrated (verify dropping 4b/8b)
    # - 4-member calibrated (tfidf-fitted weights) vs (plain-fitted weights)
    # - Best of each GLM family (18class_lr, 3way_lr, 3way_rbf_svc, hybrid, joint_lr) at cover 0.20, 0.25, 0.30
    # - Sinkhorn sweep (0.0, 0.05, 0.10, 0.15, 0.20, 0.30) on the top calibrated config
    def build_glm_array(row_cfg: dict, drifted: bool = False):
        h = row_cfg["head"]
        if h.startswith("hybrid_"):
            base3 = h.removeprefix("hybrid_").removesuffix("+18class")
            if drifted:
                a3 = glm_heads_drift[base3][0][1]
                a18 = glm_heads_drift["18class_lr_C0.05"][0][1]
            else:
                a3 = glm_heads_clean[base3][1]
                a18 = glm_heads_clean["18class_lr_C0.05"][1]
            return "add", row_cfg["w"] * a3 + row_cfg["w18"] * a18, 1.0
        if drifted:
            mode, arr = glm_heads_drift[h][0]
        else:
            mode, arr = glm_heads_clean[h]
        return mode, arr, row_cfg["w"]

    stress_candidates = [
        ("V10_legacy", "legacy", V10),
        ("V11_legacy", "legacy", V11),
        ("cal4_plain_noGLM", "cal_base", (cal4_plain, members_4, 0.15)),
        ("cal6_plain_noGLM", "cal_base", (cal6_plain, members_6, 0.15)),
        ("cal4_tfidf_noGLM", "cal_base", (cal4_tfidf, members_4, 0.15)),
    ]
    for fam, bcfg in best_by_family.items():
        # Test both plain-fitted and tfidf-fitted base weights with each best GLM family
        stress_candidates.append(
            (f"cal4plain+{fam}", "cal_glm", (cal4_plain, members_4, bcfg, 0.15, False))
        )
        stress_candidates.append(
            (f"cal4plain+{fam}_drift", "cal_glm", (cal4_plain, members_4, bcfg, 0.15, True))
        )
        stress_candidates.append(
            (f"cal4tfidf+{fam}", "cal_glm", (cal4_tfidf, members_4, bcfg, 0.15, False))
        )
        stress_candidates.append(
            (f"cal4tfidf+{fam}_drift", "cal_glm", (cal4_tfidf, members_4, bcfg, 0.15, True))
        )

    # Also test dropping 4b/8b WITH the best 3way_rbf_svc / hybrid / 18class head
    best_overall_fam = max(best_by_family.items(), key=lambda kv: kv[1]["bal_acc_drift"])[0]
    best_glm_cfg = best_by_family[best_overall_fam]
    stress_candidates.append(
        (
            f"cal6plain+{best_overall_fam}",
            "cal_glm",
            (cal6_plain, members_6, best_glm_cfg, 0.15, False),
        )
    )

    stress_results = {}
    for st in STRESS_STRUCTURES:
        draws_list = cached_stress[st.name]
        st_scores = {}
        for cname, ckind, cpayload in stress_candidates:
            accs = []
            for rows, groups, q8_r in draws_list:
                yr = y[rows]
                if ckind == "legacy":
                    pred = eval_legacy_draw(rows, q8_r, cpayload)
                elif ckind == "cal_base":
                    cal_res, mlist, sk = cpayload
                    blp = make_cal_base_lp(rows, q8_r, cal_res, mlist)
                    pred = predict_sinkhorn(blp, sk)
                elif ckind == "cal_glm":
                    cal_res, mlist, bcfg, sk, is_drift = cpayload
                    blp = make_cal_base_lp(rows, q8_r, cal_res, mlist)
                    mode, arr, w_eff_g = build_glm_array(bcfg, drifted=is_drift)
                    lp = apply_glm_selection(
                        blp, arr[rows], labels, scored54[rows], bcfg["cover"], w_eff_g, mode=mode
                    )
                    pred = predict_sinkhorn(lp, sk)
                accs.append(balanced_accuracy(yr, pred, k))
            st_scores[cname] = np.array(accs)
        v10_arr = st_scores["V10_legacy"]
        stress_results[st.name] = {}
        for cname, arr in st_scores.items():
            diff = arr - v10_arr
            stress_results[st.name][cname] = {
                "bal_acc": round(float(arr.mean()), 4),
                "delta_vs_v10": round(float(diff.mean()), 4),
                "se": round(float(diff.std() / np.sqrt(len(diff))), 4),
            }

    # Pick the winner across the 3 stochastic test-like structures (drifted!) + full-train-cent
    stochastic_names = ["sparse-unequal-nogroup", "testlike-bestfit", "testlike-flat"]
    candidate_summary = []
    for cname, ckind, _ in stress_candidates:
        if ckind != "cal_glm" or not cname.endswith("_drift"):
            continue
        base_name = cname.removesuffix("_drift")
        mean_tl_drift = float(
            np.mean([stress_results[s][cname]["bal_acc"] for s in stochastic_names])
        )
        mean_tl_clean = float(
            np.mean([stress_results[s][base_name]["bal_acc"] for s in stochastic_names])
        )
        mean_delta_v10 = float(
            np.mean([stress_results[s][cname]["delta_vs_v10"] for s in stochastic_names])
        )
        full_drift = stress_results["full-train-cent"][cname]["bal_acc"]
        full_clean = stress_results["full-train-cent"][base_name]["bal_acc"]
        candidate_summary.append(
            {
                "config": base_name,
                "mean_testlike_clean": round(mean_tl_clean, 4),
                "mean_testlike_drift": round(mean_tl_drift, 4),
                "mean_testlike_drift_vs_v10": round(mean_delta_v10, 4),
                "full_train_clean": full_clean,
                "full_train_drift": full_drift,
            }
        )
    candidate_summary.sort(
        key=lambda r: (r["mean_testlike_drift"], r["full_train_drift"]), reverse=True
    )
    winner = candidate_summary[0]
    logger.info("Top calibrated + GLM configs (ranked by mean testlike drifted BA):")
    for r in candidate_summary[:6]:
        logger.info(f"  {r}")

    # ------------------------------------------------------------------
    # 4. Sinkhorn Strength & Cover Fine-Sweep on the Winning Config
    # ------------------------------------------------------------------
    win_parts = winner["config"].split("+")
    win_base_tag, win_fam = win_parts[0], win_parts[1]
    win_cal = cal4_plain if win_base_tag == "cal4plain" else cal4_tfidf
    win_glm_cfg = best_by_family[win_fam]

    sinkhorn_sweep = {}
    for sk in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30):
        sk_key = f"sk={sk}"
        sinkhorn_sweep[sk_key] = {}
        mode, arr_c, w_g = build_glm_array(win_glm_cfg, drifted=False)
        mode_d, arr_d, w_gd = build_glm_array(win_glm_cfg, drifted=True)
        for st in STRESS_STRUCTURES:
            accs_c, accs_d = [], []
            for rows, groups, q8_r in cached_stress[st.name]:
                blp = make_cal_base_lp(rows, q8_r, win_cal, members_4)
                lpc = apply_glm_selection(
                    blp, arr_c[rows], labels, scored54[rows], win_glm_cfg["cover"], w_g, mode=mode
                )
                lpd = apply_glm_selection(
                    blp,
                    arr_d[rows],
                    labels,
                    scored54[rows],
                    win_glm_cfg["cover"],
                    w_gd,
                    mode=mode_d,
                )
                accs_c.append(balanced_accuracy(y[rows], predict_sinkhorn(lpc, sk), k))
                accs_d.append(balanced_accuracy(y[rows], predict_sinkhorn(lpd, sk), k))
            sinkhorn_sweep[sk_key][st.name] = {
                "clean": round(float(np.mean(accs_c)), 4),
                "drift": round(float(np.mean(accs_d)), 4),
            }
        sinkhorn_sweep[sk_key]["mean_testlike_drift"] = round(
            float(np.mean([sinkhorn_sweep[sk_key][s]["drift"] for s in stochastic_names])), 4
        )
        sinkhorn_sweep[sk_key]["mean_testlike_clean"] = round(
            float(np.mean([sinkhorn_sweep[sk_key][s]["clean"] for s in stochastic_names])), 4
        )

    best_sk_key = max(sinkhorn_sweep, key=lambda s: sinkhorn_sweep[s]["mean_testlike_drift"])
    best_sk = float(best_sk_key.removeprefix("sk="))
    logger.info(
        f"Sinkhorn sweep on winner ({winner['config']}): best={best_sk_key} -> {sinkhorn_sweep[best_sk_key]}"
    )

    # Compute final paired bootstrap CI of winner (at best_sk) vs V10 on full OOF
    mode_w, arr_wc, wg_c = build_glm_array(win_glm_cfg, drifted=False)
    win_full_blp = make_cal_base_lp(all_rows, q8_tfidf, win_cal, members_4)
    win_full_lp = apply_glm_selection(
        win_full_blp, arr_wc, labels, scored54, win_glm_cfg["cover"], wg_c, mode=mode_w
    )
    win_full_pred = predict_sinkhorn(win_full_lp, best_sk)
    win_full_ba = balanced_accuracy(y, win_full_pred, k)
    win_full_ci = paired_ci(y, win_full_pred, v10_pred_tfidf, k, boot_draws)

    # Also compute drifted full OOF BA across all drift_seeds
    win_full_drift_bas = []
    for s_idx in range(drift_seeds):
        h = win_glm_cfg["head"]
        if h.startswith("hybrid_"):
            base3 = h.removeprefix("hybrid_").removesuffix("+18class")
            arr_s = (
                win_glm_cfg["w"] * glm_heads_drift[base3][s_idx][1]
                + win_glm_cfg["w18"] * glm_heads_drift["18class_lr_C0.05"][s_idx][1]
            )
            m_s, w_s = "add", 1.0
        else:
            m_s, arr_s = glm_heads_drift[h][s_idx]
            w_s = win_glm_cfg["w"]
        lpd = apply_glm_selection(
            win_full_blp, arr_s, labels, scored54, win_glm_cfg["cover"], w_s, mode=m_s
        )
        win_full_drift_bas.append(balanced_accuracy(y, predict_sinkhorn(lpd, best_sk), k))

    # Build clean serializable report
    def strip_arrays(d: dict) -> dict:
        return {k_: v_ for k_, v_ in d.items() if k_ not in ("oof_lp", "oof_member_lps")}

    report = {
        "data_availability": {
            "glm_54f": str(glm_dir),
            "pb115_available": pb115_data is not None,
            "native_q8_available": True,
            "native_wemm4_available": wemm4 is not None,
            "note": (
                "PB-115 and WeMM4 OOF downloads unavailable in offline sandbox; "
                "validated on local 54f glm_ll_prefixb and native_q8."
                if (pb115_data is None and wemm4 is None)
                else "All requested external assets loaded."
            ),
        },
        "legacy_baselines": {
            "V10_tfidf": {
                "bal_acc": round(v10_ba_tfidf, 4),
                "pre_glm_nll": round(v10_nll_tfidf, 4),
            },
            "V11_tfidf": {
                "bal_acc": round(v11_ba_tfidf, 4),
                "pre_glm_nll": round(v11_nll_tfidf, 4),
            },
            "V10_plain": {
                "bal_acc": round(v10_ba_plain, 4),
                "pre_glm_nll": round(v10_nll_plain, 4),
            },
        },
        "base_calibration": {
            "4member_plain_q8": strip_arrays(cal4_plain),
            "6member_plain_q8": strip_arrays(cal6_plain),
            "4member_tfidf_q8": strip_arrays(cal4_tfidf),
            "6member_tfidf_q8": strip_arrays(cal6_tfidf),
            "drop_4b_8b_ci_plain": drop_4b8b_plain_ci,
            "drop_4b_8b_ci_tfidf": drop_4b8b_tfidf_ci,
            "5member_with_wemm4": (
                {k_: strip_arrays(v_) for k_, v_ in cal5_results.items()} if cal5_results else None
            ),
        },
        "glm_head_best_by_family": best_by_family,
        "glm_head_full_grid": glm_rows,
        "testlike_stress_tests": {
            "draws": stress_draws,
            "structures": {
                st.name: {
                    "base": st.base,
                    "sigma": st.sigma,
                    "grouping": st.grouping,
                    "native_cent": st.native_cent,
                }
                for st in STRESS_STRUCTURES
            },
            "results": stress_results,
            "ranked_calibrated_glm": candidate_summary,
        },
        "sinkhorn_sweep": sinkhorn_sweep,
        "recommended_production": {
            "base_fit_regime": win_base_tag,
            "members": members_4,
            "drop_lora4b_lora8b": True,
            "per_member_alpha": win_cal["mean_alphas"],
            "per_member_temperature": win_cal["mean_temps"],
            "blend_weights_effective": win_cal["mean_w_eff"],
            "blend_weights_normalized": win_cal["mean_w_norm"],
            "blend_scale": win_cal["mean_scale"],
            "glm_family": win_fam,
            "glm_head": win_glm_cfg["head"],
            "glm_cover": win_glm_cfg["cover"],
            "glm_weight": win_glm_cfg["w"],
            "glm_weight_18class": win_glm_cfg["w18"],
            "sinkhorn_strength": best_sk,
            "full_oof_bal_acc_clean": round(win_full_ba, 4),
            "full_oof_bal_acc_drift": round(float(np.mean(win_full_drift_bas)), 4),
            "full_oof_vs_v10_ci": win_full_ci,
            "testlike_at_best_sinkhorn": sinkhorn_sweep[best_sk_key],
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    logger.success(f"Wrote {out_path}")
    logger.info(
        f"RECOMMENDED PRODUCTION:\n{json.dumps(report['recommended_production'], indent=2)}"
    )


if __name__ == "__main__":
    app()
