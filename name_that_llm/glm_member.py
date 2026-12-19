"""The GLM-5.3 likelihood member, shared by its out-of-fold measurement and the submission notebook.

``modeling/glm_blend.py`` and ``modeling/calibrated_blend.py`` measure it on the out-of-fold blend;
``kaggle_notebook.py`` copies this file's body into the submission notebook, so both fit and apply
the member the same way.

Supports seven head modes on the likelihood features (``glm_ll/``, 54f or PB-115 115f):
  * ``18class``: 18-class multinomial logistic regression
  * ``3way_rbf_svc``: calibrated 3-way RBF-SVC (non-GLM / glm-5.3 / glm-5.3-flash) Bayesian LLR
  * ``3way_lr``: 3-way logistic regression Bayesian LLR
  * ``hybrid``: 3-way logistic regression Bayesian LLR + small 18-class logistic regression
  * ``hybrid_rbf_svc``: calibrated 3-way RBF-SVC Bayesian LLR + small 18-class logistic regression
  * ``3way_winsor_rbf_svc``: ``3way_rbf_svc`` with per-column ``[1%, 99%]`` training clipping
  * ``hybrid_winsor_rbf_svc``: ``3way_winsor_rbf_svc`` Bayesian LLR + 18-class LR
  * ``3way_rbf_svc_len``: ``3way_rbf_svc`` augmented with ``arXiv:2611.10901`` length interactions
  * ``hybrid_rbf_svc_len``: ``3way_rbf_svc_len`` Bayesian LLR + small 18-class logistic regression

Only the passages the blend most suspects of being GLM are scored (the likelihood run is slow);
the member's log-probability update is added to theirs.
"""

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

GLM_TAGS = ("flash", "glm53")
GLM_LABELS = ("glm-5.3", "glm-5.3-flash")
GLM_MODES = (
    "18class",
    "3way_rbf_svc",
    "3way_lr",
    "hybrid",
    "hybrid_rbf_svc",
    "3way_winsor_rbf_svc",
    "hybrid_winsor_rbf_svc",
    "3way_rbf_svc_len",
    "hybrid_rbf_svc_len",
)
DIFF_FEATURES = ("lp_mean", "lp_q50", "ent_mean", "top1", "logrank_mean", "fdg")
GLM_LEN_TOK_COL = "flash:n_tok"
GLM_LEN_INTERACT_COLS = (
    "p:dlp_mean",
    "p:dlp_q50",
    "p:dz_mean",
    "p:dlp_hi_ent",
    "d:lp_mean",
    "d:fdg",
    "glm53:fdg",
    "flash:fdg",
    "glm53:lp_mean",
    "flash:lp_mean",
)


def _resolve_len_indices(col_names: list[str]) -> tuple[int, list[int]]:
    """Return column indices for ``flash:n_tok`` and existing length-interaction features."""
    assert GLM_LEN_TOK_COL in col_names, f"Missing {GLM_LEN_TOK_COL} for length-aware GLM head"
    tok_idx = col_names.index(GLM_LEN_TOK_COL)
    interact_idx = [col_names.index(c) for c in GLM_LEN_INTERACT_COLS if c in col_names]
    assert len(interact_idx) > 0, "No length-interaction columns found in GLM inputs"
    return tok_idx, interact_idx


def _augment_len_features(x: np.ndarray, tok_idx: int, interact_idx: list[int]) -> np.ndarray:
    """Append ``log1p(n_tok)``, ``1/sqrt(n_tok)``, and scaled feature interactions."""
    n_tok = np.clip(x[:, tok_idx], 1.0, None)
    log_n = np.log1p(n_tok)
    inv_sq = 1.0 / np.sqrt(n_tok)
    extras = [log_n[:, None], inv_sq[:, None]]
    for j in interact_idx:
        col = x[:, j]
        extras.append((inv_sq * col)[:, None])
        extras.append((log_n * col)[:, None])
    return np.hstack([x] + extras)


def likelihood_frame(flash: pd.DataFrame, glm53: pd.DataFrame, ids) -> pd.DataFrame:
    """Member inputs in ``ids`` order: each model's features (frames indexed by passage id as
    str), then the Flash - GLM-5.3 differences. A passage missing from either frame has NaNs."""
    blocks = [f.add_prefix(f"{tag}:") for tag, f in zip(GLM_TAGS, (flash, glm53))]
    frame = pd.concat(blocks, axis=1).reindex([str(i) for i in ids])
    for c in DIFF_FEATURES:
        frame[f"d:{c}"] = frame[f"flash:{c}"] - frame[f"glm53:{c}"]
    return frame


def fit_member(x: np.ndarray, y: np.ndarray, C: float):
    """Standardised features, then a multinomial logistic regression."""
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    return model.fit(x, y)


def fit_glm_head(
    x: np.ndarray | pd.DataFrame,
    y: np.ndarray,
    classes,
    mode: str = "18class",
    C: float = 0.05,
    C18: float = 0.05,
    col_names: list[str] | None = None,
) -> dict:
    """Fit the selected GLM likelihood head on ``x`` and string labels ``y``."""
    classes = list(classes)
    y = np.asarray(y)
    if col_names is None and isinstance(x, pd.DataFrame):
        col_names = list(x.columns)
    x_arr = (
        x.to_numpy(dtype=np.float64)
        if isinstance(x, pd.DataFrame)
        else np.asarray(x, dtype=np.float64)
    )
    if mode == "18class":
        model = fit_member(x_arr, y, C)
        assert list(model.classes_) == classes
        return {"mode": mode, "classes": classes, "model": model}
    g0, g1 = classes.index(GLM_LABELS[0]), classes.index(GLM_LABELS[1])
    non_cols = [c for c in range(len(classes)) if c not in (g0, g1)]
    y3 = np.zeros(len(y), dtype=int)
    y3[y == GLM_LABELS[0]] = 1
    y3[y == GLM_LABELS[1]] = 2
    prior = np.bincount(y3, minlength=3) / len(y3)
    log_prior = np.log(np.maximum(prior, 1e-12))
    if mode in (
        "3way_rbf_svc",
        "hybrid_rbf_svc",
        "3way_winsor_rbf_svc",
        "hybrid_winsor_rbf_svc",
        "3way_rbf_svc_len",
        "hybrid_rbf_svc_len",
    ):
        clip_lo = clip_hi = None
        if mode in ("3way_winsor_rbf_svc", "hybrid_winsor_rbf_svc"):
            clip_lo = np.quantile(x_arr, 0.01, axis=0)
            clip_hi = np.quantile(x_arr, 0.99, axis=0)
            x_arr = np.clip(x_arr, clip_lo, clip_hi)
        if mode in ("3way_rbf_svc_len", "hybrid_rbf_svc_len"):
            assert col_names is not None, f"{mode} requires col_names or DataFrame input"
            tok_idx, interact_idx = _resolve_len_indices(list(col_names))
            x3 = _augment_len_features(x_arr, tok_idx, interact_idx)
        else:
            tok_idx, interact_idx = None, None
            x3 = x_arr
        clf3 = make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(SVC(kernel="rbf", C=C, gamma="scale"), cv=5, ensemble=False),
        ).fit(x3, y3)
        head = {
            "mode": mode,
            "classes": classes,
            "g0": g0,
            "g1": g1,
            "non_cols": non_cols,
            "log_prior": log_prior,
            "clf3": clf3,
            "len_tok_idx": tok_idx,
            "len_interact_idx": interact_idx,
            "clip_lo": clip_lo,
            "clip_hi": clip_hi,
        }
        if mode in ("hybrid_rbf_svc", "hybrid_winsor_rbf_svc", "hybrid_rbf_svc_len"):
            m18 = fit_member(x_arr, y, C18)
            assert list(m18.classes_) == classes
            head["model18"] = m18
        return head
    if mode in ("3way_lr", "hybrid"):
        clf3 = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(
            x_arr, y3
        )
        head = {
            "mode": mode,
            "classes": classes,
            "g0": g0,
            "g1": g1,
            "non_cols": non_cols,
            "log_prior": log_prior,
            "clf3": clf3,
        }
        if mode == "hybrid":
            m18 = fit_member(x_arr, y, C18)
            assert list(m18.classes_) == classes
            head["model18"] = m18
        return head
    raise ValueError(f"unknown GLM mode: {mode}")


def _prepare_x_for_head(head: dict, x_arr: np.ndarray) -> np.ndarray:
    if head.get("clip_lo") is not None:
        return np.clip(x_arr, head["clip_lo"], head["clip_hi"])
    return x_arr


def _x3_for_head(head: dict, x_arr: np.ndarray) -> np.ndarray:
    if head["mode"] in ("3way_rbf_svc_len", "hybrid_rbf_svc_len"):
        return _augment_len_features(x_arr, head["len_tok_idx"], head["len_interact_idx"])
    return x_arr


def glm_log_delta(
    head: dict,
    x: np.ndarray | pd.DataFrame,
    weight: float = 1.0,
    w18: float = 0.0,
    llr_cap: float | None = None,
) -> np.ndarray:
    """Additive log-probability update of shape ``(len(x), len(classes))``."""
    x_arr = (
        x.to_numpy(dtype=np.float64)
        if isinstance(x, pd.DataFrame)
        else np.asarray(x, dtype=np.float64)
    )
    x_arr = _prepare_x_for_head(head, x_arr)
    mode = head["mode"]
    if mode == "18class":
        return weight * head["model"].predict_log_proba(x_arr)
    probs = np.clip(head["clf3"].predict_proba(_x3_for_head(head, x_arr)), 1e-12, 1.0)
    llr = np.log(probs) - head["log_prior"][None, :]
    delta = np.empty((len(x_arr), len(head["classes"])), dtype=np.float64)
    delta[:, head["non_cols"]] = llr[:, 0:1]
    delta[:, head["g0"]] = llr[:, 1]
    delta[:, head["g1"]] = llr[:, 2]
    if llr_cap is not None and llr_cap > 0:
        cap = float(llr_cap)
        delta = cap * np.tanh(delta / cap)
    out = weight * delta
    if mode in ("hybrid", "hybrid_rbf_svc", "hybrid_winsor_rbf_svc", "hybrid_rbf_svc_len"):
        out = out + w18 * head["model18"].predict_log_proba(x_arr)
    return out


def glm_head_predict(head: dict, x: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Class prediction for interactive check agreement (18-class label or 3-way bucket)."""
    x_arr = (
        x.to_numpy(dtype=np.float64)
        if isinstance(x, pd.DataFrame)
        else np.asarray(x, dtype=np.float64)
    )
    x_arr = _prepare_x_for_head(head, x_arr)
    if head["mode"] == "18class":
        return head["model"].predict(x_arr)
    return head["clf3"].predict(_x3_for_head(head, x_arr))


def glm_mass(logp: np.ndarray, labels) -> np.ndarray:
    """The blend's probability of the two GLM labels, per passage (rows of log-probabilities)."""
    cols = [list(labels).index(c) for c in GLM_LABELS]
    z = np.exp(logp - logp.max(axis=1, keepdims=True))
    return (z[:, cols].sum(axis=1)) / z.sum(axis=1)
