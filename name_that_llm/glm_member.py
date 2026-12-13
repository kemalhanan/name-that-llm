"""The GLM-5.3 likelihood member, shared by its out-of-fold measurement and the submission notebook.

``modeling/glm_blend.py`` and ``modeling/calibrated_blend.py`` measure it on the out-of-fold blend;
``kaggle_notebook.py`` copies this file's body into the submission notebook, so both fit and apply
the member the same way.

Supports five head modes on the likelihood features (``glm_ll/``, 54f or PB-115 115f):
  * ``18class``: 18-class multinomial logistic regression
  * ``3way_rbf_svc``: calibrated 3-way RBF-SVC (non-GLM / glm-5.3 / glm-5.3-flash) Bayesian LLR
  * ``3way_lr``: 3-way logistic regression Bayesian LLR
  * ``hybrid``: 3-way logistic regression Bayesian LLR + small 18-class logistic regression
  * ``hybrid_rbf_svc``: calibrated 3-way RBF-SVC Bayesian LLR + small 18-class logistic regression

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
GLM_MODES = ("18class", "3way_rbf_svc", "3way_lr", "hybrid", "hybrid_rbf_svc")
DIFF_FEATURES = ("lp_mean", "lp_q50", "ent_mean", "top1", "logrank_mean", "fdg")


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
    x: np.ndarray,
    y: np.ndarray,
    classes,
    mode: str = "18class",
    C: float = 0.05,
    C18: float = 0.05,
) -> dict:
    """Fit the selected GLM likelihood head on ``x`` and string labels ``y``."""
    classes = list(classes)
    y = np.asarray(y)
    if mode == "18class":
        model = fit_member(x, y, C)
        assert list(model.classes_) == classes
        return {"mode": mode, "classes": classes, "model": model}
    g0, g1 = classes.index(GLM_LABELS[0]), classes.index(GLM_LABELS[1])
    non_cols = [c for c in range(len(classes)) if c not in (g0, g1)]
    y3 = np.zeros(len(y), dtype=int)
    y3[y == GLM_LABELS[0]] = 1
    y3[y == GLM_LABELS[1]] = 2
    prior = np.bincount(y3, minlength=3) / len(y3)
    log_prior = np.log(np.maximum(prior, 1e-12))
    if mode in ("3way_rbf_svc", "hybrid_rbf_svc"):
        clf3 = make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(SVC(kernel="rbf", C=C, gamma="scale"), cv=5, ensemble=False),
        ).fit(x, y3)
        head = {
            "mode": mode,
            "classes": classes,
            "g0": g0,
            "g1": g1,
            "non_cols": non_cols,
            "log_prior": log_prior,
            "clf3": clf3,
        }
        if mode == "hybrid_rbf_svc":
            m18 = fit_member(x, y, C18)
            assert list(m18.classes_) == classes
            head["model18"] = m18
        return head
    if mode in ("3way_lr", "hybrid"):
        clf3 = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(x, y3)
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
            m18 = fit_member(x, y, C18)
            assert list(m18.classes_) == classes
            head["model18"] = m18
        return head
    raise ValueError(f"unknown GLM mode: {mode}")


def glm_log_delta(head: dict, x: np.ndarray, weight: float = 1.0, w18: float = 0.0) -> np.ndarray:
    """Additive log-probability update of shape ``(len(x), len(classes))``."""
    mode = head["mode"]
    if mode == "18class":
        return weight * head["model"].predict_log_proba(x)
    probs = np.clip(head["clf3"].predict_proba(x), 1e-12, 1.0)
    llr = np.log(probs) - head["log_prior"][None, :]
    delta = np.empty((len(x), len(head["classes"])), dtype=np.float64)
    delta[:, head["non_cols"]] = llr[:, 0:1]
    delta[:, head["g0"]] = llr[:, 1]
    delta[:, head["g1"]] = llr[:, 2]
    out = weight * delta
    if mode in ("hybrid", "hybrid_rbf_svc"):
        out = out + w18 * head["model18"].predict_log_proba(x)
    return out


def glm_head_predict(head: dict, x: np.ndarray) -> np.ndarray:
    """Class prediction for interactive check agreement (18-class label or 3-way bucket)."""
    if head["mode"] == "18class":
        return head["model"].predict(x)
    return head["clf3"].predict(x)


def glm_mass(logp: np.ndarray, labels) -> np.ndarray:
    """The blend's probability of the two GLM labels, per passage (rows of log-probabilities)."""
    cols = [list(labels).index(c) for c in GLM_LABELS]
    z = np.exp(logp - logp.max(axis=1, keepdims=True))
    return (z[:, cols].sum(axis=1)) / z.sum(axis=1)
