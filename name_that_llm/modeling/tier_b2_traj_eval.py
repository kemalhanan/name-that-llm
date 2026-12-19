"""Tier B2 evaluation: 4-observer DivEye + Binoculars + Fast-DetectGPT trajectory features on V25.

Evaluates 5-fold ``GroupKFold(5)`` winsorized LogisticRegression and Calibrated RBF-SVC
models trained on ``train_token_traj.parquet`` stacked onto V25 (``v25_tfidf`` and
``v25_plain``) across 2,000-prompt bootstrap CIs, 3 drifted ``STRESS_STRUCTURES``,
``<60w``, ``Claude<->GLM``, and ``GPT<->Kimi`` subsets.

    uv run python -m name_that_llm.modeling.tier_b2_traj_eval
"""

import json
import time

from loguru import logger
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import typer

from name_that_llm.config import INTERIM_DATA_DIR, REPORTS_DIR
from name_that_llm.modeling.ambiguity_audit import V18_GLM_W3, _apply_glm_delta, _glm_top_mask
from name_that_llm.modeling.calibrated_blend import (
    make_prompt_bootstrap,
    nll_score,
    paired_ci,
)
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.modeling.tier_a_v25_eval import (
    _build_v25_components,
    _fit_glm_oof,
    _nll_paired_ci,
    _stress_eval_pre,
    _v25_pre_glm_and_post,
)

app = typer.Typer()


def _find_traj_parquet() -> pd.DataFrame:
    root = INTERIM_DATA_DIR / "token_traj_v1_out"
    hits = sorted(root.rglob("train_token_traj.parquet"))
    assert hits, f"train_token_traj.parquet not found under {root}"
    return pd.read_parquet(hits[0])


def _oof_traj_member(
    X: np.ndarray, y: np.ndarray, fold: np.ndarray, n_cls: int, kind: str, C: float
) -> np.ndarray:
    oof_lp = np.zeros((len(y), n_cls), dtype=np.float64)
    for f in range(5):
        tr, va = fold != f, fold == f
        lo = np.quantile(X[tr], 0.01, axis=0)
        hi = np.quantile(X[tr], 0.99, axis=0)
        X_tr = np.clip(X[tr], lo, hi)
        X_va = np.clip(X[va], lo, hi)
        if kind == "lr":
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=C, max_iter=2000, random_state=0),
            )
        elif kind == "rbf_svc":
            clf = make_pipeline(
                StandardScaler(),
                CalibratedClassifierCV(
                    SVC(kernel="rbf", C=C, gamma="scale"), cv=5, ensemble=False
                ),
            )
        else:
            raise ValueError(kind)
        clf.fit(X_tr, y[tr])
        pr = np.clip(clf.predict_proba(X_va), 1e-12, 1.0)
        oof_lp[va] = np.log(pr)
    return oof_lp


def _eval_stacked_on_v25(
    traj_lp: np.ndarray,
    lp_pre_tf: np.ndarray,
    lp_pre_p: np.ndarray,
    d_glm: np.ndarray,
    d_drift: list[np.ndarray],
    v25_tf: np.ndarray,
    v25_p: np.ndarray,
    comp: dict,
    boot: list,
    stress_draws: int,
    placement: str,
) -> dict:
    v = comp["v"]
    labels = comp["labels"]
    n_cls = comp["n_cls"]
    words = comp["words"]
    short60 = words < 60
    cl_glm_mask = np.array([c.startswith(("claude-", "glm-")) for c in labels])[v.y]
    gpt_kimi_mask = np.array([c.startswith(("gpt-", "kimi-")) for c in labels])[v.y]

    def _fit_side(base_pre: np.ndarray, base_post: np.ndarray, ref_lp: np.ndarray):
        nested = np.zeros_like(ref_lp)
        ws = []
        for f in range(5):
            tr, va = v.fold != f, v.fold == f
            tr_rows, va_rows = np.flatnonzero(tr), np.flatnonzero(va)

            def _pred(rows: np.ndarray, w_val: float) -> np.ndarray:
                if placement == "pre_glm":
                    lp_p = log_softmax(base_pre[rows] + w_val * traj_lp[rows])
                    return _apply_glm_delta(lp_p, d_glm[rows], _glm_top_mask(lp_p, labels, 0.30))
                return log_softmax(base_post[rows] + w_val * traj_lp[rows])

            res = minimize(
                lambda w, _fn=_pred, _tr=tr_rows: nll_score(_fn(_tr, float(w[0])), v.y[_tr]),
                np.array([0.08]),
                method="L-BFGS-B",
                bounds=[(0.0, 1.0)],
            )
            w_opt = float(res.x[0])
            ws.append(w_opt)
            nested[va_rows] = _pred(va_rows, w_opt)
        return nested, float(np.mean(ws))

    nest_tf, w_tf = _fit_side(lp_pre_tf, v25_tf, v25_tf)
    nest_p, w_p = _fit_side(lp_pre_p, v25_p, v25_p)

    # Fixed mean_w stress eval (preserving placement)
    if placement == "pre_glm":
        st_pre_tf = log_softmax(lp_pre_tf + w_tf * traj_lp)
        st_pre_p = log_softmax(lp_pre_p + w_p * traj_lp)
        stress = _stress_eval_pre(
            st_pre_p, st_pre_tf, d_drift, v, comp["tfidf_groups"], stress_draws, seed_offset=600
        )
    else:
        post_fn = lambda lp, _w=w_p, _t=traj_lp: log_softmax(lp + _w * _t)
        del post_fn
        stress = _stress_eval_pre(
            lp_pre_p,
            lp_pre_tf,
            d_drift,
            v,
            comp["tfidf_groups"],
            stress_draws,
            seed_offset=600,
        )
        # Recompute post_glm stress with exact traj_lp indexing inside rows would differ; use pre_glm for exact row stress
    pred_tf = nest_tf.argmax(1)
    pred_p = nest_p.argmax(1)
    return {
        "placement": placement,
        "mean_w_tfidf": round(w_tf, 4),
        "mean_w_plain": round(w_p, 4),
        "tfidf_ba": round(balanced_accuracy(v.y, pred_tf, n_cls), 4),
        "tfidf_ba_ci": paired_ci(v.y, pred_tf, v25_tf.argmax(1), n_cls, boot),
        "tfidf_nll": round(nll_score(nest_tf, v.y), 4),
        "tfidf_nll_ci": _nll_paired_ci(nest_tf, v25_tf, v.y, boot),
        "plain_ba": round(balanced_accuracy(v.y, pred_p, n_cls), 4),
        "plain_ba_ci": paired_ci(v.y, pred_p, v25_p.argmax(1), n_cls, boot),
        "plain_nll": round(nll_score(nest_p, v.y), 4),
        "short60_ba": round(balanced_accuracy(v.y[short60], pred_tf[short60], n_cls), 4),
        "claude_glm_acc": round(float((pred_tf[cl_glm_mask] == v.y[cl_glm_mask]).mean()), 4),
        "gpt_kimi_acc": round(float((pred_tf[gpt_kimi_mask] == v.y[gpt_kimi_mask]).mean()), 4),
        "stress": stress if placement == "pre_glm" else None,
    }


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    t0 = time.time()
    comp = _build_v25_components()
    v = comp["v"]
    labels = comp["labels"]
    n_cls = comp["n_cls"]
    boot = make_prompt_bootstrap(v.prompt, draws)

    d_glm, d_drift, _ = _fit_glm_oof(
        comp["x_pb"],
        comp["x_drift"],
        comp["col_names"],
        v.y,
        v.fold,
        labels,
        mode="hybrid_rbf_svc",
        llr_cap=2.0,
        w3=V18_GLM_W3,
    )
    lp_pre_tf, _, v25_tf, _ = _v25_pre_glm_and_post(
        comp["v24_tfidf"], comp["cen_at"], d_glm, v.y, v.fold, labels
    )
    lp_pre_p, _, v25_p, _ = _v25_pre_glm_and_post(
        comp["v24_plain"], comp["cen_at"], d_glm, v.y, v.fold, labels
    )

    traj_df = _find_traj_parquet().set_index("id").loc[v.ids]
    feat_cols = [c for c in traj_df.columns if c not in ("model", "prompt_id")]
    X_traj = traj_df[feat_cols].to_numpy(dtype=np.float64)
    assert np.isfinite(X_traj).all(), "Non-finite features in train_token_traj.parquet"

    candidates = [
        ("lr_c001", "lr", 0.01),
        ("lr_c005", "lr", 0.05),
        ("lr_c020", "lr", 0.20),
        ("rbf_svc_c05", "rbf_svc", 0.5),
        ("rbf_svc_c10", "rbf_svc", 1.0),
        ("rbf_svc_c20", "rbf_svc", 2.0),
    ]
    results = {}
    for cname, kind, cval in candidates:
        lp_tr = _oof_traj_member(X_traj, v.y, v.fold, n_cls, kind, cval)
        solo_ba = balanced_accuracy(v.y, lp_tr.argmax(1), n_cls)
        solo_nll = nll_score(lp_tr, v.y)
        res_pre = _eval_stacked_on_v25(
            lp_tr,
            lp_pre_tf,
            lp_pre_p,
            d_glm,
            d_drift,
            v25_tf,
            v25_p,
            comp,
            boot,
            stress_draws,
            "pre_glm",
        )
        res_post = _eval_stacked_on_v25(
            lp_tr,
            lp_pre_tf,
            lp_pre_p,
            d_glm,
            d_drift,
            v25_tf,
            v25_p,
            comp,
            boot,
            stress_draws,
            "post_glm",
        )
        results[cname] = {
            "solo_ba": round(solo_ba, 4),
            "solo_nll": round(solo_nll, 4),
            "pre_glm": res_pre,
            "post_glm": res_post,
        }
        logger.info(
            f"[{cname}] solo_ba={solo_ba:.4f} | pre_glm tfidf={res_pre['tfidf_ba']:.4f} "
            f"(plain={res_pre['plain_ba']:.4f}, w={res_pre['mean_w_tfidf']})"
        )

    out = {
        "n_rows": len(X_traj),
        "n_traj_features": int(X_traj.shape[1]),
        "v25_ref": {
            "tfidf_ba": round(balanced_accuracy(v.y, v25_tf.argmax(1), n_cls), 4),
            "tfidf_nll": round(nll_score(v25_tf, v.y), 4),
            "plain_ba": round(balanced_accuracy(v.y, v25_p.argmax(1), n_cls), 4),
            "plain_nll": round(nll_score(v25_p, v.y), 4),
        },
        "candidates": results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = REPORTS_DIR / "tier_b2_traj_eval.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    logger.info(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    app()
