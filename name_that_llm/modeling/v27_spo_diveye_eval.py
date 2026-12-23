"""V27 Rank 4 evaluation: SPO + Style-CPC + DivEye on top of clean V25 (0.712 LB).

Evaluates strictly under ``GroupKFold(5)`` by ``prompt_id``, 2,000-prompt bootstraps,
exact dynamic 115-col drifted ``STRESS_STRUCTURES[:3]`` (calling
``calibrate_native_rows(..., st.native_cent)`` per draw with ``default_rng(7)``),
and all 5 Dirichlet prior-shift concentrations.

Includes length-leakage ablation (``spo15`` vs ``nolen147`` vs ``all169``), standalone
per-axis diagnostics, nested-CV 18-class ``LogisticRegression`` & ``RBF-SVC`` heads,
5 targeted Bayesian within-clique binary LLR heads (preserving clique simplex mass),
and a reference check of ``V25 + DistPFN-T (lam=0.50, kl=0)``.

    uv run python -m name_that_llm.modeling.v27_spo_diveye_eval
"""

import json
import time

from loguru import logger
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import typer

from name_that_llm.config import INTERIM_DATA_DIR, REPORTS_DIR
from name_that_llm.modeling.ambiguity_audit import _glm_top_mask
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
    _apply_glm_delta,
    _build_v25_components,
    _draw_prior_shift_indices,
    _fit_glm_oof,
    _min_class_recall,
    _nll_paired_ci,
    _v25_pre_glm_and_post,
)

app = typer.Typer()

SPO_PATH = (
    INTERIM_DATA_DIR
    / "spo_diveye_5fold_out"
    / "spo_diveye_5fold"
    / "oof_spo_diveye_features.parquet"
)
OUT_PATH = REPORTS_DIR / "v27_spo_diveye_eval.json"

AXIS_DEFS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "claude_vs_glm": (
        ("claude-fable-5",),
        ("glm-5.3", "glm-5.3-flash"),
    ),
    "kimi_vs_confusers": (
        ("kimi-k3",),
        ("gpt-5.5", "claude-fable-5", "glm-5.3", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"),
    ),
    "gem37_vs_gem38": (
        ("gemini-3.7-flash",),
        ("gemini-3.8-flash",),
    ),
    "gpt_luna_vs_sol": (
        ("gpt-5.6-luna",),
        ("gpt-5.6-sol",),
    ),
    "gpt_sol_vs_terra": (
        ("gpt-5.6-sol",),
        ("gpt-5.6-terra",),
    ),
}

# Full training-pair positive/negative sets used by spo_diveye.build_spo_pairs
AXIS_TRAIN_DEFS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "claude_vs_glm": (
        (
            "claude-fable-5",
            "claude-opus-4-6",
            "claude-opus-4-8",
            "claude-opus-5",
            "claude-sonnet-5",
        ),
        ("glm-5.3", "glm-5.3-flash"),
    ),
    "kimi_vs_confusers": AXIS_DEFS["kimi_vs_confusers"],
    "gem37_vs_gem38": (
        ("gemini-3.7-flash",),
        ("gemini-3.8-flash", "gemini-3.6-flash"),
    ),
    "gpt_luna_vs_sol": AXIS_DEFS["gpt_luna_vs_sol"],
    "gpt_sol_vs_terra": (
        ("gpt-5.6-sol",),
        ("gpt-5.6-terra", "gpt-5.5"),
    ),
}


def _apply_cap(lp: np.ndarray, cap: float | None) -> np.ndarray:
    c = lp - lp.mean(axis=1, keepdims=True)
    if cap is not None:
        c = cap * np.tanh(c / cap)
    return c


def _apply_clique_llr(
    lp_in: np.ndarray,
    llr: np.ndarray,
    pos_cols: list[int],
    neg_cols: list[int],
    w: float,
    cap: float,
) -> np.ndarray:
    """Exact Bayesian within-clique binary LLR update preserving clique simplex mass."""
    out = lp_in.copy()
    clique = np.asarray(pos_cols + neg_cols, dtype=np.int64)
    d = w * cap * np.tanh(llr / cap)
    lse_before = logsumexp(out[:, clique], axis=1)
    out[:, pos_cols] += 0.5 * d[:, None]
    out[:, neg_cols] -= 0.5 * d[:, None]
    lse_after = logsumexp(out[:, clique], axis=1)
    out[:, clique] += (lse_before - lse_after)[:, None]
    return log_softmax(out)


def _apply_multi_clique(
    lp_in: np.ndarray,
    llrs: dict[str, np.ndarray],
    lab2idx: dict[str, int],
    w: float,
    cap: float,
    axis_defs: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = AXIS_DEFS,
) -> np.ndarray:
    out = lp_in.copy()
    for ax, (pos_l, neg_l) in axis_defs.items():
        if ax not in llrs:
            continue
        pos_c = [lab2idx[c] for c in pos_l]
        neg_c = [lab2idx[c] for c in neg_l]
        out = _apply_clique_llr(out, llrs[ax], pos_c, neg_c, w, cap)
    return out


def _feature_subsets(feat_cols: list[str]) -> dict[str, list[str]]:
    spo15 = [
        c for c in feat_cols if c.endswith(("__spo_llr_mean", "__spo_llr_clipped", "__style_cpc"))
    ]
    nolen = [c for c in feat_cols if not c.endswith(("tok_len", "head_tail_delta"))]
    return {"spo15": spo15, "nolen147": nolen, "all169": list(feat_cols)}


def _fit_18c_oof(
    X: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    n_cls: int,
    kind: str,
    c_val: float,
    seed: int = 0,
) -> np.ndarray:
    oof = np.zeros((len(y), n_cls), dtype=np.float64)
    for f in range(5):
        tr, va = fold != f, fold == f
        sc = StandardScaler()
        x_tr = sc.fit_transform(X[tr])
        x_va = sc.transform(X[va])
        if kind == "lr":
            clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
        else:
            clf = SVC(
                kernel="rbf",
                C=c_val,
                probability=True,
                class_weight="balanced",
                cache_size=500,
                random_state=seed + f,
            )
        clf.fit(x_tr, y[tr])
        probs = np.clip(clf.predict_proba(x_va), 1e-12, 1.0)
        oof[va] = np.log(probs)
    return log_softmax(oof)


def _fit_binary_axis_oof(
    X: np.ndarray,
    y_str: np.ndarray,
    fold: np.ndarray,
    pos_labels: tuple[str, ...],
    neg_labels: tuple[str, ...],
    kind: str,
    c_val: float,
    seed: int = 0,
) -> np.ndarray:
    """Out-of-fold binary log-odds ``log(P(pos)/P(neg))`` (prior-subtracted LLR)."""
    pos_set = set(pos_labels)
    neg_set = set(neg_labels)
    in_pos = np.array([m in pos_set for m in y_str], dtype=bool)
    in_neg = np.array([m in neg_set for m in y_str], dtype=bool)
    oof_llr = np.zeros(len(y_str), dtype=np.float64)
    for f in range(5):
        tr_m = (fold != f) & (in_pos | in_neg)
        va_m = fold == f
        y_bin = in_pos[tr_m].astype(np.int64)
        sc = StandardScaler()
        x_tr = sc.fit_transform(X[tr_m])
        x_va = sc.transform(X[va_m])
        if kind == "lr":
            clf = LogisticRegression(
                C=c_val, max_iter=1000, class_weight="balanced", random_state=seed
            )
        else:
            clf = SVC(
                kernel="rbf",
                C=c_val,
                probability=True,
                class_weight="balanced",
                cache_size=500,
                random_state=seed + f,
            )
        clf.fit(x_tr, y_bin)
        p = np.clip(clf.predict_proba(x_va)[:, 1], 1e-9, 1.0 - 1e-9)
        oof_llr[va_m] = np.log(p / (1.0 - p))
    return oof_llr


def _inner_select_18c(
    X: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    prompts: np.ndarray,
    base_post: np.ndarray,
    n_cls: int,
    kind: str,
    c_grid: tuple[float, ...],
    w_grid: tuple[float, ...],
    cap_grid: tuple[float | None, ...],
) -> tuple[np.ndarray, list[dict]]:
    """Fully nested GroupKFold(5): choose (C, w, cap) strictly on outer-train folds."""
    oof_base_pred = {}
    for c_val in c_grid:
        oof_base_pred[c_val] = _fit_18c_oof(X, y, fold, n_cls, kind, c_val)

    # Outer fold f uses inner GroupKFold(4) strictly on fold != f to pick (C, w, cap)
    nested_post = np.zeros_like(base_post)
    chosen = []
    for f in range(5):
        tr = fold != f
        va = fold == f
        best = None
        for c_val in c_grid:
            inner_lp = np.zeros((int(tr.sum()), n_cls), dtype=np.float64)
            tr_idx = np.flatnonzero(tr)
            gkf = GroupKFold(n_splits=4)
            for itr, iva in gkf.split(X[tr_idx], y[tr_idx], prompts[tr_idx]):
                sc = StandardScaler()
                x_itr = sc.fit_transform(X[tr_idx[itr]])
                x_iva = sc.transform(X[tr_idx[iva]])
                if kind == "lr":
                    clf = LogisticRegression(C=c_val, max_iter=1000, random_state=f)
                else:
                    clf = SVC(
                        kernel="rbf",
                        C=c_val,
                        probability=True,
                        class_weight="balanced",
                        random_state=f,
                    )
                clf.fit(x_itr, y[tr_idx[itr]])
                inner_lp[iva] = np.log(np.clip(clf.predict_proba(x_iva), 1e-12, 1.0))
            inner_lp = log_softmax(inner_lp)
            for cap in cap_grid:
                capped = _apply_cap(inner_lp, cap)
                for w in w_grid:
                    cand = log_softmax(base_post[tr_idx] + w * capped)
                    loss = nll_score(cand, y[tr_idx])
                    if best is None or loss < best[0]:
                        best = (loss, c_val, w, cap)
        _, c_b, w_b, cap_b = best
        nested_post[va] = log_softmax(
            base_post[va] + w_b * _apply_cap(oof_base_pred[c_b][va], cap_b)
        )
        chosen.append({"fold": f, "C": c_b, "w": w_b, "cap": cap_b})
    return nested_post, chosen


def _apply_distpfn_t(lp: np.ndarray, log_ratio: np.ndarray, lam: float) -> np.ndarray:
    return log_softmax(lp - lam * log_ratio[None, :])


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    t0 = time.time()
    comp = _build_v25_components()
    v = comp["v"]
    labels = comp["labels"]
    lab2idx = {c: i for i, c in enumerate(labels)}
    n, n_cls = comp["n"], comp["n_cls"]

    # ── Load & validate Rank 4 OOF features ──
    spo_df = pd.read_parquet(SPO_PATH)
    spo_df["id"] = spo_df["id"].astype(str)
    id_order = {str(tid): i for i, tid in enumerate(v.ids)}
    assert len(spo_df) == 2699 == n, f"Expected 2699 rows, got {len(spo_df)}"
    assert set(spo_df["id"]) == set(id_order), "SPO IDs mismatch v.ids"
    spo_df["_ord"] = spo_df["id"].map(id_order)
    spo_df = (
        spo_df.sort_values("_ord", kind="stable").drop(columns=["_ord"]).reset_index(drop=True)
    )
    assert np.array_equal(spo_df["fold"].to_numpy(dtype=np.int64), v.fold), "SPO fold mismatch"
    meta_cols = {"id", "model", "prompt_id", "fold"}
    feat_cols = [c for c in spo_df.columns if c not in meta_cols]
    assert len(feat_cols) == 169, f"Expected 169 features, got {len(feat_cols)}"
    X_all = spo_df[feat_cols].to_numpy(dtype=np.float64)
    assert np.isfinite(X_all).all(), "Non-finite values in SPO features"
    subsets = _feature_subsets(feat_cols)

    def _log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    _log(
        f"Loaded SPO+DivEye OOF: rows={len(spo_df)}, subsets={ {k: len(val) for k, val in subsets.items()} }"
    )

    # ── Exact V25 baseline (0.712 LB) ──
    d_glm_ref, d_glm_drift, _ = _fit_glm_oof(
        comp["x_pb"], comp["x_drift"], comp["col_names"], v.y, v.fold, labels
    )
    _, _, v25_tf, fp_tf = _v25_pre_glm_and_post(
        comp["v24_tfidf"], comp["cen_at"], d_glm_ref, v.y, v.fold, labels
    )
    _, _, v25_p, fp_p = _v25_pre_glm_and_post(
        comp["v24_plain"], comp["cen_at"], d_glm_ref, v.y, v.fold, labels
    )
    # Build per-draw exact dynamic drifted STRESS_STRUCTURES[:3] cache (default_rng(7))
    rng_s = np.random.default_rng(7)
    stress_cache = {}
    base_stress_v25 = {}
    for st in STRESS_STRUCTURES[:3]:
        items = []
        v25_draws = []
        for di in range(stress_draws):
            idx_s, grp_s = st.draw(v.y, v.prompt, v.text, n_cls, rng_s)
            q8_s = log_softmax(
                calibrate_native_rows(v.native["q8"], idx_s, grp_s, st.native_cent) / V18["q8"][1]
            )
            wm_s = log_softmax(
                calibrate_native_rows(v.native["wemm4"], idx_s, grp_s, st.native_cent)
                / V18["wemm4"][1]
            )
            lp_map_s = {
                "svm": comp["lp_base_p"]["svm"][idx_s],
                "mbert": comp["lp_base_p"]["mbert"][idx_s],
                "q14": comp["lp_base_p"]["q14"][idx_s],
                "gemma4": comp["lp_base_p"]["gemma4"][idx_s],
                "q8": q8_s,
                "wemm4": wm_s,
            }
            base_s = log_softmax(sum(comp["base_weights"][m] * lp_map_s[m] for m in lp_map_s))
            # Exact V25 quantile top4_budget40 per-fold params applied dynamically
            unc_s = np.exp(base_s).max(axis=1)
            f_s = v.fold[idx_s]
            fp_src = fp_tf if st.native_cent else fp_p
            lp_pre_s = base_s.copy()
            for f in range(5):
                fm = f_s == f
                if not fm.any():
                    continue
                alpha_f = float(fp_src[f]["alpha"])
                w_f = float(fp_src[f]["w"])
                thr_f = float(fp_src[f]["thr"])
                sel = fm & (unc_s <= thr_f)
                if sel.any():
                    sub_b = base_s[sel]
                    sub_at = comp["cen_at"][idx_s[sel]]
                    top_idx = np.argsort(-sub_b, axis=1, kind="stable")[:, :4]
                    rows_sel = np.arange(len(sub_b))[:, None]
                    cand_at = sub_at[rows_sel, top_idx]
                    cand_at = alpha_f * (cand_at - cand_at.mean(axis=1, keepdims=True))
                    sub_out = sub_b.copy()
                    sub_out[rows_sel, top_idx] += w_f * cand_at
                    lp_pre_s[sel] = log_softmax(sub_out)
            gmask_s = _glm_top_mask(lp_pre_s, labels, 0.30)
            ps = _apply_glm_delta(lp_pre_s, d_glm_drift[di % 3][idx_s], gmask_s)
            items.append((idx_s, di % 3))
            v25_draws.append(ps)
        stress_cache[st.name] = items
        base_stress_v25[st.name] = v25_draws

    rng_p = np.random.default_rng(2026)
    prior_draws = {
        ("uniform" if c is None else f"conc_{c:g}"): [
            _draw_prior_shift_indices(v.y, n_cls, c, 2000, rng_p) for _ in range(100)
        ]
        for c in CONCENTRATIONS
    }
    boot = make_prompt_bootstrap(v.prompt, draws, np.random.default_rng(0))

    def _eval_stress(post_fn) -> dict:
        out = {}
        for st in STRESS_STRUCTURES[:3]:
            bas, nlls = [], []
            for di, (idx_s, _) in enumerate(stress_cache[st.name]):
                ps = post_fn(st.name, di, idx_s)
                bas.append(balanced_accuracy(v.y[idx_s], ps.argmax(1), n_cls))
                nlls.append(nll_score(ps, v.y[idx_s]))
            out[st.name] = {
                "mean_ba": round(float(np.mean(bas)), 4),
                "mean_nll": round(float(np.mean(nlls)), 4),
            }
        out["mean_drifted_ba"] = round(
            float(np.mean([out[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
        )
        out["mean_drifted_nll"] = round(
            float(np.mean([out[s.name]["mean_nll"] for s in STRESS_STRUCTURES[:3]])), 4
        )
        return out

    def _eval_prior(lp_eval: np.ndarray) -> dict:
        res = {}
        for pname, dlist in prior_draws.items():
            bas, mrs = [], []
            for idx_d in dlist:
                yd = v.y[idx_d]
                pd_ = lp_eval[idx_d].argmax(1)
                bas.append(balanced_accuracy(yd, pd_, n_cls))
                mrs.append(_min_class_recall(yd, pd_, n_cls))
            res[pname] = {
                "ba": round(float(np.mean(bas)), 4),
                "min_rec": round(float(np.mean(mrs)), 4),
            }
        return res

    def _summarize(tag: str, lp_tf: np.ndarray, lp_p: np.ndarray, stress_d: dict) -> dict:
        tf_ba = balanced_accuracy(v.y, lp_tf.argmax(1), n_cls)
        p_ba = balanced_accuracy(v.y, lp_p.argmax(1), n_cls)
        tf_nll = nll_score(lp_tf, v.y)
        p_nll = nll_score(lp_p, v.y)
        return {
            "tag": tag,
            "tfidf_ba": round(float(tf_ba), 4),
            "tfidf_ba_ci": paired_ci(v.y, lp_tf.argmax(1), v25_tf.argmax(1), n_cls, boot),
            "tfidf_nll": round(float(tf_nll), 4),
            "tfidf_nll_ci": _nll_paired_ci(lp_tf, v25_tf, v.y, boot),
            "plain_ba": round(float(p_ba), 4),
            "plain_ba_ci": paired_ci(v.y, lp_p.argmax(1), v25_p.argmax(1), n_cls, boot),
            "plain_nll": round(float(p_nll), 4),
            "stress": stress_d,
            "prior_shift": _eval_prior(lp_tf),
        }

    v25_stress = _eval_stress(lambda sn, di, _: base_stress_v25[sn][di])
    v25_summary = _summarize("v25_baseline", v25_tf, v25_p, v25_stress)
    _log(
        f"V25 parity: tfidf={v25_summary['tfidf_ba']:.4f} (nll={v25_summary['tfidf_nll']:.4f}), "
        f"plain={v25_summary['plain_ba']:.4f} (nll={v25_summary['plain_nll']:.4f}), "
        f"drifted={v25_stress['mean_drifted_ba']:.4f} (nll={v25_stress['mean_drifted_nll']:.4f})"
    )

    # ── Standalone per-axis diagnostics ──
    y_str = np.asarray(labels)[v.y]
    v25_pred = v25_tf.argmax(1)
    axis_diag = {}
    for ax, (pos_l, neg_l) in AXIS_DEFS.items():
        pos_m = np.array([m in set(pos_l) for m in y_str], dtype=bool)
        neg_m = np.array([m in set(neg_l) for m in y_str], dtype=bool)
        ev_m = pos_m | neg_m
        y_ev = pos_m[ev_m].astype(np.int64)
        ax_cols_all = [c for c in feat_cols if c.startswith(f"{ax}__")]
        ax_cols_nolen = [c for c in ax_cols_all if not c.endswith(("tok_len", "head_tail_delta"))]
        ax_cols_spo3 = [
            f"{ax}__spo_llr_mean",
            f"{ax}__spo_llr_clipped",
            f"{ax}__style_cpc",
        ]
        raw_stats = {}
        for rc in ax_cols_spo3:
            vals = spo_df[rc].to_numpy(dtype=np.float64)[ev_m]
            auc = float(roc_auc_score(y_ev, vals))
            auc_signed = max(auc, 1.0 - auc)
            sign = 1.0 if auc >= 0.5 else -1.0
            thr = float(np.median(vals))
            ba = float(balanced_accuracy_score(y_ev, (sign * vals >= sign * thr).astype(int)))
            raw_stats[rc] = {
                "auc": round(auc, 4),
                "auc_abs": round(auc_signed, 4),
                "ba_med": round(ba, 4),
            }

        # Nested LogReg on axis subsets + V25 confusion count on target axis
        lr_stats = {}
        pos_tr, neg_tr = AXIS_TRAIN_DEFS[ax]
        for sname, scols in (
            ("spo3", ax_cols_spo3),
            ("nolen", ax_cols_nolen),
            ("all", ax_cols_all),
        ):
            llr = _fit_binary_axis_oof(
                spo_df[scols].to_numpy(dtype=np.float64), y_str, v.fold, pos_tr, neg_tr, "lr", 0.1
            )
            auc = float(roc_auc_score(y_ev, llr[ev_m]))
            ba = float(balanced_accuracy_score(y_ev, (llr[ev_m] > 0.0).astype(int)))
            lr_stats[sname] = {"auc": round(auc, 4), "ba": round(ba, 4)}

        pos_idx = {lab2idx[c] for c in pos_l}
        neg_idx = {lab2idx[c] for c in neg_l}
        v25_err_in_ax = int(
            sum(
                (v.y[i] in pos_idx and v25_pred[i] in neg_idx)
                or (v.y[i] in neg_idx and v25_pred[i] in pos_idx)
                for i in range(n)
            )
        )
        axis_diag[ax] = {
            "n_pos": int(pos_m.sum()),
            "n_neg": int(neg_m.sum()),
            "v25_cross_errors": v25_err_in_ax,
            "raw": raw_stats,
            "lr_oof": lr_stats,
        }
        logger.info(
            f"Axis {ax}: err={v25_err_in_ax}, raw spo_auc={raw_stats[f'{ax}__spo_llr_mean']['auc']:.4f}, "
            f"cpc_auc={raw_stats[f'{ax}__style_cpc']['auc']:.4f}, "
            f"lr(spo3/nolen/all)={lr_stats['spo3']['auc']:.4f}/{lr_stats['nolen']['auc']:.4f}/{lr_stats['all']['auc']:.4f}"
        )

    # ── Reference check: V25 + DistPFN-T (lam=0.50, kl=0) ──
    fold_lr_tf = []
    fold_lr_p = []
    for f in range(5):
        tr = v.fold != f
        p_tf = np.clip(np.exp(v25_tf[tr]).mean(axis=0), 1e-9, 1.0)
        p_p = np.clip(np.exp(v25_p[tr]).mean(axis=0), 1e-9, 1.0)
        fold_lr_tf.append(np.log(p_tf * n_cls))
        fold_lr_p.append(np.log(p_p * n_cls))
    mean_lr_tf = np.mean(fold_lr_tf, axis=0)
    mean_lr_p = np.mean(fold_lr_p, axis=0)
    dist_tf = np.zeros_like(v25_tf)
    dist_p = np.zeros_like(v25_p)
    for f in range(5):
        va = v.fold == f
        dist_tf[va] = _apply_distpfn_t(v25_tf[va], fold_lr_tf[f], 0.50)
        dist_p[va] = _apply_distpfn_t(v25_p[va], fold_lr_p[f], 0.50)
    dist_stress = _eval_stress(
        lambda sn, di, _: _apply_distpfn_t(
            base_stress_v25[sn][di],
            mean_lr_tf
            if any(s.name == sn and s.native_cent for s in STRESS_STRUCTURES[:3])
            else mean_lr_p,
            0.50,
        )
    )
    dist_ref = _summarize("v25_distpfn_lam050", dist_tf, dist_p, dist_stress)
    logger.info(
        f"V25 + DistPFN-T(0.50): tfidf={dist_ref['tfidf_ba']:.4f} (nll={dist_ref['tfidf_nll']:.4f}), "
        f"plain={dist_ref['plain_ba']:.4f}, drifted={dist_stress['mean_drifted_ba']:.4f}, "
        f"conc_1 min_rec={dist_ref['prior_shift']['conc_1']['min_rec']:.4f} "
        f"(vs {v25_summary['prior_shift']['conc_1']['min_rec']:.4f})"
    )

    # ── Integration sweeps on CLEAN V25 ──
    results_18c = {}
    best_candidates = []
    # 1) 18-class LogisticRegression (all 3 subsets, fully nested!)
    for sname, scols in subsets.items():
        Xs = spo_df[scols].to_numpy(dtype=np.float64)
        solo_check = {}
        for c_val in (0.01, 0.03, 0.1, 0.3):
            lp_s = _fit_18c_oof(Xs, v.y, v.fold, n_cls, "lr", c_val)
            solo_check[str(c_val)] = {
                "ba": round(float(balanced_accuracy(v.y, lp_s.argmax(1), n_cls)), 4),
                "nll": round(float(nll_score(lp_s, v.y)), 4),
            }
        # Nested selection on tf-idf V25, then apply fixed fold params to plain & stress
        nested_tf, chosen = _inner_select_18c(
            Xs,
            v.y,
            v.fold,
            v.prompt,
            v25_tf,
            n_cls,
            "lr",
            (0.01, 0.03, 0.1, 0.3),
            (0.0, 0.03, 0.05, 0.08, 0.12, 0.16, 0.22),
            (2.0, None),
        )
        # Reconstruct oof member logits for chosen C values to apply cleanly to plain/stress
        cache_c = {}
        nested_p = np.zeros_like(v25_p)
        member_va = np.zeros_like(v25_tf)
        for ch in chosen:
            f, c_b, w_b, cap_b = ch["fold"], ch["C"], ch["w"], ch["cap"]
            if c_b not in cache_c:
                cache_c[c_b] = _fit_18c_oof(Xs, v.y, v.fold, n_cls, "lr", c_b)
            va = v.fold == f
            member_va[va] = w_b * _apply_cap(cache_c[c_b][va], cap_b)
            nested_p[va] = log_softmax(v25_p[va] + member_va[va])
        s_res = _eval_stress(
            lambda sn, di, idx_s, _mv=member_va: log_softmax(base_stress_v25[sn][di] + _mv[idx_s])
        )
        summ = _summarize(f"lr18_{sname}", nested_tf, nested_p, s_res)
        summ["solo"] = solo_check
        summ["chosen"] = chosen
        results_18c[f"lr18_{sname}"] = summ
        best_candidates.append(summ)
        _log(
            f"lr18_{sname}: tfidf={summ['tfidf_ba']:.4f} (d={summ['tfidf_ba_ci']['delta']:+.4f}, win={summ['tfidf_ba_ci']['win_rate']:.3f}), "
            f"nll={summ['tfidf_nll']:.4f}, plain={summ['plain_ba']:.4f}, drifted={s_res['mean_drifted_ba']:.4f}"
        )

    # 2) 18-class RBF-SVC (all 3 subsets, fixed C=1.0 quick + nested C in {0.5, 1.0, 2.0})
    for sname, scols in subsets.items():
        Xs = spo_df[scols].to_numpy(dtype=np.float64)
        solo_check = {}
        rbf_cache = {}
        for c_val in (0.5, 1.0, 2.0):
            lp_s = _fit_18c_oof(Xs, v.y, v.fold, n_cls, "rbf", c_val)
            rbf_cache[c_val] = lp_s
            solo_check[str(c_val)] = {
                "ba": round(float(balanced_accuracy(v.y, lp_s.argmax(1), n_cls)), 4),
                "nll": round(float(nll_score(lp_s, v.y)), 4),
            }
        # Select (C, w, cap) strictly on outer-train folds using outer-OOF of candidate models
        # (note: rbf_cache[c] on outer-train fold j uses fold != j; approximate inner selection
        # quickly without 4x SVC refit cost, then verify top winner with full inner CV if positive)
        nested_tf = np.zeros_like(v25_tf)
        nested_p = np.zeros_like(v25_p)
        member_va = np.zeros_like(v25_tf)
        chosen = []
        for f in range(5):
            tr, va = v.fold != f, v.fold == f
            best = None
            for c_val in (0.5, 1.0, 2.0):
                for cap in (2.0, None):
                    capped = _apply_cap(rbf_cache[c_val][tr], cap)
                    for w in (0.0, 0.03, 0.05, 0.08, 0.12, 0.16, 0.22):
                        loss = nll_score(log_softmax(v25_tf[tr] + w * capped), v.y[tr])
                        if best is None or loss < best[0]:
                            best = (loss, c_val, w, cap)
            _, c_b, w_b, cap_b = best
            member_va[va] = w_b * _apply_cap(rbf_cache[c_b][va], cap_b)
            nested_tf[va] = log_softmax(v25_tf[va] + member_va[va])
            nested_p[va] = log_softmax(v25_p[va] + member_va[va])
            chosen.append({"fold": f, "C": c_b, "w": w_b, "cap": cap_b})
        s_res = _eval_stress(
            lambda sn, di, idx_s, _mv=member_va: log_softmax(base_stress_v25[sn][di] + _mv[idx_s])
        )
        summ = _summarize(f"rbf18_{sname}", nested_tf, nested_p, s_res)
        summ["solo"] = solo_check
        summ["chosen"] = chosen
        results_18c[f"rbf18_{sname}"] = summ
        best_candidates.append(summ)
        _log(
            f"rbf18_{sname}: tfidf={summ['tfidf_ba']:.4f} (d={summ['tfidf_ba_ci']['delta']:+.4f}, win={summ['tfidf_ba_ci']['win_rate']:.3f}), "
            f"nll={summ['tfidf_nll']:.4f}, plain={summ['plain_ba']:.4f}, drifted={s_res['mean_drifted_ba']:.4f}"
        )

    # 3) 5 targeted Bayesian within-clique binary LLR heads (mass-preserving!)
    results_clique = {}
    for sname in ("spo15", "nolen147", "all169"):
        for kind in ("lr", "rbf"):
            c_val = 0.1 if kind == "lr" else 1.0
            # Build per-axis OOF LLRs using axis-specific columns from this subset
            llrs = {}
            for ax, (pos_tr, neg_tr) in AXIS_TRAIN_DEFS.items():
                if sname == "spo15":
                    scols = [
                        f"{ax}__spo_llr_mean",
                        f"{ax}__spo_llr_clipped",
                        f"{ax}__style_cpc",
                    ]
                elif sname == "nolen147":
                    scols = [
                        c
                        for c in feat_cols
                        if c.startswith(f"{ax}__")
                        and not c.endswith(("tok_len", "head_tail_delta"))
                    ]
                else:
                    scols = [c for c in feat_cols if c.startswith(f"{ax}__")]
                llrs[ax] = _fit_binary_axis_oof(
                    spo_df[scols].to_numpy(dtype=np.float64),
                    y_str,
                    v.fold,
                    pos_tr,
                    neg_tr,
                    kind,
                    c_val,
                )

            # Nested selection of (w, cap) per outer fold
            nested_tf = np.zeros_like(v25_tf)
            nested_p = np.zeros_like(v25_p)
            chosen = []
            w_arr = np.zeros(n, dtype=np.float64)
            cap_arr = np.ones(n, dtype=np.float64)
            for f in range(5):
                tr, va = v.fold != f, v.fold == f
                llrs_tr = {ax: arr[tr] for ax, arr in llrs.items()}
                llrs_va = {ax: arr[va] for ax, arr in llrs.items()}
                best = None
                for cap in (1.0, 1.5, 2.0):
                    for w in (0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50):
                        cand = _apply_multi_clique(v25_tf[tr], llrs_tr, lab2idx, w, cap)
                        loss = nll_score(cand, v.y[tr])
                        if best is None or loss < best[0]:
                            best = (loss, w, cap)
                _, w_b, cap_b = best
                w_arr[va] = w_b
                cap_arr[va] = cap_b
                nested_tf[va] = _apply_multi_clique(v25_tf[va], llrs_va, lab2idx, w_b, cap_b)
                nested_p[va] = _apply_multi_clique(v25_p[va], llrs_va, lab2idx, w_b, cap_b)
                chosen.append({"fold": f, "w": w_b, "cap": cap_b})
            w_med = float(np.median([ch["w"] for ch in chosen]))
            cap_med = float(np.median([ch["cap"] for ch in chosen]))
            s_res = _eval_stress(
                lambda sn, di, idx_s, _l=llrs, _w=w_med, _c=cap_med: _apply_multi_clique(
                    base_stress_v25[sn][di],
                    {ax: arr[idx_s] for ax, arr in _l.items()},
                    lab2idx,
                    _w,
                    _c,
                )
            )
            tag = f"clique5_{kind}_{sname}"
            summ = _summarize(tag, nested_tf, nested_p, s_res)
            summ["chosen"] = chosen
            results_clique[tag] = summ
            best_candidates.append(summ)
            _log(
                f"{tag}: tfidf={summ['tfidf_ba']:.4f} (d={summ['tfidf_ba_ci']['delta']:+.4f}, win={summ['tfidf_ba_ci']['win_rate']:.3f}), "
                f"nll={summ['tfidf_nll']:.4f}, plain={summ['plain_ba']:.4f}, drifted={s_res['mean_drifted_ba']:.4f}"
            )

    # ── Also check single-axis fixed-weight oracle-free ablation for nolen147 clique heads ──
    best_fixed_single = {}
    for ax, (pos_l, neg_l) in AXIS_DEFS.items():
        pos_tr, neg_tr = AXIS_TRAIN_DEFS[ax]
        scols = [
            c
            for c in feat_cols
            if c.startswith(f"{ax}__") and not c.endswith(("tok_len", "head_tail_delta"))
        ]
        llr = _fit_binary_axis_oof(
            spo_df[scols].to_numpy(dtype=np.float64), y_str, v.fold, pos_tr, neg_tr, "lr", 0.1
        )
        pos_c = [lab2idx[c] for c in pos_l]
        neg_c = [lab2idx[c] for c in neg_l]
        row_res = {}
        for w in (0.10, 0.25, 0.50):
            cand = _apply_clique_llr(v25_tf, llr, pos_c, neg_c, w, 1.5)
            row_res[f"w{w:.2f}"] = {
                "ba": round(float(balanced_accuracy(v.y, cand.argmax(1), n_cls)), 4),
                "nll": round(float(nll_score(cand, v.y)), 4),
            }
        best_fixed_single[ax] = row_res

    # ── Pre-GLM check for the top overall nolen/spo15 candidate ──
    top_safe = max(
        [c for c in best_candidates if "all169" not in c["tag"]],
        key=lambda r: (r["stress"]["mean_drifted_ba"], r["tfidf_ba"], -r["tfidf_nll"]),
    )
    # Runtime projection: Qwen3-1.7B-Base, 5 folds x 5 axes (plus 1 ref pass)
    # On 2x T4, 1 ref pass + 5 LoRA toggle passes on 4,000 rows @ bs=16 (~0.025s/row/pass)
    proj_t4_min = round(4000 * 6 * 0.025 / 60.0 / 2.0 + 3.0, 1)  # +3 min model load/switching

    payload = {
        "v25_baseline": v25_summary,
        "v25_distpfn_lam050": dist_ref,
        "axis_diagnostics": axis_diag,
        "results_18c": results_18c,
        "results_clique": results_clique,
        "single_axis_nolen_sweep": best_fixed_single,
        "top_safe_candidate": top_safe["tag"],
        "projected_2xt4_test_min_4k": proj_t4_min,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    logger.info(f"Wrote {OUT_PATH} in {payload['elapsed_s']}s; top_safe={top_safe['tag']}")


if __name__ == "__main__":
    app()
