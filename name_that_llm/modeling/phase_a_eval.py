"""Phase A quantitative evaluation: 115-col GLM drift, OOD short texts, and Open Pool hardening.

Builds ``reports/glm_drift_columns_115.csv`` (combining ``reports/glm_drift_columns.csv``
with empirical ``features_61`` cross-run gaps from ``v23_commit_out`` vs ``pb115``), then
evaluates GLM head candidates and hardened SVM Open Pool sampling on ``GroupKFold(5)`` and
3 full-115-column drifted ``STRESS_STRUCTURES``.

Writes aggregate metrics only (zero passage text) to ``reports/phase_a_eval.json``.

    uv run python -m name_that_llm.modeling.phase_a_eval
"""

from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import time

from loguru import logger
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from name_that_llm.features import StyleFeatures
from name_that_llm.glm_member import GLM_LEN_TOK_COL, fit_glm_head, glm_log_delta, glm_mass
from name_that_llm.modeling.ambiguity_audit import (
    V18_GLM_W3,
    V18_GLM_W18,
    _apply_glm_delta,
    _confusion_counts,
    _glm_top_mask,
)
from name_that_llm.modeling.calibrated_blend import (
    DRIFT_CSV,
    STRESS_STRUCTURES,
    apply_drift,
    calibrate_native_rows,
    load_pb115_matrix,
    make_prompt_bootstrap,
    nested_cv_base_calibration,
    nll_score,
    paired_ci,
)
from name_that_llm.modeling.honest_readers import V18, V18Parts
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.step3_blend import V18_MEMBERS
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.modeling.two_stage import family_of
from name_that_llm.native_member import prompt_groups

app = typer.Typer()


def build_drift_columns_115() -> pd.DataFrame:
    """Combine 54-col drift CSV with empirical 61-col paired token-feature drift."""
    drift54 = pd.read_csv(DRIFT_CSV)
    train_df = pd.read_csv(RAW_DATA_DIR / "train.csv", dtype={"id": str, "text": str})
    pb_paired = pd.read_parquet(EXTERNAL_DATA_DIR / "pb115" / "paired_token_features.parquet")
    if "id" in pb_paired.columns:
        pb_paired = pb_paired.set_index("id")
    pb_paired.index = pb_paired.index.astype(str)

    tf_path = Path(__file__).resolve().parent.parent / "glm_ll" / "token_features.py"
    spec = importlib.util.spec_from_file_location("glm_ll_token_features", tf_path)
    tf_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tf_mod)

    v23_dir = INTERIM_DATA_DIR / "v23_commit_out" / "glm_ll"
    paired_chk = tf_mod.extract_paired_score_features(
        v23_dir / "flash_scores.npz", v23_dir / "glm53_scores.npz"
    )
    rows = []
    chk_ids = [f"train:{i}" for i in range(8)]
    ref_ids = [str(train_df["id"].iloc[i]) for i in range(8)]
    a = paired_chk.loc[chk_ids].to_numpy(dtype=np.float64)
    b = pb_paired.loc[ref_ids].to_numpy(dtype=np.float64)
    gap = a - b
    for j, col in enumerate(paired_chk.columns):
        g = gap[:, j]
        sd = float(pb_paired[col].std(ddof=1))
        rms = float(np.sqrt(np.mean(g**2)))
        rows.append(
            {
                "col": col,
                "max_gap": float(np.max(np.abs(g))),
                "rms_gap": rms,
                "mean_gap": float(np.mean(g)),
                "feat_sd": sd,
                "rms/sd": rms / max(sd, 1e-12),
            }
        )
    out = pd.concat([drift54, pd.DataFrame(rows)], ignore_index=True)
    assert len(out) == 115, len(out)
    out_path = REPORTS_DIR / "glm_drift_columns_115.csv"
    out.to_csv(out_path, index=False)
    logger.info(f"Wrote {out_path} ({len(out)} cols)")
    return out


def _oof_heads_and_deltas(
    x: np.ndarray,
    col_names: list[str],
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    mode: str,
    llr_cap: float | None,
    x_evals: list[np.ndarray],
) -> tuple[list[dict], list[np.ndarray]]:
    str_y = np.asarray(labels)[y]
    heads: list[dict] = [None] * 5  # type: ignore[list-item]
    deltas = [np.zeros((len(y), len(labels)), dtype=np.float64) for _ in x_evals]
    for f in range(5):
        fit, held = fold != f, fold == f
        head = fit_glm_head(
            x[fit],
            str_y[fit],
            labels,
            mode=mode,
            C=1.0,
            C18=0.02,
            col_names=col_names,
        )
        heads[f] = head
        for out, x_te in zip(deltas, x_evals):
            out[held] = glm_log_delta(
                head, x_te[held], weight=V18_GLM_W3, w18=V18_GLM_W18, llr_cap=llr_cap
            )
    return heads, deltas


def _adaptive_apply(
    base_lp: np.ndarray,
    delta_full: np.ndarray,
    heads: list[dict],
    x_clean: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    llr_cap: float | None,
) -> np.ndarray:
    """Adaptive gate: mass >= 0.01 clamped to [25%, 40%], with w18=0 past top 30%."""
    n = len(base_lp)
    mass = glm_mass(base_lp, labels)
    order = np.argsort(-mass, kind="stable")
    n_lo = round(0.25 * n)
    n_30 = round(0.30 * n)
    n_hi = round(0.40 * n)
    n_mass = int((mass >= 0.01).sum())
    n_sel = int(np.clip(n_mass, n_lo, n_hi))

    sel30 = np.zeros(n, dtype=bool)
    sel30[order[: min(n_sel, n_30)]] = True
    z = base_lp.copy()
    z[sel30] = log_softmax(z[sel30] + delta_full[sel30])

    if n_sel > n_30:
        tail_idx = order[n_30:n_sel]
        delta_3only = np.zeros_like(delta_full)
        for f in range(5):
            mf = fold[tail_idx] == f
            if mf.any():
                rows_f = tail_idx[mf]
                delta_3only[rows_f] = glm_log_delta(
                    heads[f], x_clean[rows_f], weight=V18_GLM_W3, w18=0.0, llr_cap=llr_cap
                )
        tail_mask = np.zeros(n, dtype=bool)
        tail_mask[tail_idx] = True
        z[tail_mask] = log_softmax(z[tail_mask] + delta_3only[tail_mask])
    return log_softmax(z)


def _eval_ood_short(
    v: V18Parts,
    base_lp: np.ndarray,
    heads: list[dict],
    x_clean: np.ndarray,
    col_names: list[str],
    llr_cap: float | None,
    short60: np.ndarray,
) -> dict:
    tok_idx = col_names.index(GLM_LEN_TOK_COL)
    g53_tok_idx = col_names.index("glm53:n_tok")
    g0 = v.labels.index("glm-5.3")
    g1 = v.labels.index("glm-5.3-flash")
    glm_mask = (v.y == g0) | (v.y == g1)
    sel = _glm_top_mask(base_lp, v.labels, 0.30)

    res = {}
    for nt in ("in_dist", 30, 25, 20, 15, 10):
        x_ood = x_clean.copy()
        if nt != "in_dist":
            x_ood[short60, tok_idx] = float(nt)
            x_ood[short60, g53_tok_idx] = float(nt)
        delta = np.zeros_like(base_lp)
        for f in range(5):
            held = v.fold == f
            delta[held] = glm_log_delta(
                heads[f], x_ood[held], weight=V18_GLM_W3, w18=V18_GLM_W18, llr_cap=llr_cap
            )
        lp = _apply_glm_delta(base_lp, delta, sel)
        pred = lp.argmax(axis=1)
        ba60 = balanced_accuracy(v.y[short60], pred[short60], len(v.labels))
        glm_rec = float(np.mean(pred[short60 & glm_mask] == v.y[short60 & glm_mask]))
        res[str(nt)] = {"short60_ba": round(ba60, 4), "short60_glm_rec": round(glm_rec, 4)}
    return res


def _hash_sample_pool(df: pd.DataFrame, seed: int, n_per_label: int) -> pd.DataFrame:
    """Hash-keyed Efraimidis-Spirakis draw invariant to unrelated row adds/drops."""
    parts = []
    for label, d in df.groupby("model", sort=True):
        keys = (d["id"].astype(str) if "id" in d.columns else d["text"].astype(str)).to_numpy()
        mw = d["match_weight"].clip(lower=1e-6).to_numpy(dtype=np.float64)
        u = np.empty(len(keys), dtype=np.float64)
        for i, kv in enumerate(keys):
            digest = hashlib.blake2b(
                f"{seed}:{label}:{kv}".encode("utf-8", "surrogatepass"), digest_size=8
            ).digest()
            u[i] = (int.from_bytes(digest, "little") + 0.5) / 18446744073709551616.0
        scores = u ** (1.0 / mw)
        take = min(n_per_label, len(d))
        parts.append(d.iloc[np.argsort(-scores, kind="stable")[:take]])
    return pd.concat(parts, ignore_index=True)


def _index_sample_pool(df: pd.DataFrame, seed: int, n_per_label: int) -> pd.DataFrame:
    parts = []
    for _, d in df.groupby("model"):
        rng = np.random.default_rng([seed, len(parts)])
        keys = rng.random(len(d)) ** (1.0 / d["match_weight"].clip(lower=1e-6).to_numpy())
        parts.append(d.iloc[np.argsort(-keys)[: min(n_per_label, len(d))]])
    return pd.concat(parts, ignore_index=True)


def _fold_tfidf(
    C_mat: sp.csr_matrix,
    fit_rows: np.ndarray,
    va_idx: np.ndarray,
    max_features: int | None = None,
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Slice pre-tokenized counts to fit_rows only (zero val leakage) and apply TfidfTransformer."""
    C_fit = C_mat[fit_rows]
    C_va = C_mat[va_idx]
    df_fit = np.asarray(C_fit.getnnz(axis=0)).ravel()
    mask = df_fit >= 2
    if max_features is not None and int(mask.sum()) > max_features:
        tfs = np.asarray(C_fit.sum(axis=0)).ravel()
        mask_inds = (-tfs[mask]).argsort()[:max_features]
        new_mask = np.zeros(len(df_fit), dtype=bool)
        new_mask[np.where(mask)[0][mask_inds]] = True
        mask = new_mask
    keep = np.flatnonzero(mask)
    tfidf = TfidfTransformer(sublinear_tf=True)
    X_tr = tfidf.fit_transform(C_fit[:, keep]).astype(np.float32)
    X_va = tfidf.transform(C_va[:, keep]).astype(np.float32)
    return X_tr, X_va


def _eval_svm_pool_hardening(
    v: V18Parts, tfidf_groups: np.ndarray, x_pb: np.ndarray, col_names: list[str]
) -> dict:
    """Measure 5-fold OOF SVM BA and V18 blend BA/NLL under v20_raw, v20_drop, v20_clean."""
    p20_path = EXTERNAL_DATA_DIR / "open_pool_v20_dl" / "ntl_open_pool.parquet"
    pool = pd.read_parquet(
        p20_path,
        columns=[
            "id",
            "text",
            "model",
            "match_weight",
            "max_cos_train",
            "flag_kb_proxy_after_ruling",
            "flag_near_train_prompt",
            "flag_train_prompt_regen",
        ],
    )
    pool = pool[pool["model"].isin(v.labels)].reset_index(drop=True)

    masks = {
        "v20_raw": np.ones(len(pool), dtype=bool),
        "v20_drop_after_ruling": ~pool["flag_kb_proxy_after_ruling"].fillna(False).to_numpy(bool),
        "v20_clean_hash": (
            (~pool["flag_kb_proxy_after_ruling"].fillna(False).to_numpy(bool))
            & (~pool["flag_near_train_prompt"].fillna(False).to_numpy(bool))
            & (~pool["flag_train_prompt_regen"].fillna(False).to_numpy(bool))
            & (pool["max_cos_train"].fillna(0.0).to_numpy(np.float64) > 0.0)
        ),
    }

    rows = np.arange(len(v.y))
    q8_plain = log_softmax(calibrate_native_rows(v.native["q8"], rows, rows, False) / V18["q8"][1])
    wemm_plain = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows, rows, False) / V18["wemm4"][1]
    )
    q8_tf = log_softmax(
        calibrate_native_rows(v.native["q8"], rows, tfidf_groups, True) / V18["q8"][1]
    )
    wemm_tf = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows, tfidf_groups, True) / V18["wemm4"][1]
    )
    other_plain = (
        V18["q14"][0] * v.lp["q14"]
        + V18["mbert"][0] * v.lp["mbert"]
        + V18["q8"][0] * q8_plain
        + V18["wemm4"][0] * wemm_plain
    )
    other_tf = (
        V18["q14"][0] * v.lp["q14"]
        + V18["mbert"][0] * v.lp["mbert"]
        + V18["q8"][0] * q8_tf
        + V18["wemm4"][0] * wemm_tf
    )
    _, v18_deltas = _oof_heads_and_deltas(
        x_pb, col_names, v.y, v.fold, v.labels, "hybrid_rbf_svc", None, [x_pb]
    )
    glm_delta = v18_deltas[0]

    train_df = pd.read_csv(RAW_DATA_DIR / "train.csv", dtype={"id": str, "text": str})
    n_train = len(train_df)
    gkf = GroupKFold(n_splits=5)
    fold_splits = list(gkf.split(train_df["text"], train_df["model"], train_df["prompt_id"]))
    v18_svm_pred = v.lp["svm"].argmax(axis=1)
    y_train = train_df["model"].to_numpy()

    results = {}
    for name, mask in masks.items():
        sub = pool.loc[mask].reset_index(drop=True)
        if name == "v20_clean_hash":
            sample = _hash_sample_pool(sub, seed=0, n_per_label=2000)
        else:
            sample = _index_sample_pool(sub, seed=0, n_per_label=2000)

        t_pre = time.time()
        all_texts = pd.concat([train_df["text"], sample["text"]], ignore_index=True)
        C_char = CountVectorizer(
            analyzer="char_wb", ngram_range=(1, 5), lowercase=False, min_df=2, dtype=np.int64
        ).fit_transform(all_texts)
        C_word = CountVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            lowercase=True,
            token_pattern=r"(?u)\b\w[\w']*\b",
            min_df=2,
            dtype=np.int64,
        ).fit_transform(all_texts)
        S_all = StyleFeatures().transform(all_texts)
        pool_rows_idx = np.arange(n_train, len(all_texts))
        y_pool = sample["model"].to_numpy()
        logger.info(
            f"[svm/{name}] pre-tokenized {len(all_texts)} texts "
            f"(char={C_char.shape[1]}, word={C_word.shape[1]}) in {time.time() - t_pre:.1f}s"
        )

        oof_scores = np.zeros((n_train, len(v.labels)), dtype=np.float64)
        for k, (tr_idx, va_idx) in enumerate(fold_splits):
            t_f = time.time()
            fit_rows = np.concatenate([tr_idx, pool_rows_idx])
            X_tr_c, X_va_c = _fold_tfidf(C_char, fit_rows, va_idx, max_features=300_000)
            X_tr_w, X_va_w = _fold_tfidf(C_word, fit_rows, va_idx, max_features=None)
            scaler = StandardScaler().fit(S_all[fit_rows])
            S_tr = (scaler.transform(S_all[fit_rows]) * 0.2).astype(np.float64)
            S_va = (scaler.transform(S_all[va_idx]) * 0.2).astype(np.float64)
            X_tr = sp.hstack([X_tr_c, X_tr_w, sp.csr_matrix(S_tr)], format="csr")
            X_va = sp.hstack([X_va_c, X_va_w, sp.csr_matrix(S_va)], format="csr")

            y_all = np.concatenate([y_train[tr_idx], y_pool])
            sw = compute_sample_weight("balanced", y_all)

            def _fit_cls(lbl: str, _Xtr=X_tr, _Xva=X_va, _y=y_all, _sw=sw) -> np.ndarray:
                clf = LinearSVC(C=0.5, max_iter=200, random_state=0)
                clf.fit(_Xtr, (_y == lbl).astype(np.int32), sample_weight=_sw)
                return clf.decision_function(_Xva)

            with ThreadPoolExecutor(max_workers=6) as ex:
                cols = list(ex.map(_fit_cls, v.labels))
            dec = np.column_stack(cols)
            oof_scores[va_idx] = dec
            fold_ba = balanced_accuracy(v.y[va_idx], dec.argmax(axis=1), len(v.labels))
            logger.info(f"[svm/{name}] fold {k + 1}/5 ba={fold_ba:.4f} ({time.time() - t_f:.1f}s)")

        del C_char, C_word, S_all, all_texts, sample
        gc.collect()

        svm_lp = log_softmax(oof_scores * V18["svm"][1])
        svm_pred = svm_lp.argmax(axis=1)
        svm_ba = balanced_accuracy(v.y, svm_pred, len(v.labels))

        base_p = log_softmax(other_plain + V18["svm"][0] * svm_lp)
        post_p = _apply_glm_delta(base_p, glm_delta, _glm_top_mask(base_p, v.labels, 0.30))
        base_t = log_softmax(other_tf + V18["svm"][0] * svm_lp)
        post_t = _apply_glm_delta(base_t, glm_delta, _glm_top_mask(base_t, v.labels, 0.30))

        results[name] = {
            "eligible_pool_rows": int(mask.sum()),
            "sampled_rows": 36000,
            "svc_max_iter": 200,
            "svm_oof_ba": round(svm_ba, 4),
            "svm_same_top_vs_v12": round(float((svm_pred == v18_svm_pred).mean()), 4),
            "v18_plain_post_ba": round(balanced_accuracy(v.y, post_p.argmax(1), len(v.labels)), 4),
            "v18_plain_post_nll": round(nll_score(post_p, v.y), 4),
            "v18_tfidf_post_ba": round(balanced_accuracy(v.y, post_t.argmax(1), len(v.labels)), 4),
            "v18_tfidf_post_nll": round(nll_score(post_t, v.y), 4),
        }
        logger.info(f"[svm/{name}] {results[name]}")
    return results


@app.command()
def main(
    draws: int = 2000,
    stress_draws: int = 200,
    skip_svm: bool = False,
):
    drift115 = build_drift_columns_115()
    v = V18Parts()
    rows = np.arange(len(v.y))
    words = np.array([len(t.split()) for t in v.text])
    short60 = words < 60
    long200 = words > 200
    boot = make_prompt_bootstrap(v.prompt, draws)
    tfidf_groups = prompt_groups(v.text)
    x, col_names = load_pb115_matrix(EXTERNAL_DATA_DIR / "pb115", v.ids)

    rng = np.random.default_rng(42)
    x_evals = [x] + [apply_drift(x, col_names, drift115, rng) for _ in range(3)]

    q8_plain = log_softmax(calibrate_native_rows(v.native["q8"], rows, rows, False) / V18["q8"][1])
    wemm_plain = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows, rows, False) / V18["wemm4"][1]
    )
    base_fixed_plain = log_softmax(
        sum(V18[m][0] * v.lp[m] for m in v.lp)
        + V18["q8"][0] * q8_plain
        + V18["wemm4"][0] * wemm_plain
    )

    raw_plain = dict(v.lp)
    raw_plain["q8"] = calibrate_native_rows(v.native["q8"], rows, rows, False)
    raw_plain["wemm4"] = calibrate_native_rows(v.native["wemm4"], rows, rows, False)
    refit_plain = nested_cv_base_calibration(raw_plain, V18_MEMBERS, v.y, v.fold)

    raw_tfidf = dict(v.lp)
    raw_tfidf["q8"] = calibrate_native_rows(v.native["q8"], rows, tfidf_groups, True)
    raw_tfidf["wemm4"] = calibrate_native_rows(v.native["wemm4"], rows, tfidf_groups, True)
    refit_tfidf = nested_cv_base_calibration(raw_tfidf, V18_MEMBERS, v.y, v.fold)

    bases = {
        "v18_fixed_plain": {"oof_lp": base_fixed_plain, "raw": None, "is_refit": False},
        "v18_refit_plain": {
            "oof_lp": refit_plain["oof_lp"],
            "raw": raw_plain,
            "weights": refit_plain["mean_w_eff"],
            "temps": {m: float(refit_plain["mean_temps"][m]) for m in V18_MEMBERS},
            "is_refit": True,
        },
        "v18_refit_tfidf": {
            "oof_lp": refit_tfidf["oof_lp"],
            "raw": raw_tfidf,
            "weights": refit_tfidf["mean_w_eff"],
            "temps": {m: float(refit_tfidf["mean_temps"][m]) for m in V18_MEMBERS},
            "is_refit": True,
        },
    }

    candidates = [
        ("v18_base", "hybrid_rbf_svc", None, False),
        ("v23_len", "hybrid_rbf_svc_len", None, False),
        ("base_tanh20", "hybrid_rbf_svc", 2.0, False),
        ("winsor_125_035", "hybrid_winsor_rbf_svc", None, False),
        ("winsor_tanh20", "hybrid_winsor_rbf_svc", 2.0, False),
        ("adaptive_gate_25_40", "hybrid_winsor_rbf_svc", 2.0, True),
    ]

    head_cache = {}
    for cname, mode, llr_cap, _adapt in candidates:
        key = (mode, llr_cap)
        if key not in head_cache:
            head_cache[key] = _oof_heads_and_deltas(
                x, col_names, v.y, v.fold, v.labels, mode, llr_cap, x_evals
            )

    glm_eval = {}
    g0 = v.labels.index("glm-5.3")
    g1 = v.labels.index("glm-5.3-flash")
    fab = v.labels.index("claude-fable-5")
    fam_of_idx = family_of(v.labels)

    for bname, binfo in bases.items():
        base_lp = binfo["oof_lp"]
        sel30 = _glm_top_mask(base_lp, v.labels, 0.30)
        b_res = {}

        # Compute baseline reference predictions & drifted testlike baselines
        _, d_v18 = head_cache[("hybrid_rbf_svc", None)]
        ref_post = _apply_glm_delta(base_lp, d_v18[0], sel30)
        ref_pred = ref_post.argmax(1)

        rng_s = np.random.default_rng(7)
        stress_draws_meta = {}
        ref_stress = {}
        for s in STRESS_STRUCTURES[:3]:
            st_items = []
            r_ba, r_nll = [], []
            for di in range(stress_draws):
                idx_s, grp_s = s.draw(v.y, v.prompt, v.text, len(v.labels), rng_s)
                if not binfo["is_refit"]:
                    q8_s = log_softmax(
                        calibrate_native_rows(v.native["q8"], idx_s, grp_s, s.native_cent)
                        / V18["q8"][1]
                    )
                    wm_s = log_softmax(
                        calibrate_native_rows(v.native["wemm4"], idx_s, grp_s, s.native_cent)
                        / V18["wemm4"][1]
                    )
                    lp_b = log_softmax(
                        sum(V18[m][0] * v.lp[m][idx_s] for m in v.lp)
                        + V18["q8"][0] * q8_s
                        + V18["wemm4"][0] * wm_s
                    )
                else:
                    parts = {}
                    for m in v.lp:
                        parts[m] = log_softmax(binfo["raw"][m][idx_s] / binfo["temps"][m])
                    for m in ("q8", "wemm4"):
                        cr = calibrate_native_rows(v.native[m], idx_s, grp_s, s.native_cent)
                        parts[m] = log_softmax(cr / binfo["temps"][m])
                    lp_b = log_softmax(sum(binfo["weights"][m] * parts[m] for m in V18_MEMBERS))
                sel_s = _glm_top_mask(lp_b, v.labels, 0.30)
                d_s = d_v18[1 + (di % 3)][idx_s]
                post_s = _apply_glm_delta(lp_b, d_s, sel_s)
                r_ba.append(balanced_accuracy(v.y[idx_s], post_s.argmax(1), len(v.labels)))
                r_nll.append(nll_score(post_s, v.y[idx_s]))
                st_items.append((idx_s, lp_b, sel_s, di % 3))
            stress_draws_meta[s.name] = st_items
            ref_stress[s.name] = (np.asarray(r_ba), np.asarray(r_nll))

        for cname, mode, llr_cap, adapt in candidates:
            heads, deltas = head_cache[(mode, llr_cap)]
            if adapt:
                post = _adaptive_apply(base_lp, deltas[0], heads, x, v.fold, v.labels, llr_cap)
            else:
                post = _apply_glm_delta(base_lp, deltas[0], sel30)
            pred = post.argmax(1)
            row_r = np.arange(len(v.y))
            nll_vec = -post[row_r, v.y]
            ref_nll_vec = -ref_post[row_r, v.y]
            nll_diffs = np.array([float((nll_vec[i] - ref_nll_vec[i]).mean()) for i in boot])
            cm_res = _confusion_counts(v.y, pred, fam_of_idx, v.labels)
            ood_res = _eval_ood_short(v, base_lp, heads, x, col_names, llr_cap, short60)

            drifted = {}
            for s in STRESS_STRUCTURES[:3]:
                bas, nlls = [], []
                for idx_s, lp_b, sel_s, eval_i in stress_draws_meta[s.name]:
                    if adapt:
                        ps = _adaptive_apply(
                            lp_b,
                            deltas[1 + eval_i][idx_s],
                            heads,
                            x_evals[1 + eval_i][idx_s],
                            v.fold[idx_s],
                            v.labels,
                            llr_cap,
                        )
                    else:
                        ps = _apply_glm_delta(lp_b, deltas[1 + eval_i][idx_s], sel_s)
                    bas.append(balanced_accuracy(v.y[idx_s], ps.argmax(1), len(v.labels)))
                    nlls.append(nll_score(ps, v.y[idx_s]))
                r_ba, r_nll = ref_stress[s.name]
                dba_d = np.asarray(bas) - r_ba
                dnll_d = np.asarray(nlls) - r_nll
                dba_m = float(np.mean(dba_d))
                dba_se = float(np.std(dba_d, ddof=1) / np.sqrt(len(dba_d)))
                dnll_m = float(np.mean(dnll_d))
                dnll_se = float(np.std(dnll_d, ddof=1) / np.sqrt(len(dnll_d)))
                drifted[s.name] = {
                    "ba_delta": round(dba_m, 4),
                    "ba_se": round(dba_se, 4),
                    "nll_delta": round(dnll_m, 4),
                    "nll_se": round(dnll_se, 4),
                }

            b_res[cname] = {
                "oof_ba": round(balanced_accuracy(v.y, pred, len(v.labels)), 4),
                "oof_nll": round(nll_score(post, v.y), 4),
                "short60_ba": round(
                    balanced_accuracy(v.y[short60], pred[short60], len(v.labels)), 4
                ),
                "long200_ba": round(
                    balanced_accuracy(v.y[long200], pred[long200], len(v.labels)), 4
                ),
                "claude_glm": int(cm_res["claude_glm_total"]),
                "glm53_recall": round(float(np.mean(pred[v.y == g0] == g0)), 4),
                "flash_recall": round(float(np.mean(pred[v.y == g1] == g1)), 4),
                "fable5_recall": round(float(np.mean(pred[v.y == fab] == fab)), 4),
                "flips_vs_v18": {
                    "r_to_w": int(((ref_pred == v.y) & (pred != v.y)).sum()),
                    "w_to_r": int(((ref_pred != v.y) & (pred == v.y)).sum()),
                },
                "vs_v18_ci": {
                    "ba": paired_ci(v.y, pred, ref_pred, len(v.labels), boot),
                    "nll": [
                        round(float(np.mean(nll_diffs)), 4),
                        round(float(np.quantile(nll_diffs, 0.025)), 4),
                        round(float(np.quantile(nll_diffs, 0.975)), 4),
                    ],
                },
                "drifted_115col_testlike": drifted,
                "ood_short_n_tok": ood_res,
            }
            logger.info(
                f"[{bname}/{cname}] ba={b_res[cname]['oof_ba']} nll={b_res[cname]['oof_nll']} "
                f"ood15={ood_res['15']['short60_ba']}"
            )
        glm_eval[bname] = b_res

    svm_res = {} if skip_svm else _eval_svm_pool_hardening(v, tfidf_groups, x, col_names)
    out = {
        "note": "Aggregate metrics only (no passage text). GroupKFold(5) by prompt_id, full 115-col drift.",
        "drift115_top10_rms_sd": drift115.sort_values("rms/sd", ascending=False)
        .head(10)[["col", "rms/sd", "mean_gap", "rms_gap"]]
        .to_dict(orient="records"),
        "glm_candidates": glm_eval,
        "svm_pool_hardening": svm_res,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "phase_a_eval.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    logger.success(f"Wrote {out_path}")


if __name__ == "__main__":
    app()
