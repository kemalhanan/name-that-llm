"""Tier A4 benchmark: cross-tokenizer BPE fertility + morphosyntactic SVM features on V25.

Tests augmenting ``StyleFeatures`` (29 style cols) with 4-tokenizer BPE fertility ratios
(Qwen3, Gemma-4, ModernBERT, Llama-3.2) and closed-class discourse/formatting features
on the exact ``v20_clean_hash`` clean Open Pool + ``GroupKFold(5)`` zero-leakage SVM,
measured both standalone and plugged into V25 + drifted ``STRESS_STRUCTURES``.

    uv run python -m name_that_llm.modeling.tier_a4_fertility_svm
"""

from concurrent.futures import ThreadPoolExecutor
import json
import re
import time

from loguru import logger
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from tokenizers import Tokenizer
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from name_that_llm.features import StyleFeatures
from name_that_llm.modeling.ambiguity_audit import GEMMA4_RUN, V18_GLM_W3
from name_that_llm.modeling.calibrated_blend import (
    apply_drift,
    calibrate_native_rows,
    fit_temperature,
    load_pb115_matrix,
    make_prompt_bootstrap,
    nll_score,
    paired_ci,
)
from name_that_llm.modeling.honest_readers import V18, V18Parts
from name_that_llm.modeling.phase_a_eval import _fold_tfidf, _hash_sample_pool
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.step3_blend import load_run
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.modeling.tier_a_v25_eval import (
    _fit_glm_oof,
    _nll_paired_ci,
    _stress_eval_pre,
    _v25_pre_glm_and_post,
)
from name_that_llm.native_member import prompt_groups

app = typer.Typer()

TOKENIZER_NAMES = ("qwen3", "gemma4", "modernbert", "llama32")
DISCOURSE_WORDS = (
    "however",
    "moreover",
    "furthermore",
    "indeed",
    "notably",
    "specifically",
    "ultimately",
    "essentially",
    "additionally",
    "meanwhile",
    "therefore",
    "consequently",
    "nonetheless",
    "nevertheless",
    "overall",
    "typically",
    "importantly",
    "interestingly",
    "although",
    "because",
)
_RE_CONTRACT = re.compile(r"\b\w+'\w+\b")
_RE_BULLET = re.compile(r"(?m)^\s*[-*•]\s+")
_RE_NUMBERED = re.compile(r"(?m)^\s*\d+[.)]\s+")
_RE_BOLD = re.compile(r"\*\*[^*]+\*\*")
_RE_HEADING = re.compile(r"(?m)^\s*#{1,4}\s+")
_RE_HYPHEN_W = re.compile(r"\b[a-zA-Z]+-[a-zA-Z]+\b")
_RE_UPPER_W = re.compile(r"\b[A-Z]{2,}\b")
_RE_DISCOURSE = {w: re.compile(rf"\b{w}\b", re.IGNORECASE) for w in DISCOURSE_WORDS}


def morpho_fertility_features(texts: list[str]) -> tuple[np.ndarray, list[str]]:
    """Compute 4-tokenizer fertility + discourse/formatting ratios for ``texts``."""
    tok_root = EXTERNAL_DATA_DIR / "tokenizers"
    n = len(texts)
    chars = np.array([max(1, len(t)) for t in texts], dtype=np.float64)
    words = np.array([max(1, len(t.split())) for t in texts], dtype=np.float64)

    cols: list[np.ndarray] = []
    names: list[str] = []
    tok_lens: dict[str, np.ndarray] = {}

    for tname in TOKENIZER_NAMES:
        tok_path = tok_root / tname / "tokenizer.json"
        tok = Tokenizer.from_file(str(tok_path))
        lens = np.empty(n, dtype=np.float64)
        uniq_ratio = np.empty(n, dtype=np.float64)
        for s in range(0, n, 2048):
            encs = tok.encode_batch(texts[s : s + 2048], add_special_tokens=False)
            for j, enc in enumerate(encs):
                ids = enc.ids
                k = max(1, len(ids))
                lens[s + j] = float(k)
                uniq_ratio[s + j] = len(set(ids)) / k
        tok_lens[tname] = lens
        cols.extend([lens / words, lens / chars, uniq_ratio])
        names.extend([f"{tname}_tpw", f"{tname}_tpc", f"{tname}_uniq"])

    for a, b in (
        ("qwen3", "gemma4"),
        ("qwen3", "llama32"),
        ("gemma4", "llama32"),
        ("modernbert", "qwen3"),
    ):
        cols.append(tok_lens[a] / np.clip(tok_lens[b], 1.0, None))
        names.append(f"ratio_{a}_{b}")

    # Morphosyntactic & formatting rates per 100 words
    for w, rx in _RE_DISCOURSE.items():
        cnt = np.array([len(rx.findall(t)) for t in texts], dtype=np.float64) / words * 100.0
        cols.append(cnt)
        names.append(f"disc_{w}")

    for fname, rx in (
        ("contraction_rate", _RE_CONTRACT),
        ("bullet_line_rate", _RE_BULLET),
        ("numbered_line_rate", _RE_NUMBERED),
        ("markdown_bold_rate", _RE_BOLD),
        ("heading_rate", _RE_HEADING),
        ("hyphen_word_rate", _RE_HYPHEN_W),
        ("upper_word_rate", _RE_UPPER_W),
    ):
        cnt = np.array([len(rx.findall(t)) for t in texts], dtype=np.float64) / words * 100.0
        cols.append(cnt)
        names.append(fname)

    nl = np.array([t.count("\n") for t in texts], dtype=np.float64) / words * 100.0
    cols.append(nl)
    names.append("newline_rate")

    mat = np.column_stack(cols).astype(np.float64)
    assert np.isfinite(mat).all(), "Non-finite morpho_fertility_features"
    return mat, names


def _train_oof_svm(
    C_char: sp.csr_matrix,
    C_word: sp.csr_matrix,
    S_mat: np.ndarray,
    fold_splits: list,
    y_train: np.ndarray,
    y_pool: np.ndarray,
    pool_rows_idx: np.ndarray,
    labels: list[str],
    style_weight: float = 0.2,
) -> tuple[np.ndarray, float]:
    n_train = len(y_train)
    oof_scores = np.zeros((n_train, len(labels)), dtype=np.float64)
    for fi, (tr_idx, va_idx) in enumerate(fold_splits):
        t_f = time.time()
        fit_rows = np.concatenate([tr_idx, pool_rows_idx])
        X_tr_c, X_va_c = _fold_tfidf(C_char, fit_rows, va_idx, max_features=300_000)
        X_tr_w, X_va_w = _fold_tfidf(C_word, fit_rows, va_idx, max_features=None)
        scaler = StandardScaler().fit(S_mat[fit_rows])
        S_tr = (scaler.transform(S_mat[fit_rows]) * style_weight).astype(np.float32)
        S_va = (scaler.transform(S_mat[va_idx]) * style_weight).astype(np.float32)
        X_tr = sp.hstack([X_tr_c, X_tr_w, sp.csr_matrix(S_tr)], format="csr")
        X_va = sp.hstack([X_va_c, X_va_w, sp.csr_matrix(S_va)], format="csr")

        y_all = np.concatenate([y_train[tr_idx], y_pool])
        sw = compute_sample_weight("balanced", y_all)

        def _fit_cls(lbl: str, _Xtr=X_tr, _Xva=X_va, _y=y_all, _sw=sw) -> np.ndarray:
            clf = LinearSVC(C=0.5, max_iter=200, random_state=0)
            clf.fit(_Xtr, (_y == lbl).astype(np.int32), sample_weight=_sw)
            return clf.decision_function(_Xva)

        with ThreadPoolExecutor(max_workers=3) as ex:
            cols = list(ex.map(_fit_cls, labels))
        oof_scores[va_idx] = np.column_stack(cols)
        logger.info(f"  fold {fi} done in {time.time() - t_f:.1f}s")

    y_idx = np.array([labels.index(m) for m in y_train], dtype=np.int64)
    ba = balanced_accuracy(y_idx, oof_scores.argmax(axis=1), len(labels))
    return oof_scores, ba


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    t0 = time.time()
    v = V18Parts()
    labels = v.labels
    n_cls = len(labels)
    rows_all = np.arange(len(v.y))
    boot = make_prompt_bootstrap(v.prompt, draws)
    tfidf_groups = prompt_groups(v.text)
    words = np.array([len(t.split()) for t in v.text], dtype=np.float64)
    short60 = words < 60
    cl_glm_mask = np.array([c.startswith(("claude-", "glm-")) for c in labels])[v.y]
    gpt_kimi_mask = np.array([c.startswith(("gpt-", "kimi-")) for c in labels])[v.y]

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
    pool = pool[pool["model"].isin(labels)].reset_index(drop=True)
    clean_mask = (
        (~pool["flag_kb_proxy_after_ruling"].fillna(False).to_numpy(bool))
        & (~pool["flag_near_train_prompt"].fillna(False).to_numpy(bool))
        & (~pool["flag_train_prompt_regen"].fillna(False).to_numpy(bool))
        & (pool["max_cos_train"].fillna(0.0).to_numpy(np.float64) > 0.0)
    )
    sample = _hash_sample_pool(
        pool.loc[clean_mask].reset_index(drop=True), seed=0, n_per_label=2000
    )

    train_df = pd.read_csv(RAW_DATA_DIR / "train.csv", dtype={"id": str, "text": str})
    assert list(train_df["id"].astype(str)) == list(v.ids), "ID alignment mismatch with V18Parts"
    fold_splits = list(
        GroupKFold(n_splits=5).split(train_df["text"], train_df["model"], train_df["prompt_id"])
    )
    all_texts_list = pd.concat([train_df["text"], sample["text"]], ignore_index=True).tolist()
    n_train = len(train_df)
    pool_rows_idx = np.arange(n_train, len(all_texts_list))
    y_train = train_df["model"].to_numpy()
    y_pool = sample["model"].to_numpy()

    logger.info(f"Pre-tokenizing {len(all_texts_list)} texts + 4-tokenizer fertility features...")
    C_char = CountVectorizer(
        analyzer="char_wb", ngram_range=(1, 5), lowercase=False, min_df=2, dtype=np.int32
    ).fit_transform(all_texts_list)
    C_word = CountVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        lowercase=True,
        token_pattern=r"(?u)\b\w[\w']*\b",
        min_df=2,
        dtype=np.int32,
    ).fit_transform(all_texts_list)
    S_base = StyleFeatures().transform(all_texts_list)
    S_extra, extra_names = morpho_fertility_features(all_texts_list)
    S_plus = np.hstack([S_base, S_extra])

    # Build shared non-SVM V25 components
    q8_p = log_softmax(
        calibrate_native_rows(v.native["q8"], rows_all, rows_all, False) / V18["q8"][1]
    )
    wm_p = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows_all, rows_all, False) / V18["wemm4"][1]
    )
    q8_tf = log_softmax(
        calibrate_native_rows(v.native["q8"], rows_all, tfidf_groups, True) / V18["q8"][1]
    )
    wm_tf = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows_all, tfidf_groups, True) / V18["wemm4"][1]
    )
    gemma_cal = log_softmax(load_run(v, GEMMA4_RUN) / 1.7678)
    at_path = (
        INTERIM_DATA_DIR / "atlas_4b_5fold_out" / "atlas_4b_5fold" / "oof_atlas_scores.parquet"
    )
    oof_at = pd.read_parquet(at_path).set_index("id").loc[v.ids]
    raw_at = oof_at[[f"clipped_ll__{c}" for c in labels]].to_numpy(dtype=np.float64)
    cen_at = raw_at - raw_at.mean(axis=1, keepdims=True)

    x_pb, col_names = load_pb115_matrix(EXTERNAL_DATA_DIR / "pb115", v.ids)
    drift115 = pd.read_csv(REPORTS_DIR / "glm_drift_columns_115.csv")
    x_drift = [
        apply_drift(x_pb, col_names, drift115, np.random.default_rng(42 + i)) for i in range(3)
    ]
    d_glm, d_drift, _ = _fit_glm_oof(
        x_pb,
        x_drift,
        col_names,
        v.y,
        v.fold,
        labels,
        mode="hybrid_rbf_svc",
        llr_cap=2.0,
        w3=V18_GLM_W3,
    )

    non_svm_p = (
        (V18["q14"][0] - 0.16375) * v.lp["q14"]
        + 0.16375 * gemma_cal
        + V18["mbert"][0] * v.lp["mbert"]
        + V18["q8"][0] * q8_p
        + V18["wemm4"][0] * wm_p
    )
    non_svm_tf = (
        (V18["q14"][0] - 0.16375) * v.lp["q14"]
        + 0.16375 * gemma_cal
        + V18["mbert"][0] * v.lp["mbert"]
        + V18["q8"][0] * q8_tf
        + V18["wemm4"][0] * wm_tf
    )

    configs = [
        ("baseline_clean_style29", S_base, 0.2),
        ("fertility_morpho_sw02", S_plus, 0.2),
        ("fertility_morpho_sw03", S_plus, 0.3),
    ]
    results = {}
    ref_tf = ref_p = None

    for name, s_mat, sw in configs:
        logger.info(
            f"Training 5-fold zero-leakage SVM: {name} (cols={s_mat.shape[1]}, sw={sw})..."
        )
        scores, solo_ba = _train_oof_svm(
            C_char, C_word, s_mat, fold_splits, y_train, y_pool, pool_rows_idx, labels, sw
        )
        # Nested temperature fit for standalone calibration check + fixed V18["svm"][1]=3.45 check
        lp_svm_fixed = log_softmax(scores / V18["svm"][1])
        lp_svm_nested = np.zeros_like(scores)
        ts = []
        for f in range(5):
            tr, va = v.fold != f, v.fold == f
            alpha = fit_temperature(scores[tr], v.y[tr], lo=0.05, hi=10.0)
            ts.append(1.0 / alpha)
            lp_svm_nested[va] = log_softmax(scores[va] * alpha)

        base_p = log_softmax(non_svm_p + V18["svm"][0] * lp_svm_fixed)
        base_tf = log_softmax(non_svm_tf + V18["svm"][0] * lp_svm_fixed)
        lp_pre_p, _, v25_p, _ = _v25_pre_glm_and_post(base_p, cen_at, d_glm, v.y, v.fold, labels)
        lp_pre_tf, _, v25_tf, _ = _v25_pre_glm_and_post(
            base_tf, cen_at, d_glm, v.y, v.fold, labels
        )
        stress = _stress_eval_pre(
            lp_pre_p, lp_pre_tf, d_drift, v, tfidf_groups, stress_draws, seed_offset=400
        )
        if ref_tf is None:
            ref_tf, ref_p = v25_tf, v25_p

        pred_tf, pred_p = v25_tf.argmax(1), v25_p.argmax(1)
        results[name] = {
            "n_style_cols": int(s_mat.shape[1]),
            "solo_svm_ba": round(solo_ba, 4),
            "solo_svm_nll_fixed": round(nll_score(lp_svm_fixed, v.y), 4),
            "solo_svm_nll_nested": round(nll_score(lp_svm_nested, v.y), 4),
            "mean_nested_T": round(float(np.mean(ts)), 4),
            "v25_tfidf_ba": round(balanced_accuracy(v.y, pred_tf, n_cls), 4),
            "v25_tfidf_ba_ci": paired_ci(v.y, pred_tf, ref_tf.argmax(1), n_cls, boot),
            "v25_tfidf_nll": round(nll_score(v25_tf, v.y), 4),
            "v25_tfidf_nll_ci": _nll_paired_ci(v25_tf, ref_tf, v.y, boot),
            "v25_plain_ba": round(balanced_accuracy(v.y, pred_p, n_cls), 4),
            "v25_plain_ba_ci": paired_ci(v.y, pred_p, ref_p.argmax(1), n_cls, boot),
            "v25_plain_nll": round(nll_score(v25_p, v.y), 4),
            "short60_ba": round(balanced_accuracy(v.y[short60], pred_tf[short60], n_cls), 4),
            "claude_glm_acc": round(float((pred_tf[cl_glm_mask] == v.y[cl_glm_mask]).mean()), 4),
            "gpt_kimi_acc": round(float((pred_tf[gpt_kimi_mask] == v.y[gpt_kimi_mask]).mean()), 4),
            "stress": stress,
        }
        logger.info(
            f"[{name}] solo_ba={solo_ba:.4f} | tfidf_ba={results[name]['v25_tfidf_ba']:.4f} "
            f"| plain_ba={results[name]['v25_plain_ba']:.4f} | drifted={stress['mean_drifted_ba']:.4f}"
        )

    out = {
        "n_extra_cols": len(extra_names),
        "extra_cols": extra_names,
        "results": results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = REPORTS_DIR / "tier_a4_fertility_svm.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    logger.info(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    app()
