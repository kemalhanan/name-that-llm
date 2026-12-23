"""V27 ws09: transductive, non-group-dependent test-time adaptation on top of V25.

Everything here treats the held-out fold (or a resampled ~2,000-4,000-row batch of out-of-fold rows) as the
unlabeled test batch, and only uses statistics of that batch's own predictions, never labels or
prompt groups:

  1. ``em``: Saerens EM label-shift prior estimation on the batch, with BCTS recalibration fitted on
     the other folds first, applied as a BA-optimal decision ``argmax lp - gamma * log q_hat``.
  2. ``svm-prep`` / ``svm-st``: self-training of the TF-IDF SVM member only. It refits on
     fold-train + Open Pool + class-balanced, capped pseudo-labelled held-out passages (teacher =
     the V25 blend), and the blend is recomputed with the new SVM member.
  3. ``bias``: per-class additive bias offsets tuned for BA under Dirichlet prior shifts, with a
     nested (fit on the other folds) evaluation.

Every variant is judged with the full V27 gate against V25 (`references/2026-12-19-v27-agent-brief.md`).

    uv run python -m name_that_llm.modeling.v27_ws09_tta svm-prep      # ~1 h, CPU, writes data/interim/v27_ws09_tta
    uv run python -m name_that_llm.modeling.v27_ws09_tta svm-st        # self-training SVM refits
    uv run python -m name_that_llm.modeling.v27_ws09_tta evaluate      # writes reports/v27_ws09_tta.json
"""

import copy
import json
import time

import joblib
from loguru import logger
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import scipy.sparse as sp
from sklearn.svm import LinearSVC
import typer

from name_that_llm.config import INTERIM_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from name_that_llm.dataset import load_pool_sample
from name_that_llm.features import build_features
from name_that_llm.modeling.ambiguity_audit import (
    V18_GLM_W3,
    _apply_glm_delta,
    _glm_top_mask,
)
from name_that_llm.modeling.atlas_blend import apply_atlas_update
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
    _fit_glm_oof,
    _min_class_recall,
    _nll_paired_ci,
    _v25_pre_glm_and_post,
)

app = typer.Typer()
WORK = INTERIM_DATA_DIR / "v27_ws09_tta"
SVM_TEMP = 3.5298  # V18["svm"][1]
SVM_C, SVM_STYLE = 0.5, 0.2


def _load_train():
    train = pd.read_csv(RAW_DATA_DIR / "train.csv")
    return train


@app.command("svm-prep")
def svm_prep():
    """Vectorise train + pool once (vocabulary fitted on all text, unlabeled) and fit the 5 baseline folds."""
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train = _load_train()
    pool = load_pool_sample(2000)
    texts = pd.concat([train.text, pool.text], ignore_index=True)
    feats = build_features(SVM_STYLE)
    X = feats.fit_transform(texts).tocsr()
    sp.save_npz(WORK / "X.npz", X)
    logger.info(f"features {X.shape} in {time.time() - t0:.0f}s")
    svm_ref = joblib.load(INTERIM_DATA_DIR / "pool2000_w1_oof_scores.joblib")
    classes = np.asarray(svm_ref["classes"], dtype=object)
    y_tr = train.model.to_numpy(dtype=object)
    y_all = np.concatenate([y_tr, pool.model.to_numpy(dtype=object)])
    q14 = pd.read_parquet(INTERIM_DATA_DIR / "lora14b_full/oof_logits.parquet").set_index("id")
    fold = q14.loc[train.id.astype(str).to_numpy()].fold.to_numpy()
    n_tr = len(train)
    scores = np.zeros((n_tr, len(classes)))
    pool_idx = np.arange(n_tr, len(y_all))
    for f in range(5):
        fit = np.concatenate([np.flatnonzero(fold != f), pool_idx])
        m = LinearSVC(C=SVM_C, class_weight="balanced", max_iter=5000).fit(X[fit], y_all[fit])
        assert list(m.classes_) == list(classes)
        scores[fold == f] = m.decision_function(X[:n_tr][fold == f])
        logger.info(f"base fold {f} done {time.time() - t0:.0f}s")
    joblib.dump({"scores": scores, "classes": classes, "fold": fold}, WORK / "svm_base_oof.joblib")
    pred = classes[scores.argmax(1)]
    ba = np.mean([np.mean(pred[y_tr == c] == c) for c in classes])
    logger.info(f"refit baseline SVM BA {ba:.4f} (reference 0.4508)")


# --------------------------------------------------------------------------------------------
# core: V25 posts, stress draws, prior-shift draws
# --------------------------------------------------------------------------------------------
def _fp_mean(fp: list[dict]) -> dict:
    return {k: float(np.mean([d[k] for d in fp])) for k in ("alpha", "w", "thr")}


def _v25g_post(base_w, names, lp_map, cen, dglm, labels, fp, svm_lp=None):
    """V25 recomputed from member log-probs with the fold-mean ATLAS parameters."""
    m = dict(lp_map)
    if svm_lp is not None:
        m["svm"] = svm_lp
    base = log_softmax(sum(base_w[k] * m[k] for k in names))
    pre = apply_atlas_update(base, cen, fp["alpha"], fp["w"], 4, 0.40, fp["thr"])
    return _apply_glm_delta(pre, dglm, _glm_top_mask(pre, labels, 0.30))


class Core:
    """Everything the variants are judged on, built once."""

    def __init__(self, draws: int = 2000, stress_draws: int = 200):
        comp = _build_v25_components()
        self.comp = comp
        v = comp["v"]
        self.v, self.labels, self.n_cls = v, comp["labels"], comp["n_cls"]
        self.y, self.fold = v.y, v.fold
        self.words = comp["words"]
        self.names = list(comp["base_weights"].keys())
        self.boot = make_prompt_bootstrap(v.prompt, draws)
        d_glm, d_drift, d_s10 = _fit_glm_oof(
            comp["x_pb"],
            comp["x_drift"],
            comp["col_names"],
            v.y,
            v.fold,
            self.labels,
            mode="hybrid_rbf_svc",
            llr_cap=2.0,
            w3=V18_GLM_W3,
        )
        self.d_glm, self.d_drift, self.d_s10 = d_glm, d_drift, d_s10
        self.pre_tf, _, self.v25_tf, self.fp_tf = _v25_pre_glm_and_post(
            comp["v24_tfidf"], comp["cen_at"], d_glm, v.y, v.fold, self.labels
        )
        self.pre_p, _, self.v25_p, self.fp_p = _v25_pre_glm_and_post(
            comp["v24_plain"], comp["cen_at"], d_glm, v.y, v.fold, self.labels
        )
        self.fpm = {"tf": _fp_mean(self.fp_tf), "p": _fp_mean(self.fp_p)}
        for post in (self.pre_tf, self.pre_p):
            assert np.isfinite(post).all()
        self.ba_tf = balanced_accuracy(v.y, self.v25_tf.argmax(1), self.n_cls)
        self.ba_p = balanced_accuracy(v.y, self.v25_p.argmax(1), self.n_cls)
        logger.info(f"V25 parity: tfidf {self.ba_tf:.4f} plain {self.ba_p:.4f}")
        assert abs(self.ba_tf - 0.7572) <= 0.0005 and abs(self.ba_p - 0.7424) <= 0.0005
        # OOD <10-token clamp on the GLM features (batch of all rows)
        self.s10_tf = _apply_glm_delta(
            self.pre_tf, d_s10, _glm_top_mask(self.pre_tf, self.labels, 0.30)
        )
        self.s10_p = _apply_glm_delta(
            self.pre_p, d_s10, _glm_top_mask(self.pre_p, self.labels, 0.30)
        )
        # stress draws, with the per-draw native calibration (rng 7) and drifted GLM columns
        rng_s = np.random.default_rng(7)
        self.stress = {}
        for st in STRESS_STRUCTURES[:3]:
            items = []
            for di in range(stress_draws):
                idx_s, grp_s = st.draw(v.y, v.prompt, v.text, self.n_cls, rng_s)
                q8_s = log_softmax(
                    calibrate_native_rows(v.native["q8"], idx_s, grp_s, st.native_cent)
                    / V18["q8"][1]
                )
                wm_s = log_softmax(
                    calibrate_native_rows(v.native["wemm4"], idx_s, grp_s, st.native_cent)
                    / V18["wemm4"][1]
                )
                lp_map = {
                    "svm": comp["lp_base_p"]["svm"][idx_s],
                    "mbert": comp["lp_base_p"]["mbert"][idx_s],
                    "q14": comp["lp_base_p"]["q14"][idx_s],
                    "gemma4": comp["lp_base_p"]["gemma4"][idx_s],
                    "q8": q8_s,
                    "wemm4": wm_s,
                }
                items.append((idx_s, lp_map, di % 3, "tf" if st.native_cent else "p"))
            self.stress[st.name] = items
        rng_p = np.random.default_rng(2026)
        self.prior2k = {
            self._ck(c): [
                _draw_prior_shift_indices(v.y, self.n_cls, c, 2000, rng_p) for _ in range(100)
            ]
            for c in CONCENTRATIONS
        }
        self.prior4k = {
            self._ck(c): [
                _draw_prior_shift_indices(v.y, self.n_cls, c, 4000, rng_p) for _ in range(40)
            ]
            for c in CONCENTRATIONS
        }
        self.stress_post = self.build_stress_posts()
        WORK.mkdir(parents=True, exist_ok=True)
        np.savez(
            WORK / "v25_posts.npz",
            y=self.y,
            fold=self.fold,
            v25_tf=self.v25_tf,
            v25_p=self.v25_p,
        )

    def with_svm(self, svm_lp: np.ndarray) -> "Core":
        """A shallow copy whose posts are V25 (fold-mean ATLAS parameters) with another SVM member."""
        c = copy.copy(self)
        post = self.v25g_oof(svm_lp)
        c.v25_tf, c.v25_p = post["tf"], post["p"]
        comp = self.comp
        pre = {}
        for key, lpm in (("tf", comp["lp_base_tf"]), ("p", comp["lp_base_p"])):
            m = dict(lpm)
            m["svm"] = svm_lp
            base = log_softmax(sum(comp["base_weights"][n] * m[n] for n in self.names))
            fp = self.fpm[key]
            pre[key] = apply_atlas_update(
                base, comp["cen_at"], fp["alpha"], fp["w"], 4, 0.40, fp["thr"]
            )
        c.s10_tf = _apply_glm_delta(
            pre["tf"], self.d_s10, _glm_top_mask(pre["tf"], self.labels, 0.30)
        )
        c.s10_p = _apply_glm_delta(
            pre["p"], self.d_s10, _glm_top_mask(pre["p"], self.labels, 0.30)
        )
        c.stress_post = self.build_stress_posts(svm_lp)
        return c

    @staticmethod
    def _ck(c):
        return "uniform" if c is None else f"conc_{c:g}"

    def v25g_oof(self, svm_lp=None):
        """V25 with global (fold-mean) ATLAS parameters over the full OOF, tf and plain views."""
        out = {}
        for key, lpm, fp in (
            ("tf", self.comp["lp_base_tf"], self.fpm["tf"]),
            ("p", self.comp["lp_base_p"], self.fpm["p"]),
        ):
            out[key] = _v25g_post(
                self.comp["base_weights"],
                self.names,
                lpm,
                self.comp["cen_at"],
                self.d_glm,
                self.labels,
                fp,
                svm_lp,
            )
        return out

    def build_stress_posts(self, svm_lp=None):
        res = {}
        for sn, items in self.stress.items():
            posts = []
            for idx_s, lp_map, di3, key in items:
                posts.append(
                    _v25g_post(
                        self.comp["base_weights"],
                        self.names,
                        lp_map,
                        self.comp["cen_at"][idx_s],
                        self.d_drift[di3][idx_s],
                        self.labels,
                        self.fpm[key],
                        None if svm_lp is None else svm_lp[idx_s],
                    )
                )
            res[sn] = posts
        return res


# --------------------------------------------------------------------------------------------
# the adaptations
# --------------------------------------------------------------------------------------------
def fit_bcts(lp: np.ndarray, y: np.ndarray, reg: float = 1e-3) -> tuple[float, np.ndarray]:
    """Temperature + per-class bias (BCTS) by NLL: z = s * lp + b."""
    n, k = lp.shape
    oh = np.zeros((n, k))
    oh[np.arange(n), y] = 1.0

    def f(theta):
        s, b = np.exp(theta[0]), theta[1:]
        lz = log_softmax(lp * s + b)
        loss = -lz[np.arange(n), y].mean() + reg * float(b @ b)
        g = np.exp(lz) - oh
        return loss, np.concatenate([[(g * lp).sum(1).mean() * s], g.mean(0) + 2 * reg * b])

    r = minimize(f, np.zeros(k + 1), jac=True, method="L-BFGS-B")
    return float(np.exp(r.x[0])), r.x[1:]


def em_prior(lp: np.ndarray, pi0: np.ndarray, iters: int) -> np.ndarray:
    """Saerens EM: label prior of the batch given source-prior posteriors ``exp(lp)``."""
    p0, q = np.exp(lp), pi0.copy()
    for _ in range(iters):
        w = p0 * (q / pi0)
        w /= w.sum(1, keepdims=True)
        q = np.clip(w.mean(0), 1e-6, None)
        q /= q.sum()
    return q


def _score_bias(y, pred, k, mu=0.3):
    support = np.bincount(y, minlength=k)
    rec = np.bincount(y[pred == y], minlength=k) / np.maximum(support, 1)
    return rec.mean() + mu * np.sort(rec)[:3].mean()


def fit_bias(
    lp: np.ndarray, y: np.ndarray, k: int, grid=(-0.3, -0.2, -0.1, 0.1, 0.2, 0.3), passes=2
):
    """Coordinate ascent on per-class offsets maximising BA + 0.3 * mean of the 3 lowest recalls."""
    b = np.zeros(k)
    cur = _score_bias(y, (lp + b).argmax(1), k)
    for _ in range(passes):
        for c in range(k):
            best_d, best = 0.0, cur
            for d in grid:
                b2 = b.copy()
                b2[c] += d
                sc = _score_bias(y, (lp + b2).argmax(1), k)
                if sc > best + 5e-4:
                    best_d, best = d, sc
            b[c] += best_d
            cur = best
    return b


class Adapt:
    """Per-view, fold-nested parameters (fit on the other 4 folds, never on the batch)."""

    def __init__(self, core: Core):
        self.core = core
        k, y, fold = core.n_cls, core.y, core.fold
        self.par = {}
        for key, post in (("tf", core.v25_tf), ("p", core.v25_p)):
            per = {}
            for f in range(5):
                tr = fold != f
                s, b = fit_bcts(post[tr], y[tr])
                lp_c = log_softmax(post[tr] * s + b)
                pi0 = np.bincount(y[tr], minlength=k) / tr.sum()
                bias_raw = fit_bias(post[tr], y[tr], k)
                bias_cal = fit_bias(lp_c, y[tr], k)
                per[f] = {"s": s, "b": b, "pi0": pi0, "bias_raw": bias_raw, "bias_cal": bias_cal}
            self.par[key] = per
            logger.info(
                f"[{key}] BCTS s per fold {[round(per[f]['s'], 3) for f in range(5)]}, "
                f"|bias_raw| mean {np.mean([np.abs(per[f]['bias_raw']).mean() for f in range(5)]):.3f}"
            )
        self.variants = self._variants()

    def _per_row(self, lp, fold_rows, key, field):
        out = np.empty_like(lp)
        for f in np.unique(fold_rows):
            m = fold_rows == f
            p = self.par[key][f]
            out[m] = log_softmax(lp[m] * p["s"] + p["b"]) if field == "bcts" else lp[m] + p[field]
        return out

    def _pi0(self, fold_rows, key):
        # the source prior is the mean of the per-fold training priors of the rows' folds
        return np.mean([self.par[key][f]["pi0"] for f in np.unique(fold_rows)], axis=0)

    def _variants(self):
        def base(lp, fr, key):
            return lp

        def bcts(lp, fr, key):
            return self._per_row(lp, fr, key, "bcts")

        def static(lp, fr, key):
            return bcts(lp, fr, key) - np.log(self._pi0(fr, key))

        def em(gamma, lam, iters, adapt=True, cal=True):
            def f(lp, fr, key):
                x = bcts(lp, fr, key) if cal else lp
                pi0 = self._pi0(fr, key)
                q = em_prior(x, pi0, iters)
                qs = (1 - lam) * q + lam * pi0
                if adapt:
                    return x + np.log(q / pi0) - gamma * np.log(qs)
                return x - gamma * np.log(qs / pi0)

            return f

        def bias_raw(lp, fr, key):
            return self._per_row(lp, fr, key, "bias_raw")

        def bias_cal(lp, fr, key):
            return self._per_row(bcts(lp, fr, key), fr, key, "bias_cal")

        v = {
            "bcts_only": bcts,
            "static_prior": static,
            "em_accuracy_adapt": em(0.0, 0.0, 50),
            "em_ba_g0.5": em(0.5, 0.0, 50),
            "em_ba_g1.5": em(1.5, 0.0, 50),
            "em_ba_g1_l0.5": em(1.0, 0.5, 50),
            "em_div_q_g0.5": em(0.5, 0.0, 50, adapt=False),
            "em_div_q_g1.0": em(1.0, 0.0, 50, adapt=False),
            "bias_raw": bias_raw,
            "bias_cal": bias_cal,
        }
        return {"base": base, **v}


# --------------------------------------------------------------------------------------------
# gate
# --------------------------------------------------------------------------------------------
def _se_from_ci(ci: dict) -> float:
    return (ci["hi"] - ci["lo"]) / 3.92


def _ba(y, S, k):
    return balanced_accuracy(y, S.argmax(1), k)


def evaluate_variant(core: Core, name: str, fn, ref: dict, ref_core: Core | None = None) -> dict:
    """Run one adaptation through the whole gate. ``ref`` holds the V25 numbers per draw."""
    ref_core = ref_core or core
    k, y, fold = core.n_cls, core.y, core.fold
    out = {"name": name}
    # 1/2/3: full OOF as one batch (2,699 rows) and fold batches (~540 rows)
    for key, post, rpost, lab in (
        ("tf", core.v25_tf, ref_core.v25_tf, "tfidf"),
        ("p", core.v25_p, ref_core.v25_p, "plain"),
    ):
        S = fn(post, fold, key)
        Sf = np.zeros_like(post)
        for f in range(5):
            m = fold == f
            Sf[m] = fn(post[m], fold[m], key)
        lp_out = log_softmax(S)
        ref_pred = rpost.argmax(1)
        pred = S.argmax(1)
        out[f"{lab}_ba"] = round(_ba(y, S, k), 4)
        out[f"{lab}_ba_ci"] = paired_ci(y, pred, ref_pred, k, core.boot)
        out[f"{lab}_nll"] = round(nll_score(lp_out, y), 4)
        out[f"{lab}_nll_ci"] = _nll_paired_ci(lp_out, rpost, y, core.boot)
        out[f"{lab}_min_rec"] = round(_min_class_recall(y, pred, k), 4)
        out[f"{lab}_foldbatch_ba"] = round(_ba(y, Sf, k), 4)
        out[f"{lab}_foldbatch_ba_ci"] = paired_ci(y, Sf.argmax(1), ref_pred, k, core.boot)
        if key == "tf":
            sh = core.words < 60
            out["tfidf_short60_ba"] = round(balanced_accuracy(y[sh], pred[sh], k), 4)
    # 4: stress
    st_out, dif_all = {}, []
    for st in STRESS_STRUCTURES[:3]:
        bas, nl = [], []
        for i, (idx_s, _, _, key) in enumerate(core.stress[st.name]):
            S = fn(core.stress_post[st.name][i], fold[idx_s], key)
            bas.append(_ba(y[idx_s], S, k))
            nl.append(nll_score(log_softmax(S), y[idx_s]))
        bas = np.array(bas)
        d = bas - ref["stress_ba"][st.name]
        st_out[st.name] = {
            "mean_ba": round(float(bas.mean()), 4),
            "mean_nll": round(float(np.mean(nl)), 4),
            "delta_ba": round(float(d.mean()), 4),
            "se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4),
        }
        dif_all.append(d.mean())
    st_out["mean_drifted_ba"] = round(
        float(np.mean([st_out[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
    )
    st_out["mean_drifted_delta"] = round(float(np.mean(dif_all)), 4)
    out["stress"] = st_out
    # 5: prior shift (tfidf view), at 2,000 and 4,000 rows
    for tag, draws in (("prior_shift_2k", core.prior2k), ("prior_shift_4k", core.prior4k)):
        pr = {}
        for ck, lst in draws.items():
            bas, mins = [], []
            for idx in lst:
                S = fn(core.v25_tf[idx], fold[idx], "tf")
                p = S.argmax(1)
                bas.append(balanced_accuracy(y[idx], p, k))
                mins.append(_min_class_recall(y[idx], p, k))
            bas, mins = np.array(bas), np.array(mins)
            db = bas - ref[tag][ck]["ba_arr"]
            dm = mins - ref[tag][ck]["min_arr"]
            pr[ck] = {
                "ba": round(float(bas.mean()), 4),
                "min_rec": round(float(mins.mean()), 4),
                "delta_ba": round(float(db.mean()), 4),
                "delta_ba_se": round(float(db.std(ddof=1) / np.sqrt(len(db))), 4),
                "delta_min_rec": round(float(dm.mean()), 4),
                "delta_min_rec_se": round(float(dm.std(ddof=1) / np.sqrt(len(dm))), 4),
            }
        out[tag] = pr
    # 6: length shift. (a) every row's GLM columns clamped to <10 tokens, (b) a batch of only
    # <100-word passages, (c) a batch of only >=100-word passages
    ls = {}
    S = fn(core.s10_tf, fold, "tf")
    ls["ood_short10_ba"] = round(_ba(y, S, k), 4)
    ls["ood_short10_ba_ci"] = paired_ci(y, S.argmax(1), ref_core.s10_tf.argmax(1), k, core.boot)
    for tag, m in (("batch_lt100w", core.words < 100), ("batch_ge100w", core.words >= 100)):
        idx = np.flatnonzero(m)
        S = fn(core.v25_tf[idx], fold[idx], "tf")
        p = S.argmax(1)
        ls[f"{tag}_ba"] = round(balanced_accuracy(y[idx], p, k), 4)
        ls[f"{tag}_min_rec"] = round(_min_class_recall(y[idx], p, k), 4)
        ls[f"{tag}_ba_ci"] = paired_ci(
            y[idx],
            p,
            ref_core.v25_tf[idx].argmax(1),
            k,
            [np.searchsorted(idx, b[np.isin(b, idx)]) for b in core.boot],
        )
    out["length_shift"] = ls
    out["verdict"] = verdict(out)
    return out


def verdict(o: dict) -> dict:
    reasons = []
    gains = [o["tfidf_ba_ci"]["delta"], o["plain_ba_ci"]["delta"]]
    if min(gains) < 0.005:
        reasons.append(f"BA gain tfidf {gains[0]:+.4f} / plain {gains[1]:+.4f} < +0.005")
    if o["tfidf_ba_ci"]["lo"] <= 0 and o["plain_ba_ci"]["lo"] <= 0:
        reasons.append("no CI lower bound above 0")
    for sn, d in o["stress"].items():
        if isinstance(d, dict) and "delta_ba" in d and d["delta_ba"] < -d["se"]:
            reasons.append(f"stress {sn} {d['delta_ba']:+.4f} < -1 SE ({d['se']})")
    for tag in ("prior_shift_2k", "prior_shift_4k"):
        for ck, d in o[tag].items():
            if d["delta_ba"] < -d["delta_ba_se"]:
                reasons.append(f"{tag} {ck} BA {d['delta_ba']:+.4f} < -1 SE")
            if d["delta_min_rec"] < -d["delta_min_rec_se"]:
                reasons.append(f"{tag} {ck} min recall {d['delta_min_rec']:+.4f} < -1 SE")
    ls = o["length_shift"]
    for key in ("ood_short10_ba_ci", "batch_lt100w_ba_ci", "batch_ge100w_ba_ci"):
        ci = ls[key]
        if ci["delta"] < -_se_from_ci(ci):
            reasons.append(f"length {key} {ci['delta']:+.4f} < -1 SE")
    return {"promotable": not reasons, "reasons": reasons[:8], "n_reasons": len(reasons)}


def reference_arrays(core: Core) -> dict:
    """Per-draw V25 numbers the candidates are paired against."""
    k, y = core.n_cls, core.y
    ref = {"stress_ba": {}}
    for st in STRESS_STRUCTURES[:3]:
        ref["stress_ba"][st.name] = np.array(
            [
                balanced_accuracy(y[it[0]], core.stress_post[st.name][i].argmax(1), k)
                for i, it in enumerate(core.stress[st.name])
            ]
        )
    for tag, draws in (("prior_shift_2k", core.prior2k), ("prior_shift_4k", core.prior4k)):
        ref[tag] = {}
        for ck, lst in draws.items():
            p = [core.v25_tf[idx].argmax(1) for idx in lst]
            ref[tag][ck] = {
                "ba_arr": np.array([balanced_accuracy(y[i], q, k) for i, q in zip(lst, p)]),
                "min_arr": np.array([_min_class_recall(y[i], q, k) for i, q in zip(lst, p)]),
            }
    return ref


def v25_reference_summary(core: Core, ref: dict) -> dict:
    k, y = core.n_cls, core.y
    out = {
        "tfidf_ba": round(core.ba_tf, 4),
        "plain_ba": round(core.ba_p, 4),
        "tfidf_nll": round(nll_score(core.v25_tf, y), 4),
        "plain_nll": round(nll_score(core.v25_p, y), 4),
        "stress": {sn: round(float(a.mean()), 4) for sn, a in ref["stress_ba"].items()},
        "ood_short10_ba": round(_ba(y, core.s10_tf, k), 4),
        "tfidf_min_rec": round(_min_class_recall(y, core.v25_tf.argmax(1), k), 4),
    }
    out["mean_drifted_ba"] = round(float(np.mean(list(out["stress"].values()))), 4)
    for tag in ("prior_shift_2k", "prior_shift_4k"):
        out[tag] = {
            ck: {
                "ba": round(float(d["ba_arr"].mean()), 4),
                "min_rec": round(float(d["min_arr"].mean()), 4),
            }
            for ck, d in ref[tag].items()
        }
    for tag, m in (("batch_lt100w", core.words < 100), ("batch_ge100w", core.words >= 100)):
        p = core.v25_tf[m].argmax(1)
        out[f"{tag}_ba"] = round(balanced_accuracy(y[m], p, k), 4)
        out[f"{tag}_min_rec"] = round(_min_class_recall(y[m], p, k), 4)
    return out


def _pseudo_select(post, y, cap, min_conf=0.5, frac=0.6):
    """Class-balanced, capped, confident pseudo-labels from a teacher posterior (no labels used)."""
    p = np.exp(post)
    pred, conf = p.argmax(1), p.max(1)
    sel = []
    for c in range(post.shape[1]):
        cand = np.flatnonzero((pred == c) & (conf >= min_conf))
        cand = cand[np.argsort(-conf[cand], kind="stable")]
        sel.append(cand[: min(cap, int(np.ceil(frac * len(cand))))])
    sel = np.concatenate(sel) if sel else np.array([], dtype=int)
    return sel, pred, float((pred[sel] == y[sel]).mean()) if len(sel) else float("nan")


@app.command("svm-st")
def svm_st(caps: str = "10,25", weight: float = 1.0):
    """Self-train the SVM: refit on fold-train + pool + pseudo-labelled held-out passages."""
    t0 = time.time()
    c = np.load(WORK / "v25_posts.npz")
    y, fold, teacher = c["y"], c["fold"], c["v25_p"]
    train = _load_train()
    pool = load_pool_sample(2000)
    X = sp.load_npz(WORK / "X.npz").tocsr()
    base = joblib.load(WORK / "svm_base_oof.joblib")
    classes = np.asarray(base["classes"], dtype=object)
    y_str = np.concatenate([train.model.to_numpy(dtype=object), pool.model.to_numpy(dtype=object)])
    n_tr = len(train)
    pool_idx = np.arange(n_tr, X.shape[0])
    res, meta = {}, {}
    for cap in [int(x) for x in caps.split(",")]:
        scores = np.zeros_like(base["scores"])
        prec, nsel = [], []
        for f in range(5):
            va = np.flatnonzero(fold == f)
            sel, pred, pr = _pseudo_select(teacher[va], y[va], cap)
            prec.append(pr)
            nsel.append(len(sel))
            fit = np.concatenate([np.flatnonzero(fold != f), pool_idx, va[sel]])
            ys = np.concatenate([y_str[:n_tr][fold != f], y_str[pool_idx], classes[pred[sel]]])
            w = np.concatenate([np.ones(len(fit) - len(sel)), np.full(len(sel), weight)])
            m = LinearSVC(C=SVM_C, class_weight="balanced", max_iter=5000).fit(
                X[fit], ys, sample_weight=w
            )
            assert list(m.classes_) == list(classes)
            scores[va] = m.decision_function(X[va])
            logger.info(
                f"cap {cap} fold {f}: {len(sel)} pseudo (precision {pr:.3f}) [{time.time() - t0:.0f}s]"
            )
        res[f"cap{cap}"] = scores
        meta[f"cap{cap}"] = {"pseudo_precision": [round(x, 4) for x in prec], "n_pseudo": nsel}
        joblib.dump({"scores": res, "meta": meta}, WORK / "svm_st_scores.joblib")


@app.command("evaluate-svm")
def evaluate_svm(draws: int = 2000, stress_draws: int = 200):
    """Gate the self-trained SVM against V25 with the refit baseline SVM."""
    t0 = time.time()
    core = Core(draws, stress_draws)
    base = joblib.load(WORK / "svm_base_oof.joblib")
    st = joblib.load(WORK / "svm_st_scores.joblib")

    def ident(lp, fr, key):
        return lp

    lp0 = log_softmax(SVM_TEMP * base["scores"])
    ref_core = core.with_svm(lp0)
    ref = reference_arrays(ref_core)
    out = {
        "svm_ba_original": round(
            balanced_accuracy(core.y, core.comp["lp_base_p"]["svm"].argmax(1), core.n_cls), 4
        ),
        "svm_ba_refit_baseline": round(balanced_accuracy(core.y, lp0.argmax(1), core.n_cls), 4),
        "v25g_with_refit_svm": v25_reference_summary(ref_core, ref),
        "variants": {},
    }
    for name, sc in st["scores"].items():
        lp = log_softmax(SVM_TEMP * sc)
        cand = core.with_svm(lp)
        r = evaluate_variant(cand, f"svm_st_{name}", ident, ref, ref_core)
        r["svm_ba"] = round(balanced_accuracy(core.y, lp.argmax(1), core.n_cls), 4)
        r["pseudo"] = st["meta"][name]
        out["variants"][name] = r
        logger.info(
            f"{name}: svm BA {r['svm_ba']} tf {r['tfidf_ba']} ({r['tfidf_ba_ci']['delta']:+.4f}) "
            f"plain {r['plain_ba']} ({r['plain_ba_ci']['delta']:+.4f}) prom={r['verdict']['promotable']}"
        )
    (WORK / "svm_st_results.json").write_text(json.dumps(out, indent=2) + "\n")
    logger.info(f"done in {time.time() - t0:.0f}s")


@app.command("evaluate")
def evaluate(draws: int = 2000, stress_draws: int = 200, only: str = ""):
    """TTA variants 1 and 3 (and the SVM self-training results if ``svm-st`` has run)."""
    t0 = time.time()
    core = Core(draws, stress_draws)
    ref = reference_arrays(core)
    ad = Adapt(core)
    res = {"v25_reference": v25_reference_summary(core, ref), "variants": {}}
    for name, fn in ad.variants.items():
        if only and name not in only.split(","):
            continue
        res["variants"][name] = evaluate_variant(core, name, fn, ref)
        v = res["variants"][name]
        logger.info(
            f"{name}: tf {v['tfidf_ba']} ({v['tfidf_ba_ci']['delta']:+.4f}) plain {v['plain_ba']} "
            f"({v['plain_ba_ci']['delta']:+.4f}) drift {v['stress']['mean_drifted_delta']:+.4f} "
            f"prom={v['verdict']['promotable']} [{time.time() - t0:.0f}s]"
        )
    st_path = WORK / "svm_st_results.json"
    if st_path.exists():
        res["svm_self_training"] = json.loads(st_path.read_text())
    res["elapsed_s"] = round(time.time() - t0, 1)
    out_path = REPORTS_DIR / ("v27_ws09_tta.json" if not only else "v27_ws09_tta_partial.json")
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    logger.info(f"Wrote {out_path}")


if __name__ == "__main__":
    app()
