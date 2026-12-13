"""Score the second-stage test runs against the pass mark (step 2 of the 2026-12-02 plan).

Give the folder holding the ``s2_<variant>_<run>_seed<seed>`` outputs of
``name_that_llm.kaggle_stage2_tests``. The plain recipe is run ``a`` plus the original 4B run
(``data/interim/lora4b_full``), which is the same recipe with seed 0.

* Luck: the spread (prompt bootstrap) of the difference between the two plain runs, divided by
  sqrt(2), because the test compares averages of two runs.
* Pass mark: at least twice the luck, and at least 0.005 in balanced accuracy, with the change run
  twice and the plain recipe twice. With one seed only the result is printed as "not yet".
* Log-loss is printed as a second opinion and never decides: raw, and calibrated (one temperature
  per fold, fitted on the other folds, as the blends do), with the change against the plain run's
  seed 100 and its 95% range. Raw log-loss mostly tracks logit size: 2c's 1.089 against 1.134 was
  smaller logits, and calibrated 2c is worse than plain, +0.0093 (+0.0022 to +0.0166).

    uv run python -m name_that_llm.modeling.stage2_tests <folder>

A run that kept its trained centred head (2h, the fair 2b: ``oof_centered_raw.parquet`` and
``centered_bias.npy``) is also mixed with its plain head as V18 mixes Q8's (``native_q8.calibrate``).
The mixture is ``(1 - w) * plain + w * centred`` in log-probabilities, on rows whose group has 2 to
18 passages. The centred head reads its raw scores minus their group mean, plus its fold's bias.
Group means take every passage of a group, whatever its fold, as at test time.

- Fitting: for each fold, the two temperatures and ``w`` (0 to 0.5) are fitted on the other folds
  by log-loss, with true prompt groups, as train.csv is built. This is not how V18's weight for Q8
  was chosen, and it favours the largest weight: 2h got 0.5 in every fold. CHEN Han chose Q8's by
  balanced accuracy averaged over full, singleton and sparse groupings, and got 0.35 in three folds
  of five (``data/external/native_q8/calibration``).
- Scoring: on the held-out folds with true prompt groups, and on the test-like structures of
  ``calibrated_blend.STRESS_STRUCTURES`` (200 draws each), whose groups are what the test would
  give. In ``sparse-unequal-nogroup`` no row has a group, so the mixture there is the plain head.
- Each is compared with run a's seed 100, the plain recipe from the same stage-1 weights.
- 2h failed (2026-12-09, plan section 27). Its mixture lowers log-loss on true prompt groups by
  0.0992 (0.0715 to 0.1410). On the three test-like structures it loses 0.0049 to 0.0112 balanced
  accuracy, because its plain head is 0.0133 below 2a's. At a fixed w of 0.35 the two grouped
  structures are even with 2a (−0.0007 and +0.0003, plan section 29), but the no-group one stays at
  −0.0112 for any w: without groups the mixture is the plain head alone.

Side test 2g: with ``s2_<variant>_a_seed*/stage1_features.npz`` in the folder, a logistic regression
on the frozen first-stage features is cross-validated on prompt-pure folds (no GPU). Until
2026-12-07 a second StandardScaler after the PCA gave all 512 components unit variance, which lifted
the small noisy ones to the weight of the first; that version scored 0.50 to 0.53 (review of
2026-12-07, section 1C). It is gone.

Writes ``reports/stage2_tests.json``.
"""

import json
from pathlib import Path
import re

from loguru import logger
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import typer

from name_that_llm.config import INTERIM_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from name_that_llm.modeling.calibrated_blend import (
    STRESS_STRUCTURES,
    fit_temperature,
    make_prompt_bootstrap,
    nll_score,
)
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.testlike import log_softmax

app = typer.Typer()

FLOOR = 0.005
WEIGHTS = np.round(np.arange(0.0, 0.51, 0.05), 2)  # the centred head's share, as native_q8 allows


def load_oof(path: Path, ids, labels):
    d = pd.read_parquet(path).set_index("id").loc[ids]
    assert (d.fold >= 0).all()
    return d[labels].to_numpy(float)


def centred_rel(c_raw, bias, fold, rows, groups):
    """The centred head's scores on ``rows``: raw scores minus their mean over each group, plus
    the bias of each row's fold; and which rows sit in a group of 2 to 18 passages."""
    _, inv = np.unique(groups, return_inverse=True)
    cnt = np.bincount(inv)
    means = np.zeros((len(cnt), c_raw.shape[1]))
    np.add.at(means, inv, c_raw[rows])
    means /= cnt[:, None]
    rel = c_raw[rows] - means[inv] + bias[fold[rows]]
    return rel, (cnt[inv] >= 2) & (cnt[inv] <= 18)


def fit_mixture(plain, c_raw, bias, y, fold, prompt) -> list[tuple[float, float, float]]:
    """For each fold, from the other folds with true prompt groups: the plain head's scale, the
    centred head's scale and the centred head's weight, by log-loss."""
    params = []
    for f in range(5):
        tr = np.flatnonzero(fold != f)
        rel, elig = centred_rel(c_raw, bias, fold, tr, prompt[tr])
        a_p = fit_temperature(plain[tr], y[tr])
        a_c = fit_temperature(rel[elig], y[tr][elig])
        lp_p, lp_c = log_softmax(a_p * plain[tr]), log_softmax(a_c * rel)
        nll = [
            nll_score(np.where(elig[:, None], (1 - w) * lp_p + w * lp_c, lp_p), y[tr])
            for w in WEIGHTS
        ]
        params.append((a_p, a_c, float(WEIGHTS[int(np.argmin(nll))])))
    return params


def mixture_lp(plain, c_raw, bias, fold, params, rows, groups):
    """Log-probabilities of the plain + centred mixture on ``rows`` with these ``groups``."""
    rel, elig = centred_rel(c_raw, bias, fold, rows, groups)
    out = np.zeros((len(rows), plain.shape[1]))
    for f in range(5):
        m = fold[rows] == f
        a_p, a_c, w = params[f]
        share = np.where(elig[m], w, 0.0)[:, None]
        lp_p, lp_c = log_softmax(a_p * plain[rows][m]), log_softmax(a_c * rel[m])
        out[m] = log_softmax((1 - share) * lp_p + share * lp_c)
    return out


@app.command()
def main(
    folder: Path,
    original: Path = INTERIM_DATA_DIR / "lora4b_full" / "oof_logits.parquet",
    draws: int = 2000,
    stress_draws: int = 200,
    report: Path = REPORTS_DIR / "stage2_tests.json",
):
    train = pd.read_csv(RAW_DATA_DIR / "train.csv")
    ids = train.id.to_numpy()
    first = pd.read_parquet(original).set_index("id").loc[ids]
    labels = [c for c in first.columns if c not in ("model", "fold")]
    y = first.model.map({m: i for i, m in enumerate(labels)}).to_numpy()
    fold, k = first.fold.to_numpy(), len(labels)
    boot = make_prompt_bootstrap(np.unique(train.prompt_id, return_inverse=True)[1], draws)
    runs: dict[str, list[np.ndarray]] = {"a": [load_oof(original, ids, labels)]}
    names: dict[str, list[str]] = {"a": ["original seed 0"]}
    cent_dirs: dict[str, list[Path]] = {}  # runs that kept their trained centred head
    for p in sorted(folder.rglob("oof_logits.parquet")):
        m = re.match(r"s2_(.+)_([a-h])_seed(\d+)$", p.parent.name)
        if m:
            runs.setdefault(m[2], []).append(load_oof(p, ids, labels))
            names.setdefault(m[2], []).append(f"seed {m[3]}")
            f = pd.read_parquet(p).set_index("id").loc[ids].fold.to_numpy()
            assert np.array_equal(f, fold), f"{p}: other folds than the original run"
            if (p.parent / "oof_centered_raw.parquet").exists():
                cent_dirs.setdefault(m[2], []).append(p.parent)
    ba = lambda p, i=slice(None): balanced_accuracy(y[i], p[i], k)

    def cal(z):
        """Per-passage log-loss, one temperature per fold fitted on the other folds."""
        out = np.zeros(len(y))
        for f in range(5):
            te = fold == f
            a = fit_temperature(z[~te], y[~te])
            out[te] = -log_softmax(a * z[te])[np.arange(te.sum()), y[te]]
        return out

    pred = {r: [z.argmax(1) for z in zs] for r, zs in runs.items()}
    out = {"runs": {}, "floor": FLOOR}
    luck = None
    if len(pred["a"]) >= 2:
        d = np.array([ba(pred["a"][0], i) - ba(pred["a"][1], i) for i in boot])
        luck = float(d.std() / np.sqrt(2))
        logger.info(
            f"plain runs {[round(ba(p), 4) for p in pred['a']]}, sd of their difference "
            f"{d.std():.4f}, luck of a two-seed average {luck:.4f}"
        )
    mark = max(FLOOR, 2 * luck) if luck is not None else None
    out["luck"], out["pass_mark"] = luck, mark
    for r in sorted(runs):
        scores = [ba(p) for p in pred[r]]
        row = {"seeds": names[r], "ba": [round(s, 4) for s in scores],
               "log_loss": [round(nll_score(z, y), 4) for z in runs[r]],
               "calibrated_log_loss": [round(float(cal(z).mean()), 4) for z in runs[r]]}  # fmt: skip
        if r != "a":
            # against the plain run's seed 100, which shares this notebook's stage-1 weights
            dc = cal(runs[r][0]) - cal(runs["a"][-1])
            c = np.array([dc[i].mean() for i in boot])
            row["calibrated_log_loss_change"] = round(float(dc.mean()), 4)
            row["cll_ci95"] = [round(float(np.quantile(c, q)), 4) for q in (0.025, 0.975)]
        if r != "a" and mark is not None:
            # mean over seeds of the change minus mean over seeds of the plain recipe
            gain = float(np.mean(scores) - np.mean([ba(p) for p in pred["a"]]))
            g = np.array([np.mean([ba(p, i) for p in pred[r]]) -
                          np.mean([ba(p, i) for p in pred["a"]]) for i in boot])  # fmt: skip
            row["gain"] = round(gain, 4)
            row["ci95"] = [round(float(np.quantile(g, q)), 4) for q in (0.025, 0.975)]
            done = len(scores) >= 2 and len(pred["a"]) >= 2
            row["verdict"] = (
                ("PASS" if gain >= mark else "fail") if done else "not yet: one seed only"
            )
        out["runs"][r] = row
        logger.info(f"run {r}: {row}")

    # runs with a trained centred head: plain + centred, as V18 uses Q8's (module docstring)
    prompt = np.unique(train.prompt_id, return_inverse=True)[1]
    text = train.text.to_numpy()
    ref = runs["a"][-1]  # the plain recipe, seed 100: the same stage-1 weights
    q = lambda x: [round(float(np.quantile(x, a)), 4) for a in (0.025, 0.975)]
    for r, dirs in sorted(cent_dirs.items()):
        c = pd.read_parquet(dirs[0] / "oof_centered_raw.parquet").set_index("id").loc[ids]
        assert np.array_equal(c.fold.to_numpy(), fold)
        c_raw, bias = c[labels].to_numpy(float), np.load(dirs[0] / "centered_bias.npy")
        plain = runs[r][0]
        params = fit_mixture(plain, c_raw, bias, y, fold, prompt)
        rows = np.arange(len(y))
        mix = mixture_lp(plain, c_raw, bias, fold, params, rows, prompt)
        dl = -mix[rows, y] - cal(ref)
        g = np.array([ba(mix.argmax(1), i) - ba(ref.argmax(1), i) for i in boot])
        res = {
            "fitted": [
                {"plain_scale": round(a, 3), "centred_scale": round(b, 3), "weight": w}
                for a, b, w in params
            ],
            "prompt_groups": {
                "ba_plain": round(ba(plain.argmax(1)), 4),
                "ba_mixture": round(ba(mix.argmax(1)), 4),
                "ba_change_vs_a": round(float(g.mean()), 4),
                "ba_ci95": q(g),
                "calibrated_log_loss_mixture": round(float(-mix[rows, y].mean()), 4),
                "log_loss_change_vs_a": round(float(dl.mean()), 4),
                "ll_ci95": q(np.array([dl[i].mean() for i in boot])),
            },
            "testlike": {},
        }
        for st in STRESS_STRUCTURES:
            n = 1 if (st.base >= 1.0 and st.sigma == 0.0) else stress_draws
            rng = np.random.default_rng(0)
            d = {"plain vs a": [], "mixture vs a": [], "mixture vs plain": []}
            for _ in range(n):
                rs, grp = st.draw(y, prompt, text, k, rng)
                b_a = balanced_accuracy(y[rs], ref[rs].argmax(1), k)
                b_p = balanced_accuracy(y[rs], plain[rs].argmax(1), k)
                lp = mixture_lp(plain, c_raw, bias, fold, params, rs, grp)
                b_m = balanced_accuracy(y[rs], lp.argmax(1), k)
                d["plain vs a"].append(b_p - b_a)
                d["mixture vs a"].append(b_m - b_a)
                d["mixture vs plain"].append(b_m - b_p)
            res["testlike"][st.name] = {
                name: {
                    "mean": round(float(np.mean(x)), 4),
                    "se": round(float(np.std(x) / np.sqrt(len(x))), 4),
                    "share_above_zero": round(float(np.mean(np.array(x) > 0)), 3),
                }
                for name, x in d.items()
            }
        out["runs"][r]["centred"] = res
        logger.info(f"run {r}, centred head: {res}")

    feats = sorted(folder.rglob("stage1_features.npz"))
    if feats:
        with np.load(feats[0], allow_pickle=False) as d:
            pos = pd.Series(np.arange(len(d["id"])), index=d["id"].astype(str)).loc[ids].to_numpy()
            x, z = d["feats"][pos].astype(np.float32), d["logits"][pos]
        out["2g"] = {"stage1_head_alone": round(ba(z.argmax(1)), 4)}
        for c in (0.001, 0.01, 0.1):
            lp = np.zeros((len(y), k))
            for f in range(5):
                tr = fold != f
                clf = make_pipeline(
                    StandardScaler(),
                    PCA(512, random_state=0),
                    LogisticRegression(C=c, max_iter=500),
                )
                lp[~tr] = clf.fit(x[tr], y[tr]).predict_log_proba(x[~tr])
            out["2g"][f"logreg C={c}"] = round(ba(lp.argmax(1)), 4)
            plain = log_softmax(runs["a"][0])
            out["2g"][f"added to the plain run, C={c}"] = round(
                ba((plain + 0.3 * lp).argmax(1)) - ba(plain.argmax(1)), 4
            )
        logger.info(f"2g: {out['2g']}")
    report.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    logger.info(f"wrote {report}")


if __name__ == "__main__":
    app()
