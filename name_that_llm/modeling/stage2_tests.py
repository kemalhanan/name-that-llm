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
    fit_temperature,
    make_prompt_bootstrap,
    nll_score,
)
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.testlike import log_softmax

app = typer.Typer()

FLOOR = 0.005


def load_oof(path: Path, ids, labels):
    d = pd.read_parquet(path).set_index("id").loc[ids]
    assert (d.fold >= 0).all()
    return d[labels].to_numpy(float)


@app.command()
def main(
    folder: Path,
    original: Path = INTERIM_DATA_DIR / "lora4b_full" / "oof_logits.parquet",
    draws: int = 2000,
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
    for p in sorted(folder.rglob("oof_logits.parquet")):
        m = re.match(r"s2_(.+)_([a-e])_seed(\d+)$", p.parent.name)
        if m:
            runs.setdefault(m[2], []).append(load_oof(p, ids, labels))
            names.setdefault(m[2], []).append(f"seed {m[3]}")
            f = pd.read_parquet(p).set_index("id").loc[ids].fold.to_numpy()
            assert np.array_equal(f, fold), f"{p}: other folds than the original run"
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
    path = REPORTS_DIR / "stage2_tests.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    logger.info(f"wrote {path}")


if __name__ == "__main__":
    app()
