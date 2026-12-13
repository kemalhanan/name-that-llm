"""Does adding the public L24 LoRA readers improve V18? (step 0 of the 2026-12-02 plan)

``kaushikkaushik/ntl-honest-oof-l24-readers`` (Apache-2.0) publishes, for the three readers in
``dhruvtibarewal/nlm-l24-adapters-v5``, every fold adapter's log-probabilities on all of ``train.csv``.
It does not say which fold held out which prompt, so the dataset's README picks, per prompt, the
adapter that fits it worst. This script does the same, reports how clear that choice is, and then
adds each reader (weight and temperature chosen inside the other folds) to V18 before the GLM step.

Download to ``data/external/honest_readers`` (2.7 MB), then:

    uv run python -m name_that_llm.modeling.honest_readers

Writes ``reports/honest_readers_v18.json``. Caveat: the recovered folds are not ours, so a passage
can be out-of-fold for the reader but not for the weight fit; with at most three numbers fitted per
fold that leak is small.
"""

import json

import joblib
from loguru import logger
import numpy as np
import pandas as pd
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from name_that_llm.modeling.calibrated_blend import (
    STRESS_STRUCTURES,
    calibrate_native_rows,
    load_native_expert,
    load_pb115_matrix,
    make_prompt_bootstrap,
    oof_glm_3way_llr_multi,
    oof_glm_18class_multi,
    paired_ci,
)
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.testlike import log_softmax

app = typer.Typer()

READERS = ("q14v5", "q8v5", "ll8v5")
# V18: (weight, temperature) per member, GLM step 1.25 x 3-way RBF-SVC + 0.35 x 18-class, top 30%
V18 = {
    "svm": (0.1176, 3.5298),
    "q14": (0.3275, 1.6615),
    "mbert": (0.14, 1.0797),
    "q8": (0.4203, 1.0259),
    "wemm4": (0.2254, 1.0411),
}


class V18Parts:
    """V18's out-of-fold members and GLM step, in ``train.csv`` row order."""

    def __init__(self):
        train = pd.read_csv(RAW_DATA_DIR / "train.csv")
        q14 = pd.read_parquet(INTERIM_DATA_DIR / "lora14b_full/oof_logits.parquet").set_index("id")
        self.ids = train.id.astype(str).to_numpy()
        q14 = q14.loc[self.ids]
        self.labels = [c for c in q14.columns if c not in ("model", "fold")]
        self.k = len(self.labels)
        l2i = {lab: i for i, lab in enumerate(self.labels)}
        self.y = train.model.map(l2i).to_numpy()
        assert (q14.model.to_numpy() == train.model.to_numpy()).all()
        self.fold = q14.fold.to_numpy()
        self.text = train.text.to_numpy()
        self.prompt = np.unique(train.prompt_id, return_inverse=True)[1]
        svm = joblib.load(INTERIM_DATA_DIR / "pool2000_w1_oof_scores.joblib")
        assert list(svm["classes"]) == self.labels
        mb = pd.read_parquet(INTERIM_DATA_DIR / "modernbert_v17/oof_logits.parquet")
        mb = mb.set_index("id").loc[self.ids]
        self.lp = {
            "svm": log_softmax(V18["svm"][1] * svm["scores"]),
            "q14": log_softmax(q14[self.labels].to_numpy(float) / V18["q14"][1]),
            "mbert": log_softmax(mb[self.labels].to_numpy(float) / V18["mbert"][1]),
        }
        self.native = {
            "q8": load_native_expert(EXTERNAL_DATA_DIR / "native_q8", self.ids, "qwen8"),
            "wemm4": load_native_expert(EXTERNAL_DATA_DIR / "native_wemm4", self.ids, "wemm4"),
        }
        x, *_ = load_pb115_matrix(EXTERNAL_DATA_DIR / "pb115", self.ids)
        d3 = oof_glm_3way_llr_multi(x, self.y, self.fold, self.labels, "rbf_svc", 1.0, [x])[0]
        d18 = oof_glm_18class_multi(x, self.y, self.fold, self.k, 0.02, [x])[0]
        self.delta = 1.25 * d3 + 0.35 * d18
        self.glm = [self.labels.index("glm-5.3"), self.labels.index("glm-5.3-flash")]

    def native_lp(self, rows, groups, cent):
        out = np.zeros((len(rows), self.k))
        for n, e in self.native.items():
            lp = log_softmax(calibrate_native_rows(e, rows, groups, cent) / V18[n][1])
            out += V18[n][0] * lp
        return out

    def predict(self, rows, native, extra=0.0):
        z = sum(V18[m][0] * self.lp[m][rows] for m in self.lp) + native + extra
        z = log_softmax(z)
        mass = np.exp(z)[:, self.glm].sum(1)
        sel = np.argsort(-mass, kind="stable")[: round(0.30 * len(rows))]
        z[sel] += self.delta[rows][sel]
        return z.argmax(1)


def recover_oof(path, v):
    """Held-out log-probabilities, and how clear the choice of held-out adapter is."""
    with np.load(path, allow_pickle=False) as d:
        assert list(d["labels"]) == v.labels and int(d["folds_done"]) == 5
        pos = pd.Series(np.arange(len(d["ids"])), index=d["ids"].astype(str)).loc[v.ids].to_numpy()
        lp = d["lp"][:, pos].astype(float)
    true = lp[:, np.arange(len(v.y)), v.y]
    by_prompt = np.stack([true[:, v.prompt == p].mean(1) for p in range(v.prompt.max() + 1)])
    two = np.sort(by_prompt, 1)
    held = by_prompt.argmin(1)
    info = {
        "fold_sizes_prompts": np.bincount(held, minlength=5).tolist(),
        "min_gap_to_2nd_worst": round(float((two[:, 1] - two[:, 0]).min()), 3),
        "mean_gap_to_2nd_worst": round(float((two[:, 1] - two[:, 0]).mean()), 3),
        "mean_other_fold_loglik": round(float(two[:, 1:].mean()), 3),
        "mean_held_out_loglik": round(float(two[:, 0].mean()), 3),
    }
    return log_softmax(lp[held[v.prompt], np.arange(len(v.y))]), info


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    v = V18Parts()
    n = len(v.y)
    rows = np.arange(n)
    plain_native = v.native_lp(rows, rows, False)
    base = v.predict(rows, plain_native)
    ba = lambda p: balanced_accuracy(v.y, p, v.k)
    boot = make_prompt_bootstrap(v.prompt, draws)
    out = {"v18": round(ba(base), 4), "readers": {}}
    logger.info(f"V18 plain {out['v18']}")

    readers = {}
    for r in READERS:
        readers[r], info = recover_oof(EXTERNAL_DATA_DIR / f"honest_readers/oof_dump_{r}.npz", v)
        info["alone"] = round(ba(readers[r].argmax(1)), 4)
        out["readers"][r] = info
        logger.info(f"{r}: {info}")

    cand = dict(readers)
    cand["all three (3/2/1)"] = sum(w * readers[r] for w, r in zip((3, 2, 1), READERS)) / 6
    weights, temps = (0.0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3), (0.5, 1.0, 1.5, 2.0)
    out["added"] = {}
    chosen_extra = {}
    for name, lp in cand.items():
        grid = {
            (w, t): v.predict(rows, plain_native, w * log_softmax(lp / t))
            for w in weights
            for t in temps
        }
        pred, picks, extra = base.copy(), [], np.zeros((n, v.k))
        for f in range(5):
            tr, te = v.fold != f, v.fold == f
            g = max(grid, key=lambda g: balanced_accuracy(v.y[tr], grid[g][tr], v.k))
            pred[te] = grid[g][te]
            extra[te] = g[0] * log_softmax(lp[te] / g[1])
            picks.append(g)
        chosen_extra[name] = extra
        best = max(grid, key=lambda g: ba(grid[g]))
        out["added"][name] = {
            "nested": paired_ci(v.y, pred, base, v.k, boot),
            "picked": picks,
            "best_same_rows_flattering": [best, round(ba(grid[best]) - ba(base), 4)],
        }
        logger.info(f"+ {name}: {out['added'][name]}")

    # replace our 14B by the public one: is q14v5 a better reader of the same kind?
    swap = {}
    for r in ("q14v5",):
        keep = v.lp["q14"]
        v.lp["q14"] = log_softmax(readers[r] / 1.0)
        swap[r] = paired_ci(v.y, v.predict(rows, plain_native), base, v.k, boot)
        v.lp["q14"] = keep
    out["swap_our_14b_for"] = swap
    logger.info(f"swap: {swap}")

    # test-like draws, using the weights picked above
    out["testlike"] = {}
    for st in STRESS_STRUCTURES[:3]:
        rng = np.random.default_rng(0)
        d = {name: [] for name in cand}
        for _ in range(stress_draws):
            rs, groups = st.draw(v.y, v.prompt, v.text, v.k, rng)
            nat = v.native_lp(rs, groups, st.native_cent)
            b = balanced_accuracy(v.y[rs], v.predict(rs, nat), v.k)
            for name in cand:
                p = v.predict(rs, nat, chosen_extra[name][rs])
                d[name].append(balanced_accuracy(v.y[rs], p, v.k) - b)
        out["testlike"][st.name] = {
            name: [round(float(np.mean(x)), 4), round(float(np.std(x)), 4)]
            for name, x in d.items()
        }
        logger.info(f"test-like {st.name}: {out['testlike'][st.name]}")
    path = REPORTS_DIR / "honest_readers_v18.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    logger.info(f"wrote {path}")


if __name__ == "__main__":
    app()
