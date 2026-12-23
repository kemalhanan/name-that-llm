"""Tune V28's base-stage weights on fresh labelled passages, and say whether the gain is real.

Input: the ``panel`` folder saved by the kernel of ``kaggle_fresh_panel.py``. Three steps:

1. Parity. V28's decision is rebuilt here from the saved member outputs and must equal the kernel's own.
2. Gate. The readers alone must score close to omerfarukmerey's figures on 1,460 fresh passages of
   kirderf's 12 classes (Phi-4 0.745, Qwen3-14B 0.737, 27B 0.716). If not, nothing is tuned.
3. Tuning. Coordinate search over the weights, once with V28's readers or their newer v23 versions
   ("free", no extra GPU time) and once with extra reader runs allowed ("extra"). Prompts are cut in two
   halves; each half is scored with the weights tuned on the other. A setting is recommended only when
   that cross-fitted gain is at least 2 paired standard errors (prompt bootstrap) and no class loses more
   than 0.03 recall by the same 2-standard-error test. Smaller dips are listed as classes to watch.

The score is balanced accuracy over the 16 classes the panel covers, with the decision over all 18.
Sinkhorn's target uses the panel's own class counts in place of train.csv's, as train.csv's counts are
close to the hidden test's but far from the panel's; the parity check uses V28's own target.

What this cannot show: claude-fable-5 and qwen3.8-max (no fresh passages), and the late stages, which
start from this decision and may already make part of the same corrections.

    uv run python -m name_that_llm.modeling.fresh_panel_tune
"""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from name_that_llm.config import INTERIM_DATA_DIR, REPORTS_DIR

app = typer.Typer()

GATE = {"bicl_phi4": 0.745, "bicl_q14": 0.737, "r27": 0.716}
GATE_TOL = 0.04
READER_W = {"bicl_phi4": 0.1184, "bicl_q14": 0.154}
SVC = ("svc4", "tfidf", "distort")
# V28's settings. "single" and "group" are passages alone or with others in the found prompt groups.
V28 = {
    "native_single": 0.40,
    "native_group": 0.40,
    "joint_single": 0.60,
    "joint_group": 0.60,
    "twin": 0.15,
    "w_r27": 1.0,
    "w_svc": 1.0,
    "w_deb": 1.0,
    "gamma": 0.0,
    "readers": "v24",
}
GRID = {
    "readers": ["v24", "v23"],
    "joint_group": [0.3, 0.45, 0.6, 0.7, 0.8],
    "joint_single": [0.3, 0.45, 0.6, 0.7, 0.8],
    "native_group": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
    "native_single": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
    "w_r27": [0.5, 0.75, 1.0, 1.5, 2.0],
    "w_svc": [0.0, 0.5, 1.0, 1.5],
    "w_deb": [0.0, 0.5, 1.0, 1.5],
    "twin": [0.0, 0.15, 0.3, 0.5],
    "gamma": [0.0, 0.25, 0.45, 0.7],
}
VARIANTS = {"v24": [""], "v23": ["_v23"], "v24+v23": ["", "_v23"], "v24+rev": ["", "_rev"]}
VARIANTS["v24+v23+rev"] = ["", "_v23", "_rev"]


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def sinkhorn_scores(P, target, strength=0.30, steps=100):
    """V28's decide_scores with its row and column updates kept as two vectors (same result, faster)."""
    r, c = np.ones(len(P)), np.zeros(18)
    for _ in range(steps):
        last, c = c, len(P) * target / np.clip(P.T @ r, 1e-300, None)
        r = 1.0 / np.clip(P @ c, 1e-300, None)
        if np.abs(c - last).max() <= 1e-13 * c.max():
            break  # converged: further steps change nothing
    Q = P * r[:, None] * c
    return (1 - strength) * np.log(P + 1e-12) + strength * np.log(Q + 1e-12)


@lru_cache(maxsize=4)
def _assignments(k):
    """Every way to give k answers k different authors, and the one-hot table of each position."""
    tuples = np.array(list(itertools.permutations(range(18), k)))
    return tuples, [np.eye(18)[tuples[:, i]] for i in range(k)]


def _enumerated(logp):
    """Marginals for (groups, k, 18) log-probabilities by listing every assignment. Slow, always exact."""
    k = logp.shape[1]
    tuples, onehot = _assignments(k)
    score = sum(logp[:, i][:, tuples[:, i]] for i in range(k))
    weight = np.exp(score - score.max(1, keepdims=True))
    return np.stack([weight @ onehot[i] for i in range(k)], 1) / weight.sum(1)[:, None, None]


def _closed_form(logp):
    """The same marginals from sums over distinct authors, with one author c left out at a time."""
    p, k = np.exp(logp), logp.shape[1]
    out = np.empty_like(p)

    def left(
        *rows,
    ):  # sum over authors other than c of the product of these answers' probabilities
        q = np.prod(p[:, list(rows)], axis=1)
        return q.sum(1, keepdims=True) - q

    for i in range(k):
        rest = [j for j in range(k) if j != i]
        total = np.prod([left(j) for j in rest], axis=0)
        if k == 3:
            total = total - left(*rest)
        if k == 4:
            a, b, c = rest
            total = total - left(a, b) * left(c) - left(a, c) * left(b) - left(b, c) * left(a)
            total = total + 2 * left(a, b, c)
        out[:, i] = p[:, i] * np.maximum(total, 0)
    return out


def distinct_authors(logp, groups):
    """Log-marginals when the answers of one prompt group of 2 to 4 have different authors."""
    out, size = logp.copy(), np.bincount(groups, minlength=int(groups.max()) + 1)[groups]
    for k in (2, 3, 4):
        rows = np.flatnonzero(size == k)
        rows = rows[np.argsort(groups[rows], kind="stable")].reshape(-1, k)
        if not len(rows):
            continue
        marginal = _closed_form(logp[rows])
        mass = marginal.sum(2, keepdims=True)
        marginal = marginal / np.maximum(mass, 1e-300)
        # answers that nearly all claim one author leave little mass, and the sums above lose digits
        weak = np.flatnonzero(mass.min(axis=(1, 2)) < 1e-4)
        for part in np.array_split(weak, len(weak) // 64 + 1):
            if len(part):
                marginal[part] = _enumerated(logp[rows[part]])
        out[rows] = np.log(np.maximum(marginal, 1e-15))
    return out


class Panel:
    """The saved member outputs, and V28's decision as a function of its weights."""

    def __init__(self, folder: Path):
        base = np.load(folder / "base.npz")
        self.labels = base["labels"].astype(str)
        self.ids = base["ids"].astype(str)
        truth = pd.read_parquet(folder / "truth.parquet")
        assert truth.id.tolist() == self.ids.tolist(), "truth and predictions differ in row order"
        self.truth = truth
        self.y = np.array([self.labels.tolist().index(m) for m in truth.model])
        self.votes = {k[4:]: base[k] for k in base.files if k.startswith("vote")}
        self.groups = base["groups"]
        size = np.bincount(self.groups)[self.groups]
        self.grouped = size >= 2
        self.failed = base["failed"].astype(str).tolist()
        self.kernel_blend, self.train_counts = base["blend"], base["train_counts"]
        self.readers = {f.stem[7:]: dict(np.load(f)) for f in folder.glob("reader_*.npz")}
        native = np.load(folder / "native.npz")
        self.native, self.finite = native["lp"], native["finite"]
        final = np.load(folder / "final_logits.npz")
        assert final["ids"].astype(str).tolist() == self.ids.tolist()
        self.kernel_pred = final["logits"].argmax(1)
        self.panel_counts = np.bincount(self.y, minlength=18)
        self.cache = {}

    def variants(self, extra: bool) -> list[str]:
        names = list(VARIANTS) if extra else ["v24", "v23"]
        have = set(self.readers)
        return [v for v in names if all(r + s in have for r in READER_W for s in VARIANTS[v])]

    def blend(self, cfg):
        """The votes and the joint readers, before native Q8: infer.py's blend and bicl_mix."""
        scale = {"r27": cfg["w_r27"], "deb": cfg["w_deb"], **dict.fromkeys(SVC, cfg["w_svc"])}
        total = sum(v * scale[k] for k, v in self.votes.items())
        logp = np.maximum(log_softmax(total / len(self.votes)), np.log(1e-15))
        joint = 0.0
        for suffix in VARIANTS[cfg["readers"]]:
            for name, w in READER_W.items():
                r = self.readers[name + suffix]
                z = r["plain"] + cfg["twin"] * np.where(r["multi"][:, None], r["cent"], 0.0)
                joint = joint + w * log_softmax(z)
        joint = joint / sum(READER_W.values()) / len(VARIANTS[cfg["readers"]])
        share = np.where(self.grouped, cfg["joint_group"], cfg["joint_single"])[:, None]
        return log_softmax((1 - share) * logp + share * joint)

    def scores(self, cfg, counts=None):
        out = self.plain_scores(cfg, counts)
        if cfg["gamma"] > 0:
            out = (1 - cfg["gamma"]) * out + cfg["gamma"] * distinct_authors(out, self.groups)
        return out

    def plain_scores(self, cfg, counts=None):
        logp = np.maximum(self.blend(cfg), np.log(1e-15))
        share = np.where(self.grouped, cfg["native_group"], cfg["native_single"])
        share = (share * self.finite)[:, None]
        prior = (self.panel_counts if counts is None else counts) + 1.0
        prior = prior / prior.sum()
        out = 0.0
        for lp in self.native:
            P = np.exp(log_softmax((1 - share) * logp + share * lp))
            marginal = np.clip(P.mean(0), 1e-6, None)
            target = np.clip(0.65 * marginal / marginal.sum() + 0.35 * prior, 1e-6, None)
            out = out + np.exp(log_softmax(sinkhorn_scores(P, target / target.sum())))
        return np.log(np.maximum(out / len(self.native), 1e-15))

    def hits(self, cfg):
        key = json.dumps(cfg, sort_keys=True)
        if key not in self.cache:
            self.cache[key] = self.scores(cfg).argmax(1) == self.y
        return self.cache[key]

    def recall(self, hits, rows):
        return pd.Series(hits[rows]).groupby(self.y[rows]).mean()

    def score(self, hits, rows):
        return float(self.recall(hits, rows).mean())


def check_parity(panel: Panel) -> dict:
    blend = np.exp(panel.blend(V28))
    pred = panel.scores(V28, panel.train_counts).argmax(1)
    result = {
        "largest_probability_difference": float(abs(blend - panel.kernel_blend).max()),
        "decisions_that_differ": int((pred != panel.kernel_pred).sum()),
    }
    assert result["largest_probability_difference"] < 1e-6, result
    assert result["decisions_that_differ"] == 0, result
    return result


def check_gate(panel: Panel) -> dict:
    rows = (panel.truth.source == "kirderf").to_numpy()
    alone = {k: v["plain"] for k, v in panel.readers.items()} | panel.votes
    out = {k: round(panel.score(v.argmax(1) == panel.y, rows), 4) for k, v in alone.items()}
    missed = [k for k, v in GATE.items() if k not in out or abs(out[k] - v) > GATE_TOL]
    return {"alone_on_kirderf": out, "reported": GATE, "tolerance": GATE_TOL, "missed": missed}


def tune(panel: Panel, rows, variants) -> dict:
    """Coordinate search from V28's settings; a step must gain, so ties keep V28's value."""
    cfg = dict(V28)
    best = panel.score(panel.hits(cfg), rows)
    for _ in range(3):
        before = dict(cfg)
        for knob, values in GRID.items():
            for value in variants if knob == "readers" else values:
                new = panel.score(panel.hits(cfg | {knob: value}), rows)
                if new > best + 1e-9:
                    best, cfg = new, cfg | {knob: value}
        if cfg == before:
            break
    return cfg


def paired(panel: Panel, new, old, draws=1000, seed=0) -> dict:
    """Gain in balanced accuracy and in each class, with a paired bootstrap over prompts."""
    codes = pd.factorize(panel.truth.prompt_id)[0]
    n, classes = codes.max() + 1, np.unique(panel.y)
    count, delta = np.zeros((2, n, 18))
    np.add.at(count, (codes, panel.y), 1)
    np.add.at(delta, (codes, panel.y), new.astype(float) - old)
    rng = np.random.default_rng(seed)
    times = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    per_class = (times @ delta)[:, classes] / np.maximum((times @ count)[:, classes], 1)
    gain = delta.sum(0)[classes] / count.sum(0)[classes]
    boot, se = per_class.mean(1), per_class.std(0)
    names = panel.labels[classes]
    return {
        "gain": round(float(gain.mean()), 4),
        "se": round(float(boot.std()), 4),
        "ci95": np.percentile(boot, [2.5, 97.5]).round(4).tolist(),
        "class_gain": {m: round(float(g), 4) for m, g in zip(names, gain)},
        "classes_hurt": [m for m, g, s in zip(names, gain, se) if g < -0.03 and g < -2 * s],
        "classes_to_watch": [m for m, g in zip(names, gain) if g < -0.03],
        "answers_changed": round(float((new != old).mean()), 4),
    }


def halves(panel: Panel, seed=0):
    """0 or 1 for every passage; a prompt is never in both."""
    prompts = np.unique(panel.truth.prompt_id)
    half = np.random.default_rng(seed).permutation(len(prompts)) % 2
    return half[np.searchsorted(prompts, panel.truth.prompt_id)]


def search(folder, variants, half) -> dict:
    """Tune on one half (0 or 1) or on everything (None); a process of its own for each search."""
    panel = Panel(Path(folder))
    rows = np.ones(len(panel.y), bool) if half is None else halves(panel) == half
    return tune(panel, rows, variants)


def study(panel: Panel, variants, tuned) -> dict:
    """Judge the settings that ``search`` found on half 0, on half 1 and on everything."""
    side = halves(panel)
    every = np.ones(len(side), bool)
    base = panel.hits(V28)
    configs = tuned[:2]
    crossed = np.where(side == 1, panel.hits(configs[0]), panel.hits(configs[1]))
    test = paired(panel, crossed, base)
    final = tuned[2]
    changed = {k: v for k, v in final.items() if v != V28[k]}
    adopt = bool(test["gain"] >= 2 * test["se"] > 0 and not test["classes_hurt"] and changed)
    hits = panel.hits(final)
    size = panel.truth.group_size.to_numpy()
    kirderf = (panel.truth.source == "kirderf").to_numpy()
    subsets = {f"answers per prompt {k}": size == k for k in np.unique(size)}
    subsets |= {"kirderf": kirderf, "colton": ~kirderf}
    return {
        "readers_allowed": variants,
        "cross_fitted": test,
        "tuned_on_half": [{k: v for k, v in c.items() if v != V28[k]} for c in configs],
        "tuned_on_all": changed,
        "in_sample": {
            "v28": round(panel.score(base, every), 4),
            "tuned": round(panel.score(hits, every), 4),
        },
        "without_each_change": {
            k: round(
                panel.score(hits, every) - panel.score(panel.hits(final | {k: V28[k]}), every), 4
            )
            for k in changed
        },
        "subsets_v28_tuned": {
            k: [round(panel.score(h, rows), 4) for h in (base, hits)]
            for k, rows in subsets.items()
            if rows.any()
        },
        "adopt": adopt,
    }


@app.command()
def main(
    folder: str = typer.Option(str(INTERIM_DATA_DIR / "v28_fresh_panel_out" / "panel")),
    tag: str = typer.Option("v28_fresh_panel_tune"),
    out_dir: str = typer.Option(str(REPORTS_DIR)),
) -> None:
    panel = Panel(Path(folder))
    if panel.failed:
        raise SystemExit(f"base members failed in the kernel: {panel.failed}; nothing tuned")
    report = {"passages": len(panel.y), "parity": check_parity(panel), "gate": check_gate(panel)}
    path = Path(out_dir) / f"{tag}.json"
    if not report["gate"]["missed"]:
        allowed = {"free": panel.variants(extra=False), "extra": panel.variants(extra=True)}
        if allowed["extra"] == allowed["free"]:
            del allowed["extra"]
        jobs = [(folder, v, half) for v in allowed.values() for half in (0, 1, None)]
        with ProcessPoolExecutor(min(len(jobs), max(2, (os.cpu_count() or 4) // 2))) as pool:
            tuned = list(pool.map(search, *zip(*jobs)))
        for i, (name, variants) in enumerate(allowed.items()):
            report[name] = study(panel, variants, tuned[3 * i : 3 * i + 3])
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["gate"]["missed"]:
        raise SystemExit(f"GATE MISSED {report['gate']['missed']}: find the cause, tune nothing")
    for name in ("free", "extra"):
        if name in report:
            r = report[name]
            verdict = "ADOPT" if r["adopt"] else "keep V28's weights"
            print(f"{name}: cross-fitted gain {r['cross_fitted']['gain']:+.4f}", end=" ")
            print(f"(SE {r['cross_fitted']['se']:.4f}): {verdict} {r['tuned_on_all']}")


if __name__ == "__main__":
    app()
