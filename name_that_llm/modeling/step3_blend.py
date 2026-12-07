"""Do the step-3 4B runs add anything to V18? (step 3 of the 2026-12-02 plan)

Run D (Qwen3-Embedding-4B, last-token reading) failed its own pass mark against run B, but it
answers differently from our 4Bs. What decides a member is the whole blend. This adds each
candidate to V18 before the GLM step, exactly as ``honest_readers.py`` added the public readers:
weight and temperature chosen inside the other folds, paired prompt-bootstrap interval, then the
three test-like checks with the weights picked per fold.

Candidates: run C, run D, C and D together (equal split), and our old ``4b-full`` as a control,
which is not in V18. If the control gains as much as D, D adds nothing a 4B would not.

Second check (2026-12-07 review): V18's own weights stay fixed above, so a new member cannot take
weight from one it overlaps. Here every weight and temperature is refitted by log-loss inside the
other folds (``nested_cv_base_calibration``), with each candidate added, or put in the 14B's place,
and the GLM step applied after. Each is compared with V18 refitted the same way. Swapping weaker
members into the 14B's place also shows how much V18 moves when that one member changes, and
dropping each member in turn shows what each is worth. Score after the GLM step only resolves Q8
(dropping it costs 0.017); log-loss resolves all but the SVM, so read both.

Needs ``data/interim/lora4b_step3{c,d}/oof_logits.parquet`` (see ``step3_compare.py``) and V18's
inputs, as ``honest_readers.py`` does.

    uv run python -m name_that_llm.modeling.step3_blend

Writes ``reports/step3_blend_v18.json``.
"""

import json

from loguru import logger
import numpy as np
import pandas as pd
import typer

from name_that_llm.config import INTERIM_DATA_DIR, REPORTS_DIR
from name_that_llm.modeling.calibrated_blend import (
    STRESS_STRUCTURES,
    calibrate_native_rows,
    fit_temperature,
    make_prompt_bootstrap,
    nested_cv_base_calibration,
    paired_ci,
)
from name_that_llm.modeling.honest_readers import V18Parts
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.testlike import log_softmax

app = typer.Typer()

RUNS = {"C": "lora4b_step3c", "D": "lora4b_step3d", "old 4b-full": "lora4b_full"}
V18_MEMBERS = ["svm", "q14", "mbert", "q8", "wemm4"]


def load_run(v: V18Parts, folder: str) -> np.ndarray:
    d = pd.read_parquet(INTERIM_DATA_DIR / folder / "oof_logits.parquet").set_index("id")
    d = d.loc[v.ids]
    assert np.array_equal(d.fold.to_numpy(), v.fold), f"{folder}: other folds than V18's 14B"
    return log_softmax(d[v.labels].to_numpy(float))


def glm_step(v: V18Parts, lp: np.ndarray) -> np.ndarray:
    """V18's GLM step on all of train.csv: add the GLM delta to the 30% most GLM-like rows."""
    z = log_softmax(lp)
    sel = np.argsort(-np.exp(z)[:, v.glm].sum(1), kind="stable")[: round(0.30 * len(z))]
    z[sel] += v.delta[sel]
    return z.argmax(1)


def calibrated_rows(v: V18Parts, lp: np.ndarray) -> np.ndarray:
    """Per-passage log-loss after one temperature per fold, fitted on the other folds."""
    out = np.zeros(len(v.y))
    for f in range(5):
        te = v.fold == f
        a = fit_temperature(lp[~te], v.y[~te])
        out[te] = -log_softmax(a * lp[te])[np.arange(te.sum()), v.y[te]]
    return out


def mean_ci(d: np.ndarray, boot: list) -> list[float]:
    """Mean of a per-passage difference and its 95% paired prompt-bootstrap range."""
    s = np.array([d[i].mean() for i in boot])
    return [round(float(x), 4) for x in (d.mean(), *np.quantile(s, [0.025, 0.975]))]


def refit_check(v: V18Parts, cand: dict, boot: list) -> dict:
    """Refit all weights by log-loss inside the other folds; add, swap in or drop members.

    Section 19 of the plan (2026-12-07) added: every member dropped in turn, runs A and B in the
    14B's place (to split C's lead there into new data and second pass), log-loss ranges, and the
    correlation of each 4B's per-passage calibrated log-loss with V18's members."""
    rows = np.arange(len(v.y))
    members = dict(v.lp)
    for n in v.native:
        members[n] = calibrate_native_rows(v.native[n], rows, rows, False)
    members |= {name: cand[name] for name in RUNS}
    members["8b-full"] = load_run(v, "lora8b_full")
    members["A"], members["B"] = load_run(v, "lora4b_step3a"), load_run(v, "lora4b_step3b")
    ba = lambda p: balanced_accuracy(v.y, p, v.k)
    sets = {"V18 refitted": V18_MEMBERS}
    sets |= {f"+ {name}": V18_MEMBERS + [name] for name in RUNS}
    sets["+ C + D"] = V18_MEMBERS + ["C", "D"]
    swaps = ("8b-full", "old 4b-full", "A", "B", "C", "D")
    for name in swaps:
        sets[f"{name} in the 14B's place"] = [m if m != "q14" else name for m in V18_MEMBERS]
    for name in V18_MEMBERS:
        sets[f"{name} dropped"] = [m for m in V18_MEMBERS if m != name]
    out, base, row_ll = {}, None, {}
    for name, ms in sets.items():
        r = nested_cv_base_calibration(members, ms, v.y, v.fold)
        pred = glm_step(v, r["oof_lp"])
        row_ll[name] = -r["oof_lp"][rows, v.y]
        row = {
            "before_glm": round(ba(r["oof_lp"].argmax(1)), 4),
            "after_glm": round(ba(pred), 4),
            "log_loss": round(r["oof_nll"], 4),
            "mean_weights": r["mean_w_eff"],
        }
        if base is None:
            base = (pred, name)
        else:
            row["change"] = paired_ci(v.y, pred, base[0], v.k, boot)
            row["log_loss_change"] = mean_ci(row_ll[name] - row_ll[base[1]], boot)
        if name.endswith("place"):
            m = name.split(" in")[0]
            row["member_calibrated_log_loss"] = round(
                float(calibrated_rows(v, members[m]).mean()), 4
            )
        out[name] = row
        logger.info(f"refit, {name}: {row}")
    out["14B member_calibrated_log_loss"] = round(
        float(calibrated_rows(v, members["q14"]).mean()), 4
    )
    place = lambda m: row_ll[f"{m} in the 14B's place"]
    out["swap_against_swap_log_loss"] = {
        "C - old 4b-full": mean_ci(place("C") - place("old 4b-full"), boot),
        "C - 8b-full": mean_ci(place("C") - place("8b-full"), boot),
        "B - A (new data)": mean_ci(place("B") - place("A"), boot),
        "C - B (second pass)": mean_ci(place("C") - place("B"), boot),
    }
    logger.info(f"refit, swap against swap: {out['swap_against_swap_log_loss']}")
    cal = {m: calibrated_rows(v, members[m]) for m in ("q8", "wemm4", "mbert", "q14", *swaps)}
    out["log_loss_correlation"] = {
        m: {o: round(float(np.corrcoef(cal[m], cal[o])[0, 1]), 3) for o in ("q8", "wemm4", "q14")}
        for m in ("q14", *swaps)
    }
    logger.info(f"refit, correlations: {out['log_loss_correlation']}")
    return out


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    v = V18Parts()
    n = len(v.y)
    rows = np.arange(n)
    plain_native = v.native_lp(rows, rows, False)
    base = v.predict(rows, plain_native)
    ba = lambda p: balanced_accuracy(v.y, p, v.k)
    boot = make_prompt_bootstrap(v.prompt, draws)
    out = {"v18": round(ba(base), 4), "alone": {}, "added": {}}
    logger.info(f"V18 plain {out['v18']}")

    cand = {name: load_run(v, folder) for name, folder in RUNS.items()}
    for name, lp in cand.items():
        out["alone"][name] = round(ba(lp.argmax(1)), 4)
    cand["C + D"] = (cand["C"] + cand["D"]) / 2
    logger.info(f"alone: {out['alone']}")

    weights, temps = (0.0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3), (0.5, 1.0, 1.5, 2.0)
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
    out["refit"] = refit_check(v, cand, boot)
    path = REPORTS_DIR / "step3_blend_v18.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    logger.info(f"wrote {path}")


if __name__ == "__main__":
    app()
