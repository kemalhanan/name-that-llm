"""Judge step 3 of references/2026-12-02-top10-zero-budget-plan.md: does the new data help the 4B?

Reads the out-of-fold logits of the step-3 runs (``ntl-lora-4b-step3{a,b,c}`` on Kaggle; download
each kernel's ``lora_out_4b_step3*/oof_logits.parquet`` into ``data/interim/lora4b_step3{a,b,c}/``)
and compares them on the plain out-of-fold balanced accuracy, with no prompt groups:

* B - A: the new data alone (100,000 passages each, one stage-1 pass).
* C - B: the second stage-1 pass.
* C - A: the combined check. **Stop rule:** go on to step 4 only if C beats A by 0.015 or more and
  the 95% range (paired prompt bootstrap) stays above zero.

Log-loss is printed as a second opinion. All runs must use the same prompt-grouped folds.

    uv run python -m name_that_llm.modeling.step3_compare

Writes ``reports/step3_compare.json``.
"""

import json

import numpy as np
import pandas as pd
import typer

from name_that_llm.config import INTERIM_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from name_that_llm.modeling.calibrated_blend import make_prompt_bootstrap, nll_score
from name_that_llm.modeling.postprocess import balanced_accuracy

app = typer.Typer()

GAIN = 0.015  # the stop rule's minimum gain of C over A
PAIRS = (("B", "A", "new data"), ("C", "B", "second pass"), ("C", "A", "combined (stop rule)"))


@app.command()
def main(draws: int = 2000):
    train = pd.read_csv(RAW_DATA_DIR / "train.csv")
    ids = train.id.to_numpy()
    runs, labels, fold = {}, None, None
    for r in "ABC":
        path = INTERIM_DATA_DIR / f"lora4b_step3{r.lower()}" / "oof_logits.parquet"
        if not path.exists():
            print(f"run {r}: {path} missing, skipped")
            continue
        d = pd.read_parquet(path).set_index("id").loc[ids]
        assert (d.fold >= 0).all(), f"{path}: some passages have no out-of-fold logits"
        if labels is None:
            labels = [c for c in d.columns if c not in ("model", "fold")]
            fold = d.fold.to_numpy()
        assert np.array_equal(d.fold.to_numpy(), fold), f"{path}: other folds than run A"
        runs[r] = d[labels].to_numpy(float)
    assert runs, "no step-3 run found"
    y = train.model.map({m: i for i, m in enumerate(labels)}).to_numpy()
    k = len(labels)
    boot = make_prompt_bootstrap(np.unique(train.prompt_id, return_inverse=True)[1], draws)
    pred = {r: z.argmax(1) for r, z in runs.items()}

    def ba(r, i=slice(None)):
        return balanced_accuracy(y[i], pred[r][i], k)

    out = {"runs": {}, "pairs": {}, "gain_needed": GAIN}
    for r, z in runs.items():
        out["runs"][r] = {"balanced_accuracy": round(ba(r), 4), "log_loss": nll_score(z, y)}
        print(f"run {r}: balanced accuracy {ba(r):.4f}, log-loss {out['runs'][r]['log_loss']:.4f}")
    for new, old, what in PAIRS:
        if new not in runs or old not in runs:
            continue
        d = np.array([ba(new, i) - ba(old, i) for i in boot])
        lo, hi = np.quantile(d, [0.025, 0.975])
        row = {"what": what, "gain": round(ba(new) - ba(old), 4), "lo": round(lo, 4)}
        row["hi"] = round(hi, 4)
        out["pairs"][f"{new}-{old}"] = row
        print(f"{new} - {old} ({what}): {row['gain']:+.4f} (95% range {lo:+.4f} to {hi:+.4f})")
    if "C-A" in out["pairs"]:
        p = out["pairs"]["C-A"]
        out["go_on"] = bool(p["gain"] >= GAIN and p["lo"] > 0)
        print("stop rule:", "PASS, go on to step 4" if out["go_on"] else "FAIL, stop")
    path = REPORTS_DIR / "step3_compare.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    app()
