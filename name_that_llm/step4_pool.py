"""The capped clean pool for step 4 of references/2026-12-02-top10-zero-budget-plan.md (section 22).

Step 4 retrains the 14B LoRA (and ModernBERT-large) on more unique passages than the 186,000 the old
14B saw. The pool, as agreed in sections 20 to 22 of the plan:

* Open Pool v18, with kimi-k3 rows kept only where ``gen_reasoning == "high"`` (as in step 3's
  pool B), coiland1's 14,202 Claude passages on new prompts (``newauth_cg``, CC0), adisak's 2,258
  high-reasoning Kimi passages (``kimi_reasoning``, CC BY 4.0) and markbarney's 12,968 mb2k passages
  (CC BY-SA 4.0; none of its 2,000 prompts is a training prompt). Loaded by
  ``step3_pool.new_data`` plus mb2k, duplicates of a text dropped.
* Rows with ``flag_kb_proxy_after_ruling`` dropped (22,941 pool rows): made through Kaggle's
  Benchmarks proxy after staff's ruling of 28-29 October (forum topic 752084), a case staff have not
  answered. A text is dropped wherever it appears if any pool row holding it is flagged.
* At most 13,000 passages per label, the cap of the earlier pools (12,000) raised to fit the new
  data. Within a label every newauth_cg, kimi_reasoning and mb2k row is kept and the rest of the cap
  is filled with Open Pool rows drawn uniformly, without style weights. gemini-3.7-flash (6,959) and
  the other labels under the cap give all they have.

Result: 244,230 unique passages available, 206,188 after the cap (210,129 with the after-ruling
rows kept). Writes ``data/interim/step4/pool_capped.parquet`` (text, model, source), which the
training notebooks read from a private Kaggle dataset (cfg ``pool_sample_path``), and
``reports/step4_pool_counts.json``.

With ``--draw match_weight`` the rest of each label's cap is filled by ``match_weight`` instead
(weighted sampling without replacement, keys ``u ** (1 / w)``), as ModernBERT v17 drew its Open
Pool rows in ``modernbert_ddp.build_stage1_dataframe``. This is ModernBERT-large's pool for step 4
(plan sections 25 and 29): only the data changes from v17, not how it is drawn. The KEEP_ALL rows,
the cap, the seed and the after-ruling drop are the same, so the two pools differ only in which
Open Pool rows fill the 9 capped labels. Writes ``pool_capped_match_weight.parquet`` and
``reports/step4_pool_counts_match_weight.json``; ``step4_blend.pool_by_label`` makes the same draw.

    uv run python -m name_that_llm.step4_pool
    uv run python -m name_that_llm.step4_pool --draw match_weight
"""

import json

import numpy as np
import pandas as pd
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, PROJ_ROOT, RAW_DATA_DIR
from name_that_llm.step3_pool import NEW_POOL, new_data

app = typer.Typer()

MB2K = EXTERNAL_DATA_DIR / "mb2k" / "passages.csv"
KEEP_ALL = ("newauth_cg", "kimi_reasoning", "mb2k")
DRAWS = ("uniform", "match_weight")
OUT = INTERIM_DATA_DIR / "step4"


def available(labels: set[str]) -> tuple[pd.DataFrame, int]:
    """Every usable passage, and how many distinct texts the after-ruling drop removed."""
    pool = pd.read_parquet(NEW_POOL, columns=["text", "flag_kb_proxy_after_ruling"])
    after_ruling = set(pool.text[pool.flag_kb_proxy_after_ruling.astype(bool)])
    mb = pd.read_csv(MB2K).assign(source="mb2k")[["text", "model", "source"]]
    d = pd.concat([new_data(labels), mb], ignore_index=True)
    d = d[d.model.isin(labels) & d.text.notna()].drop_duplicates("text", ignore_index=True)
    drop = d.text.isin(after_ruling)
    return d[~drop].reset_index(drop=True), int(drop.sum())


def capped_sample(d: pd.DataFrame, cap: int, seed: int, draw: str = "uniform") -> pd.DataFrame:
    """Per label: every KEEP_ALL row, then Open Pool rows up to ``cap``, drawn uniformly or, with
    ``draw="match_weight"``, by ``d.match_weight`` (missing weights count as 1)."""
    assert draw in DRAWS, draw
    parts = []
    for i, (label, g) in enumerate(d.groupby("model")):
        keep = g[g.source.isin(KEEP_ALL)]
        assert len(keep) <= cap, f"{label}: {len(keep)} kept rows exceed the cap {cap}"
        rest = g[~g.source.isin(KEEP_ALL)]
        rng = np.random.default_rng([seed, i])
        if draw == "uniform":
            order = rng.permutation(len(rest))
        else:
            w = rest.match_weight.fillna(1.0).clip(lower=1e-6).to_numpy()
            order = np.argsort(-(rng.random(len(rest)) ** (1.0 / w)))
        parts += [keep, rest.iloc[order[: cap - len(keep)]]]
    return pd.concat(parts, ignore_index=True)[["text", "model", "source"]]


@app.command()
def main(
    cap: int = 13_000,
    seed: int = 12,
    draw: str = typer.Option("uniform", help="uniform or match_weight"),
):
    train = pd.read_csv(RAW_DATA_DIR / "train.csv")
    labels, train_texts = set(train.model), set(train.text.str.strip())

    d, n_dropped = available(labels)
    if draw == "match_weight":
        mw = pd.read_parquet(NEW_POOL, columns=["text", "match_weight"]).drop_duplicates("text")
        d = d.merge(mw, on="text", how="left")
    s = capped_sample(d, cap, seed, draw)
    assert not s.text.str.strip().isin(train_texts).any(), "the pool holds train.csv text"
    assert set(s.model) == labels and s.text.is_unique
    assert s.model.value_counts().max() <= cap

    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "" if draw == "uniform" else f"_{draw}"
    path = OUT / f"pool_capped{suffix}.parquet"
    s.to_parquet(path, index=False)
    report = {
        "cap_per_label": cap,
        "seed": seed,
        "draw": draw,
        "after_ruling_texts_dropped": n_dropped,
        "rows": len(s),
        "per_label": s.model.value_counts().sort_index().to_dict(),
        "per_source": s.source.value_counts().to_dict(),
        "available": {
            "rows": len(d),
            "per_label": d.model.value_counts().sort_index().to_dict(),
            "per_source": d.source.value_counts().to_dict(),
        },
    }
    rpath = PROJ_ROOT / "reports" / f"step4_pool_counts{suffix}.json"
    rpath.write_text(json.dumps(report, indent=1) + "\n")
    print(f"cap {cap}: {len(s):,} of {len(d):,} rows ({n_dropped:,} after-ruling texts dropped)")
    print(f"-> {path}; counts in {rpath}")


if __name__ == "__main__":
    app()
