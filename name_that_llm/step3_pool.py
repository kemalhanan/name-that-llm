"""The first-stage training samples for step 3 of references/2026-12-02-top10-zero-budget-plan.md.

Step 3 asks whether newer data helps the 4B LoRA. Runs A and B train the same recipe on 100,000
passages each; only the data differs:

* **A (old):** our local Open Pool v12 copy (211,369 rows), drawn by ``match_weight`` exactly as
  every earlier LoRA run drew it (``lora_ddp.sample_pool``).
* **B (new):** Open Pool v18 (245,586 rows), plus coiland1's 14,202 Claude passages on new prompts
  (``coiland1/ntl-newauth-cg``, CC0; its 749 answers to the 150 training prompts are dropped, and so
  are its Gemini rows) and adisak's 2,258 high-reasoning Kimi passages
  (``adisak/kimi-k3-reasoning-passages``, CC BY 4.0). kimi-k3 rows of the pool are kept only where
  ``gen_reasoning == "high"``, as in the clean-pool recipe. Drawn uniformly within each label, with
  no style weights.

Both use one per-label cap, chosen so that A has 100,000 passages; labels with fewer passages give
all they have. Writes ``data/interim/step3/pool_{A,B}.parquet`` (text, model, source) and
``reports/step3_pool_counts.json``. The notebooks read these files from a private Kaggle dataset
instead of drawing their own sample (cfg ``pool_sample_path``).

    uv run python -m name_that_llm.step3_pool
"""

import json

import numpy as np
import pandas as pd
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, PROJ_ROOT, RAW_DATA_DIR
from name_that_llm.lora_ddp import sample_pool

app = typer.Typer()

OLD_POOL = EXTERNAL_DATA_DIR / "open_pool" / "ntl_open_pool.parquet"
NEW_POOL = EXTERNAL_DATA_DIR / "open_pool_v18" / "ntl_open_pool.parquet"
CLAUDE = EXTERNAL_DATA_DIR / "newauth_cg" / "ntl_newauth_cg.csv"
KIMI = EXTERNAL_DATA_DIR / "kimi_reasoning" / "kimi_k3_reasoning_passages.parquet"
OUT = INTERIM_DATA_DIR / "step3"


def cap_for_total(counts: pd.Series, total: int) -> int:
    """The smallest per-label cap whose capped counts sum to at least ``total``."""
    lo, hi = 1, int(counts.max())
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (mid + 1, hi) if counts.clip(upper=mid).sum() < total else (lo, mid)
    return lo


def new_data(labels: set[str]) -> pd.DataFrame:
    pool = pd.read_parquet(NEW_POOL)
    assert len(pool) == 245_586, len(pool)
    is_kimi = pool.model == "kimi-k3"
    pool = pool[~is_kimi | (pool.gen_reasoning.astype(str).str.lower() == "high")]
    pool = pool.assign(source="open_pool_v18")[["text", "model", "source"]]

    claude = pd.read_csv(CLAUDE)
    claude = claude[(claude.source == "claude") & claude.prompt_id.str.startswith("nc_new")]
    claude = claude.assign(source="newauth_cg")[["text", "model", "source"]]

    kimi = pd.read_parquet(KIMI)
    kimi = kimi[kimi.reasoning_effort == "high"].assign(source="kimi_reasoning")
    kimi = kimi[["text", "model", "source"]]

    d = pd.concat([pool, claude, kimi], ignore_index=True)
    d = d[d.model.isin(labels) & d.text.notna()]
    return d.drop_duplicates("text", ignore_index=True)


def uniform_sample(d: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    parts = []
    for i, (_, g) in enumerate(d.groupby("model")):
        rng = np.random.default_rng([seed, i])
        parts.append(g.iloc[rng.permutation(len(g))[: min(cap, len(g))]])
    return pd.concat(parts, ignore_index=True)


@app.command()
def main(total: int = 100_000, seed: int = 8):
    train = pd.read_csv(RAW_DATA_DIR / "train.csv")
    labels, train_texts = set(train.model), set(train.text.str.strip())

    old = pd.read_parquet(OLD_POOL, columns=["text", "model", "match_weight"])
    assert len(old) == 211_369, len(old)
    cap = cap_for_total(old.model.value_counts(), total)
    a = sample_pool(old, cap, seed).assign(source="open_pool_v12")[["text", "model", "source"]]

    new = new_data(labels)
    b = uniform_sample(new, cap, seed)

    OUT.mkdir(parents=True, exist_ok=True)
    report = {"cap_per_label": cap, "seed": seed}
    for name, s in (("A", a), ("B", b)):
        assert not s.text.str.strip().isin(train_texts).any(), f"{name} holds train.csv text"
        assert set(s.model) == labels
        s.to_parquet(OUT / f"pool_{name}.parquet", index=False)
        report[name] = {
            "rows": len(s),
            "per_label": s.model.value_counts().sort_index().to_dict(),
            "per_source": s.source.value_counts().to_dict(),
        }
    report["B_available"] = {
        "rows": len(new),
        "per_label": new.model.value_counts().sort_index().to_dict(),
        "per_source": new.source.value_counts().to_dict(),
    }
    path = PROJ_ROOT / "reports" / "step3_pool_counts.json"
    path.write_text(json.dumps(report, indent=1) + "\n")
    print(f"cap {cap}: A {len(a):,} rows, B {len(b):,} rows -> {OUT}; counts in {path}")


if __name__ == "__main__":
    app()
