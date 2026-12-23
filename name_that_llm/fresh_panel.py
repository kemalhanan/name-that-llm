"""Build a test-like set of labelled passages newer than every model in V28.

The public readers were trained on train.csv and on public pools up to early December 2026, so their
scores on those passages say nothing. Two CC0 sets are newer:

- kirderf/ntl-proxy-gens: the rows created from 2026-12-12 on, 12 classes, mostly low reasoning effort;
- coltondowning/ntl-passages-non-claude-classes (2026-12-17): 12 classes, minimal reasoning effort.

Together they cover 16 of 18 classes. claude-fable-5 and qwen3.8-max are in neither.

Both hold up to 12 answers to each prompt. The hidden test seems to hold about one to three, and a
joint reader gains from every extra answer, so the raw sets would flatter it. ``build_panel`` therefore
splits each prompt's answers into groups of one to four and gives the groups of one prompt different
"draws". Prompt groups are later searched inside a draw only, as if each draw were its own small test set.
SIZE_SHARE is our assumption about the test, so read results by group size as well.

Copied into the notebook by ``kaggle_fresh_panel.py``: standard library, numpy and pandas only.
"""

from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd

FIRST_DAY = "2026-12-12"  # the newest checkpoint in V28 was uploaded on 2026-12-04
SIZE_SHARE = {1: 0.45, 2: 0.30, 3: 0.15, 4: 0.10}  # share of passages in groups of each size


def load_fresh(kirderf_csv, colton_csv) -> pd.DataFrame:
    k = pd.read_csv(kirderf_csv, low_memory=False)
    created = pd.to_datetime(k.created, errors="coerce", utc=True, format="mixed")
    k = k[(created >= FIRST_DAY) & (k.passed_filter.astype(str) == "True")]
    c = pd.read_csv(colton_csv)
    rows = pd.concat(
        [
            pd.DataFrame(
                {"model": d.model, "text": d.text, "prompt_id": name + ":" + d.prompt_id}
            ).assign(source=name)
            for name, d in (("kirderf", k), ("colton", c))
        ],
        ignore_index=True,
    )
    # the host's passages hold no line breaks
    rows["text"] = [re.sub(r"\s*\n\s*", " ", str(t)).strip() for t in rows.text]
    rows = rows[rows.text.str.len() > 0].drop_duplicates("text")
    return rows.drop_duplicates(["prompt_id", "model"]).reset_index(drop=True)


def split_groups(rows: pd.DataFrame, rng) -> pd.DataFrame:
    """Give every passage a draw; the passages of one prompt in one draw are its test-like group."""
    sizes = np.array(list(SIZE_SHARE))
    p = np.array(list(SIZE_SHARE.values())) / sizes
    p /= p.sum()
    draws = int(rows.groupby("prompt_id").size().max())
    draw = np.empty(len(rows), dtype=np.int64)
    for idx in rows.groupby("prompt_id").indices.values():
        idx, free, start = rng.permutation(idx), rng.permutation(draws), 0
        for d in free:
            if start >= len(idx):
                break
            size = int(rng.choice(sizes, p=p))
            draw[idx[start : start + size]] = d
            start += size
        assert start >= len(idx)
    return rows.assign(draw=draw)


def build_panel(data_dir, out_dir, kirderf_csv, colton_csv, max_rows=7000, seed=20261223):
    """Write out_dir/{train,test}.csv, truth.parquet and draw.npy; return the truth table."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(Path(data_dir) / "train.csv")
    shutil.copyfile(Path(data_dir) / "train.csv", out_dir / "train.csv")
    rows = load_fresh(kirderf_csv, colton_csv)
    assert set(rows.model) <= set(train.model), set(rows.model) - set(train.model)
    rows = rows[~rows.text.isin(train.text)].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    # over the limit: drop whole kirderf prompts, since the other set alone covers four classes
    order = rng.permutation(np.unique(rows.prompt_id[rows.source == "kirderf"]))
    size = rows.prompt_id.value_counts()
    room = max_rows - int((rows.source != "kirderf").sum())
    keep = set(order[np.cumsum(size[order].to_numpy()) <= room])
    rows = rows[(rows.source != "kirderf") | rows.prompt_id.isin(keep)].reset_index(drop=True)
    rows = split_groups(rows, rng)
    rows = rows.iloc[rng.permutation(len(rows))].reset_index(drop=True)
    rows.insert(0, "id", [f"{x:012x}" for x in rng.choice(2**47, len(rows), replace=False)])
    rows["group_size"] = rows.groupby(["prompt_id", "draw"]).id.transform("size")
    rows[["id", "text"]].to_csv(out_dir / "test.csv", index=False)
    truth = rows.drop(columns="text")
    truth.to_parquet(out_dir / "truth.parquet", index=False)
    np.save(out_dir / "draw.npy", rows.draw.to_numpy())
    print(
        f"fresh panel: {len(rows)} passages, {rows.prompt_id.nunique()} prompts, "
        f"{rows.model.nunique()} classes, {rows.draw.nunique()} draws, passages by group size "
        f"{rows.group_size.value_counts(normalize=True).sort_index().round(3).to_dict()}",
        flush=True,
    )
    return truth
