"""Local reference for the submission notebook's SVM replay check (``kaggle_notebook --svm-check``).

There are no saved fold SVMs, and Kaggle serves the newest Open Pool while the local copy is an older
one, so a refit with the pool is comparable only when the pool sample is the same. This fits the SVM
on ``train.csv`` alone without fold 0 (no pool), which does not depend on the pool version, and
stores its fold-0 predictions with fingerprints of ``train.csv`` and of the local pool sample. The
builder copies the file into the notebook. Run it again after changing ``features.py``:

    uv run python -m name_that_llm.modeling.replay_reference

Writes ``reports/replay_svm_fold0.json``.
"""

import hashlib
import json
import time

from loguru import logger
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import GroupKFold
import typer

from name_that_llm.config import RAW_DATA_DIR, REPORTS_DIR
from name_that_llm.dataset import POOL_PATH, load_pool_sample
from name_that_llm.modeling.train import svc_pipeline

app = typer.Typer()

REFERENCE_PATH = REPORTS_DIR / "replay_svm_fold0.json"


def sha_of(values) -> str:
    return hashlib.sha256("\n".join(map(str, values)).encode("utf-8", "surrogatepass")).hexdigest()


@app.command()
def main(n_per_label: int = 2000, pool_seed: int = 0, c: float = 0.5, style_weight: float = 0.2):
    train = pd.read_csv(RAW_DATA_DIR / "train.csv")
    y = train.model.to_numpy(dtype=object)
    tr, va = next(GroupKFold(n_splits=5).split(train.text, y, train.prompt_id))
    t0 = time.time()
    pred = (
        svc_pipeline(c, style_weight).fit(train.text.iloc[tr], y[tr]).predict(train.text.iloc[va])
    )
    seconds = time.time() - t0
    labels = sorted(set(y))
    ba = float(np.mean([np.mean(pred[y[va] == m] == m) for m in labels]))
    pool = load_pool_sample(n_per_label, pool_seed)
    out = {
        "train_ids_sha256": sha_of(train.id),
        "labels": labels,
        "train_only_ba": round(ba, 5),
        "train_only_pred": [labels.index(p) for p in pred],
        "pool_rows": pq.ParquetFile(POOL_PATH).metadata.num_rows,
        "pool_sample_sha256": sha_of(pool.model + "\t" + pool.text),
    }
    REFERENCE_PATH.write_text(json.dumps(out) + "\n", encoding="utf-8")
    logger.info(
        f"train-only fold 0 balanced accuracy {ba:.4f}, {seconds:.0f} s -> {REFERENCE_PATH}"
    )


if __name__ == "__main__":
    app()
