"""Build the Kaggle 2x T4 notebook for 5-fold DeBERTa-v3-large clique verifiers.

Trains two 5-fold ``GroupKFold(5)`` within-clique specialists in parallel (GPU 0:
``gpt_core4``, GPU 1: ``claude_5way``) from ``illuminatep/deberta-v3-plain/Transformers/large/1``
and ``muhammadkemalhanan/ntl-step4-pool-mw``, writing OOF clique log-prob parquets and
fold checkpoints to ``/kaggle/working/deberta_clique_5fold``.

    uv run python -m name_that_llm.kaggle_deberta_clique
"""

import inspect
import json
from pathlib import Path

import nbformat as nbf
import typer

from name_that_llm import clique_verifier
from name_that_llm.config import INTERIM_DATA_DIR, PROJ_ROOT

app = typer.Typer()

NOTEBOOK_PATH = PROJ_ROOT / "notebooks" / "kaggle_deberta_clique_5fold.ipynb"
DEFAULT_SLUG = "ntl-deberta-clique-5fold"
DEFAULT_PUSH_DIR = INTERIM_DATA_DIR / "kaggle_push_deberta_clique_5fold"
STEP4_MW_DATASET = "muhammadkemalhanan/ntl-step4-pool-mw"
DEBERTA_MODEL = "illuminatep/deberta-v3-plain/Transformers/large/1"

CLIQUE_WORKER_SOURCE = '''
"""Worker process training Stage-1 + 5-fold Stage-2 DeBERTa clique verifier on 1 GPU."""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import GroupKFold
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clique_verifier as cv


def sample_clique_pool(
    pool_path: str, clique_labels: tuple[str, ...], n_per_label: int, seed: int
) -> pd.DataFrame:
    df = pd.read_parquet(pool_path, columns=["text", "model"])
    df = df[df["model"].isin(clique_labels)].reset_index(drop=True)
    parts = []
    for li, lab in enumerate(clique_labels):
        sub = df[df["model"] == lab]
        if len(sub) <= n_per_label:
            parts.append(sub)
        else:
            rng = np.random.default_rng([seed, li])
            idx = np.sort(rng.choice(len(sub), size=n_per_label, replace=False))
            parts.append(sub.iloc[idx])
    return pd.concat(parts, ignore_index=True)


def main():
    cfg = json.loads(open(sys.argv[1]).read())
    clique_name = sys.argv[2]
    gpu_id = int(sys.argv[3])
    clique_labels = tuple(cv.CLIQUE_SPECS[clique_name])
    k_cls = len(clique_labels)
    lab2idx = {c: i for i, c in enumerate(clique_labels)}

    use_cuda = torch.cuda.is_available() and cfg.get("device", "cuda") != "cpu"
    if use_cuda:
        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
    else:
        dev = torch.device("cpu")

    train_df = pd.read_csv(cfg["train_csv"], dtype={"id": str, "text": str}, keep_default_na=False)
    tok = cv.load_clique_tokenizer(cfg["base_dir"])
    model = cv.CliqueClassifier(
        cfg["base_dir"], n_classes=k_cls, ckpt=bool(cfg.get("ckpt", True)), dropout=0.1
    ).to(dev)

    out_dir = os.path.join(cfg["out_dir"], clique_name)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    if cfg.get("pool_path"):
        pool_df = sample_clique_pool(
            cfg["pool_path"], clique_labels, cfg["s1_n_per_label"], cfg["seed"]
        )
    else:
        pool_df = train_df[train_df["model"].isin(clique_labels)].reset_index(drop=True)
    y_pool = np.array([lab2idx[m] for m in pool_df["model"]], dtype=np.int64)
    print(f"[{clique_name}] Stage 1: {len(pool_df)} pool rows on {dev}", flush=True)
    s1_info = cv.train_clique_stage(
        model,
        tok,
        pool_df["text"].tolist(),
        y_pool,
        prompt_ids=None,
        epochs=cfg["s1_epochs"],
        lr_enc=cfg["s1_lr_enc"],
        lr_head=cfg["s1_lr_head"],
        global_bs=cfg["global_bs"],
        micro_bs=cfg["micro_bs"],
        max_len=cfg["max_len"],
        label_smoothing=0.03,
        pair_w=0.0,
        max_steps=cfg.get("s1_max_steps"),
        seed=cfg["seed"],
        device=dev,
    )
    cv.save_clique_checkpoint(model, os.path.join(out_dir, "stage1"), {"s1": s1_info})
    s1_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(train_df["text"], train_df["model"], train_df["prompt_id"]))
    target_folds = [int(f) for f in cfg.get("folds", [0, 1, 2, 3, 4])]
    oof_logits = np.zeros((len(train_df), k_cls), dtype=np.float32)
    oof_filled = np.zeros(len(train_df), dtype=bool)
    fold_stats = {}

    for f in target_folds:
        with torch.no_grad():
            model.load_state_dict(s1_state, strict=True)
        tr_idx, va_idx = splits[f]
        tr_df = train_df.iloc[tr_idx]
        tr_cl = tr_df[tr_df["model"].isin(clique_labels)].reset_index(drop=True)
        va_df = train_df.iloc[va_idx].reset_index(drop=True)
        if cfg.get("eval_max_rows"):
            va_df = va_df.iloc[: int(cfg["eval_max_rows"])].reset_index(drop=True)
            va_idx = va_idx[: int(cfg["eval_max_rows"])]

        y_tr = np.array([lab2idx[m] for m in tr_cl["model"]], dtype=np.int64)
        s2_info = cv.train_clique_stage(
            model,
            tok,
            tr_cl["text"].tolist(),
            y_tr,
            prompt_ids=tr_cl["prompt_id"].to_numpy(),
            epochs=cfg["s2_epochs"],
            lr_enc=cfg["s2_lr_enc"],
            lr_head=cfg["s2_lr_head"],
            global_bs=cfg["s2_global_bs"],
            micro_bs=cfg["micro_bs"],
            max_len=cfg["max_len"],
            label_smoothing=0.02,
            pair_w=cfg["s2_pair_w"],
            pair_margin=cfg["s2_pair_margin"],
            max_steps=cfg.get("s2_max_steps"),
            seed=cfg["seed"] + 50 + f,
            device=dev,
            log_every=25,
        )
        lg = cv.predict_clique_logits(
            model, tok, va_df["text"].tolist(), bs=cfg["eval_bs"], max_len=cfg["max_len"], device=dev
        )
        assert np.isfinite(lg).all(), f"Non-finite logits in {clique_name} fold {f}"
        oof_logits[va_idx] = lg
        oof_filled[va_idx] = True

        # Clique-subset validation metrics
        va_cl_mask = va_df["model"].isin(clique_labels).to_numpy()
        y_va_cl = np.array([lab2idx[m] for m in va_df.loc[va_cl_mask, "model"]], dtype=np.int64)
        lg_cl = lg[va_cl_mask]
        z = lg_cl - lg_cl.max(axis=1, keepdims=True)
        pr = np.exp(z)
        pr /= pr.sum(axis=1, keepdims=True)
        f_ba = float(balanced_accuracy_score(y_va_cl, pr.argmax(1)))
        f_nll = float(log_loss(y_va_cl, np.clip(pr, 1e-12, 1.0), labels=list(range(k_cls))))
        fold_stats[str(f)] = {
            "ba_in_clique": round(f_ba, 4),
            "nll_in_clique": round(f_nll, 4),
            "s2": s2_info,
        }
        cv.save_clique_checkpoint(model, os.path.join(out_dir, f"fold{f}"), fold_stats[str(f)])
        print(f"[{clique_name}] fold {f}: ba={f_ba:.4f}, nll={f_nll:.4f}", flush=True)

    keep_rows = np.flatnonzero(oof_filled)
    out_df = pd.DataFrame(
        {
            "id": train_df.iloc[keep_rows]["id"].astype(str).to_numpy(),
            "model": train_df.iloc[keep_rows]["model"].to_numpy(),
            "prompt_id": train_df.iloc[keep_rows]["prompt_id"].to_numpy(),
        }
    )
    for ci, cname in enumerate(clique_labels):
        out_df[f"logit__{cname}"] = oof_logits[keep_rows, ci]
    out_df.to_parquet(os.path.join(out_dir, "oof_clique_logits.parquet"), index=False)

    # Summary on all covered clique rows
    sub_df = out_df[out_df["model"].isin(clique_labels)]
    y_all_cl = np.array([lab2idx[m] for m in sub_df["model"]], dtype=np.int64)
    lg_all = sub_df[[f"logit__{c}" for c in clique_labels]].to_numpy(dtype=np.float64)
    z = lg_all - lg_all.max(axis=1, keepdims=True)
    pr = np.exp(z)
    pr /= pr.sum(axis=1, keepdims=True)
    summary = {
        "clique": clique_name,
        "labels": list(clique_labels),
        "oof_ba_in_clique": round(float(balanced_accuracy_score(y_all_cl, pr.argmax(1))), 4),
        "oof_nll_in_clique": round(
            float(log_loss(y_all_cl, np.clip(pr, 1e-12, 1.0), labels=list(range(k_cls)))), 4
        ),
        "folds": fold_stats,
        "total_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[{clique_name}] DONE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
'''


def _module_body(mod) -> str:
    src = inspect.getsource(mod)
    if src.lstrip().startswith('"""'):
        end = src.index('"""', src.index('"""') + 3) + 3
        src = src[end:]
    return src.strip() + "\n"


def build() -> nbf.NotebookNode:
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md(
            "# Name That LLM: 5-Fold DeBERTa-v3-large Within-Clique Verifiers\n\n"
            "Trains `gpt_core4` (GPU 0) and `claude_5way` (GPU 1) in parallel with Stage-1 Open Pool "
            "+ Stage-2 `GroupKFold(5)` Cross-Entropy & same-prompt pairwise contrast."
        ),
        code("%%writefile clique_verifier.py\n" + _module_body(clique_verifier)),
        code("%%writefile clique_worker.py\n" + CLIQUE_WORKER_SOURCE.strip() + "\n"),
        code(
            "import glob\nimport json\nimport os\nimport subprocess\nimport sys\nimport torch\n\n"
            "ON_KAGGLE = os.path.exists('/kaggle/input')\n"
            "if ON_KAGGLE:\n"
            "    tr_hits = sorted(glob.glob('/kaggle/input/**/name-that-llm/train.csv', recursive=True))\n"
            "    pool_hits = sorted(\n"
            "        glob.glob('/kaggle/input/**/pool_capped_match_weight.parquet', recursive=True)\n"
            "    )\n"
            "    cfgs = []\n"
            "    for p in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):\n"
            "        pl = p.lower()\n"
            "        if '.cache' in pl:\n"
            "            continue\n"
            "        d = os.path.dirname(p)\n"
            "        if not os.path.exists(os.path.join(d, 'tokenizer.json')):\n"
            "            continue\n"
            "        c = json.load(open(p))\n"
            "        if c.get('model_type') == 'deberta-v2' and c.get('hidden_size') == 1024:\n"
            "            cfgs.append(d)\n"
            "    assert tr_hits and pool_hits and cfgs, f'Missing DeBERTa inputs: tr={len(tr_hits)} pool={len(pool_hits)} cfg={cfgs}'\n"
            "    cfg = {\n"
            "        'base_dir': cfgs[0],\n"
            "        'train_csv': tr_hits[0],\n"
            "        'pool_path': pool_hits[0],\n"
            "        'out_dir': '/kaggle/working/deberta_clique_5fold',\n"
            "        'folds': [0, 1, 2, 3, 4],\n"
            "        's1_n_per_label': 2000,\n"
            "        's1_epochs': 1.0,\n"
            "        's1_lr_enc': 1.5e-5,\n"
            "        's1_lr_head': 1.5e-4,\n"
            "        's2_epochs': 3.0,\n"
            "        's2_lr_enc': 1.2e-5,\n"
            "        's2_lr_head': 1.2e-4,\n"
            "        's2_pair_w': 0.35,\n"
            "        's2_pair_margin': 0.5,\n"
            "        'global_bs': 16,\n"
            "        's2_global_bs': 8,\n"
            "        'micro_bs': 4,\n"
            "        'eval_bs': 16,\n"
            "        'max_len': 384,\n"
            "        'seed': 7,\n"
            "        'ckpt': True,\n"
            "    }\n"
            "else:\n"
            "    cfg = {\n"
            "        'base_dir': '../data/interim/tiny_modernbert',\n"
            "        'train_csv': '../data/raw/train.csv',\n"
            "        'pool_path': None,\n"
            "        'out_dir': '../data/interim/tiny_deberta_clique_out',\n"
            "        'folds': [0, 1],\n"
            "        's1_n_per_label': 4,\n"
            "        's1_epochs': 1.0,\n"
            "        's1_lr_enc': 1e-4,\n"
            "        's1_lr_head': 5e-4,\n"
            "        's2_epochs': 1.0,\n"
            "        's2_lr_enc': 5e-5,\n"
            "        's2_lr_head': 2e-4,\n"
            "        's2_pair_w': 0.35,\n"
            "        's2_pair_margin': 0.5,\n"
            "        'global_bs': 4,\n"
            "        's2_global_bs': 4,\n"
            "        'micro_bs': 2,\n"
            "        's1_max_steps': 2,\n"
            "        's2_max_steps': 2,\n"
            "        'eval_bs': 4,\n"
            "        'eval_max_rows': 16,\n"
            "        'max_len': 48,\n"
            "        'seed': 7,\n"
            "        'ckpt': False,\n"
            "        'device': 'cpu',\n"
            "    }\n"
            "open('clique_cfg.json', 'w').write(json.dumps(cfg, indent=1))\n"
            "n_gpu = torch.cuda.device_count() if ON_KAGGLE else 1\n"
            "tasks = [('gpt_core4', 0), ('claude_5way', 1 if n_gpu > 1 else 0)]\n"
            "if ON_KAGGLE and n_gpu > 1:\n"
            "    procs = [\n"
            "        subprocess.Popen([sys.executable, 'clique_worker.py', 'clique_cfg.json', name, str(g)])\n"
            "        for name, g in tasks\n"
            "    ]\n"
            "    codes = [p.wait() for p in procs]\n"
            "    assert codes == [0, 0], f'Clique workers failed: {codes}'\n"
            "else:\n"
            "    for name, g in tasks:\n"
            "        subprocess.run(\n"
            "            [sys.executable, 'clique_worker.py', 'clique_cfg.json', name, str(g)],\n"
            "            check=True,\n"
            "        )\n"
        ),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return nb


PATH_OPT = typer.Option(NOTEBOOK_PATH, help="Output notebook path.")
PUSH_DIR_OPT = typer.Option(DEFAULT_PUSH_DIR, help="Stage push dir.")


@app.command()
def main(
    path: Path = PATH_OPT,
    push_dir: Path | None = PUSH_DIR_OPT,
    user: str = typer.Option("muhammadkemalhanan", help="Kaggle username."),
    slug: str = typer.Option(DEFAULT_SLUG, help="Kaggle kernel slug."),
):
    nb = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    typer.echo(f"wrote {path}")
    if push_dir is not None and str(push_dir):
        push_dir.mkdir(parents=True, exist_ok=True)
        nbf.write(nb, push_dir / path.name)
        meta = {
            "id": f"{user}/{slug}",
            "title": slug.replace("-", " "),
            "code_file": path.name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": False,
            "keywords": ["gpu"],
            "dataset_sources": [STEP4_MW_DATASET],
            "kernel_sources": [],
            "competition_sources": ["name-that-llm"],
            "model_sources": [DEBERTA_MODEL],
            "docker_image": "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01",
            "machine_shape": "NvidiaTeslaT4",
        }
        (push_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        typer.echo(f"wrote {push_dir / 'kernel-metadata.json'}")


if __name__ == "__main__":
    app()
