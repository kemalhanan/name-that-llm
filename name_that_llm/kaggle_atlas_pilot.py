"""Build the Kaggle 2x T4 DDP pilot notebook for ATLAS-4B Fold-0 validation.

Trains a Stage-1 generative ATLAS-4B model (``Qwen3-4B-Base``, all 36 layers + ``lm_head``,
LoRA r=16 + 4-token ``source_prompts``) on 36,000 clean passages (2,000/label) from
``muhammadkemalhanan/ntl-step4-pool``, fine-tunes Stage 2 with same-family contrastive
NLL margin on ``GroupKFold(5)`` Fold-0 train (2,159 passages), and scores all 18 classes
on Fold-0 held-out (540 passages).

    uv run python -m name_that_llm.kaggle_atlas_pilot --push-dir data/interim/kaggle_push_atlas_4b_pilot
"""

import inspect
import json
from pathlib import Path

import nbformat as nbf
import typer

from name_that_llm import atlas
from name_that_llm.config import INTERIM_DATA_DIR, PROJ_ROOT

app = typer.Typer()

NOTEBOOK_PATH = PROJ_ROOT / "notebooks" / "kaggle_atlas_4b_pilot.ipynb"
DEFAULT_SLUG = "ntl-atlas-4b-pilot"
STEP4_DATASET = "muhammadkemalhanan/ntl-step4-pool"
QWEN4B_MODEL = "qwen-lm/qwen-3/Transformers/4b-base/1"

ATLAS_RUNNER_SOURCE = '''
"""Two-GPU DDP runner for ATLAS-4B Fold-0 pilot (and tiny CPU smoke tests)."""

from datetime import timedelta
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import GroupKFold
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import atlas


def sample_stage1_pool(pool_path: str, labels: list[str], n_per_label: int, seed: int) -> pd.DataFrame:
    df = pd.read_parquet(pool_path, columns=["text", "model"])
    df = df[df["model"].isin(labels)].copy()
    parts = []
    for li, lab in enumerate(labels):
        sub = df[df["model"] == lab]
        if len(sub) <= n_per_label:
            parts.append(sub)
        else:
            rng = np.random.default_rng([seed, li])
            idx = np.sort(rng.choice(len(sub), size=n_per_label, replace=False))
            parts.append(sub.iloc[idx])
    out = pd.concat(parts, ignore_index=True)
    return out


def metrics_from_ll(ll: np.ndarray, y_true: np.ndarray, n_cls: int) -> dict:
    centered = ll - ll.mean(axis=1, keepdims=True)
    z = centered - centered.max(axis=1, keepdims=True)
    probs = np.exp(z)
    probs /= probs.sum(axis=1, keepdims=True)
    ba = float(balanced_accuracy_score(y_true, probs.argmax(axis=1)))
    nll = float(log_loss(y_true, np.clip(probs, 1e-12, 1.0), labels=list(range(n_cls))))
    return {"ba": round(ba, 4), "nll": round(nll, 4)}


def main():
    cfg_path = sys.argv[1]
    cfg = json.loads(open(cfg_path).read())
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    use_cuda = torch.cuda.is_available() and cfg.get("device", "cuda") != "cpu"
    backend = "nccl" if use_cuda else "gloo"

    if world > 1:
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
    if use_cuda:
        torch.cuda.set_device(rank)
        dev = torch.device(f"cuda:{rank}")
        amp = torch.bfloat16 if torch.cuda.get_device_capability(rank)[0] >= 8 else torch.float16
    else:
        dev = torch.device("cpu")
        amp = torch.float32

    t0_wall = time.time()
    train_df = pd.read_csv(cfg["train_csv"], dtype={"id": str, "text": str}, keep_default_na=False)
    labels = sorted(train_df["model"].unique().tolist())
    n_cls = len(labels)
    lab2idx = {c: i for i, c in enumerate(labels)}

    tok = atlas.load_atlas_tokenizer(cfg["base_dir"])
    lm = atlas.load_causal_lm(cfg["base_dir"], dtype=amp, device=dev, ckpt=cfg.get("ckpt", True))
    core = atlas.AtlasLikelihoodModel(
        lm,
        n_classes=n_cls,
        n_prefix=cfg["n_prefix"],
        r=cfg["r"],
        alpha=cfg["alpha"],
        dropout=cfg["dropout"],
        chunk_size=cfg["chunk_size"],
        clip_tok_nll=cfg["clip_tok_nll"],
        seed=cfg["seed"],
    )
    model = DDP(core, device_ids=[rank]) if world > 1 and use_cuda else (DDP(core) if world > 1 else core)

    # Stage 1: Clean Open Pool generative likelihood fit
    if cfg.get("pool_path"):
        pool_df = sample_stage1_pool(cfg["pool_path"], labels, cfg["s1_n_per_label"], cfg["seed"])
    else:
        pool_df = train_df.copy()
    if rank == 0:
        print(
            f"[atlas] Stage 1: {len(pool_df)} pool passages, lora={core.n_lora}, "
            f"prompts={tuple(core.source_prompts.shape)}",
            flush=True,
        )
    y_pool = np.array([lab2idx[m] for m in pool_df["model"]], dtype=np.int64)
    s1_info = atlas.train_atlas_stage(
        model,
        tok,
        pool_df["text"].tolist(),
        y_pool,
        epochs=cfg["s1_epochs"],
        lr_lora=cfg["s1_lr_lora"],
        lr_prompt=cfg["s1_lr_prompt"],
        global_bs=cfg["global_bs"],
        micro_bs=cfg["s1_micro_bs"],
        max_len=cfg["max_len"],
        amp_dtype=amp,
        seed=cfg["seed"],
        rank=rank,
        world_size=world,
        max_steps=cfg.get("s1_max_steps"),
        stop_after_min=cfg.get("stop_after_min"),
        t0_wall=t0_wall,
    )

    # Stage 2: Fold 0 contrastive likelihood refinement
    tr_idx, va_idx = next(GroupKFold(n_splits=5).split(train_df["text"], train_df["model"], train_df["prompt_id"]))
    tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
    va_df = train_df.iloc[va_idx].reset_index(drop=True)
    y_tr = np.array([lab2idx[m] for m in tr_df["model"]], dtype=np.int64)
    y_va = np.array([lab2idx[m] for m in va_df["model"]], dtype=np.int64)
    pools = atlas.build_hard_neg_pools(labels)

    if rank == 0:
        print(f"[atlas] Stage 2 Fold 0: {len(tr_df)} train / {len(va_df)} val passages", flush=True)
    s2_info = atlas.train_atlas_stage(
        model,
        tok,
        tr_df["text"].tolist(),
        y_tr,
        epochs=cfg["s2_epochs"],
        lr_lora=cfg["s2_lr_lora"],
        lr_prompt=cfg["s2_lr_prompt"],
        global_bs=cfg["global_bs"],
        micro_bs=cfg["s2_micro_bs"],
        max_len=cfg["max_len"],
        amp_dtype=amp,
        seed=cfg["seed"] + 100,
        rank=rank,
        world_size=world,
        hard_neg_pools=pools,
        contrastive_w=cfg["s2_contrastive_w"],
        tau=cfg["s2_tau"],
        max_steps=cfg.get("s2_max_steps"),
        log_every=25,
    )

    # Switch off gradient checkpointing for fast Fold-0 18-class inference
    lm.gradient_checkpointing_disable()
    t_eval = time.time()
    scores = atlas.score_all_classes(
        model,
        tok,
        va_df["text"].tolist(),
        bs=cfg["eval_bs"],
        max_len=cfg["max_len"],
        amp_dtype=amp,
        rank=rank,
        world_size=world,
    )
    eval_s = time.time() - t_eval

    if rank == 0:
        out_dir = cfg["out_dir"]
        os.makedirs(out_dir, exist_ok=True)
        out_df = pd.DataFrame(
            {
                "id": va_df["id"].astype(str).to_numpy(),
                "model": va_df["model"].to_numpy(),
                "prompt_id": va_df["prompt_id"].to_numpy(),
                "fold": np.zeros(len(va_df), dtype=np.int32),
            }
        )
        for prefix in ("mean_ll", "clipped_ll", "sum_ll"):
            arr = scores[prefix]
            assert np.isfinite(arr).all(), f"Non-finite {prefix}"
            for ci, cname in enumerate(labels):
                out_df[f"{prefix}__{cname}"] = arr[:, ci]
        out_df.to_parquet(os.path.join(out_dir, "fold0_atlas_scores.parquet"), index=False)

        s_per_p_cls = eval_s / max(1, len(va_df) * n_cls)
        proj_4k_top4_min = (s_per_p_cls * 4000 * 4 * 0.40) / 60.0
        meta = {
            "labels": labels,
            "cfg": cfg,
            "stage1": s1_info,
            "stage2": s2_info,
            "eval_s": round(eval_s, 2),
            "total_s": round(time.time() - t0_wall, 2),
            "s_per_passage_per_class": float(f"{s_per_p_cls:.5f}"),
            "projected_4k_40pct_top4_min": round(proj_4k_top4_min, 2),
            "fold0_metrics": {
                k: metrics_from_ll(scores[k], y_va, n_cls)
                for k in ("mean_ll", "clipped_ll", "sum_ll")
            },
        }
        atlas.save_atlas_checkpoint(core, os.path.join(out_dir, "fold0"), meta)
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        print("[atlas] Fold-0 summary:", json.dumps(meta["fold0_metrics"]), "eval_s=", round(eval_s, 1), flush=True)

    if world > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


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
            "# Name That LLM: ATLAS-4B Fold-0 Generative Likelihood Pilot\n\n"
            "Stage 1 generative likelihood (`Qwen3-4B-Base`, 36k clean step-4 pool passages) + "
            "Stage 2 contrastive same-family margin on `GroupKFold(5)` Fold 0 (`2,159` train), "
            "evaluated across all 18 classes on Fold-0 held-out (`540` passages)."
        ),
        code("%%writefile atlas.py\n" + _module_body(atlas)),
        code("%%writefile atlas_runner.py\n" + ATLAS_RUNNER_SOURCE.strip() + "\n"),
        code(
            "import glob\nimport json\nimport os\nimport subprocess\nimport sys\n"
            "import threading\nimport time\nimport torch\n\n"
            "ON_KAGGLE = os.path.exists('/kaggle/input')\n"
            "if ON_KAGGLE:\n"
            "    tr_hits = sorted(glob.glob('/kaggle/input/**/name-that-llm/train.csv', recursive=True))\n"
            "    pool_hits = sorted(glob.glob('/kaggle/input/**/pool_capped.parquet', recursive=True))\n"
            "    cfgs = [\n"
            "        os.path.dirname(p) for p in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True))\n"
            "        if 'embedding' not in p.lower() and json.load(open(p)).get('model_type') == 'qwen3'\n"
            "        and json.load(open(p)).get('hidden_size') == 2560\n"
            "    ]\n"
            "    assert tr_hits and pool_hits and cfgs, 'Missing Kaggle inputs for ATLAS-4B pilot'\n"
            "    cfg = {\n"
            "        'base_dir': cfgs[0],\n"
            "        'train_csv': tr_hits[0],\n"
            "        'pool_path': pool_hits[0],\n"
            "        'out_dir': '/kaggle/working/atlas_4b_pilot',\n"
            "        'n_prefix': 4,\n"
            "        'r': 16,\n"
            "        'alpha': 32.0,\n"
            "        'dropout': 0.05,\n"
            "        'chunk_size': 64,\n"
            "        'clip_tok_nll': 10.0,\n"
            "        's1_n_per_label': 2000,\n"
            "        's1_epochs': 1.0,\n"
            "        's1_lr_lora': 1e-4,\n"
            "        's1_lr_prompt': 5e-4,\n"
            "        's1_micro_bs': 2,\n"
            "        's2_epochs': 2.0,\n"
            "        's2_lr_lora': 5e-5,\n"
            "        's2_lr_prompt': 2e-4,\n"
            "        's2_micro_bs': 1,\n"
            "        's2_contrastive_w': 0.3,\n"
            "        's2_tau': 1.0,\n"
            "        'global_bs': 16,\n"
            "        'eval_bs': 16,\n"
            "        'max_len': 384,\n"
            "        'seed': 0,\n"
            "        'ckpt': True,\n"
            "        'stop_after_min': 480.0,\n"
            "    }\n"
            "else:\n"
            "    cfg = {\n"
            "        'base_dir': '../data/interim/tiny_qwen3',\n"
            "        'train_csv': '../data/raw/train.csv',\n"
            "        'pool_path': None,\n"
            "        'out_dir': '../data/interim/tiny_atlas_out',\n"
            "        'n_prefix': 4,\n"
            "        'r': 8,\n"
            "        'alpha': 16.0,\n"
            "        'dropout': 0.0,\n"
            "        'chunk_size': 16,\n"
            "        'clip_tok_nll': 10.0,\n"
            "        's1_n_per_label': 4,\n"
            "        's1_epochs': 1.0,\n"
            "        's1_lr_lora': 1e-4,\n"
            "        's1_lr_prompt': 5e-4,\n"
            "        's1_micro_bs': 2,\n"
            "        's1_max_steps': 2,\n"
            "        's2_epochs': 1.0,\n"
            "        's2_lr_lora': 5e-5,\n"
            "        's2_lr_prompt': 2e-4,\n"
            "        's2_micro_bs': 2,\n"
            "        's2_max_steps': 2,\n"
            "        's2_contrastive_w': 0.3,\n"
            "        's2_tau': 1.0,\n"
            "        'global_bs': 4,\n"
            "        'eval_bs': 4,\n"
            "        'max_len': 48,\n"
            "        'seed': 0,\n"
            "        'ckpt': False,\n"
            "    }\n"
            "open('cfg.json', 'w').write(json.dumps(cfg, indent=1))\n"
            "n_proc = torch.cuda.device_count() if ON_KAGGLE else 1\n"
            "env = dict(os.environ, MASTER_ADDR='127.0.0.1', MASTER_PORT='29519', WORLD_SIZE=str(n_proc),\n"
            "           USE_LIBUV='0', PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',\n"
            "           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')\n"
            "procs, logs = [], [open(f'rank{r}.log', 'w') for r in range(1, n_proc)]\n"
            "for r in range(n_proc):\n"
            "    out = subprocess.PIPE if r == 0 else logs[r - 1]\n"
            "    procs.append(subprocess.Popen([sys.executable, 'atlas_runner.py', 'cfg.json'],\n"
            "                                  env=dict(env, RANK=str(r), LOCAL_RANK=str(r)),\n"
            "                                  stdout=out, stderr=subprocess.STDOUT, text=True))\n"
            "def stream(p):\n"
            "    for line in p.stdout:\n"
            "        print(line, end='', flush=True)\n"
            "reader = threading.Thread(target=stream, args=(procs[0],), daemon=True)\n"
            "reader.start()\n"
            "while any(p.poll() is None for p in procs):\n"
            "    if any(p.poll() not in (None, 0) for p in procs):\n"
            "        for p in procs:\n"
            "            if p.poll() is None:\n"
            "                p.kill()\n"
            "        break\n"
            "    time.sleep(5)\n"
            "reader.join(timeout=30)\n"
            "codes = [p.wait() for p in procs]\n"
            "for f in logs:\n"
            "    f.close()\n"
            "for r in range(1, n_proc):\n"
            "    if codes[r] != 0:\n"
            "        print(f'--- rank {r} log ---')\n"
            "        print(open(f'rank{r}.log').read()[-4000:])\n"
            "assert codes == [0] * n_proc, f'ATLAS pilot failed with codes {codes}'\n"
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
PUSH_DIR_OPT = typer.Option(
    INTERIM_DATA_DIR / "kaggle_push_atlas_4b_pilot",
    help="Stage notebook and kernel-metadata.json here (pass empty to skip).",
)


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
            "dataset_sources": [STEP4_DATASET],
            "kernel_sources": [],
            "competition_sources": ["name-that-llm"],
            "model_sources": [QWEN4B_MODEL],
            "docker_image": "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01",
            "machine_shape": "NvidiaTeslaT4",
        }
        (push_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        typer.echo(f"wrote {push_dir / 'kernel-metadata.json'}")


if __name__ == "__main__":
    app()
