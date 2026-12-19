"""Build the Kaggle notebook that extracts 4-observer DivEye + Binoculars + FDG features.

Pairs ``Llama-3.2-3B`` (Base on ``cuda:0``, Instruct on ``cuda:1``) then ``Qwen3-1.7B``
(Base on ``cuda:0``, Instruct on ``cuda:1``) in one chunked forward pass per passage on
``train.csv`` (2,699 rows), writing ``/kaggle/working/token_traj_v1/train_token_traj.parquet``
and ``meta.json``.

    uv run python -m name_that_llm.kaggle_traj_extract
"""

import inspect
import json
from pathlib import Path

import nbformat as nbf
import typer

from name_that_llm import token_traj
from name_that_llm.config import INTERIM_DATA_DIR, PROJ_ROOT

app = typer.Typer()

NOTEBOOK_PATH = PROJ_ROOT / "notebooks" / "kaggle_traj_extract_v1.ipynb"
DEFAULT_SLUG = "ntl-traj-extract-v1"
DEFAULT_PUSH_DIR = INTERIM_DATA_DIR / "kaggle_push_traj_extract_v1"

MODEL_SOURCES = [
    "hark99/unsloth-llama-3-2-3b/Transformers/default/1",
    "danbth/llama-3-2-3b-instruct/Transformers/default/1",
    "qwen-lm/qwen-3/Transformers/1.7b-base/1",
    "qwen-lm/qwen-3/Transformers/1.7b/1",
]

TRAJ_RUNNER_SOURCE = '''
"""Extract 4-observer DivEye + Binoculars + Fast-DetectGPT trajectory features."""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import token_traj


def main():
    cfg = json.loads(open(sys.argv[1]).read())
    os.makedirs(cfg["out_dir"], exist_ok=True)
    df = pd.read_csv(cfg["train_csv"], dtype={"id": str, "text": str}, keep_default_na=False)
    if cfg.get("max_rows"):
        df = df.iloc[: int(cfg["max_rows"])].reset_index(drop=True)

    use_cuda = torch.cuda.is_available() and cfg.get("device", "cuda") != "cpu"
    if use_cuda:
        n_gpu = torch.cuda.device_count()
        dev0 = torch.device("cuda:0")
        dev1 = torch.device("cuda:1" if n_gpu > 1 else "cuda:0")
        amp = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    else:
        dev0 = dev1 = torch.device("cpu")
        amp = torch.float32

    t0 = time.time()
    t_llama0 = time.time()
    f_llama = token_traj.extract_pair_features(
        cfg["llama_base_dir"],
        cfg["llama_inst_dir"],
        df["text"].tolist(),
        tag="llama",
        obs_device=dev0,
        perf_device=dev1,
        dtype=amp,
        bs=cfg["bs"],
        max_len=cfg["max_len"],
        chunk_size=cfg["chunk_size"],
        log_every=cfg.get("log_every", 50),
    )
    llama_s = round(time.time() - t_llama0, 2)

    t_qwen0 = time.time()
    f_qwen = token_traj.extract_pair_features(
        cfg["qwen_base_dir"],
        cfg["qwen_inst_dir"],
        df["text"].tolist(),
        tag="qwen",
        obs_device=dev0,
        perf_device=dev1,
        dtype=amp,
        bs=cfg["bs"],
        max_len=cfg["max_len"],
        chunk_size=cfg["chunk_size"],
        log_every=cfg.get("log_every", 50),
    )
    qwen_s = round(time.time() - t_qwen0, 2)

    feats = pd.concat([f_llama, f_qwen], axis=1)
    feats = token_traj.add_cross_family_traj_ratios(feats, ("llama", "qwen"))
    feat_vals = feats.to_numpy(dtype=np.float64)
    assert np.isfinite(feat_vals).all(), "Non-finite trajectory features"
    assert (feats["llama__x_ppl"] >= feats["llama__obs_ent"] - 1e-3).all(), (
        "Gibbs inequality violated for llama x_ppl >= obs_ent"
    )
    assert (feats["qwen__x_ppl"] >= feats["qwen__obs_ent"] - 1e-3).all(), (
        "Gibbs inequality violated for qwen x_ppl >= obs_ent"
    )

    out_df = pd.concat(
        [
            df[["id", "model", "prompt_id"]].reset_index(drop=True),
            feats.reset_index(drop=True),
        ],
        axis=1,
    )
    out_path = os.path.join(cfg["out_dir"], "train_token_traj.parquet")
    out_df.to_parquet(out_path, index=False)

    meta = {
        "rows": int(len(out_df)),
        "n_features": int(feats.shape[1]),
        "columns": list(feats.columns),
        "llama_s": llama_s,
        "qwen_s": qwen_s,
        "total_s": round(time.time() - t0, 2),
        "mean_llama_bino": round(float(feats["llama__bino_ratio"].mean()), 4),
        "mean_qwen_bino": round(float(feats["qwen__bino_ratio"].mean()), 4),
    }
    with open(os.path.join(cfg["out_dir"], "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[traj] Done: {json.dumps({k: v for k, v in meta.items() if k != 'columns'})}", flush=True)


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
            "# Name That LLM: 4-Observer DivEye + Binoculars + FDG Trajectory Extractor\n\n"
            "Runs `Llama-3.2-3B` (Base + Instruct) and `Qwen3-1.7B` (Base + Instruct) on "
            "`train.csv` (2,699 rows, `max_len=384`) and writes `train_token_traj.parquet`."
        ),
        code("%%writefile token_traj.py\n" + _module_body(token_traj)),
        code("%%writefile traj_runner.py\n" + TRAJ_RUNNER_SOURCE.strip() + "\n"),
        code(
            "import glob\nimport json\nimport os\nimport subprocess\nimport sys\n\n"
            "ON_KAGGLE = os.path.exists('/kaggle/input')\n"
            "if ON_KAGGLE:\n"
            "    tr_hits = sorted(glob.glob('/kaggle/input/**/name-that-llm/train.csv', recursive=True))\n"
            "    cfgs = []\n"
            "    for p in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):\n"
            "        pl = p.lower()\n"
            "        if '.cache' in pl or 'embedding' in pl:\n"
            "            continue\n"
            "        d = os.path.dirname(p)\n"
            "        if not os.path.exists(os.path.join(d, 'tokenizer.json')):\n"
            "            continue\n"
            "        c = json.load(open(p))\n"
            "        cfgs.append((pl, d, c))\n"
            "    llama_base = [d for pl, d, c in cfgs if 'unsloth-llama-3-2-3b' in pl and c.get('model_type') == 'llama']\n"
            "    llama_inst = [d for pl, d, c in cfgs if 'llama-3-2-3b-instruct' in pl and c.get('model_type') == 'llama']\n"
            "    qwen_base = [d for pl, d, c in cfgs if '1.7b-base' in pl and c.get('model_type') == 'qwen3']\n"
            "    qwen_inst = [\n"
            "        d for pl, d, c in cfgs\n"
            "        if 'qwen-3' in pl and ('/1.7b/' in pl or '\\\\1.7b\\\\' in pl)\n"
            "        and '1.7b-base' not in pl and c.get('model_type') == 'qwen3'\n"
            "    ]\n"
            "    assert tr_hits and llama_base and llama_inst and qwen_base and qwen_inst, (\n"
            "        f'Missing inputs: tr={len(tr_hits)} lb={llama_base} li={llama_inst} qb={qwen_base} qi={qwen_inst}'\n"
            "    )\n"
            "    cfg = {\n"
            "        'train_csv': tr_hits[0],\n"
            "        'llama_base_dir': llama_base[0],\n"
            "        'llama_inst_dir': llama_inst[0],\n"
            "        'qwen_base_dir': qwen_base[0],\n"
            "        'qwen_inst_dir': qwen_inst[0],\n"
            "        'out_dir': '/kaggle/working/token_traj_v1',\n"
            "        'bs': 8,\n"
            "        'max_len': 384,\n"
            "        'chunk_size': 64,\n"
            "        'log_every': 50,\n"
            "    }\n"
            "else:\n"
            "    cfg = {\n"
            "        'train_csv': '../data/raw/train.csv',\n"
            "        'llama_base_dir': '../data/interim/tiny_llama',\n"
            "        'llama_inst_dir': '../data/interim/tiny_llama',\n"
            "        'qwen_base_dir': '../data/interim/tiny_qwen3',\n"
            "        'qwen_inst_dir': '../data/interim/tiny_qwen3',\n"
            "        'out_dir': '../data/interim/tiny_token_traj_out',\n"
            "        'max_rows': 8,\n"
            "        'bs': 4,\n"
            "        'max_len': 48,\n"
            "        'chunk_size': 16,\n"
            "        'log_every': 2,\n"
            "        'device': 'cpu',\n"
            "    }\n"
            "open('traj_cfg.json', 'w').write(json.dumps(cfg, indent=1))\n"
            "subprocess.run([sys.executable, 'traj_runner.py', 'traj_cfg.json'], check=True)\n"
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
            "dataset_sources": [],
            "kernel_sources": [],
            "competition_sources": ["name-that-llm"],
            "model_sources": MODEL_SOURCES,
            "docker_image": "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01",
            "machine_shape": "NvidiaTeslaT4",
        }
        (push_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        typer.echo(f"wrote {push_dir / 'kernel-metadata.json'}")


if __name__ == "__main__":
    app()
