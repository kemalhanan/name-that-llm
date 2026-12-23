"""Build the Kaggle 2x T4 DDP notebook for full 5-fold ATLAS training and OOF scoring.

Supports ``--variant qwen4b`` (default, V25 ``Qwen3-4B-Base``) and ``--variant llama3b-simpo``
(orthogonal ``Llama-3.2-3B`` with reference-free SimPO margin loss and Kimi-bridge hard negatives).

    uv run python -m name_that_llm.kaggle_atlas_train --variant qwen4b
    uv run python -m name_that_llm.kaggle_atlas_train --variant llama3b-simpo

``--variant qwen8b-gence`` (Qwen3-8B split over both T4s, GenCE stage 2) attaches the saved
Stage 1 dataset, so its sessions only run Stage 2 folds (about 4.7 h each). Sessions resume
from every attached earlier output: ``--folds`` sets the fold order (run disjoint orders on two
kernels at once) and ``--resume-kernel`` attaches finished sessions so the last one merges all
five folds into ``oof_atlas_scores.parquet``:

    uv run python -m name_that_llm.kaggle_atlas_train --variant qwen8b-gence --folds 4,3,2
    uv run python -m name_that_llm.kaggle_atlas_train --variant qwen8b-gence \\
        --slug ntl-atlas-qwen8b-gence-5fold-s3 \\
        --push-dir data/interim/kaggle_push_atlas_qwen8b_gence_5fold_s3 \\
        --resume-kernel muhammadkemalhanan/ntl-atlas-qwen8b-gence-5fold-s2 \\
        --resume-kernel muhammadkemalhanan/ntl-atlas-qwen8b-gence-5fold
"""

import inspect
import json
from pathlib import Path

import nbformat as nbf
import typer

from name_that_llm import atlas
from name_that_llm.config import INTERIM_DATA_DIR, PROJ_ROOT

app = typer.Typer()

NOTEBOOK_PATH = PROJ_ROOT / "notebooks" / "kaggle_atlas_4b_5fold.ipynb"
DEFAULT_SLUG = "ntl-atlas-4b-5fold"
DEFAULT_PUSH_DIR = INTERIM_DATA_DIR / "kaggle_push_atlas_4b_5fold"
STEP4_DATASET = "muhammadkemalhanan/ntl-step4-pool"
QWEN4B_MODEL = "qwen-lm/qwen-3/Transformers/4b-base/1"

ATLAS_VARIANTS = {
    "qwen4b": {
        "notebook": NOTEBOOK_PATH,
        "slug": DEFAULT_SLUG,
        "push_dir": DEFAULT_PUSH_DIR,
        "model_source": QWEN4B_MODEL,
        "out_dir": "/kaggle/working/atlas_4b_5fold",
        "local_base_dir": "../data/interim/tiny_qwen3",
        "local_out_dir": "../data/interim/tiny_atlas_5fold_out",
        "model_type": "qwen3",
        "hidden_size": 2560,
        "num_hidden_layers": 36,
        "seed": 0,
        "s2_loss_mode": "ce",
        "s2_simpo_beta": 8.0,
        "s2_simpo_gamma": 0.4,
        "s2_contrastive_w": 0.3,
        "bridge_kimi": False,
        "title": "Name That LLM: ATLAS-4B Full 5-Fold Generative Likelihood Training",
    },
    "llama3b-simpo": {
        "notebook": PROJ_ROOT / "notebooks" / "kaggle_atlas_llama3b_simpo_5fold.ipynb",
        "slug": "ntl-atlas-llama3b-simpo-5fold",
        "push_dir": INTERIM_DATA_DIR / "kaggle_push_atlas_llama3b_simpo_5fold",
        "model_source": "hark99/unsloth-llama-3-2-3b/Transformers/default/1",
        "out_dir": "/kaggle/working/atlas_llama3b_simpo_5fold",
        "local_base_dir": "../data/interim/tiny_llama",
        "local_out_dir": "../data/interim/tiny_atlas_llama3b_simpo_out",
        "model_type": "llama",
        "hidden_size": 3072,
        "num_hidden_layers": 28,
        "seed": 11,
        "s2_loss_mode": "simpo",
        "s2_simpo_beta": 8.0,
        "s2_simpo_gamma": 0.4,
        "s2_contrastive_w": 0.35,
        "bridge_kimi": True,
        "title": "Name That LLM: ATLAS Llama-3.2-3B 5-Fold SimPO Generative Likelihood Training",
    },
    "qwen8b-gence": {
        "notebook": PROJ_ROOT / "notebooks" / "kaggle_atlas_qwen8b_gence_5fold.ipynb",
        "slug": "ntl-atlas-qwen8b-gence-5fold",
        "push_dir": INTERIM_DATA_DIR / "kaggle_push_atlas_qwen8b_gence_5fold",
        "model_source": "qwen-lm/qwen-3/Transformers/8b-base/1",
        "out_dir": "/kaggle/working/atlas_qwen8b_gence_5fold",
        "local_base_dir": "../data/interim/tiny_qwen3",
        "local_out_dir": "../data/interim/tiny_atlas_qwen8b_gence_out",
        "model_type": "qwen3",
        "hidden_size": 4096,
        "num_hidden_layers": 36,
        "seed": 23,
        "split": True,
        "s1_n_per_label": 1200,
        "s1_micro_bs": 1,
        "s2_micro_bs": 1,
        "eval_bs": 8,
        "s2_loss_mode": "gence",
        "s2_k_neg": 2,
        "s2_tau": 0.05,
        "s2_simpo_beta": 8.0,
        "s2_simpo_gamma": 0.4,
        "s2_contrastive_w": 0.35,
        "bridge_kimi": True,
        "stop_after_min": 640.0,
        # Stage 1 (1,350 steps, 4.4 h) from the failed first version, so no session retrains it.
        "extra_datasets": ["muhammadkemalhanan/ntl-atlas-qwen8b-gence-stage1"],
        "title": "Name That LLM: ATLAS Qwen3-8B-Base 5-Fold GenCE Generative Likelihood Training",
    },
}

ATLAS_5FOLD_RUNNER_SOURCE = '''
"""Two-GPU DDP runner for 5-fold ATLAS-4B training (shared Stage 1 + 5x Stage 2 + OOF)."""

from datetime import timedelta
import json
import os
import shutil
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
    return pd.concat(parts, ignore_index=True)


def metrics_from_ll(ll: np.ndarray, y_true: np.ndarray, n_cls: int) -> dict:
    centered = ll - ll.mean(axis=1, keepdims=True)
    z = centered - centered.max(axis=1, keepdims=True)
    probs = np.exp(z)
    probs /= probs.sum(axis=1, keepdims=True)
    ba = float(balanced_accuracy_score(y_true, probs.argmax(axis=1)))
    nll = float(log_loss(y_true, np.clip(probs, 1e-12, 1.0), labels=list(range(n_cls))))
    return {"ba": round(ba, 4), "nll": round(nll, 4)}


def sync_stop_reached(stop_after_min: float | None, t0_wall: float, world: int, dev) -> bool:
    reached = bool(
        stop_after_min is not None and (time.time() - t0_wall) / 60.0 >= float(stop_after_min)
    )
    if world > 1 and dist.is_initialized():
        t = torch.tensor(1 if reached else 0, device=dev)
        dist.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
        reached = bool(t.item() == 1)
    return reached


def rebuild_oof_and_meta(
    out_dir: str,
    train_df: pd.DataFrame,
    labels: list[str],
    cfg: dict,
    s1_info: dict,
    fold_summaries: dict,
    t0_wall: float,
):
    """Rebuild combined OOF parquet aligned to train.csv IDs and update top-level meta.json."""
    id_order = {str(tid): i for i, tid in enumerate(train_df["id"].astype(str))}
    lab2idx = {c: i for i, c in enumerate(labels)}
    n_cls = len(labels)
    frames = []
    completed = []
    for k in range(5):
        p = os.path.join(out_dir, f"fold{k}_atlas_scores.parquet")
        if os.path.exists(p):
            frames.append(pd.read_parquet(p))
            completed.append(k)
    oof_metrics = {}
    if frames:
        oof = pd.concat(frames, ignore_index=True)
        oof["_ord"] = oof["id"].astype(str).map(id_order)
        oof = oof.sort_values("_ord", kind="stable").drop(columns=["_ord"]).reset_index(drop=True)
        oof.to_parquet(os.path.join(out_dir, "oof_atlas_scores.parquet"), index=False)
        y_oof = np.array([lab2idx[m] for m in oof["model"]], dtype=np.int64)
        for prefix in ("mean_ll", "clipped_ll", "sum_ll"):
            arr = oof[[f"{prefix}__{c}" for c in labels]].to_numpy(dtype=np.float64)
            assert np.isfinite(arr).all(), f"Non-finite OOF {prefix}"
            oof_metrics[prefix] = metrics_from_ll(arr, y_oof, n_cls)
    meta = {
        "labels": labels,
        "cfg": cfg,
        "stage1": s1_info,
        "completed_folds": completed,
        "folds": fold_summaries,
        "oof_metrics": oof_metrics,
        "total_s": round(time.time() - t0_wall, 2),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return oof_metrics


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
    out_dir = cfg["out_dir"]
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
    if world > 1 and dist.is_initialized():
        dist.barrier()

    tok = atlas.load_atlas_tokenizer(cfg["base_dir"])
    dev2 = None
    if cfg.get("split", False):
        if use_cuda and torch.cuda.device_count() >= 2:
            dev2 = torch.device("cuda:1")
        elif cfg.get("force_split", False):
            dev2 = dev
    lm = atlas.load_causal_lm(
        cfg["base_dir"],
        dtype=amp,
        device=dev,
        ckpt=cfg.get("ckpt", True),
        device2=dev2,
        force_split=bool(cfg.get("force_split", False)),
    )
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
    model = (
        DDP(core, device_ids=[rank]) if world > 1 and use_cuda else (DDP(core) if world > 1 else core)
    )

    # Stage 1: Shared clean Open Pool fit (resumable from resume_dir/stage1)
    resume_dir = cfg.get("resume_dir")
    resume_s1 = (
        os.path.join(resume_dir, "stage1")
        if resume_dir
        and os.path.exists(os.path.join(resume_dir, "stage1", "atlas_classifier.safetensors"))
        else None
    )
    if resume_s1 is not None:
        with torch.no_grad():
            atlas.load_atlas_checkpoint(core, resume_s1)
        s1_info = {"resumed": True, "skipped": 0, "stopped_early": False}
        if rank == 0:
            dst_s1 = os.path.join(out_dir, "stage1")
            if os.path.abspath(resume_s1) != os.path.abspath(dst_s1):
                shutil.copytree(resume_s1, dst_s1, dirs_exist_ok=True)
            print(f"[atlas] Resumed Stage 1 from {resume_s1}", flush=True)
    else:
        if cfg.get("pool_path"):
            pool_df = sample_stage1_pool(
                cfg["pool_path"], labels, cfg["s1_n_per_label"], cfg["seed"]
            )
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
        if s1_info.get("stopped_early"):
            if rank == 0:
                print("[atlas] Stage 1 stopped early before completion; exiting cleanly.", flush=True)
            if world > 1 and dist.is_initialized():
                dist.barrier()
                dist.destroy_process_group()
            return
        if rank == 0:
            atlas.save_atlas_checkpoint(
                core,
                os.path.join(out_dir, "stage1"),
                {"labels": labels, "cfg": cfg, "stage1": s1_info},
            )
            print("[atlas] Saved shared Stage 1 checkpoint.", flush=True)

    if world > 1 and dist.is_initialized():
        dist.barrier()
    stage1_state = {k: v.clone() for k, v in core.trainable_state().items()}

    # Stage 2 + 18-class scoring per GroupKFold(5) fold
    fold_splits = list(
        GroupKFold(n_splits=5).split(train_df["text"], train_df["model"], train_df["prompt_id"])
    )
    pools = atlas.build_hard_neg_pools(labels, bridge_kimi=bool(cfg.get("bridge_kimi", False)))
    target_folds = [int(f) for f in cfg.get("folds", [0, 1, 2, 3, 4])]
    fold_summaries = {}
    fold_mins = []

    # Completed folds may come from several earlier sessions (parallel kernels each running a
    # different fold subset), so look for each fold in every attached resume directory.
    resume_roots = [d for d in [resume_dir, *cfg.get("extra_resume_dirs", [])] if d]
    for fold in target_folds:
        resume_f_dir, resume_f_scores = "", ""
        for root in resume_roots:
            cand_dir = os.path.join(root, f"fold{fold}")
            cand_scores = os.path.join(root, f"fold{fold}_atlas_scores.parquet")
            if os.path.exists(
                os.path.join(cand_dir, "atlas_classifier.safetensors")
            ) and os.path.exists(cand_scores):
                resume_f_dir, resume_f_scores = cand_dir, cand_scores
                break
        if resume_f_dir:
            if rank == 0:
                dst_f_dir = os.path.join(out_dir, f"fold{fold}")
                if os.path.abspath(resume_f_dir) != os.path.abspath(dst_f_dir):
                    shutil.copytree(resume_f_dir, dst_f_dir, dirs_exist_ok=True)
                dst_f_scores = os.path.join(out_dir, f"fold{fold}_atlas_scores.parquet")
                if os.path.abspath(resume_f_scores) != os.path.abspath(dst_f_scores):
                    shutil.copy2(resume_f_scores, dst_f_scores)
                f_meta_p = os.path.join(dst_f_dir, "meta.json")
                if os.path.exists(f_meta_p):
                    fold_summaries[str(fold)] = json.loads(open(f_meta_p).read())
                rebuild_oof_and_meta(
                    out_dir, train_df, labels, cfg, s1_info, fold_summaries, t0_wall
                )
                print(f"[atlas] Copied completed Fold {fold} from {resume_f_dir}", flush=True)
            if world > 1 and dist.is_initialized():
                dist.barrier()
            continue

        if sync_stop_reached(cfg.get("stop_after_min"), t0_wall, world, dev):
            if rank == 0:
                print(f"[atlas] stop_after_min reached before Fold {fold}; stopping.", flush=True)
            break

        est_next = max(fold_mins) * 1.05 if fold_mins else 0.0
        if (
            est_next > 0.0
            and cfg.get("stop_after_min") is not None
            and (time.time() - t0_wall) / 60.0 + est_next >= float(cfg["stop_after_min"])
        ):
            if rank == 0:
                print(
                    f"[atlas] skipping Fold {fold}: est {est_next:.1f}m exceeds remaining budget",
                    flush=True,
                )
            break

        with torch.no_grad():
            missing = core.load_state_dict(stage1_state, strict=False)
            assert not missing.unexpected_keys, missing.unexpected_keys
        if world > 1 and dist.is_initialized():
            dist.barrier()

        if cfg.get("ckpt", True):
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        tr_idx, va_idx = fold_splits[fold]
        tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
        va_df = train_df.iloc[va_idx].reset_index(drop=True)
        if cfg.get("eval_max_rows"):
            va_df = va_df.iloc[: int(cfg["eval_max_rows"])].reset_index(drop=True)
        y_tr = np.array([lab2idx[m] for m in tr_df["model"]], dtype=np.int64)
        y_va = np.array([lab2idx[m] for m in va_df["model"]], dtype=np.int64)

        if rank == 0:
            print(
                f"[atlas] Stage 2 Fold {fold}: {len(tr_df)} train / {len(va_df)} val passages",
                flush=True,
            )
        t_fold = time.time()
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
            seed=cfg["seed"] + 100 + fold,
            rank=rank,
            world_size=world,
            hard_neg_pools=pools,
            contrastive_w=cfg["s2_contrastive_w"],
            tau=cfg["s2_tau"],
            loss_mode=cfg.get("s2_loss_mode", "ce"),
            simpo_beta=float(cfg.get("s2_simpo_beta", 8.0)),
            simpo_gamma=float(cfg.get("s2_simpo_gamma", 0.4)),
            k_neg=int(cfg.get("s2_k_neg", 1)),
            max_steps=cfg.get("s2_max_steps"),
            log_every=25,
            stop_after_min=cfg.get("stop_after_min"),
            t0_wall=t0_wall,
        )
        if s2_info.get("stopped_early"):
            if rank == 0:
                print(
                    f"[atlas] Fold {fold} stopped early during Stage 2; keeping prior folds.",
                    flush=True,
                )
            break

        if cfg.get("ckpt", True):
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
            out_df = pd.DataFrame(
                {
                    "id": va_df["id"].astype(str).to_numpy(),
                    "model": va_df["model"].to_numpy(),
                    "prompt_id": va_df["prompt_id"].to_numpy(),
                    "fold": np.full(len(va_df), fold, dtype=np.int32),
                }
            )
            for prefix in ("mean_ll", "clipped_ll", "sum_ll"):
                arr = scores[prefix]
                assert np.isfinite(arr).all(), f"Fold {fold} non-finite {prefix}"
                for ci, cname in enumerate(labels):
                    out_df[f"{prefix}__{cname}"] = arr[:, ci]
            out_df.to_parquet(
                os.path.join(out_dir, f"fold{fold}_atlas_scores.parquet"), index=False
            )

            fold_metrics = {
                k: metrics_from_ll(scores[k], y_va, n_cls)
                for k in ("mean_ll", "clipped_ll", "sum_ll")
            }
            fold_meta = {
                "fold": fold,
                "n_val": int(len(va_df)),
                "stage2": s2_info,
                "eval_s": round(eval_s, 2),
                "fold_s": round(time.time() - t_fold, 2),
                "metrics": fold_metrics,
            }
            fold_summaries[str(fold)] = fold_meta
            atlas.save_atlas_checkpoint(core, os.path.join(out_dir, f"fold{fold}"), fold_meta)
            oof_metrics = rebuild_oof_and_meta(
                out_dir, train_df, labels, cfg, s1_info, fold_summaries, t0_wall
            )
            print(
                f"[atlas] Fold {fold} done ({round(time.time() - t_fold, 1)}s): "
                f"{json.dumps(fold_metrics)} | OOF so far: {json.dumps(oof_metrics)}",
                flush=True,
            )

        fold_mins.append((time.time() - t_fold) / 60.0)
        if use_cuda:
            torch.cuda.empty_cache()
        if world > 1 and dist.is_initialized():
            dist.barrier()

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


def build(variant: str = "qwen4b", folds: list[int] | None = None) -> nbf.NotebookNode:
    """Build the notebook; ``folds`` sets the Kaggle fold order (default 0..4)."""
    v = ATLAS_VARIANTS[variant]
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    m_type = v["model_type"]
    h_size = int(v["hidden_size"])
    n_layers = int(v["num_hidden_layers"])
    out_leaf = Path(v["out_dir"]).name
    cells = [
        md(
            f"# {v['title']}\n\n"
            f"Stage 1 generative likelihood (`{variant}`, 36k clean step-4 pool passages, "
            "trained once) + 5-fold `GroupKFold(5)` Stage 2 contrastive margin + 18-class OOF scoring.\n\n"
            f"Resumable via attaching a previous run's output holding `/kaggle/input/**/{out_leaf}/`."
        ),
        code("%%writefile atlas.py\n" + _module_body(atlas)),
        code("%%writefile atlas_runner_5fold.py\n" + ATLAS_5FOLD_RUNNER_SOURCE.strip() + "\n"),
        code(
            "import glob\nimport json\nimport os\nimport subprocess\nimport sys\n"
            "import threading\nimport time\nimport torch\n\n"
            "ON_KAGGLE = os.path.exists('/kaggle/input')\n"
            "if ON_KAGGLE:\n"
            "    tr_hits = sorted(glob.glob('/kaggle/input/**/name-that-llm/train.csv', recursive=True))\n"
            "    pool_hits = sorted(glob.glob('/kaggle/input/**/pool_capped.parquet', recursive=True))\n"
            "    cfgs = []\n"
            "    for p in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):\n"
            "        pl = p.lower()\n"
            "        if 'embedding' in pl or '.cache' in pl:\n"
            "            continue\n"
            "        d = os.path.dirname(p)\n"
            "        if not os.path.exists(os.path.join(d, 'tokenizer.json')):\n"
            "            continue\n"
            "        c = json.load(open(p))\n"
            f"        if c.get('model_type') == {m_type!r} and c.get('hidden_size') == {h_size} "
            f"and c.get('num_hidden_layers') == {n_layers}:\n"
            "            cfgs.append(d)\n"
            "    # Every attached earlier output of this variant: a kernel output holding\n"
            f"    # {out_leaf}/stage1, or a dataset whose stage1/meta.json names this out_dir.\n"
            "    resume_roots = []\n"
            "    for _p in sorted(glob.glob('/kaggle/input/**/stage1/atlas_classifier.safetensors', recursive=True)):\n"
            "        _d = os.path.dirname(os.path.dirname(_p))\n"
            "        _mp = os.path.join(os.path.dirname(_p), 'meta.json')\n"
            f"        _ok = os.path.basename(_d) == {out_leaf!r}\n"
            "        if not _ok and os.path.exists(_mp):\n"
            f"            _ok = json.load(open(_mp)).get('cfg', {{}}).get('out_dir') == {v['out_dir']!r}\n"
            "        if _ok and _d not in resume_roots:\n"
            "            resume_roots.append(_d)\n"
            "    _n_done = lambda d: len(glob.glob(os.path.join(d, 'fold*_atlas_scores.parquet')))\n"
            "    resume_roots.sort(key=lambda d: (-_n_done(d), d))\n"
            "    resume_dir = resume_roots[0] if resume_roots else None\n"
            "    for _d in resume_roots:\n"
            "        print(f'[atlas] resume root {_d}: {_n_done(_d)} completed folds', flush=True)\n"
            "    print(f'[atlas] resume_dir={resume_dir}', flush=True)\n"
            + (
                "    assert resume_dir, 'Stage 1 checkpoint not attached; refusing to retrain it'\n"
                if v.get("extra_datasets")
                else ""
            )
            + f"    assert tr_hits and pool_hits and cfgs, 'Missing Kaggle inputs for ATLAS {variant}'\n"
            "    cfg = {\n"
            "        'base_dir': cfgs[0],\n"
            "        'train_csv': tr_hits[0],\n"
            "        'pool_path': pool_hits[0],\n"
            "        'resume_dir': resume_dir,\n"
            "        'extra_resume_dirs': resume_roots[1:],\n"
            f"        'out_dir': {v['out_dir']!r},\n"
            f"        'folds': {list(folds) if folds else [0, 1, 2, 3, 4]!r},\n"
            "        'n_prefix': 4,\n"
            "        'r': 16,\n"
            "        'alpha': 32.0,\n"
            "        'dropout': 0.05,\n"
            "        'chunk_size': 64,\n"
            "        'clip_tok_nll': 10.0,\n"
            f"        's1_n_per_label': {v.get('s1_n_per_label', 2000)},\n"
            "        's1_epochs': 1.0,\n"
            "        's1_lr_lora': 1e-4,\n"
            "        's1_lr_prompt': 5e-4,\n"
            f"        's1_micro_bs': {v.get('s1_micro_bs', 2)},\n"
            "        's2_epochs': 2.0,\n"
            "        's2_lr_lora': 5e-5,\n"
            "        's2_lr_prompt': 2e-4,\n"
            f"        's2_micro_bs': {v.get('s2_micro_bs', 1)},\n"
            f"        's2_contrastive_w': {v['s2_contrastive_w']},\n"
            f"        's2_tau': {v.get('s2_tau', 1.0)},\n"
            f"        's2_loss_mode': {v['s2_loss_mode']!r},\n"
            f"        's2_k_neg': {v.get('s2_k_neg', 1)},\n"
            f"        's2_simpo_beta': {v['s2_simpo_beta']},\n"
            f"        's2_simpo_gamma': {v['s2_simpo_gamma']},\n"
            f"        'bridge_kimi': {v['bridge_kimi']!r},\n"
            f"        'split': {bool(v.get('split', False))!r},\n"
            "        'global_bs': 16,\n"
            f"        'eval_bs': {v.get('eval_bs', 16)},\n"
            "        'max_len': 384,\n"
            f"        'seed': {v['seed']},\n"
            "        'ckpt': True,\n"
            f"        'stop_after_min': {v.get('stop_after_min', 660.0)},\n"
            "    }\n"
            "else:\n"
            "    cfg = {\n"
            f"        'base_dir': {v['local_base_dir']!r},\n"
            "        'train_csv': '../data/raw/train.csv',\n"
            "        'pool_path': None,\n"
            "        'resume_dir': None,\n"
            f"        'out_dir': {v['local_out_dir']!r},\n"
            "        'folds': [0, 1],\n"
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
            f"        's2_contrastive_w': {v['s2_contrastive_w']},\n"
            f"        's2_tau': {v.get('s2_tau', 1.0)},\n"
            f"        's2_loss_mode': {v['s2_loss_mode']!r},\n"
            f"        's2_k_neg': {v.get('s2_k_neg', 1)},\n"
            f"        's2_simpo_beta': {v['s2_simpo_beta']},\n"
            f"        's2_simpo_gamma': {v['s2_simpo_gamma']},\n"
            f"        'bridge_kimi': {v['bridge_kimi']!r},\n"
            f"        'split': {bool(v.get('split', False))!r},\n"
            # On CPU, split the tiny model onto the same device so the smoke test still runs
            # the layer-split hooks that the 2-GPU 8B run depends on.
            f"        'force_split': {bool(v.get('split', False))!r},\n"
            "        'global_bs': 4,\n"
            "        'eval_bs': 4,\n"
            "        'eval_max_rows': 12,\n"
            "        'max_len': 48,\n"
            f"        'seed': {v['seed']},\n"
            "        'ckpt': False,\n"
            "    }\n"
            "open('cfg.json', 'w').write(json.dumps(cfg, indent=1))\n"
            f"n_proc = 1 if ({bool(v.get('split', False))!r} or not ON_KAGGLE) else torch.cuda.device_count()\n"
            "env = dict(os.environ, MASTER_ADDR='127.0.0.1', MASTER_PORT='29521', WORLD_SIZE=str(n_proc),\n"
            "           USE_LIBUV='0', PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',\n"
            "           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')\n"
            "procs, logs = [], [open(f'rank{r}.log', 'w') for r in range(1, n_proc)]\n"
            "for r in range(n_proc):\n"
            "    out = subprocess.PIPE if r == 0 else logs[r - 1]\n"
            "    procs.append(subprocess.Popen([sys.executable, 'atlas_runner_5fold.py', 'cfg.json'],\n"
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
            "assert codes == [0] * n_proc, f'ATLAS 5-fold failed with codes {codes}'\n"
        ),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return nb


PATH_OPT = typer.Option(None, help="Output notebook path (defaults to variant notebook).")
PUSH_DIR_OPT = typer.Option(
    None,
    help="Stage notebook and kernel-metadata.json here (pass empty string to skip).",
)
VARIANT_OPT = typer.Option("qwen4b", help="ATLAS variant: qwen4b or llama3b-simpo.")
RESUME_KERNEL_OPT = typer.Option(
    [], help="Earlier session kernel(s) whose output to resume from (repeatable)."
)


@app.command()
def main(
    variant: str = VARIANT_OPT,
    path: Path | None = PATH_OPT,
    push_dir: Path | None = PUSH_DIR_OPT,
    user: str = typer.Option("muhammadkemalhanan", help="Kaggle username."),
    slug: str | None = typer.Option(None, help="Kaggle kernel slug."),
    folds: str = typer.Option("", help="Kaggle fold order, e.g. '4,3,2' (default 0,1,2,3,4)."),
    resume_kernel: list[str] = RESUME_KERNEL_OPT,
):
    if variant not in ATLAS_VARIANTS:
        raise typer.BadParameter(
            f"Unknown variant {variant!r}; choose from {list(ATLAS_VARIANTS)}"
        )
    v = ATLAS_VARIANTS[variant]
    path = v["notebook"] if path is None else path
    push_dir = v["push_dir"] if push_dir is None else push_dir
    slug = v["slug"] if slug is None else slug
    fold_list = [int(x) for x in folds.split(",") if x.strip()] or None
    nb = build(variant, folds=fold_list)
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    typer.echo(f"wrote {path}")
    if push_dir is not None and str(push_dir) not in ("", "."):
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
            "dataset_sources": [STEP4_DATASET, *v.get("extra_datasets", [])],
            "kernel_sources": list(resume_kernel),
            "competition_sources": ["name-that-llm"],
            "model_sources": [v["model_source"]],
            "docker_image": "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01",
            "machine_shape": "NvidiaTeslaT4",
        }
        (push_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        typer.echo(f"wrote {push_dir / 'kernel-metadata.json'}")


if __name__ == "__main__":
    app()
