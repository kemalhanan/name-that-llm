"""Two-stage 5-fold DDP trainer for ModernBERT-large on Kaggle GPU T4 x2.

Run via ``kaggle_modernbert_train.py`` (or directly with 2 processes using RANK / WORLD_SIZE).
Imports ``modernbert`` as a sibling module when copied into a Kaggle notebook.

Pipeline:
  * Stage 1: 2 epochs on Open Pool v17 (excluding near-train prompts & contaminated gemini-3.7)
    + Mark Barney's 5-model 1k dataset (999 clean Vertex gemini-3.7-flash, 989 kimi-k3 high,
    glm-5.3, glm-5.3-flash, qwen3.8-max), length-bucketed DDP across 2x T4. With
    ``pool_sample_path`` in the cfg, stage 1 trains on that parquet's rows instead, drawn
    beforehand: step 4 of references/2026-12-02-top10-zero-budget-plan.md uses
    ``step4_pool.py --draw match_weight`` (206,188 passages, at most 13,000 per label).
  * Stage 2: From Stage-1 weights, fine-tune 5 prompt-grouped folds (``GroupKFold(5)`` by
    ``prompt_id`` on ``train.csv``) and score each held-out fold to build ``oof_logits.parquet``.
  * Saves ``stage1/``, ``fold0..4/``, ``oof_logits.parquet``, and ``meta.json`` under ``cfg["out"]``.
  * When the GradScaler finds inf/NaN gradients, it lowers its scale and drops the optimizer step.
    Since 9 December the same batch is then done again at the lower scale, up to ``REDO_MAX`` times,
    as in ``lora_ddp.py``. The log and the meta files count the drops (``scaler_skipped``) and the
    batches lost after ``REDO_MAX`` redos (``lost``). Before, a dropped batch was lost, the schedule
    stepped anyway, and nothing counted the drops (plan section 28).
"""

import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

try:  # flat files on Kaggle
    from modernbert import (
        DEFAULT_DEPTHS,
        ModernBertMultiDepthClassifier,
        collate_batch,
        load_checkpoint,
        load_encoder,
        load_tokenizer,
        make_length_batches,
        predict_logits,
        save_checkpoint,
        tokenize_texts,
    )
except ImportError:  # inside this package
    from name_that_llm.modernbert import (
        DEFAULT_DEPTHS,
        ModernBertMultiDepthClassifier,
        collate_batch,
        load_checkpoint,
        load_encoder,
        load_tokenizer,
        make_length_batches,
        predict_logits,
        save_checkpoint,
        tokenize_texts,
    )

RANK = 0
REDO_MAX = 8  # times a batch is done again after the GradScaler drops its step (65536 -> 256)


def log(msg: str):
    if RANK == 0:
        print(msg, flush=True)


def build_stage1_dataframe(cfg: dict, labels: list[str]) -> pd.DataFrame:
    """Stage 1's passages: a sample drawn beforehand (cfg ``pool_sample_path``), or Open Pool v17
    cleaned and drawn by ``match_weight`` plus Mark Barney 1k."""
    label_set = set(labels)
    if cfg.get("pool_sample_path"):
        df = pd.read_parquet(cfg["pool_sample_path"], columns=["text", "model"])
        df = df[df["model"].isin(label_set) & df["text"].notna()].reset_index(drop=True)
        log(f"Stage 1: fixed pool sample {cfg['pool_sample_path']}: {len(df):,} rows")
        return df
    pool = pd.read_parquet(cfg["pool_path"])
    n_raw = len(pool)
    pool = pool[pool["model"].isin(label_set)].copy()
    for flag in (
        "flag_near_train_prompt",
        "flag_train_prompt_regen",
        "flag_gemini37_routing_risk",
    ):
        if flag in pool.columns:
            pool = pool[~pool[flag].fillna(False).astype(bool)]
    # In Open Pool v17, filter kimi-k3 to high reasoning if column exists and leaves >= 1000 rows
    if "gen_reasoning" in pool.columns:
        is_kimi = pool["model"] == "kimi-k3"
        kimi_hi = is_kimi & (pool["gen_reasoning"].astype(str).str.lower() == "high")
        if int(kimi_hi.sum()) >= 1000:
            pool = pool[~is_kimi | kimi_hi]
            log(f"Stage 1: filtered kimi-k3 to gen_reasoning=='high' ({int(kimi_hi.sum())} rows)")

    n_per_label = int(cfg["n_per_label"])
    seed = int(cfg["pool_seed"])
    parts = []
    for i, (m, d) in enumerate(pool.groupby("model", sort=True)):
        if len(d) <= n_per_label:
            parts.append(d[["text", "model"]])
        else:
            rng = np.random.default_rng([seed, i])
            w = (
                d["match_weight"].fillna(1.0).clip(lower=1e-6).to_numpy()
                if "match_weight" in d.columns
                else np.ones(len(d))
            )
            keys = rng.random(len(d)) ** (1.0 / w)
            parts.append(d.iloc[np.argsort(-keys)[:n_per_label]][["text", "model"]])
    df = pd.concat(parts, ignore_index=True)
    log(f"Stage 1 Open Pool: {n_raw:,} raw -> {len(df):,} clean sampled rows")

    mb_path = cfg.get("markbarney_path")
    if mb_path and os.path.exists(mb_path):
        mb = pd.read_csv(mb_path)
        mb = mb[mb["model"].isin(label_set) & mb["text"].notna()][["text", "model"]].copy()
        mb_rep = int(cfg.get("markbarney_repeat", 2))
        df = pd.concat([df, *([mb] * mb_rep)], ignore_index=True)
        log(f"Stage 1 + Mark Barney 1k: +{len(mb):,} rows (x{mb_rep}) -> {len(df):,} total")
    return df


def make_optimizer_and_scheduler(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
    wd: float,
    total_steps: int,
    warmup_frac: float = 0.05,
):
    raw = model.module if hasattr(model, "module") else model
    enc_decay, enc_nodecay, head_decay, head_nodecay = [], [], [], []
    for name, p in raw.named_parameters():
        if not p.requires_grad:
            continue
        is_head = not name.startswith("encoder.")
        no_decay = p.ndim == 1 or name.endswith(".bias") or "norm" in name.lower()
        if is_head:
            (head_nodecay if no_decay else head_decay).append(p)
        else:
            (enc_nodecay if no_decay else enc_decay).append(p)
    groups = [
        {"params": enc_decay, "lr": backbone_lr, "weight_decay": wd},
        {"params": enc_nodecay, "lr": backbone_lr, "weight_decay": 0.0},
        {"params": head_decay, "lr": head_lr, "weight_decay": wd},
        {"params": head_nodecay, "lr": head_lr, "weight_decay": 0.0},
    ]
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-6)
    warmup = max(1, int(total_steps * warmup_frac))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return opt, sched


def train_epochs(
    model: nn.Module,
    ids: list[list[int]],
    y: np.ndarray,
    pad_id: int,
    epochs: int,
    global_bs: int,
    micro_bs: int,
    backbone_lr: float,
    head_lr: float,
    wd: float,
    label_smoothing: float,
    seed: int,
    device: torch.device,
    world: int,
    rank: int,
    max_steps: int = 0,
    log_every: int = 100,
    tag: str = "train",
    class_weight: torch.Tensor | None = None,
):
    """Run DDP fp16 training with length-bucketed batches and gradient accumulation; returns the
    seconds taken, the steps made and the GradScaler's drops."""
    lengths = np.array([len(x) for x in ids], dtype=np.int32)
    per_rank_bs = global_bs // world
    assert global_bs % world == 0 and per_rank_bs % micro_bs == 0, (global_bs, world, micro_bs)
    accum = per_rank_bs // micro_bs
    steps_per_ep = len(ids) // global_bs
    total_steps = max_steps if max_steps > 0 else max(1, steps_per_ep * epochs)
    opt, sched = make_optimizer_and_scheduler(model, backbone_lr, head_lr, wd, total_steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(weight=class_weight, label_smoothing=label_smoothing)

    model.train()
    step, scaler_skipped, lost = 0, 0, 0
    t0 = time.time()
    loss_sum, loss_n = 0.0, 0
    for ep in range(epochs):
        rng = np.random.default_rng(seed + ep * 1009)
        g_batches = make_length_batches(lengths, global_bs, rng, drop_last=(len(ids) >= global_bs))
        for b_idx in g_batches:
            if max_steps > 0 and step >= max_steps:
                break
            my_idx = b_idx[rank::world]
            for attempt in range(REDO_MAX + 1):
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                for a in range(accum):
                    sub = my_idx[a * micro_bs : (a + 1) * micro_bs]
                    if len(sub) == 0:
                        continue
                    inp, att, yb = collate_batch([ids[i] for i in sub], pad_id, y[sub])
                    inp = inp.to(device, non_blocking=True)
                    att = att.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    sync_ctx = (
                        model.no_sync()
                        if (isinstance(model, DDP) and a < accum - 1)
                        else torch.enable_grad()
                    )
                    with sync_ctx:
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            logits = model(inp, att)
                            loss = criterion(logits, yb) / accum
                        scaler.scale(loss).backward()
                        step_loss += float(loss.detach().cpu())
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale = scaler.get_scale() if scaler.is_enabled() else 0.0
                scaler.step(opt)
                scaler.update()
                # the scaler lowers its scale exactly when it found inf/NaN gradients and skipped
                # opt.step(); DDP has averaged the gradients, so every rank agrees
                if scaler.is_enabled() and scaler.get_scale() < scale:
                    scaler_skipped += 1
                    if attempt < REDO_MAX:
                        continue  # this batch again, at the lowered scale
                    lost += 1
                break
            sched.step()
            step += 1
            loss_sum += step_loss
            loss_n += 1
            if step % log_every == 0 or step == total_steps:
                dt = time.time() - t0
                log(
                    f"[{tag}] ep {ep + 1}/{epochs} step {step}/{total_steps} "
                    f"loss={loss_sum / max(1, loss_n):.4f} lr={sched.get_last_lr()[0]:.2e} "
                    f"({dt / step:.3f} s/step, elapsed {dt / 60:.1f} min) "
                    f"scaler_skipped {scaler_skipped} lost {lost}"
                )
                loss_sum, loss_n = 0.0, 0
        if max_steps > 0 and step >= max_steps:
            break
    return time.time() - t0, step, {"scaler_skipped": scaler_skipped, "lost": lost}


def run(cfg_path: str):
    global RANK
    cfg = json.loads(Path(cfg_path).read_text())
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    RANK = rank

    use_cuda = torch.cuda.is_available()
    if world > 1:
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True

    torch.manual_seed(int(cfg["seed"]) + rank)
    np.random.seed(int(cfg["seed"]) + rank)

    out_dir = Path(cfg["out"])
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    train = pd.read_csv(cfg["train_path"])
    subset = cfg.get("subset_labels")
    labels = sorted(subset) if subset else sorted(train["model"].unique().tolist())
    label_to_idx = {m: i for i, m in enumerate(labels)}
    # Assign folds on FULL train.csv so prompt-grouped splits align 100% with 18-class models
    gkf = GroupKFold(n_splits=5)
    full_splits = list(gkf.split(train, train["model"], train["prompt_id"]))
    in_subset = train["model"].isin(label_to_idx).to_numpy()
    y_train = train["model"].map(label_to_idx).fillna(-1).to_numpy(dtype=np.int64)
    tok = load_tokenizer(cfg["base"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    max_len = int(cfg["max_len"])
    depths = tuple(cfg.get("depths", list(DEFAULT_DEPTHS)))

    # ---------------- Stage 1: External Pre-training ----------------
    s1_dir = out_dir / "stage1"
    if not (s1_dir / "model.safetensors").exists():
        df1 = build_stage1_dataframe(cfg, labels)
        if cfg["mode"] == "timing":
            df1 = df1.sample(n=min(len(df1), 4096), random_state=int(cfg["seed"])).reset_index(
                drop=True
            )
        ids1 = tokenize_texts(tok, df1["text"].tolist(), max_len)
        y1 = df1["model"].map(label_to_idx).to_numpy(dtype=np.int64)
        cw1 = None
        if subset:
            cnt = np.bincount(y1, minlength=len(labels)).astype(np.float64)
            w = np.clip(cnt.mean() / np.maximum(cnt, 1.0), 0.5, 2.5)
            cw1 = torch.tensor(w, dtype=torch.float32, device=device)
            log(
                f"Stage 1 class counts: {dict(zip(labels, cnt.astype(int).tolist()))}, "
                f"weights={np.round(w, 3).tolist()}"
            )
        enc = load_encoder(cfg["base"], grad_ckpt=bool(cfg.get("grad_ckpt", True)))
        model = ModernBertMultiDepthClassifier(
            enc, depths, len(labels), drop=float(cfg.get("drop", 0.1))
        ).to(device)
        if world > 1:
            model = DDP(
                model, device_ids=[local_rank] if use_cuda else None, find_unused_parameters=True
            )
        max_steps = int(cfg.get("timing_steps", 60)) if cfg["mode"] == "timing" else 0
        dt, steps, drops1 = train_epochs(
            model,
            ids1,
            y1,
            pad_id=pad_id,
            epochs=int(cfg["s1_epochs"]),
            global_bs=int(cfg["s1_bs"]),
            micro_bs=int(cfg["micro_bs"]),
            backbone_lr=float(cfg["s1_lr"]),
            head_lr=float(cfg["s1_head_lr"]),
            wd=float(cfg["wd"]),
            label_smoothing=float(cfg["label_smoothing"]),
            seed=int(cfg["seed"]),
            device=device,
            world=world,
            rank=rank,
            max_steps=max_steps,
            log_every=20 if cfg["mode"] == "timing" else 200,
            tag="stage1",
            class_weight=cw1,
        )
        if cfg["mode"] == "timing":
            full_steps = (len(df1) // int(cfg["s1_bs"])) * int(cfg["s1_epochs"])
            est_h = (dt / max(1, steps)) * full_steps / 3600.0
            log(
                f"TIMING SUMMARY: {dt / max(1, steps):.3f} s/step -> est Stage 1 (~{full_steps} steps): {est_h:.2f} h"
            )
            if world > 1:
                dist.destroy_process_group()
            return
        if rank == 0:
            save_checkpoint(
                model, s1_dir, {"labels": labels, "cfg": cfg, "stage": "stage1", "scaler": drops1}
            )
            log(f"Saved Stage 1 checkpoint to {s1_dir} ({dt / 60:.1f} min, scaler {drops1})")
        del model, enc, ids1, df1
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        if world > 1:
            dist.barrier()

    # ---------------- Stage 2: 5-Fold GroupKFold(5) by prompt_id ----------------
    ids_tr = tokenize_texts(tok, train["text"].tolist(), max_len)
    oof_logits = np.zeros((len(train), len(labels)), dtype=np.float32)
    fold_ids = np.full(len(train), -1, dtype=np.int32)
    fold_bas = []

    for f, (tr_idx_all, va_idx_all) in enumerate(full_splits):
        f_dir = out_dir / f"fold{f}"
        holdout_npz = f_dir / "holdout.npz"
        fold_ids[va_idx_all] = f
        tr_idx = tr_idx_all[in_subset[tr_idx_all]]
        va_sub = in_subset[va_idx_all]
        if holdout_npz.exists() and (f_dir / "model.safetensors").exists():
            z = np.load(holdout_npz)
            oof_logits[va_idx_all] = z["logits"]
            ba = balanced_accuracy_score(
                y_train[va_idx_all][va_sub], z["logits"][va_sub].argmax(1)
            )
            fold_bas.append(float(ba))
            log(f"[fold {f}] restored existing holdout BA={ba:.4f}")
            continue

        enc = load_encoder(cfg["base"], grad_ckpt=bool(cfg.get("grad_ckpt", True)))
        model = ModernBertMultiDepthClassifier(
            enc, depths, len(labels), drop=float(cfg.get("drop", 0.1))
        ).to(device)
        load_checkpoint(model, s1_dir, device)
        if world > 1:
            model = DDP(
                model, device_ids=[local_rank] if use_cuda else None, find_unused_parameters=True
            )

        tr_ids_f = [ids_tr[i] for i in tr_idx]
        y_tr_f = y_train[tr_idx]
        dt, _, drops = train_epochs(
            model,
            tr_ids_f,
            y_tr_f,
            pad_id=pad_id,
            epochs=int(cfg["s2_epochs"]),
            global_bs=int(cfg["s2_bs"]),
            micro_bs=int(cfg["micro_bs"]),
            backbone_lr=float(cfg["s2_lr"]),
            head_lr=float(cfg["s2_head_lr"]),
            wd=float(cfg["wd"]),
            label_smoothing=float(cfg["label_smoothing"]),
            seed=int(cfg["seed"]) + 100 * (f + 1),
            device=device,
            world=world,
            rank=rank,
            log_every=50,
            tag=f"fold{f}",
        )
        if rank == 0:
            va_texts = train["text"].iloc[va_idx_all].tolist()
            va_logits = predict_logits(
                model,
                tok,
                va_texts,
                batch_size=int(cfg.get("eval_bs", 32)),
                max_len=max_len,
                device=device,
                amp_dtype=torch.float16 if use_cuda else torch.float32,
            )
            ba = float(
                balanced_accuracy_score(y_train[va_idx_all][va_sub], va_logits[va_sub].argmax(1))
            )
            fold_bas.append(ba)
            oof_logits[va_idx_all] = va_logits
            save_checkpoint(
                model,
                f_dir,
                {
                    "labels": labels,
                    "cfg": cfg,
                    "fold": f,
                    "holdout_balanced_accuracy": ba,
                    "scaler": drops,
                },
            )
            np.savez(holdout_npz, idx=va_idx_all, logits=va_logits)
            log(f"[fold {f}] done in {dt / 60:.1f} min | holdout BA={ba:.4f} | scaler {drops}")
        del model, enc
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        if world > 1:
            dist.barrier()

    if rank == 0:
        oof_ba = float(
            balanced_accuracy_score(y_train[in_subset], oof_logits[in_subset].argmax(1))
        )
        z = oof_logits[in_subset].astype(np.float64)
        z = z - z.max(axis=1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        oof_nll = float(-lp[np.arange(int(in_subset.sum())), y_train[in_subset]].mean())
        oof_df = pd.DataFrame(oof_logits, columns=labels)
        oof_df.insert(0, "fold", fold_ids)
        oof_df.insert(0, "model", train["model"].to_numpy())
        oof_df.insert(0, "prompt_id", train["prompt_id"].to_numpy())
        oof_df.insert(0, "id", train["id"].astype(str).to_numpy())
        oof_df.to_parquet(out_dir / "oof_logits.parquet", index=False)
        scaler_counts = {}
        for d in ["stage1"] + [f"fold{f}" for f in range(len(full_splits))]:
            m = out_dir / d / "meta.json"
            if m.exists():  # saves made before 9 December have no counts
                scaler_counts[d] = json.loads(m.read_text()).get("scaler")
        meta = {
            "labels": labels,
            "cfg": cfg,
            "scaler": scaler_counts,
            "fold_balanced_accuracies": fold_bas,
            "oof_balanced_accuracy": oof_ba,
            "oof_nll": oof_nll,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        log(
            f"ALL 5 FOLDS DONE | OOF BA={oof_ba:.4f} | OOF NLL={oof_nll:.4f} | folds={[round(x, 4) for x in fold_bas]}"
        )

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    run(sys.argv[1])
