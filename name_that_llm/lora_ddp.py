"""Two-stage LoRA training on several GPUs or TPU chips, with stage 2 on every prompt-grouped fold.

Run with ``torchrun --standalone --nproc_per_node=N lora_ddp.py cfg.json`` (references/
lora-2gpu-5fold-plan.md). kaggle_lora_train.py copies this file and ``lora.py`` verbatim into the
notebook's working folder, so it imports ``lora`` as a sibling module there.

* Stage 1: 1 epoch on the Open Pool sample, data-parallel (DDP): every GPU builds the same batch
  list from the same seed and takes its share of each batch, so the global batch and the recipe
  are the same as on one GPU.
* Stage 2: from the stage-1 weights, once per fold leaving that fold out (its held-out logits make
  ``oof_logits.parquet``), then once on all of train.csv.
* A batch whose fp16 loss is not finite on any GPU is skipped on all of them, so no GPU waits
  forever for another one's gradients; the log's ``skipped`` counts the batches lost this way.
* When the GradScaler finds inf/NaN gradients (the loss is finite), it lowers its scale and drops
  the optimizer step. Since 9 December the same batch is then done again at the lower scale, up to
  ``REDO_MAX`` times. Every planned step therefore makes one optimizer step, and the schedule moves
  only with real steps. ``scaler_skipped`` counts the scaler's drops. Before 9 December the dropped
  batch was lost and the schedule stepped anyway. The 14B's stage 2 lost 4 to 5 of its first steps
  per fold that way (section 26 of references/2026-12-02-top10-zero-budget-plan.md), and PyTorch
  warned that ``lr_scheduler.step()`` ran before ``optimizer.step()``. Before 7 December the
  scaler's drops were not counted at all (section 18). Since 10 December the scaler starts at
  2**12, not 65536: Gemma 4's timing run found its level at 256 in stage 1 and 1,024 to 2,048 in
  stage 2, and every halving on the way there costs a step.
* With one process on GPUs (a split trunk, or one GPU on Colab), gradient checkpointing is chosen
  per batch since 10 December (``CheckpointPlan``; ``"partial_ckpt": false`` in cfg.json turns it
  off): the last layers on each GPU run unchecked, as many as the batch's tokens leave memory
  for, which saves the recompute (+50% work) on them. A step that still runs out of memory is done
  again with every layer checkpointed. Several processes keep every layer checkpointed: one of
  them cannot redo a step alone.
* Without a GPU it runs on CPU with the gloo backend (the local smoke test).
* With ``"save_every_min"`` in cfg.json (remote_train.py sets it), a run can resume after the
  machine goes away: stage 1 saves its weights, optimizer and position every that many minutes
  to ``stage1_resume.pt``, and a rerun on the same output folder skips the finished stage 1 and
  folds (each fold writes ``holdout.npz`` last) and continues stage 1 from the last save.

With ``"split": true`` in cfg.json and one process, a trunk too large for one GPU is spread over
two (``lora.split_trunk``): the 24-layer Qwen3-14B trunk on two 15 GB T4s. With
``"stop_after_min"``, the run saves and stops cleanly once that much time has passed (a Kaggle
session ends after 12 h and keeps the output only of a run that finished): it prints ``PAUSED``
and exits with code 0, and a later run on the same output folder continues it.

With ``"accelerator": "tpu"`` in cfg.json, run it once as ``python lora_ddp.py cfg.json``: it starts
one PyTorch/XLA process per TPU chip itself (``xmp.spawn``). The recipe is the same; what changes:

* The trunk is bf16 and runs without autocast or loss scaling (bf16 does not overflow like fp16),
  and gradient checkpointing is off (a TPU v5e chip has 16 GB, enough for the 8B trunk at batch 1).
* Static shapes: every rank pads to the same length, the longest passage of the whole global
  batch rounded up to 64 tokens, and a last batch smaller than ``bs`` is dropped. XLA then compiles
  one training program per length (at most 6 at max_len 384) instead of one per batch.
* Gradients are averaged with ``xm.reduce_gradients``, and the loss is read back to the host only
  when it is logged, since every read waits for the TPU.
* Every rank builds its model on the CPU from the same seed, a few ranks at a time so host RAM
  holds only a few copies of the trunk at once, then moves it to its chip.

With ``"stage1_dir"`` in cfg.json (kaggle_stage2_tests.py), stage 1 is not trained: its saved weights
are loaded from that folder, the Open Pool is not read, and only stage 2 runs. The stage-2 changes
of step 2 of references/2026-12-02-top10-zero-budget-plan.md are switches in cfg ``"s2"``:

* ``pull_back`` (2c): after every step, move all trained weights this fraction of the way back to
  their stage-1 values, with AdamW's own decay (which pulls to 0) off.
* ``fresh_rank`` (2d): keep the stage-1 LoRA frozen and train a new one of this rank next to it. Both
  sit in one LoRA of rank r + fresh_rank (alpha scaled to match), so the saved checkpoint loads in
  the submission notebook with cfg r and alpha, as any other.
* ``lab_weight`` (2e): an extra linear head guesses which lab wrote the passage; its loss is added
  with this weight. It is not saved.
* ``centred_weight`` (2b): each batch is whole prompts, each prompt's 18 answers split over the
  GPUs. A second linear head reads the features minus their mean over the prompt, and its loss is
  added with this weight. Since 9 December the trained centred head is kept:
  - It is saved next to each fold's checkpoint as ``centered_head.safetensors``, in the format
    ``fit_centered_head`` writes and the submission notebook reads.
  - It is scored on the held-out prompts (``oof_centered_raw.parquet``, ``centered_bias.npy``).

  Before 9 December it was dropped. Three more switches go with it (CHEN Han's settings, section 18
  of the plan):
  - ``prompts_per_step``: how many prompts a step accumulates (CHEN Han: 4, so 72 passages).
  - ``head_dropout``: dropout on the features before both heads, while training (CHEN Han: 0.1).
  - ``micro_bs`` below a prompt's size, with one process (a split trunk): a prompt runs in two
    passes that give the exact gradient (``prompt_backward``).
* ``save_features`` (2g): write the frozen stage-1 features of train.csv before stage 2.
* ``skip_full`` / ``seed``: leave out the final fit on all of train.csv; another random seed.

With ``"pooling": "last"``, ``"final_norm": true`` and ``"end_token"`` in cfg.json (run D of step 3),
the features are read at each passage's last token, the trunk keeps its final norm, and passages
end in that token instead of the tokenizer's EOS: how Qwen3-Embedding was trained to be read.

With ``"pool_sample_path"`` in cfg.json (step 3 of the same plan), stage 1 trains on that parquet's
rows (text, model) as they are, instead of drawing its own sample from the Open Pool.
"""

import contextlib
import copy
from datetime import timedelta
import gc
import json
import math
import os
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
    from lora import (
        LoRAClassifier,
        batches,
        collate,
        fit_centered_head,
        load_checkpoint,
        load_tokenizer,
        load_trunk,
        predict_features,
        predict_logits,
        save_checkpoint,
        static_len,
        tokenize,
    )
except ImportError:  # inside this package
    from name_that_llm.lora import (
        LoRAClassifier,
        batches,
        collate,
        fit_centered_head,
        load_checkpoint,
        load_tokenizer,
        load_trunk,
        predict_features,
        predict_logits,
        save_checkpoint,
        static_len,
        tokenize,
    )


LAB_OF = ("claude", "gemini", "glm", "gpt", "kimi", "qwen")  # a label starts with its lab's name
REDO_MAX = 8  # times a batch is done again after the GradScaler drops its step (4096 -> 16)
INIT_SCALE = 2.0**12  # the GradScaler's first scale (its default, 65536, is 4-8 halvings too high)


class Stage2Classifier(LoRAClassifier):
    """``LoRAClassifier`` plus training-only heads (``aux``) and dropout before the heads.

    ``aux`` is never in the checkpoint; the centred head is saved on its own."""

    def add_aux(self, n_labs: int = 0, centred: bool = False, head_dropout: float = 0.0):
        self.aux = nn.ModuleDict()
        self.head_drop = nn.Dropout(head_dropout)  # used by centred_loss only
        dim, dev = self.head.in_features, self.head.weight.device
        if n_labs:
            self.aux["lab"] = nn.Linear(dim, n_labs).to(dev)
        if centred:  # starts as a copy of the plain head
            self.aux["centred"] = copy.deepcopy(self.head)

    def forward(self, input_ids, attention_mask, want_features: bool = False):
        z = self.extract_features(input_ids, attention_mask)
        return z if want_features else self.head(z)

    def trainable_state(self) -> dict:
        return {k: v for k, v in super().trainable_state().items() if not k.startswith("aux.")}


def widen_lora(state: dict, r: int, fresh: int) -> dict:
    """Stage-1 LoRA of rank ``r`` as the first rows/columns of one of rank ``r + fresh``; the new
    rows of A are random (Kaiming, as a new LoRA) and the new columns of B are zero."""
    out = {}
    for n, v in state.items():
        if n.endswith("lora_A"):
            new = torch.empty(fresh, v.shape[1])
            nn.init.kaiming_uniform_(new, a=math.sqrt(5))
            v = torch.cat([v, new.to(v.dtype)], 0)
        elif n.endswith("lora_B"):
            v = torch.cat([v, torch.zeros(v.shape[0], fresh, dtype=v.dtype)], 1)
        out[n] = v
    return out


def freeze_old_rank(model, r: int):
    """Zero the gradient of the stage-1 rows of A and columns of B (set AdamW's decay to 0 too)."""

    def mask_a(g):
        g = g.clone()
        g[:r] = 0
        return g

    def mask_b(g):
        g = g.clone()
        g[:, :r] = 0
        return g

    for n, p in model.named_parameters():
        if n.endswith("lora_A"):
            p.register_hook(mask_a)
        elif n.endswith("lora_B"):
            p.register_hook(mask_b)


def prompt_batches(groups: np.ndarray, rng, per_step: int = 1) -> list[list[np.ndarray]]:
    """Steps of ``per_step`` prompts (the last one may have fewer). A prompt is all its passages
    in random order, and the prompts come in random order."""
    out = [rng.permutation(np.flatnonzero(groups == g)) for g in np.unique(groups)]
    out = [out[i] for i in rng.permutation(len(out))]
    return [out[i : i + per_step] for i in range(0, len(out), per_step)]


def centred_loss(model, feats, y_mine, world, rank, class_w, weight, smoothing):
    """Plain plus prompt-centred cross-entropy over one prompt split across GPUs.

    Every rank holds all rows' features, others' without gradient, and computes the loss of the
    whole prompt. Its gradient for its own rows is then exact (the mean couples all rows). DDP
    averages over ranks, so the gradient into the trunk is scaled by ``world``; the heads, which
    see the whole prompt on every rank, are not."""
    full, ys = feats, y_mine
    if world > 1:
        n = torch.tensor([len(feats)], device=feats.device)
        sizes = [torch.zeros_like(n) for _ in range(world)]
        dist.all_gather(sizes, n)
        cap = max(int(s) for s in sizes)
        pad_z = torch.zeros(cap, feats.shape[1], dtype=feats.dtype, device=feats.device)
        pad_y = torch.zeros(cap, dtype=y_mine.dtype, device=feats.device)
        pad_z[: len(feats)], pad_y[: len(feats)] = feats.detach(), y_mine
        zs, yy = [torch.zeros_like(pad_z) for _ in sizes], [torch.zeros_like(pad_y) for _ in sizes]
        dist.all_gather(zs, pad_z)
        dist.all_gather(yy, pad_y)
        zs = [z[: int(s)] for z, s in zip(zs, sizes)]
        zs[rank] = feats.detach() + world * (feats - feats.detach())
        full, ys = torch.cat(zs), torch.cat([t[: int(s)] for t, s in zip(yy, sizes)])
    ce = lambda out: nn.functional.cross_entropy(
        out.float(), ys, weight=class_w, label_smoothing=smoothing
    )
    cent = full - full.mean(0, keepdim=True)
    drop = model.head_drop  # its own mask for each head
    return ce(model.head(drop(full))) + weight * ce(model.aux["centred"](drop(cent)))


def rng_state():
    """The CPU and every GPU's random state (dropout draws from both)."""
    return torch.get_rng_state(), (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )


def set_rng_state(state):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state_all(state[1])


def prompt_backward(fwd, tok, ids, rows, mbs: int, device, amp_dtype, use_amp, loss_of, scale):
    """One prompt in micro-batches of ``mbs`` passages, with the gradient of a single pass.

    For one process holding a trunk too large to backprop a whole prompt at once (the 14B, split
    over two GPUs). Pass 1 computes the features of every passage without gradient. The loss on
    them gives the heads their gradient and the features theirs, ``g``. Pass 2 runs each
    micro-batch again with gradient and pushes its rows of ``g`` into the trunk. Each micro-batch
    starts pass 2 from the random state it started pass 1 with, so the LoRA dropout masks match.
    Returns the loss; when it is not finite nothing is backpropagated."""
    subs = [rows[i : i + mbs] for i in range(0, len(rows), mbs)]
    states, zs = [], []
    for sub in subs:
        states.append(rng_state())
        input_ids, mask = collate(tok, ids, sub, device, None)
        with (
            torch.no_grad(),
            torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp),
        ):
            zs.append(fwd(input_ids, mask, want_features=True).float())
    z = torch.cat(zs).requires_grad_(True)
    loss = loss_of(z)
    if not torch.isfinite(loss):
        return loss
    scale(loss).backward()  # the heads' gradients, and z.grad
    after = rng_state()  # the heads' dropout drew after pass 1; go on from there
    start = 0
    for sub, state in zip(subs, states):
        set_rng_state(state)
        input_ids, mask = collate(tok, ids, sub, device, None)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            z_sub = fwd(input_ids, mask, want_features=True)
        z_sub.float().backward(z.grad[start : start + len(sub)])
        start += len(sub)
    set_rng_state(after)
    return loss


def sample_pool(pool: pd.DataFrame, n_per_label: int, seed: int) -> pd.DataFrame:
    """Same draw as name_that_llm/dataset.py: weighted sampling without replacement by
    match_weight (Efraimidis-Spirakis), up to ``n_per_label`` passages per label."""
    parts = []
    for _, d in pool.groupby("model"):
        rng = np.random.default_rng([seed, len(parts)])
        keys = rng.random(len(d)) ** (1.0 / d.match_weight.clip(lower=1e-6).to_numpy())
        parts.append(d.iloc[np.argsort(-keys)[: min(n_per_label, len(d))]])
    return pd.concat(parts, ignore_index=True)


RANK = 0  # this process's rank, set in run()
DEADLINE = None  # time.time() after which the run saves and stops (cfg "stop_after_min")
RATE = None  # seconds per step of the last training stage in this process


class Paused(Exception):
    """The time budget is used up; what is done is saved, and a rerun continues from it."""


def out_of_time(need_s: float = 0.0) -> bool:
    return DEADLINE is not None and time.time() + need_s > DEADLINE


def log0(*args):
    if RANK == 0:
        print(*args, flush=True)


class Comm:
    """What training needs from the process group: torch.distributed (NCCL on GPU, gloo on CPU)
    or PyTorch/XLA on TPU."""

    def __init__(self, xla: bool):
        self.xla = xla
        if xla:
            import torch_xla
            import torch_xla.core.xla_model as xm
            import torch_xla.runtime as xr

            self.xm = xm
            self.rank, self.world = xr.global_ordinal(), xr.world_size()
            self.device = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
            self.sync = getattr(torch_xla, "sync", None) or xm.mark_step
            self.amp = torch.bfloat16  # the trunk's dtype; no autocast on XLA
            return
        use_cuda = torch.cuda.is_available()
        world_env = int(os.environ.get("WORLD_SIZE", "1"))
        if world_env > 1:
            # a GPU waits at most 30 min for another one (rank 0 alone scores each held-out fold)
            dist.init_process_group("nccl" if use_cuda else "gloo", timeout=timedelta(minutes=30))
            self.rank, self.world = dist.get_rank(), dist.get_world_size()
        else:
            self.rank, self.world = 0, 1
        if use_cuda:
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", self.rank)))
            self.device = torch.device("cuda", torch.cuda.current_device())
            major = torch.cuda.get_device_capability()[0]
            self.amp = torch.bfloat16 if major >= 8 else torch.float16
        else:
            self.device, self.amp = torch.device("cpu"), torch.float32

    def barrier(self, tag: str):
        if self.xla:
            self.xm.rendezvous(tag)
        elif self.world > 1:
            dist.barrier()

    def close(self):
        if not self.xla and self.world > 1:
            dist.destroy_process_group()


class _CudaMemory:
    """The CUDA caching allocator's counters for a device (a test passes its own)."""

    allocated = staticmethod(torch.cuda.memory_allocated)
    peak = staticmethod(torch.cuda.max_memory_allocated)
    reset_peak = staticmethod(torch.cuda.reset_peak_memory_stats)

    @staticmethod
    def capacity(device) -> int:
        """What PyTorch can hold on ``device``: what it holds now plus what is free."""
        return torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device)


def _tensors(x):
    """Every tensor in ``x`` (also inside tuples, lists and dicts)."""
    if torch.is_tensor(x):
        yield x
    elif isinstance(x, (tuple, list)):
        for v in x:
            yield from _tensors(v)
    elif isinstance(x, dict):
        for v in x.values():
            yield from _tensors(v)


def _storage_key(t: torch.Tensor):
    return t.device, t.untyped_storage().data_ptr()


class CheckpointPlan:
    """Gradient checkpointing chosen per batch, for one process on one GPU or on a trunk split
    over two (step 2 of references/2026-12-10-training-speed-review-reply.md).

    Checkpointing recomputes a layer's forward in backward: +50% work on a frozen trunk. A layer
    left unchecked keeps its activations until backward instead, several hundred KB a token, so a
    batch of long passages cannot leave every layer unchecked on a T4. Before each batch,
    ``set_for`` leaves unchecked the last layers on each GPU, as many as that batch's tokens leave
    room for. Backward reaches them first and frees them before it recomputes any checkpointed
    layer, so their activations and a recomputed layer's never need memory at the same time.

    The room is predicted from what ``calibrate`` measures at the start, on the run's own model
    and devices, each as a constant plus bytes a token:

    * what each layer keeps for backward when unchecked (``saved_tensors_hooks``, two lengths);
    * the peak of a fully checkpointed forward and backward over what was allocated before, less
      the gradients (two batch sizes).

    A batch's layers fit on a GPU while what is allocated before it, the gradients still to come,
    the checkpointed batch's need and the unchecked layers add up to at most what PyTorch can hold
    there less ``margin``. Each backward's measured peak raises the prediction for later batches
    where it was higher. A step that still runs out of memory is done again with every layer
    checkpointed (``train_stage_ddp``), and the prediction rises by ``margin``.
    """

    MIN_TOKENS = 1024  # a peak above the prediction is spread over at least this many tokens

    def __init__(self, model, margin_gib: float = 1.0, mem=None):
        self.layers = list(model.trunk.layers)
        self.devs = [next(layer.parameters()).device for layer in self.layers]
        self.groups: dict = {}
        for i, d in enumerate(self.devs):
            self.groups.setdefault(d, []).append(i)
        trainable = [p for p in model.parameters() if p.requires_grad]
        for p in trainable:
            self.groups.setdefault(p.device, [])
        self.params = {d: [p for p in trainable if p.device == d] for d in self.groups}
        self.margin = margin_gib * 2**30
        self.mem = mem or _CudaMemory()
        n = len(self.layers)
        self.fixed, self.slope = [0.0] * n, [0.0] * n  # one layer left unchecked
        self.full = {d: (0.0, 0.0) for d in self.groups}  # a fully checkpointed batch
        self.extra = {d: 0.0 for d in self.groups}  # bytes a token that peaks added
        self.cap = {d: 0 for d in self.groups}
        self.forced, self.pending, self.any_unchecked = False, None, False
        self.stage_start()

    @staticmethod
    def supported(model) -> bool:
        """Decoder layers that each read their own ``gradient_checkpointing`` switch, as
        transformers' ``GradientCheckpointingLayer`` does, with checkpointing switched on."""
        layers = list(getattr(model.trunk, "layers", None) or [])
        return bool(layers) and all(
            any(c.__name__ == "GradientCheckpointingLayer" for c in type(layer).__mro__)
            and getattr(layer, "gradient_checkpointing", False)
            and hasattr(layer, "_gradient_checkpointing_func")
            for layer in layers
        )

    def _set(self, unchecked):
        unchecked = set(unchecked)
        for i, layer in enumerate(self.layers):
            layer.gradient_checkpointing = i not in unchecked

    def _grads_to_come(self, d) -> int:
        return sum(p.numel() * p.element_size() for p in self.params[d] if p.grad is None)

    @staticmethod
    def _dummy(token_id: int, rows: int, length: int, device):
        """A batch of one repeated token whose last row is half padding, as real batches have."""
        ids = torch.full((rows, length), token_id, dtype=torch.long, device=device)
        mask = torch.ones_like(ids)
        mask[-1, length // 2 :] = 0
        return ids, mask

    def calibrate(self, model, amp_dtype, token_id: int, rows: int, max_len: int):
        """Measure what ``set_for`` predicts from (see the class docstring). The random state is
        left as it was, and no gradient is kept."""
        cuda = sorted({d.index for d in self.groups if d.type == "cuda"})
        was = model.training
        with torch.random.fork_rng(devices=cuda):
            model.train()
            try:
                self._measure_layers(model, amp_dtype, token_id)
                self._measure_full(model, amp_dtype, token_id, rows, max_len)
            finally:
                self._set(())
                model.train(was)
                for p in model.parameters():
                    p.grad = None
        self.cap = {d: self.mem.capacity(d) for d in self.groups}

    def _measure_layers(self, model, amp_dtype, token_id: int):
        """Bytes each layer keeps for backward when unchecked, at two lengths. Each storage
        counts once, and what is kept anyway is left out: weights, the layer's input, and on the
        first device the mask and rotary tables that all its layers share (each layer on the
        second device keeps its own copies)."""
        dev0 = model.trunk.embed_tokens.weight.device
        lengths = (64, 192)
        kept = [
            self._saved_by_layer(model, *self._dummy(token_id, 2, n, dev0), amp_dtype)
            for n in lengths
        ]
        t1, t2 = (2 * n for n in lengths)
        for i in range(len(self.layers)):
            per = max((kept[1][i] - kept[0][i]) / (t2 - t1), 0.0)
            self.slope[i], self.fixed[i] = per, max(kept[0][i] - per * t1, 0.0)

    def _saved_by_layer(self, model, ids, mask, amp_dtype) -> list[int]:
        """One forward with every layer unchecked: the bytes each layer saves for backward."""
        dev0 = ids.device
        seen = {_storage_key(t) for t in (*model.parameters(), *model.buffers())}
        got, cur = [0] * len(self.layers), [None]

        def enter(i):
            def hook(mod, args, kwargs):
                cur[0] = i
                x = args[0] if args else kwargs.get("hidden_states")
                shared = list(_tensors(kwargs)) if self.devs[i] == dev0 else []
                seen.update(_storage_key(t) for t in [x, *shared] if torch.is_tensor(t))

            return hook

        def leave(mod, args, out):
            cur[0] = None

        def pack(t):
            key = _storage_key(t)
            if cur[0] is not None and key not in seen:
                seen.add(key)
                got[cur[0]] += t.untyped_storage().nbytes()
            return t

        hooks = [
            layer.register_forward_pre_hook(enter(i), with_kwargs=True)
            for i, layer in enumerate(self.layers)
        ]
        hooks += [layer.register_forward_hook(leave) for layer in self.layers]
        self._set(range(len(self.layers)))
        try:
            with (
                torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t),
                torch.autocast(dev0.type, dtype=amp_dtype, enabled=dev0.type == "cuda"),
            ):
                out = model.trunk(input_ids=ids, attention_mask=mask)
            del out
        finally:
            for h in hooks:
                h.remove()
        return got

    def _measure_full(self, model, amp_dtype, token_id: int, rows: int, max_len: int):
        """Each device's peak during a fully checkpointed forward and backward, over what was
        allocated before and the gradients, at a quarter of ``max_len`` and at ``max_len``."""
        dev0 = model.trunk.embed_tokens.weight.device
        if dev0.type != "cuda":
            return  # no allocator counters on the CPU; a test sets ``full`` itself
        self._set(())
        points = []
        for length in (max(16, max_len // 4), max_len):
            ids, mask = self._dummy(token_id, rows, length, dev0)
            for p in model.parameters():
                p.grad = None
            start = {}
            for d in self.groups:
                start[d] = self.mem.allocated(d) + self._grads_to_come(d)
                self.mem.reset_peak(d)
            with torch.autocast("cuda", dtype=amp_dtype):
                out = model(ids, mask)
            (out.float().sum() * 0.0).backward()
            del out
            points.append((ids.numel(), {d: self.mem.peak(d) - start[d] for d in self.groups}))
        (t1, e1), (t2, e2) = points
        for d in self.groups:
            per = max((e2[d] - e1[d]) / (t2 - t1), 0.0)
            self.full[d] = (max(e1[d] - per * t1, 0.0), per)

    def describe(self) -> str:
        parts = []
        for d, idx in self.groups.items():
            fixed, per = self.full[d]
            text = f"{d}: "
            if idx:
                kb = [self.slope[i] / 1024 for i in idx]
                text += (
                    f"layers {idx[0]}-{idx[-1]} keep {min(kb):.0f}-{max(kb):.0f} KB a token "
                    f"unchecked (+{sum(self.fixed[i] for i in idx) / 2**20:.0f} MB); "
                )
            parts.append(
                text + f"a checkpointed batch needs {fixed / 2**30:.2f} GiB + {per / 1024:.0f} "
                f"KB a token; {self.cap[d] / 2**30:.1f} GiB usable, "
                f"{self.margin / 2**30:.1f} kept free"
            )
        return "partial checkpointing: " + "; ".join(parts)

    def set_for(self, n_tokens: int | None):
        """Choose the layers to leave unchecked in a batch of ``n_tokens`` (rows x padded
        length) and start measuring its peak. ``None``: every layer checkpointed, unmeasured."""
        for d in self.groups:  # what ran since the last batch (optimizer step, scoring) counts
            self.peak[d] = max(self.peak[d], self.mem.peak(d))
        if n_tokens is None:
            self._set(())
            self.pending = None
            return
        chosen, unchecked = {}, []
        for d, idx in self.groups.items():
            fixed, per = self.full[d]
            need = self.mem.allocated(d) + self._grads_to_come(d) + fixed
            need += (per + self.extra[d]) * n_tokens
            room, mine = self.cap[d] - self.margin - need, []
            for i in reversed(idx):  # from the last layer on this device down
                cost = self.fixed[i] + self.slope[i] * n_tokens
                if self.forced or cost > room:
                    break
                room -= cost
                mine.append(i)
            chosen[d] = (need, mine)
            unchecked += mine
            self.mem.reset_peak(d)
        self._set(unchecked)
        self.pending = (n_tokens, chosen)
        self.any_unchecked = self.any_unchecked or bool(unchecked)
        for count in (self.stage, self.since_log):
            count["layer_tokens"] += n_tokens * len(self.layers)
            count["unchecked"] += n_tokens * len(unchecked)

    def observe(self):
        """After a batch's backward: where its peak beat the prediction, raise later ones."""
        if self.pending is None:
            return
        n_tokens, chosen = self.pending
        self.pending = None
        for d, (need, mine) in chosen.items():
            got = self.mem.peak(d)
            self.peak[d] = max(self.peak[d], got)
            predicted = need + sum(self.fixed[i] + self.slope[i] * n_tokens for i in mine)
            if got > predicted:
                self.extra[d] += (got - predicted) / max(n_tokens, self.MIN_TOKENS)

    def out_of_memory(self):
        """A batch ran out of memory with layers unchecked: predict ``margin`` more for it."""
        n_tokens = self.pending[0] if self.pending else self.MIN_TOKENS
        for d in self.groups:
            self.extra[d] += self.margin / max(n_tokens, self.MIN_TOKENS)
        self.pending = None
        self.stage["ooms"] += 1
        self.since_log["ooms"] += 1

    @contextlib.contextmanager
    def checkpoint_all(self):
        """Batches run inside check every layer (their peaks still count)."""
        self.forced = True
        try:
            yield
        finally:
            self.forced = False

    def stage_start(self):
        self.stage = {"layer_tokens": 0, "unchecked": 0, "ooms": 0}
        self.since_log = dict(self.stage)
        self.peak = {d: 0 for d in self.groups}
        for d in self.groups:
            self.mem.reset_peak(d)

    def stage_summary(self) -> dict:
        for d in self.groups:
            self.peak[d] = max(self.peak[d], self.mem.peak(d))
        s = self.stage
        return {
            "unchecked_share": round(s["unchecked"] / max(1, s["layer_tokens"]), 4),
            "oom_redos": s["ooms"],
            "peak_gib": [round(self.peak[d] / 2**30, 2) for d in self.groups],
            "usable_gib": [round(self.cap[d] / 2**30, 2) for d in self.groups],
        }

    def interval_note(self) -> str:
        """For the log line: the share of layer-tokens left unchecked since the last one."""
        s = self.since_log
        self.since_log = {"layer_tokens": 0, "unchecked": 0, "ooms": 0}
        note = f", {s['unchecked'] / max(1, s['layer_tokens']):.0%} unchecked"
        return note + (f", {s['ooms']} out-of-memory redo(s)" if s["ooms"] else "")


def train_stage_ddp(
    comm,
    fwd,
    model,
    tok,
    texts,
    y,
    *,
    epochs: float,
    lr_lora: float,
    lr_head: float,
    bs: int,
    max_len: int,
    n_classes: int,
    amp_dtype,
    seed: int = 0,
    max_steps: int | None = None,
    log_every: int = 50,
    resume: str | None = None,
    save_every_s: float = 0,
    micro_bs: int | None = None,
    label_smoothing: float = 0.0,
    s2: dict | None = None,
    groups=None,
    lab_of=None,
    anchor: dict | None = None,
    ckpt_plan: CheckpointPlan | None = None,
):
    """``lora.train_stage`` on several processes: same schedule, global batch ``bs``.

    ``fwd`` is the DDP wrapper on GPU/CPU (it averages the gradients in backward) and the bare
    model on XLA (gradients averaged by ``xm.reduce_gradients``).

    With ``resume`` (a file path, GPU/CPU only), rank 0 saves the trainable weights, the optimizer,
    the schedule and the position in the batch order there every ``save_every_s`` seconds; if the
    file exists at the start, training continues from it. The batch order of the interrupted epoch
    is rebuilt from the saved RNG state and the batches already done are passed over.

    ``s2`` (the module docstring), with ``groups`` (prompt of each passage), ``lab_of`` (lab index of
    each label) and ``anchor`` (stage-1 weights by name), switches the stage-2 changes on.

    ``ckpt_plan`` (one process only) picks the layers each batch leaves unchecked
    (``CheckpointPlan``), and a step that runs out of GPU memory is done again with every layer
    checkpointed."""
    s2 = s2 or {}
    by_prompt = s2.get("centred_weight", 0) > 0
    per_step = int(s2.get("prompts_per_step", 1))
    pull = float(s2.get("pull_back", 0))
    rank, world, xla = comm.rank, comm.world, comm.xla
    device = model.head.weight.device
    rng = np.random.default_rng(seed)
    ids = tokenize(tok, texts, max_len)
    y = np.asarray(y)
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    class_w = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), device=device)

    per_epoch = (
        math.ceil(len(np.unique(groups)) / per_step) if by_prompt else math.ceil(len(ids) / bs)
    )
    total = math.ceil(epochs * per_epoch)
    if max_steps is not None:
        total = min(total, max_steps)
    lora = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    # the pull-back replaces AdamW's decay, and decay would shrink a frozen stage-1 LoRA
    decay = 0.0 if pull or s2.get("fresh_rank") else 0.01
    opt = torch.optim.AdamW(
        [{"params": lora, "lr": lr_lora}, {"params": rest, "lr": lr_head}], weight_decay=decay
    )
    anchors = [(p, anchor[n].to(device=p.device, dtype=p.dtype))
               for n, p in model.named_parameters()
               if pull and p.requires_grad and not n.startswith("aux.")]  # fmt: skip
    lab_idx = torch.as_tensor(lab_of, device=device) if s2.get("lab_weight") else None
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warm
            if s < warm
            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
        ),
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=INIT_SCALE, enabled=use_amp and amp_dtype == torch.float16
    )
    if ckpt_plan is not None:
        ckpt_plan.stage_start()
    # every rank needs a share of each batch; on XLA every batch also needs the same shape
    min_batch = bs if xla else world
    # the steps after the first few (and, on XLA, after most compiling) give the steady s/step
    warm_steps = min(20, total // 2)

    def piece_loss(sub, w_c):
        """Forward and backward of one piece of a step (a micro-batch, or one prompt), its loss
        weighted by ``w_c``; returns the loss. A loss that is not finite is not backpropagated."""
        target = torch.as_tensor(y[sub]).to(device)
        if by_prompt:
            loss_of = lambda z: centred_loss(
                model, z, target, world, rank, class_w, float(s2["centred_weight"]),
                label_smoothing,
            )  # fmt: skip
            if micro_bs and micro_bs < len(sub):
                assert world == 1, "a prompt in micro-batches needs one process"
                if ckpt_plan is not None:  # two passes per micro-batch: keep it simple, check all
                    ckpt_plan.set_for(None)
                return prompt_backward(
                    fwd, tok, ids, sub, micro_bs, device, amp_dtype, use_amp, loss_of,
                    lambda loss: scaler.scale(loss * w_c),
                )  # fmt: skip
        input_ids, mask = collate(tok, ids, sub, device, None)
        if ckpt_plan is not None:
            ckpt_plan.set_for(input_ids.numel())
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if by_prompt or lab_idx is not None:
                z = fwd(input_ids, mask, want_features=True)
            else:
                logits = fwd(input_ids, mask)
        if by_prompt:
            loss = loss_of(z.float())
        else:
            if lab_idx is not None:
                logits = model.head(z.float())
            loss = nn.functional.cross_entropy(
                logits.float(), target, weight=class_w, label_smoothing=label_smoothing
            )
            if lab_idx is not None:
                lab_logits = model.aux["lab"](z.float()).float()
                loss = loss + float(s2["lab_weight"]) * nn.functional.cross_entropy(
                    lab_logits, lab_idx[target]
                )
        if torch.isfinite(loss):
            scaler.scale(loss * w_c).backward()
            if ckpt_plan is not None:
                ckpt_plan.observe()
        return loss

    def pieces_once(pieces):
        """Forward and backward of every piece of a step: (every loss finite, the step's loss)."""
        step_loss = 0.0
        for ci, (sub, w_c) in enumerate(pieces):
            no_sync = world > 1 and ci < len(pieces) - 1 and hasattr(fwd, "no_sync")
            with fwd.no_sync() if no_sync else torch.enable_grad():
                sub_loss = piece_loss(sub, w_c)
            if not torch.isfinite(sub_loss):
                return False, 0.0
            step_loss += sub_loss.item() * w_c
        return True, step_loss

    def run_pieces(pieces):
        """``pieces_once``. With a ``ckpt_plan``, a step that runs out of GPU memory while some
        layers are unchecked is done again with every layer checkpointed, from the same random
        state, so it trains on what a fully checkpointed run would have."""
        if ckpt_plan is None:
            return pieces_once(pieces)
        state, ckpt_plan.any_unchecked = rng_state(), False
        try:
            return pieces_once(pieces)
        except torch.cuda.OutOfMemoryError:
            if not ckpt_plan.any_unchecked:
                raise
        # past the except block, the failed pass's tensors went with its traceback
        ckpt_plan.out_of_memory()
        opt.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        set_rng_state(state)
        log0(f"step {step + 1}: out of GPU memory with layers unchecked; done again checkpointed")
        with ckpt_plan.checkpoint_all():
            return pieces_once(pieces)

    step, skipped, scaler_skipped, resumed_at = 0, 0, 0, 0
    if resume and os.path.exists(resume):
        st = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict({k: v.to(device) for k, v in st["model"].items()}, strict=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        if st["scaler"] and scaler.is_enabled():  # empty when saved by a bf16 run (no scaling)
            scaler.load_state_dict(st["scaler"])
        rng.bit_generator.state = st["epoch_rng"]
        step, skipped, resumed_at = st["epoch_first_step"], st["skipped"], st["step"]
        scaler_skipped = st.get("scaler_skipped", 0)  # absent in saves made before 7 December
        log0(f"resuming at step {resumed_at}/{total} from {resume}")
        del st

    def save_resume(epoch_rng, epoch_first_step):
        tmp = resume + ".tmp"
        torch.save(
            {
                "model": model.trainable_state(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch_rng": epoch_rng,
                "epoch_first_step": epoch_first_step,
                "step": step,
                "skipped": skipped,
                "scaler_skipped": scaler_skipped,
            },
            tmp,
        )
        os.replace(tmp, resume)  # a copy taken meanwhile gets the old file or the new one, whole

    fwd.train()
    run_n, t0, t_warm = 0, time.time(), None
    passes, passes_warm = 0, 0  # forward-backward passes, a scaler redo included
    t_saved, t_log, step_log = t0, t0, resumed_at
    warm_steps = min(resumed_at + warm_steps, total - 1)
    run_loss = torch.zeros((), device=device) if xla else 0.0
    while step < total:
        epoch_rng, epoch_first_step = copy.deepcopy(rng.bit_generator.state), step
        plan = prompt_batches(groups, rng, per_step) if by_prompt else batches(ids, bs, True, rng)
        for idx in plan:  # same list on every rank
            if step >= total:
                break
            if by_prompt:  # a prompt shared out over the ranks needs a passage for each
                idx = [p for p in idx if len(p) >= min_batch]
            # the last batch of an epoch, or no prompt left; the same on every rank
            if len(idx) < (1 if by_prompt else min_batch):
                continue
            if step < resumed_at:  # done before the restart (the schedule was restored)
                step += 1
                continue
            if by_prompt:  # one piece per prompt, its passages shared out over the ranks
                pieces = [(p[rank::world], 1.0 / len(idx)) for p in idx]
            else:
                mine = idx[rank::world]
                mbs = micro_bs if (micro_bs and not xla and micro_bs < len(mine)) else len(mine)
                pieces = [
                    (mine[i : i + mbs], min(mbs, len(mine) - i) / len(mine))
                    for i in range(0, len(mine), mbs)
                ]
            opt.zero_grad(set_to_none=True)
            if xla:
                length = static_len(ids, idx, max_len)
                input_ids, mask = collate(tok, ids, mine, device, length)
                target = torch.as_tensor(y[mine]).to(device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = fwd(input_ids, mask)
                loss = nn.functional.cross_entropy(
                    logits.float(), target, weight=class_w, label_smoothing=label_smoothing
                )
                loss.backward()
                comm.xm.reduce_gradients(opt)
                torch.nn.utils.clip_grad_norm_(lora + rest, 1.0)
                opt.step()
                comm.sync()  # run this step's graph on the TPU
                passes += 1
                run_loss = run_loss + loss.detach()
                run_n += 1
            else:
                for attempt in range(REDO_MAX + 1):
                    if attempt:
                        opt.zero_grad(set_to_none=True)
                    batch_ok, batch_loss = run_pieces(pieces)
                    passes += 1
                    ok = torch.tensor(float(batch_ok), device=device)
                    if world > 1:
                        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                    if ok.item() < 1:
                        opt.zero_grad(set_to_none=True)
                        skipped += 1  # fp16 overflow on some GPU; every GPU drops this batch
                        break
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(lora + rest, 1.0)
                    scale = scaler.get_scale() if scaler.is_enabled() else 0.0
                    scaler.step(opt)
                    scaler.update()
                    # the scaler lowers its scale exactly when it found inf/NaN gradients and
                    # skipped opt.step(); DDP has averaged the gradients, so all ranks agree
                    if scaler.is_enabled() and scaler.get_scale() < scale:
                        scaler_skipped += 1
                        if attempt < REDO_MAX:
                            continue  # this batch again, at the lowered scale
                        skipped += 1
                        break
                    if pull:
                        with torch.no_grad():
                            for p, p0 in anchors:
                                p.lerp_(p0, pull)
                    run_loss += batch_loss
                    run_n += 1
                    break
            sched.step()
            step += 1
            if step == warm_steps:
                t_warm, passes_warm = time.time(), passes
            if resume and rank == 0 and step < total and time.time() - t_saved > save_every_s:
                save_resume(epoch_rng, epoch_first_step)
                t_saved = time.time()
                log0(f"saved the stage at step {step} to {resume}")
            # one process only: several would have to agree on the step at which to stop
            if resume and world == 1 and step < total and step % 20 == 0 and out_of_time():
                save_resume(epoch_rng, epoch_first_step)
                raise Paused(f"stage paused at step {step}/{total}, saved to {resume}")
            if step % log_every == 0 or step == total:
                now = time.time()
                el, done = now - t0, step - resumed_at
                recent = (now - t_log) / max(1, step - step_log)  # this log interval only
                t_log, step_log = now, step
                mean = float(run_loss) / max(1, run_n)  # on XLA this waits for the TPU
                extra = ""
                if xla:
                    import torch_xla.debug.metrics as met

                    compiles = met.metric_data("CompileTime")
                    extra = f", {compiles[0] if compiles else 0} XLA compilations"
                if ckpt_plan is not None:
                    extra += ckpt_plan.interval_note()
                log0(
                    f"step {step}/{total} loss {mean:.4f} "
                    f"{el / done:.2f}s/step (last {recent:.2f}), "
                    f"~{el / done * (total - step) / 60:.0f} min left, skipped {skipped} "
                    f"(scaler {scaler_skipped}){extra}"
                )
                run_loss = torch.zeros((), device=device) if xla else 0.0
                run_n = 0
    fwd.eval()
    t_end = time.time()
    global RATE
    if step > resumed_at:
        RATE = (t_end - t0) / (step - resumed_at)
    out = {
        "steps": total,
        "skipped": skipped,
        "scaler_skipped": scaler_skipped,
        "seconds": t_end - t0,
    }
    if resumed_at:
        out["resumed_at"] = resumed_at
    if t_warm is not None and total > warm_steps:
        out["steady_s_per_step"] = (t_end - t_warm) / (total - warm_steps)
        # the same without the scaler's redos, which a run's first steps have more of
        out["steady_s_per_pass"] = (t_end - t_warm) / max(1, passes - passes_warm)
    if ckpt_plan is not None:
        out.update(ckpt_plan.stage_summary())
    return out


def build_model(comm, C: dict, n_classes: int):
    """The classifier on this rank's device with the same initial weights on every rank, and
    what to call for the forward pass (DDP on GPU/CPU, the bare model on XLA)."""
    if not comm.xla:
        torch.manual_seed(C["seed"])  # same LoRA and head init on every rank (DDP broadcasts too)
        on_gpu = comm.device.type == "cuda"
        dtype = comm.amp if on_gpu else torch.float32
        # one process, two GPUs: a trunk too large for one of them is spread over both
        split = C.get("split") and on_gpu and comm.world == 1 and torch.cuda.device_count() > 1
        device2 = torch.device("cuda", 1 - comm.device.index) if split else None
        trunk = load_trunk(
            C["base_dir"],
            C["keep"],
            dtype,
            comm.device,
            device2=device2,
            final_norm=bool(C.get("final_norm")),
        )
        cls = Stage2Classifier if C.get("stage1_dir") else LoRAClassifier
        s2 = C.get("s2") or {}
        r, alpha, fresh = C["r"], C["alpha"], int(s2.get("fresh_rank", 0))
        if fresh:
            assert C.get("stage1_dir"), "fresh_rank needs a stage-1 checkpoint"
            alpha, r = alpha * (r + fresh) / r, r + fresh  # same alpha / r as in stage 1
        model = cls(
            trunk, C["layers"], n_classes, r, alpha, C["dropout"], pooling=C.get("pooling", "mean")
        )
        if cls is Stage2Classifier:
            model.add_aux(
                len(LAB_OF) if s2.get("lab_weight") else 0,
                bool(s2.get("centred_weight")),
                float(s2.get("head_dropout", 0.0)),
            )
        if fresh:
            freeze_old_rank(model, C["r"])
        if comm.world == 1:  # nothing to average with one process (and split uses two devices)
            return model, model
        return model, DDP(model, device_ids=[comm.device.index] if on_gpu else None)
    # XLA: build on the CPU (CPU RNG, so the same init everywhere), a few ranks at a time
    wave = C.get("load_parallel", 4)
    model = None
    for first in range(0, comm.world, wave):
        if first <= comm.rank < first + wave:
            torch.manual_seed(C["seed"])
            trunk = load_trunk(
                C["base_dir"],
                C["keep"],
                comm.amp,
                "cpu",
                attn_implementation="eager",
                final_norm=bool(C.get("final_norm")),
            )
            model = LoRAClassifier(
                trunk,
                C["layers"],
                n_classes,
                C["r"],
                C["alpha"],
                C["dropout"],
                ckpt=C.get("ckpt", False),
                pooling=C.get("pooling", "mean"),
            ).to(comm.device)
            comm.sync()
            gc.collect()
        comm.barrier(f"load{first}")
    return model, model


def main(cfg_path: str):
    with open(cfg_path) as f:
        C = json.load(f)
    if C.get("accelerator") == "tpu":
        import torch_xla.distributed.xla_multiprocessing as xmp

        xmp.spawn(run, args=(C,))  # one process per TPU chip
    else:
        run(None, C)


def run(index, C: dict):
    global RANK, DEADLINE
    comm = Comm(xla=C.get("accelerator") == "tpu")
    RANK = comm.rank
    if C.get("stop_after_min"):
        DEADLINE = time.time() + 60 * C["stop_after_min"]
    try:
        train_all(comm, C)
    except Paused as e:
        log0(f"PAUSED: {e}. Run again on the same output folder to continue.")
    comm.close()


def centred_head_arrays(model) -> tuple[np.ndarray, np.ndarray]:
    """Weight and bias of the centred head trained with the centred loss."""
    head = model.aux["centred"]
    return (
        head.weight.detach().float().cpu().numpy(),
        head.bias.detach().float().cpu().numpy(),
    )


def write_centred(train, labels, folds, fold_of, oof_c_raw, c_biases, out, meta, y_train):
    """``oof_centered_raw.parquet`` (the held-out raw projections ``f @ W.T``) and
    ``centered_bias.npy`` (one bias per fold). Puts the balanced accuracy of centring each
    held-out prompt's rows in ``meta``."""
    frame = pd.DataFrame(oof_c_raw, columns=labels)
    frame.insert(0, "id", train.id.to_numpy())
    frame.insert(1, "model", train.model.to_numpy())
    frame.insert(2, "fold", fold_of)
    frame.to_parquet(f"{out}/oof_centered_raw.parquet", index=False)
    np.save(f"{out}/centered_bias.npy", c_biases)
    pred = np.zeros(len(train), dtype=np.int64)
    for k, (_, hold_idx) in enumerate(folds):
        _, inv, cnt = np.unique(
            train.prompt_id.iloc[hold_idx].to_numpy(), return_inverse=True, return_counts=True
        )
        means = np.zeros((len(cnt), len(labels)), dtype=np.float32)
        np.add.at(means, inv, oof_c_raw[hold_idx])
        means /= cnt[:, None]
        pred[hold_idx] = (oof_c_raw[hold_idx] - means[inv] + c_biases[k]).argmax(1)
    done = fold_of >= 0
    meta["oof_centered_balanced_accuracy"] = float(
        balanced_accuracy_score(y_train[done], pred[done])
    )


def write_oof(train, labels, oof, fold_of, out, meta, y_train):
    """``oof_logits.parquet`` and ``meta.json`` of a run without the fit on all of train.csv."""
    done = fold_of >= 0
    meta["oof_balanced_accuracy"] = balanced_accuracy_score(y_train[done], oof[done].argmax(1))
    meta["holdout_balanced_accuracy"] = meta["folds"][0]["balanced_accuracy"]
    with open(f"{out}/meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    frame = pd.DataFrame(oof, columns=labels)
    frame.insert(0, "id", train.id.to_numpy())
    frame.insert(1, "model", train.model.to_numpy())
    frame.insert(2, "fold", fold_of)
    frame.to_parquet(f"{out}/oof_logits.parquet", index=False)
    cent = meta.get("oof_centered_balanced_accuracy")
    log0(f"out-of-fold balanced accuracy {meta['oof_balanced_accuracy']:.4f}"
         + (f", centred head {cent:.4f}" if cent is not None else "")
         + f"; per fold {[round(f['balanced_accuracy'], 4) for f in meta['folds']]}")  # fmt: skip


def train_all(comm, C: dict):
    rank, world, device, amp = comm.rank, comm.world, comm.device, comm.amp
    use_cuda = device.type == "cuda"
    T0 = time.time()
    log0(f"{world} processes on {device.type}, dtype {amp}, mode {C['mode']}")

    train = pd.read_csv(f"{C['comp']}/train.csv")
    labels = sorted(train.model.unique())
    label_set = set(labels)
    s1_dir = C.get("stage1_dir")
    if s1_dir:
        assert not comm.xla, "stage-2-only runs are for GPUs"
        pool = pool_sample = pd.DataFrame({"text": [], "model": []}, dtype=object)
    elif C.get("pool_sample_path"):  # a sample drawn beforehand (step3_pool.py)
        pool = pool_sample = pd.read_parquet(C["pool_sample_path"], columns=["text", "model"])
        if C.get("smoke"):
            pool = pool_sample = pool_sample.groupby("model").head(C["n_per_label"])
        log0(f"fixed pool sample {C['pool_sample_path']}: {len(pool_sample):,} rows")
    elif C.get("clean_pool"):
        pool = pd.read_parquet(C["pool"])
        n_raw = len(pool)
        pool = pool[pool["model"].isin(label_set)].copy()
        for flag in (
            "flag_near_train_prompt",
            "flag_train_prompt_regen",
            "flag_gemini37_routing_risk",
        ):
            if flag in pool.columns:
                pool = pool[~pool[flag].fillna(False).astype(bool)]
        if "gen_reasoning" in pool.columns:
            is_kimi = pool["model"] == "kimi-k3"
            kimi_hi = is_kimi & (pool["gen_reasoning"].astype(str).str.lower() == "high")
            if int(kimi_hi.sum()) >= 1000:
                pool = pool[~is_kimi | kimi_hi]
                log0(f"filtered kimi-k3 to gen_reasoning=='high' ({int(kimi_hi.sum())} rows)")
        pool_sample = sample_pool(
            pool[["text", "model", "match_weight"]], C["n_per_label"], C["pool_seed"]
        )
        log0(f"clean Open Pool: {n_raw:,} raw -> {len(pool_sample):,} sampled rows")
    else:
        pool = pd.read_parquet(C["pool"], columns=["text", "model", "match_weight"])
        pool_sample = sample_pool(pool, C["n_per_label"], C["pool_seed"])
    del pool
    mb_path = C.get("markbarney_path")
    if not s1_dir and mb_path and os.path.exists(mb_path):
        mb = pd.read_csv(mb_path)
        mb = mb[mb["model"].isin(label_set) & mb["text"].notna()][["text", "model"]].copy()
        if C.get("smoke"):
            mb = mb.head(20)
        mb_rep = int(C.get("markbarney_repeat", 2))
        pool_sample = pd.concat(
            [pool_sample[["text", "model"]], *([mb] * mb_rep)], ignore_index=True
        )
        log0(f"+ Mark Barney 1k: +{len(mb):,} rows (x{mb_rep}) -> {len(pool_sample):,} total")
    if C.get("smoke"):
        train = train.groupby("model").head(12).reset_index(drop=True)
    l2i = {m: i for i, m in enumerate(labels)}
    assert len(labels) == 18 and set(pool_sample.model) <= label_set
    y_train = train.model.map(l2i).to_numpy()
    y_pool = pool_sample.model.map(l2i).to_numpy()
    folds = list(GroupKFold(n_splits=C["folds"]).split(train, y_train, train.prompt_id))
    log0(f"train {len(train)} in {C['folds']} folds, pool sample {len(pool_sample)}")

    tok = load_tokenizer(C["base_dir"])
    if C.get("end_token"):  # the token an embedding model was trained to end a passage with
        tok.eos_token = C["end_token"]
        log0(f"passages end in {C['end_token']} (id {tok.eos_token_id})")
    model, fwd = build_model(comm, C, len(labels))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log0(
        f"{model.n_lora} LoRA layers, {n_train / 1e6:.1f}M trainable, loaded in "
        f"{time.time() - T0:.0f}s"
    )
    ckpt_plan = None
    if use_cuda and world == 1 and not comm.xla and C.get("partial_ckpt", True):
        if CheckpointPlan.supported(model):
            ckpt_plan = CheckpointPlan(model, margin_gib=float(C.get("ckpt_margin_gib", 1.0)))
            mbs = C.get("micro_bs") or C["bs"]
            try:
                ckpt_plan.calibrate(model, amp, tok.eos_token_id, min(mbs, C["bs"]), C["max_len"])
                log0(ckpt_plan.describe())
            except Exception as e:  # noqa: BLE001  (a fully checkpointed run still works)
                ckpt_plan = None
                for layer in model.trunk.layers:
                    layer.gradient_checkpointing = True
                gc.collect()
                torch.cuda.empty_cache()
                log0(f"partial checkpointing off: measuring the layers failed with {e!r}")
        else:
            log0("partial checkpointing off: these decoder layers have no switch of their own")
    common = {
        "bs": C["bs"],
        "micro_bs": C.get("micro_bs"),
        "label_smoothing": float(C.get("label_smoothing", 0.0)),
        "max_len": C["max_len"],
        "n_classes": len(labels),
        "amp_dtype": amp,
        "ckpt_plan": ckpt_plan,
    }
    out = C["out"]
    s2_cfg = C.get("s2") or {}
    s2_kw = {}
    if s1_dir:
        s2_kw = {"s2": s2_cfg, "lab_of": [
            next(i for i, lab in enumerate(LAB_OF) if m.startswith(lab)) for m in labels
        ]}  # fmt: skip
    fold_groups = lambda ix: {"groups": train.prompt_id.iloc[ix].to_numpy()} if s1_dir else {}

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    timing = C["mode"] == "timing"
    save_s = 60 * C.get("save_every_min", 0)
    resumable = save_s > 0 and not comm.xla
    s1_resume = f"{out}/stage1_resume.pt" if resumable else None
    os.makedirs(out, exist_ok=True)
    if s1_dir:
        from safetensors.torch import load_file

        with open(f"{s1_dir}/meta.json") as f:
            s1_meta = json.load(f)
        assert s1_meta["labels"] == labels, "stage 1 used other labels"
        for key in ("keep", "layers", "r", "alpha"):
            assert s1_meta["cfg"][key] == C[key], (key, s1_meta["cfg"][key], C[key])
        state = load_file(f"{s1_dir}/lora_classifier.safetensors")
        if s2_cfg.get("fresh_rank"):
            torch.manual_seed(C["seed"])
            state = widen_lora(state, C["r"], int(s2_cfg["fresh_rank"]))
        got = model.load_state_dict(state, strict=False)
        assert not got.unexpected_keys, got.unexpected_keys
        assert not [
            k for k in got.missing_keys if "lora_" in k or k.startswith(("norms.", "head."))
        ], "stage 1 is incomplete"
        if "centred" in getattr(model, "aux", {}):  # from the trained head, not the random one
            model.aux["centred"].load_state_dict(model.head.state_dict())
        s1 = s1_meta["stage1"]
        log0(f"stage 1: loaded from {s1_dir}")
        if s2_cfg.get("save_features") and rank == 0:
            z0, f0 = predict_features(
                model,
                tok,
                train.text,
                bs=C.get("eval_bs", 2 * C["bs"]),
                max_len=C["max_len"],
                amp_dtype=amp,
            )
            np.savez(
                f"{out}/stage1_features.npz",
                id=train.id.astype(str).to_numpy(dtype=str),
                feats=f0,
                logits=z0,
            )
            log0(
                f"saved frozen stage-1 features {f0.shape}; stage-1 head alone "
                f"{balanced_accuracy_score(y_train, z0.argmax(1)):.4f}"
            )
            del z0, f0
        comm.barrier("features")
    elif resumable and os.path.exists(f"{out}/stage1/meta.json"):
        load_checkpoint(model, f"{out}/stage1")
        with open(f"{out}/stage1/meta.json") as f:
            s1 = json.load(f)["stage1"]
        log0(f"stage 1: loaded the finished stage from {out}/stage1")
    else:
        s1 = train_stage_ddp(
            comm,
            fwd,
            model,
            tok,
            pool_sample.text,
            y_pool,
            **C["stage1"],
            **common,
            seed=C["seed"],
            max_steps=C["timing_steps"] if timing else None,
            log_every=20 if timing else 200,
            resume=s1_resume,
            save_every_s=save_s,
        )
    log0("stage 1:", s1)
    if use_cuda and "peak_gib" in s1:  # the plan resets the counters every batch: its record
        log0("peak GPU memory " + ", ".join(
            f"{p:.1f} of {u:.1f} GiB" for p, u in zip(s1["peak_gib"], s1["usable_gib"])
        ))  # fmt: skip
    elif use_cuda:
        peaks = [
            torch.cuda.max_memory_allocated(i) / 2**30 for i in range(torch.cuda.device_count())
        ]
        log0("peak GPU memory " + ", ".join(f"{p:.1f} GiB" for p in peaks if p > 0.01))
    if comm.xla and rank == 0:
        try:
            log0(f"TPU memory: {comm.xm.get_memory_info(device)}")
        except Exception as e:  # noqa: BLE001  (API differs between torch_xla versions)
            log0(f"TPU memory: not available ({e})")
    if timing:
        per_step = s1.get("steady_s_per_step", s1["seconds"] / s1["steps"])
        log0(f"steady {per_step:.2f}s/step (after the first steps and compiles)")
        bs = C["bs"]
        s1_ep = float(C["stage1"]["epochs"])
        s2_ep = float(C["stage2"]["epochs"])
        steps = {"stage 1": math.ceil(s1_ep * -(-len(pool_sample) // bs))}
        steps["stage 2, 5 folds"] = sum(math.ceil(s2_ep * -(-len(f) // bs)) for f, _ in folds)
        steps["stage 2 on all"] = math.ceil(s2_ep * -(-len(train) // bs))
        for k, v in steps.items():
            log0(f"{k}: {v} steps, ~{v * per_step / 60:.0f} min")
        log0(
            f"forecast for mode full: ~{sum(steps.values()) * per_step / 3600:.1f} h of "
            "training plus loading and scoring"
        )
        # then a short pass through everything mode full does, so a bug there shows up now
        log0("timing mode: a few stage-2 steps per fold to check the rest of the run")

    stage1_state = {k: v.clone() for k, v in model.trainable_state().items()}
    if s1_dir:  # every fold starts the training-only heads from the same values too
        stage1_state.update({k: v.detach().cpu().clone() for k, v in model.named_parameters()
                             if k.startswith("aux.")})  # fmt: skip
        s2_kw["anchor"] = stage1_state
    if s2_cfg.get("fresh_rank"):  # what test-time loading must build
        fresh = int(s2_cfg["fresh_rank"])
        C = dict(C, r=C["r"] + fresh, alpha=C["alpha"] * (C["r"] + fresh) / C["r"])
    meta = {"labels": labels, "cfg": C, "world_size": world, "stage1": s1, "folds": []}
    if rank == 0 and not s1_dir:
        save_checkpoint(model, f"{out}/stage1", {"labels": labels, "cfg": C, "stage1": s1})
        if s1_resume and os.path.exists(s1_resume):
            os.remove(s1_resume)  # stage1/ now holds the finished stage

    s2_steps = 10 if timing else None
    # a centred head: the one trained with the centred loss, or else one fitted afterwards
    trained_cent = "centred" in getattr(model, "aux", {})
    fit_cent = (trained_cent or bool(C.get("fit_centered_head"))) and not timing and not comm.xla
    oof = np.zeros((len(train), len(labels)), np.float32)
    oof_c_raw = np.zeros((len(train), len(labels)), np.float32) if fit_cent else None
    c_biases = np.zeros((len(folds), len(labels)), np.float32) if fit_cent else None
    fold_of = np.full(len(train), -1)
    for k, (fit_idx, hold_idx) in enumerate(folds):
        if timing:
            hold_idx = hold_idx[:48]
        done_k = f"{out}/fold{k}/holdout.npz"
        if resumable and os.path.exists(done_k):  # finished before a restart
            if rank == 0:
                with np.load(done_k) as d:
                    assert np.array_equal(d["idx"], hold_idx), f"fold {k} is not the saved one"
                    oof[hold_idx], fold_of[hold_idx] = d["z"], k
                    if fit_cent and "c_raw" in d:
                        oof_c_raw[hold_idx] = d["c_raw"]
                        c_biases[k] = d["c_bias"]
                with open(f"{out}/fold{k}/meta.json") as f:
                    m = json.load(f)
                bacc = m["holdout_balanced_accuracy"]
                f_entry = dict(fold=k, balanced_accuracy=bacc, n=len(hold_idx), **m["stage2"])
                if "holdout_centered_balanced_accuracy" in m:
                    f_entry["centered_balanced_accuracy"] = m["holdout_centered_balanced_accuracy"]
                meta["folds"].append(f_entry)
                log0(f"fold {k}: loaded, balanced accuracy {bacc:.4f}")
            continue
        fold_steps = math.ceil(float(C["stage2"]["epochs"]) * -(-len(fit_idx) // C["bs"]))
        # a fold cannot be saved half-way: start it only if it fits in the time left
        if resumable and not timing and out_of_time(1.15 * fold_steps * RATE if RATE else 3600):
            raise Paused(f"no time left for fold {k}")
        model.load_state_dict({n: v.to(device) for n, v in stage1_state.items()}, strict=False)
        s2 = train_stage_ddp(
            comm,
            fwd,
            model,
            tok,
            train.text.iloc[fit_idx],
            y_train[fit_idx],
            **C["stage2"],
            **common,
            seed=C["seed"] + 1 + k,
            max_steps=s2_steps,
            log_every=100,
            **s2_kw,
            **fold_groups(fit_idx),
        )
        if rank == 0:
            if device.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
            eval_bs = C.get("eval_bs", 2 * C["bs"])
            c_raw, c_bias, c_bacc = None, None, None
            if fit_cent:
                from safetensors.torch import save_file

                z, va_f = predict_features(
                    model,
                    tok,
                    train.text.iloc[hold_idx],
                    bs=eval_bs,
                    max_len=C["max_len"],
                    amp_dtype=amp,
                )
                if trained_cent:
                    w_c, b_c = centred_head_arrays(model)
                else:
                    _, tr_f = predict_features(
                        model,
                        tok,
                        train.text.iloc[fit_idx],
                        bs=eval_bs,
                        max_len=C["max_len"],
                        amp_dtype=amp,
                    )
                    w_c, b_c = fit_centered_head(
                        tr_f,
                        y_train[fit_idx],
                        train.prompt_id.iloc[fit_idx].to_numpy(),
                        len(labels),
                        device,
                        label_smoothing=float(C.get("label_smoothing", 0.05)),
                    )
                    del tr_f
                c_raw = (va_f.astype(np.float32) @ w_c.T).astype(np.float32)
                c_bias = b_c.astype(np.float32)
                oof_c_raw[hold_idx] = c_raw
                c_biases[k] = c_bias
                _, inv_v, cnt_v = np.unique(
                    train.prompt_id.iloc[hold_idx].to_numpy(),
                    return_inverse=True,
                    return_counts=True,
                )
                m_v = np.zeros((len(cnt_v), len(labels)), dtype=np.float32)
                np.add.at(m_v, inv_v, c_raw)
                m_v /= cnt_v[:, None]
                c_bacc = float(
                    balanced_accuracy_score(
                        y_train[hold_idx], (c_raw - m_v[inv_v] + c_bias).argmax(1)
                    )
                )
                os.makedirs(f"{out}/fold{k}", exist_ok=True)
                save_file(
                    {"weight": torch.from_numpy(w_c), "bias": torch.from_numpy(b_c)},
                    f"{out}/fold{k}/centered_head.safetensors",
                )
                del va_f
            else:
                z = predict_logits(
                    model,
                    tok,
                    train.text.iloc[hold_idx],
                    bs=eval_bs,
                    max_len=C["max_len"],
                    amp_dtype=amp,
                    static=comm.xla,
                )
            oof[hold_idx], fold_of[hold_idx] = z, k
            bacc = balanced_accuracy_score(y_train[hold_idx], z.argmax(1))
            f_entry = dict(fold=k, balanced_accuracy=bacc, n=len(hold_idx), **s2)
            if c_bacc is not None:
                f_entry["centered_balanced_accuracy"] = c_bacc
            meta["folds"].append(f_entry)
            save_checkpoint(
                model,
                f"{out}/fold{k}",
                {
                    "labels": labels,
                    "cfg": C,
                    "fold": k,
                    "holdout_balanced_accuracy": bacc,
                    **(
                        {"holdout_centered_balanced_accuracy": c_bacc}
                        if c_bacc is not None
                        else {}
                    ),
                    "stage2": s2,
                },
            )
            if resumable:  # written last: its presence means the fold is complete
                npz_payload = {"idx": hold_idx, "z": z}
                if c_raw is not None:
                    npz_payload["c_raw"] = c_raw
                    npz_payload["c_bias"] = c_bias
                with open(done_k + ".tmp", "wb") as f:
                    np.savez(f, **npz_payload)
                os.replace(done_k + ".tmp", done_k)
            c_msg = f", centered {c_bacc:.4f}" if c_bacc is not None else ""
            log0(
                f"fold {k}: balanced accuracy {bacc:.4f}{c_msg} ({len(hold_idx)} passages) "
                f"after {(time.time() - T0) / 60:.0f} min"
            )
        comm.barrier(f"fold{k}")

    if s2_cfg.get("skip_full"):  # the test runs need only the out-of-fold logits
        if rank == 0:
            if fit_cent:
                write_centred(
                    train, labels, folds, fold_of, oof_c_raw, c_biases, out, meta, y_train
                )
            write_oof(train, labels, oof, fold_of, out, meta, y_train)
        comm.barrier("done")
        return
    all_steps = math.ceil(float(C["stage2"]["epochs"]) * -(-len(train) // C["bs"]))
    if resumable and not timing and out_of_time(1.15 * all_steps * RATE if RATE else 3600):
        raise Paused("no time left for the fit on all of train.csv")
    model.load_state_dict({n: v.to(device) for n, v in stage1_state.items()}, strict=False)
    s2_all = train_stage_ddp(
        comm,
        fwd,
        model,
        tok,
        train.text,
        y_train,
        **C["stage2"],
        **common,
        seed=C["seed"] + 1 + C["folds"],
        max_steps=s2_steps,
        log_every=100,
        **s2_kw,
        **fold_groups(np.arange(len(train))),
    )
    if rank == 0:
        done = fold_of >= 0  # every passage in mode full
        oof_bacc = balanced_accuracy_score(y_train[done], oof[done].argmax(1))
        meta.update(
            stage2_all=s2_all,
            oof_balanced_accuracy=oof_bacc,
            holdout_balanced_accuracy=meta["folds"][0]["balanced_accuracy"],
        )
        if fit_cent:
            from safetensors.torch import save_file

            if trained_cent:
                w_all, b_all = centred_head_arrays(model)
            else:
                if device.type == "cuda":
                    gc.collect()
                    torch.cuda.empty_cache()
                _, all_f = predict_features(
                    model,
                    tok,
                    train.text,
                    bs=C.get("eval_bs", 2 * C["bs"]),
                    max_len=C["max_len"],
                    amp_dtype=amp,
                )
                w_all, b_all = fit_centered_head(
                    all_f,
                    y_train,
                    train.prompt_id.to_numpy(),
                    len(labels),
                    device,
                    label_smoothing=float(C.get("label_smoothing", 0.05)),
                )
                del all_f
            save_file(
                {"weight": torch.from_numpy(w_all), "bias": torch.from_numpy(b_all)},
                f"{out}/centered_head.safetensors",
            )
            write_centred(train, labels, folds, fold_of, oof_c_raw, c_biases, out, meta, y_train)
        # the full fit sits at the top of the output folder, like the single-GPU runs
        save_checkpoint(model, out, meta)
        frame = pd.DataFrame(oof, columns=labels)
        frame.insert(0, "id", train.id.to_numpy())
        frame.insert(1, "model", train.model.to_numpy())
        frame.insert(2, "fold", fold_of)
        frame.to_parquet(f"{out}/oof_logits.parquet", index=False)
        frame[frame.fold == 0].drop(columns="fold").to_parquet(
            f"{out}/holdout_logits.parquet", index=False
        )
        c_summary = (
            f" | centered OOF {meta['oof_centered_balanced_accuracy']:.4f}"
            if "oof_centered_balanced_accuracy" in meta
            else ""
        )
        log0(
            f"out-of-fold balanced accuracy {oof_bacc:.4f}{c_summary} over {done.sum()} passages; "
            f"per fold {[round(f['balanced_accuracy'], 4) for f in meta['folds']]}"
        )
        log0(f"saved to {out} in {(time.time() - T0) / 60:.1f} min")
    comm.barrier("done")


if __name__ == "__main__":
    main(sys.argv[1])
