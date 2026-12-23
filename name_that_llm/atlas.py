"""ATLAS source-conditioned generative likelihood reranker (arXiv:2610.19583).

Self-contained (stdlib + numpy + torch + transformers only, no ``peft``) so
``kaggle_atlas_pilot.py`` and future submission notebooks can embed it verbatim.

Conditions a frozen causal LM + LoRA adapters on per-class learnable soft prefixes
``source_prompts`` (one prefix of ``n_prefix`` embeddings per LLM class) and scores
the causal next-token negative log-likelihood ``NLL(x | c_y)`` via chunked ``lm_head``
projection to keep peak fp32 softmax memory below ~80 MB on 15 GB T4 GPUs.
"""

import contextlib
import math
import os
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """Frozen linear base plus trainable rank-r update ``B @ A * alpha / r``."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        a, b = self.lora_A.to(x.dtype), self.lora_B.to(x.dtype)
        delta = nn.functional.linear(nn.functional.linear(self.drop(x), a) * self.scale, b)
        return self.base(x) + delta


def add_lora(model: nn.Module, r: int, alpha: float, dropout: float) -> int:
    """Wrap target linear layers inside ``model`` in ``LoRALinear``; returns count."""
    targets = [
        (parent, name)
        for parent in model.modules()
        for name, child in parent.named_children()
        if isinstance(child, nn.Linear) and name in LORA_TARGETS
    ]
    for parent, name in targets:
        setattr(parent, name, LoRALinear(getattr(parent, name), r, alpha, dropout))
    return len(targets)


def load_atlas_tokenizer(base_dir: str):
    tok = AutoTokenizer.from_pretrained(base_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def _to_device(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, (tuple, list)):
        return type(x)(_to_device(v, device) for v in x)
    if isinstance(x, dict):
        return {k: _to_device(v, device) for k, v in x.items()}
    return x


def split_causal_lm(lm: nn.Module, device, device2) -> int:
    """Split a causal LM across ``device`` and ``device2`` preserving grad-ckpt RNG state."""
    size = lambda m: sum(q.numel() * q.element_size() for q in m.parameters())
    if (
        hasattr(lm, "lm_head")
        and hasattr(lm.model, "embed_tokens")
        and lm.lm_head.weight.data_ptr() == lm.model.embed_tokens.weight.data_ptr()
    ):
        # Untie before cross-device split so moving lm_head doesn't drag embed_tokens.
        lm.lm_head.weight = nn.Parameter(
            lm.lm_head.weight.detach().clone().to(device2), requires_grad=False
        )
    half = size(lm) / 2.0
    used = size(lm.model.embed_tokens)
    first = 0
    for layer in lm.model.layers:
        if used + size(layer) > half and first > 0:
            break
        used += size(layer)
        first += 1
    first = max(1, min(first, len(lm.model.layers) - 1))
    lm.model.embed_tokens.to(device)
    if hasattr(lm.model, "rotary_emb"):
        lm.model.rotary_emb.to(device)
    for i, layer in enumerate(lm.model.layers):
        layer.to(device if i < first else device2)
        if i >= first:
            layer.register_forward_pre_hook(
                lambda mod, args, kwargs: (_to_device(args, device2), _to_device(kwargs, device2)),
                with_kwargs=True,
            )
    lm.model.layers[first - 1].register_forward_hook(
        lambda mod, args, output: _to_device(output, device2)
    )
    lm.model.norm.to(device2)
    lm.model.norm.register_forward_pre_hook(
        lambda mod, args, kwargs: (_to_device(args, device2), _to_device(kwargs, device2)),
        with_kwargs=True,
    )
    lm.lm_head.to(device2)
    lm._split_info = (first, torch.device(device), torch.device(device2))
    print(
        f"[atlas] split LM: embed+layers[0..{first - 1}] on {device}, "
        f"layers[{first}..{len(lm.model.layers) - 1}]+norm+lm_head on {device2}",
        flush=True,
    )
    return first


def load_causal_lm(
    base_dir: str, dtype, device, ckpt: bool = False, device2=None, force_split: bool = False
):
    cfg = AutoConfig.from_pretrained(base_dir)
    cfg.use_cache = False
    lm = AutoModelForCausalLM.from_pretrained(base_dir, config=cfg, dtype=dtype)
    lm = lm.to(dtype=dtype)
    lm.requires_grad_(False)
    if ckpt:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lm.enable_input_require_grads()
    if device2 is not None:
        nbytes = sum(q.numel() * q.element_size() for q in lm.parameters())
        room = (
            torch.cuda.get_device_properties(device).total_memory
            if torch.device(device).type == "cuda"
            else None
        )
        if force_split or room is None or nbytes > 0.8 * room:
            split_causal_lm(lm, device, device2)
            return lm
    return lm.to(device)


class AtlasLikelihoodModel(nn.Module):
    """Per-class soft prompt + LoRA causal LM scoring ``mean_nll``, ``clipped_nll``, ``sum_nll``."""

    def __init__(
        self,
        lm: nn.Module,
        n_classes: int,
        n_prefix: int = 4,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
        chunk_size: int = 64,
        clip_tok_nll: float = 10.0,
        seed: int = 0,
    ):
        super().__init__()
        self.lm = lm
        self.n_classes = int(n_classes)
        self.n_prefix = int(n_prefix)
        self.chunk_size = int(chunk_size)
        self.clip_tok_nll = float(clip_tok_nll)
        self.n_lora = add_lora(lm.model, r, alpha, dropout) if r > 0 else 0

        emb_w = lm.model.embed_tokens.weight
        dev = emb_w.device
        H = emb_w.shape[1]
        with torch.no_grad():
            mean_emb = emb_w.detach().float().mean(dim=0)
        g = torch.Generator().manual_seed(seed)
        noise = torch.randn((self.n_classes, self.n_prefix, H), generator=g) * 0.02
        init_prompts = mean_emb.cpu().view(1, 1, H) + noise
        self.source_prompts = nn.Parameter(init_prompts.to(device=dev, dtype=torch.float32))

    def score_batch_ll(self, input_ids, attention_mask, class_ids):
        """Return ``(mean_nll, clipped_nll, sum_nll)`` vectors of shape ``(B,)``."""
        B, T = input_ids.shape
        P = self.n_prefix
        emb = self.lm.model.embed_tokens(input_ids)
        pref = self.source_prompts[class_ids].to(emb.dtype)
        inputs_embeds = torch.cat([pref, emb], dim=1)
        pref_mask = torch.ones((B, P), dtype=attention_mask.dtype, device=attention_mask.device)
        full_mask = torch.cat([pref_mask, attention_mask], dim=1)
        pos_ids = torch.arange(P + T, device=input_ids.device).unsqueeze(0).expand(B, -1)

        out = self.lm.model(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            position_ids=pos_ids,
            use_cache=False,
        )
        # Position P-1 + t predicts token input_ids[:, t]
        hidden = out.last_hidden_state[:, P - 1 : P + T - 1, :]
        V = self.lm.lm_head.out_features
        out_dev = self.lm.lm_head.weight.device
        ret_dev = input_ids.device

        sum_nll = torch.zeros(B, dtype=torch.float32, device=out_dev)
        clip_sum = torch.zeros(B, dtype=torch.float32, device=out_dev)
        for s in range(0, T, self.chunk_size):
            e = min(s + self.chunk_size, T)
            hc = hidden[:, s:e, :].to(out_dev)
            tc = input_ids[:, s:e].to(out_dev)
            mc = attention_mask[:, s:e].to(out_dev).float()
            logits_c = self.lm.lm_head(hc).float()
            nll_c = nn.functional.cross_entropy(
                logits_c.reshape(-1, V), tc.reshape(-1), reduction="none"
            ).view(B, e - s)
            sum_nll = sum_nll + (nll_c * mc).sum(dim=1)
            clip_sum = clip_sum + (torch.clamp(nll_c, max=self.clip_tok_nll) * mc).sum(dim=1)

        tok_cnt = attention_mask.to(out_dev).float().sum(dim=1).clamp(min=1.0)
        return (
            (sum_nll / tok_cnt).to(ret_dev),
            (clip_sum / tok_cnt).to(ret_dev),
            sum_nll.to(ret_dev),
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        class_ids,
        neg_ids=None,
        contrastive_w=0.3,
        tau=1.0,
        loss_mode="ce",
        simpo_beta=8.0,
        simpo_gamma=0.4,
        bank_ema=None,
    ):
        mean_pos, clip_pos, sum_pos = self.score_batch_ll(input_ids, attention_mask, class_ids)
        if neg_ids is None:
            return mean_pos.mean(), mean_pos, clip_pos, sum_pos
        if loss_mode == "simpo":
            _, clip_neg, _ = self.score_batch_ll(input_ids, attention_mask, neg_ids)
            margin = clip_neg - clip_pos
            loss_con = nn.functional.softplus(
                float(simpo_gamma) - float(simpo_beta) * margin
            ).mean()
        elif loss_mode == "ce":
            mean_neg, _, _ = self.score_batch_ll(input_ids, attention_mask, neg_ids)
            # Pairwise ranking CE over [-mean_nll(x|y+), -mean_nll(x|y-)] / tau
            pair_logits = torch.stack([-mean_pos, -mean_neg], dim=1) / float(tau)
            targets = torch.zeros(len(class_ids), dtype=torch.long, device=input_ids.device)
            loss_con = nn.functional.cross_entropy(pair_logits, targets)
        elif loss_mode == "gence":
            # Multi-negative (K+1)-way CE + non-local GenCE ratio (arXiv:2604.06689)
            neg_2d = neg_ids.unsqueeze(1) if neg_ids.ndim == 1 else neg_ids
            k_neg = neg_2d.shape[1]
            clip_negs = [
                self.score_batch_ll(input_ids, attention_mask, neg_2d[:, j])[1]
                for j in range(k_neg)
            ]
            logits_k = torch.stack([-clip_pos, *(-c for c in clip_negs)], dim=1) / float(tau)
            targets = torch.zeros(len(class_ids), dtype=torch.long, device=input_ids.device)
            loss_ce_k = nn.functional.cross_entropy(logits_k, targets)
            probs_k = torch.softmax(logits_k, dim=1)
            p_pos = probs_k[:, 0]
            if bank_ema is not None:
                bank_y = bank_ema[class_ids.detach().cpu()].to(p_pos.device).detach()
                loss_gence = -torch.log(
                    (p_pos + 1e-7) / (p_pos + float(k_neg) * bank_y + 1e-7)
                ).mean()
                # Detached EMA update info stored for trainer outside forward
                self._last_gence_obs = (
                    torch.cat(
                        [class_ids.detach().cpu(), neg_2d.detach().cpu().reshape(-1)], dim=0
                    ),
                    probs_k.detach().cpu().reshape(-1),
                )
            else:
                loss_gence = loss_ce_k
            loss_con = 0.5 * loss_ce_k + 0.5 * loss_gence
        else:
            raise ValueError(f"unknown loss_mode: {loss_mode}")
        loss = (1.0 - contrastive_w) * mean_pos.mean() + contrastive_w * loss_con
        return loss, mean_pos, clip_pos, sum_pos

    def trainable_state(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}


def tokenize_texts(tok, texts, max_len: int) -> list[list[int]]:
    bos = [] if tok.bos_token_id is None else [tok.bos_token_id]
    ids = tok(
        list(texts),
        add_special_tokens=False,
        truncation=True,
        max_length=max_len - 1 - len(bos),
    )
    return [bos + x + [tok.eos_token_id] for x in ids["input_ids"]]


def length_batches(ids, bs: int, shuffle: bool, rng=None):
    if not shuffle:
        order = np.argsort([len(x) for x in ids], kind="stable")
    else:
        order = rng.permutation(len(ids))
        chunk = bs * 50
        order = np.concatenate(
            [
                sorted(order[i : i + chunk], key=lambda j: len(ids[j]))
                for i in range(0, len(order), chunk)
            ]
        )
    out = [order[i : i + bs] for i in range(0, len(order), bs)]
    if shuffle:
        out = [out[i] for i in rng.permutation(len(out))]
    return out


def collate_ids(tok, ids, idx, device):
    enc = tok.pad({"input_ids": [ids[i] for i in idx]}, return_tensors="pt")
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def build_hard_neg_pools(classes: list[str], bridge_kimi: bool = False) -> list[np.ndarray]:
    """Same-family negatives per class (plus Claude<->GLM and optional Kimi bridges)."""
    n = len(classes)
    fams = [c.split("-", 1)[0] for c in classes]
    pools = []
    for i, ci in enumerate(classes):
        fam = fams[i]
        same = [j for j in range(n) if j != i and fams[j] == fam]
        if ci.startswith("claude-"):
            same += [j for j in range(n) if classes[j].startswith("glm-")]
        elif ci.startswith("glm-"):
            same += [j for j in range(n) if classes[j].startswith("claude-")]
        if bridge_kimi:
            if ci.startswith("kimi-"):
                same += [
                    j
                    for j in range(n)
                    if classes[j].startswith("gpt-")
                    or classes[j] == "claude-fable-5"
                    or classes[j].startswith("glm-")
                ]
            elif ci.startswith("gpt-") or ci == "claude-fable-5":
                same += [j for j in range(n) if classes[j].startswith("kimi-")]
        if not same:
            same = [j for j in range(n) if j != i]
        pools.append(np.asarray(sorted(set(same)), dtype=np.int64))
    return pools


def sample_negatives(
    y_arr: np.ndarray, pools: list[np.ndarray], n_classes: int, rng
) -> np.ndarray:
    neg = np.empty(len(y_arr), dtype=np.int64)
    for i, yi in enumerate(y_arr):
        if rng.random() < 0.75:
            p = pools[int(yi)]
            neg[i] = int(p[rng.integers(len(p))])
        else:
            cand = int(rng.integers(n_classes - 1))
            neg[i] = cand + (1 if cand >= int(yi) else 0)
    return neg


def sample_multi_negatives(
    y_arr: np.ndarray, pools: list[np.ndarray], n_classes: int, k_neg: int, rng
) -> np.ndarray:
    """Sample ``k_neg`` distinct negatives per row (preferring hard-negative pools)."""
    out = np.empty((len(y_arr), k_neg), dtype=np.int64)
    all_cls = np.arange(n_classes, dtype=np.int64)
    for i, yi in enumerate(y_arr):
        yi_i = int(yi)
        chosen: list[int] = []
        pool = [int(x) for x in pools[yi_i] if int(x) != yi_i]
        rng.shuffle(pool)
        n_hard = min(len(pool), k_neg)
        for c in pool[:n_hard]:
            if rng.random() < 0.85 or len(chosen) < max(1, k_neg - 1):
                chosen.append(c)
        rem = [int(x) for x in all_cls if int(x) != yi_i and int(x) not in chosen]
        rng.shuffle(rem)
        chosen.extend(rem[: max(0, k_neg - len(chosen))])
        out[i] = np.asarray(chosen[:k_neg], dtype=np.int64)
    return out


def save_atlas_checkpoint(model: AtlasLikelihoodModel, out_dir: str, meta: dict):
    import json

    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model
    save_file(raw.trainable_state(), os.path.join(out_dir, "atlas_classifier.safetensors"))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


def load_atlas_checkpoint(model: AtlasLikelihoodModel, ckpt_dir: str) -> AtlasLikelihoodModel:
    from safetensors.torch import load_file

    state = load_file(os.path.join(ckpt_dir, "atlas_classifier.safetensors"))
    missing = model.load_state_dict(state, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    return model


def train_atlas_stage(
    model: AtlasLikelihoodModel,
    tok,
    texts,
    y: np.ndarray,
    *,
    epochs: float,
    lr_lora: float,
    lr_prompt: float,
    global_bs: int,
    micro_bs: int,
    max_len: int,
    amp_dtype,
    seed: int = 0,
    rank: int = 0,
    world_size: int = 1,
    hard_neg_pools: list[np.ndarray] | None = None,
    contrastive_w: float = 0.0,
    tau: float = 1.0,
    loss_mode: str = "ce",
    simpo_beta: float = 8.0,
    simpo_gamma: float = 0.4,
    k_neg: int = 1,
    max_steps: int | None = None,
    log_every: int = 40,
    stop_after_min: float | None = None,
    t0_wall: float | None = None,
):
    """Train ATLAS stage (supports single GPU/CPU and 2-GPU DDP with grad accumulation)."""
    raw = model.module if hasattr(model, "module") else model
    dev = raw.source_prompts.device
    use_amp = dev.type == "cuda"
    ids = tokenize_texts(tok, texts, max_len)
    rng = np.random.default_rng(seed)
    all_batches = length_batches(ids, global_bs, shuffle=True, rng=rng)
    steps_per_epoch = len(all_batches)
    total_steps = math.ceil(epochs * steps_per_epoch)
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)

    lora_params = [p for n, p in raw.named_parameters() if p.requires_grad and "lora_" in n]
    prompt_params = [raw.source_prompts]
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": lr_lora}, {"params": prompt_params, "lr": lr_prompt}],
        weight_decay=0.01,
    )
    warm = max(1, int(0.08 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warm
            if s < warm
            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
        ),
    )
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=2.0**12, enabled=use_amp and amp_dtype == torch.float16
    )

    y_np = np.asarray(y, dtype=np.int64)
    bank_ema = (
        torch.full((raw.n_classes,), 1.0 / float(max(1, k_neg) + 1), dtype=torch.float32)
        if loss_mode == "gence"
        else None
    )
    model.train()
    step, skipped, run_loss, run_n = 0, 0, 0.0, 0
    t_stage = time.time()

    while step < total_steps:
        epoch_batches = length_batches(ids, global_bs, shuffle=True, rng=rng)
        for gb in epoch_batches:
            if step >= total_steps:
                break
            if (
                stop_after_min is not None
                and t0_wall is not None
                and (time.time() - t0_wall) / 60.0 >= stop_after_min
            ):
                if rank == 0:
                    print(
                        f"[atlas] hit stop_after_min={stop_after_min} at step {step}", flush=True
                    )
                return {"steps": step, "skipped": skipped, "stopped_early": True}

            local_idx = gb[rank::world_size]
            if len(local_idx) == 0:
                local_idx = gb[:1]
            sub_batches = [local_idx[i : i + micro_bs] for i in range(0, len(local_idx), micro_bs)]
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            finite = True
            for si, sb in enumerate(sub_batches):
                sync_ctx = (
                    model.no_sync()
                    if hasattr(model, "no_sync") and si < len(sub_batches) - 1
                    else contextlib.nullcontext()
                )
                input_ids, mask = collate_ids(tok, ids, sb, dev)
                yb = torch.tensor(y_np[sb], dtype=torch.long, device=dev)
                neg_b = None
                if hard_neg_pools is not None and contrastive_w > 0:
                    if loss_mode == "gence" and k_neg > 1:
                        neg_np = sample_multi_negatives(
                            y_np[sb], hard_neg_pools, raw.n_classes, int(k_neg), rng
                        )
                    else:
                        neg_np = sample_negatives(y_np[sb], hard_neg_pools, raw.n_classes, rng)
                    neg_b = torch.tensor(neg_np, dtype=torch.long, device=dev)
                with sync_ctx:
                    with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                        loss, _, _, _ = model(
                            input_ids,
                            mask,
                            yb,
                            neg_ids=neg_b,
                            contrastive_w=contrastive_w,
                            tau=tau,
                            loss_mode=loss_mode,
                            simpo_beta=simpo_beta,
                            simpo_gamma=simpo_gamma,
                            bank_ema=bank_ema,
                        )
                    loss_scaled = loss * (len(sb) / max(1, len(local_idx)))
                    if not torch.isfinite(loss_scaled):
                        finite = False
                    else:
                        scaler.scale(loss_scaled).backward()
                        step_loss += float(loss_scaled.detach().item())
                        if bank_ema is not None and hasattr(raw, "_last_gence_obs"):
                            obs_cls, obs_p = raw._last_gence_obs
                            for c_i, p_i in zip(obs_cls.tolist(), obs_p.tolist()):
                                bank_ema[c_i] = 0.95 * bank_ema[c_i] + 0.05 * float(p_i)
                            del raw._last_gence_obs

            if world_size > 1 and torch.distributed.is_initialized():
                ok_t = torch.tensor(1 if finite else 0, device=dev)
                torch.distributed.all_reduce(ok_t, op=torch.distributed.ReduceOp.MIN)
                finite = bool(ok_t.item() == 1)

            if not finite:
                opt.zero_grad(set_to_none=True)
                skipped += 1
            else:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in raw.parameters() if p.requires_grad], 1.0
                )
                old_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if not scaler.is_enabled() or scaler.get_scale() >= old_scale:
                    sched.step()
            step += 1
            if finite:
                run_loss += step_loss
                run_n += 1
            if rank == 0 and (step % log_every == 0 or step == total_steps):
                avg = run_loss / max(1, run_n)
                elapsed = time.time() - t_stage
                print(
                    f"[atlas] step {step}/{total_steps} loss={avg:.4f} skipped={skipped} ({elapsed:.0f}s)",
                    flush=True,
                )
                run_loss, run_n = 0.0, 0
    return {"steps": step, "skipped": skipped, "stopped_early": False}


@torch.no_grad()
def score_all_classes(
    model: AtlasLikelihoodModel,
    tok,
    texts,
    *,
    bs: int = 16,
    max_len: int = 384,
    amp_dtype=torch.float32,
    rank: int = 0,
    world_size: int = 1,
) -> dict[str, np.ndarray]:
    """Score all classes for ``texts`` (sharded across DDP ranks if ``world_size > 1``)."""
    raw = model.module if hasattr(model, "module") else model
    dev = raw.source_prompts.device
    use_amp = dev.type == "cuda"
    raw.eval()

    ids = tokenize_texts(tok, texts, max_len)
    n_texts = len(ids)
    n_cls = raw.n_classes
    mean_ll = np.zeros((n_texts, n_cls), dtype=np.float32)
    clip_ll = np.zeros((n_texts, n_cls), dtype=np.float32)
    sum_ll = np.zeros((n_texts, n_cls), dtype=np.float32)

    all_idx = np.argsort([len(x) for x in ids], kind="stable")
    my_idx = all_idx[rank::world_size]
    my_batches = [my_idx[i : i + bs] for i in range(0, len(my_idx), bs)]

    for sb in my_batches:
        input_ids, mask = collate_ids(tok, ids, sb, dev)
        for c in range(n_cls):
            c_ids = torch.full((len(sb),), c, dtype=torch.long, device=dev)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                m_nll, c_nll, s_nll = raw.score_batch_ll(input_ids, mask, c_ids)
            mean_ll[sb, c] = -m_nll.float().cpu().numpy()
            clip_ll[sb, c] = -c_nll.float().cpu().numpy()
            sum_ll[sb, c] = -s_nll.float().cpu().numpy()

    if world_size > 1 and torch.distributed.is_initialized():
        for arr in (mean_ll, clip_ll, sum_ll):
            t = torch.from_numpy(arr).to(dev)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
            arr[:] = t.cpu().numpy()

    return {"mean_ll": mean_ll, "clipped_ll": clip_ll, "sum_ll": sum_ll}


@torch.no_grad()
def score_candidate_classes(
    model: AtlasLikelihoodModel,
    tok,
    texts,
    cand_classes: np.ndarray,
    *,
    bs: int = 16,
    max_len: int = 384,
    amp_dtype=torch.float32,
) -> dict[str, np.ndarray]:
    """Score only the K candidate classes per row of ``texts``."""
    cand_classes = np.asarray(cand_classes, dtype=np.int64)
    assert cand_classes.ndim == 2 and cand_classes.shape[0] == len(texts), cand_classes.shape
    raw = model.module if hasattr(model, "module") else model
    dev = raw.source_prompts.device
    use_amp = dev.type == "cuda"
    raw.eval()

    ids = tokenize_texts(tok, texts, max_len)
    n_texts, k_cand = cand_classes.shape
    mean_ll = np.zeros((n_texts, k_cand), dtype=np.float32)
    clip_ll = np.zeros((n_texts, k_cand), dtype=np.float32)
    sum_ll = np.zeros((n_texts, k_cand), dtype=np.float32)

    order = np.argsort([len(x) for x in ids], kind="stable")
    for s in range(0, n_texts, bs):
        sb = order[s : s + bs]
        input_ids, mask = collate_ids(tok, ids, sb, dev)
        for k in range(k_cand):
            c_ids = torch.tensor(cand_classes[sb, k], dtype=torch.long, device=dev)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                m_nll, c_nll, s_nll = raw.score_batch_ll(input_ids, mask, c_ids)
            mean_ll[sb, k] = -m_nll.float().cpu().numpy()
            clip_ll[sb, k] = -c_nll.float().cpu().numpy()
            sum_ll[sb, k] = -s_nll.float().cpu().numpy()

    return {"mean_ll": mean_ll, "clipped_ll": clip_ll, "sum_ll": sum_ll}
