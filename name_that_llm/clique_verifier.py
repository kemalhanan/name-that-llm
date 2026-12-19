"""Within-clique DeBERTa-v3-large pairwise/multi-class verifier for sibling LLMs.

Self-contained (stdlib + numpy + torch + transformers + safetensors only) so both
``kaggle_deberta_clique.py`` and future submission notebooks can embed it verbatim.

Trains a clique specialist (e.g. ``gpt_core4`` or ``claude_5way``) with full fine-tuning
(fp32 master weights + fp16 autocast on T4), Stage 1 on clean Open Pool clique rows,
and Stage 2 per ``GroupKFold(5)`` fold with Cross-Entropy + same-prompt logit-margin
contrastive loss, scoring all rows within the clique's log-probability simplex.
"""

import contextlib
import json
import math
import os
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

CLIQUE_SPECS = {
    "gpt_core4": ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"),
    "claude_5way": (
        "claude-fable-5",
        "claude-opus-4-6",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
    ),
}


def load_clique_tokenizer(base_dir: str):
    tok = AutoTokenizer.from_pretrained(base_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.sep_token
    tok.padding_side = "right"
    return tok


class CliqueClassifier(nn.Module):
    """Encoder with multi-layer mean+max pooling and linear clique head."""

    def __init__(self, base_dir: str, n_classes: int, ckpt: bool = True, dropout: float = 0.1):
        super().__init__()
        cfg = AutoConfig.from_pretrained(base_dir)
        cfg.use_cache = False
        cfg.output_hidden_states = True
        self.encoder = AutoModel.from_pretrained(base_dir, config=cfg, dtype=torch.float32)
        self.encoder = self.encoder.to(dtype=torch.float32)
        if ckpt and hasattr(self.encoder, "gradient_checkpointing_enable"):
            try:
                self.encoder.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                self.encoder.gradient_checkpointing_enable()
        n_layers = int(getattr(cfg, "num_hidden_layers", 4))
        self.tap_offsets = (-1, -min(3, n_layers), -min(6, n_layers))
        H = int(cfg.hidden_size)
        self.norm = nn.LayerNorm(H * len(self.tap_offsets))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(H * len(self.tap_offsets), int(n_classes))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hs = out.hidden_states
        m = attention_mask.unsqueeze(-1).float()
        denom = m.sum(dim=1).clamp(min=1.0)
        pooled = []
        for idx in self.tap_offsets:
            h = hs[idx].float()
            pooled.append((h * m).sum(dim=1) / denom)
        feat = self.drop(self.norm(torch.cat(pooled, dim=-1)))
        return self.head(feat)


def save_clique_checkpoint(model: CliqueClassifier, out_dir: str, meta: dict):
    os.makedirs(out_dir, exist_ok=True)
    save_file(
        {k: v.detach().cpu() for k, v in model.state_dict().items()},
        os.path.join(out_dir, "model.safetensors"),
    )
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


def load_clique_checkpoint(model: CliqueClassifier, ckpt_dir: str) -> CliqueClassifier:
    state = load_file(os.path.join(ckpt_dir, "model.safetensors"))
    missing = model.load_state_dict(state, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    return model


def _tokenize(tok, texts: list[str], max_len: int) -> list[list[int]]:
    enc = tok(list(texts), truncation=True, max_length=max_len)
    return enc["input_ids"]


def _prompt_or_length_batches(
    ids: list[list[int]],
    prompt_ids: np.ndarray | None,
    bs: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    if prompt_ids is None:
        order = rng.permutation(len(ids))
        chunk = bs * 40
        grouped = np.concatenate(
            [
                sorted(order[i : i + chunk], key=lambda j: len(ids[j]))
                for i in range(0, len(order), chunk)
            ]
        )
        batches = [grouped[i : i + bs] for i in range(0, len(grouped), bs)]
        return [batches[i] for i in rng.permutation(len(batches))]

    # Keep passages sharing a prompt_id together so pairwise same-prompt loss fires cleanly
    unique_p = rng.permutation(np.unique(prompt_ids))
    by_p = {}
    for idx, pid in enumerate(prompt_ids):
        by_p.setdefault(pid, []).append(idx)
    batches = []
    cur: list[int] = []
    for pid in unique_p:
        rows = by_p[pid]
        rng.shuffle(rows)
        if cur and len(cur) + len(rows) > bs:
            batches.append(np.array(cur, dtype=np.int64))
            cur = []
        for r in rows:
            cur.append(int(r))
            if len(cur) >= bs:
                batches.append(np.array(cur, dtype=np.int64))
                cur = []
    if cur:
        batches.append(np.array(cur, dtype=np.int64))
    return [batches[i] for i in rng.permutation(len(batches))]


def _same_prompt_pairwise_loss(
    logits: torch.Tensor, y: torch.Tensor, prompt_ids: torch.Tensor, margin: float = 0.5
) -> torch.Tensor:
    """Margin contrast across different-model passages sharing a prompt in the micro-batch."""
    same_p = prompt_ids.unsqueeze(1) == prompt_ids.unsqueeze(0)
    diff_y = y.unsqueeze(1) != y.unsqueeze(0)
    valid = same_p & diff_y
    if not valid.any():
        return logits.new_zeros(())
    log_p = torch.log_softmax(logits.float(), dim=-1)
    # Pairwise log-odds difference: (log_p[i, y_i] - log_p[i, y_j]) + (log_p[j, y_j] - log_p[j, y_i])
    lp_self = log_p.gather(1, y.unsqueeze(1))  # (B, 1)
    lp_other = log_p[:, y]  # (B, B): entry (i, j) is log_p[i, y[j]]
    diff = lp_self - lp_other  # want positive margin
    losses = nn.functional.softplus(margin - diff[valid])
    return losses.mean()


def train_clique_stage(
    model: CliqueClassifier,
    tok,
    texts: list[str],
    y: np.ndarray,
    *,
    prompt_ids: np.ndarray | None = None,
    epochs: float = 1.0,
    lr_enc: float = 2e-5,
    lr_head: float = 2e-4,
    global_bs: int = 16,
    micro_bs: int = 4,
    max_len: int = 384,
    label_smoothing: float = 0.03,
    pair_w: float = 0.0,
    pair_margin: float = 0.5,
    max_steps: int | None = None,
    seed: int = 0,
    device=None,
    log_every: int = 40,
) -> dict:
    dev = next(model.parameters()).device if device is None else device
    use_amp = dev.type == "cuda"
    ids = _tokenize(tok, texts, max_len)
    rng = np.random.default_rng(seed)
    p_np = np.asarray(prompt_ids) if prompt_ids is not None else None
    y_np = np.asarray(y, dtype=np.int64)

    sample_batches = _prompt_or_length_batches(ids, p_np, global_bs, rng)
    total_steps = math.ceil(epochs * len(sample_batches))
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)

    enc_params = [
        p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad
    ]
    head_params = [
        p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad
    ]
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": lr_enc, "weight_decay": 0.01},
            {"params": head_params, "lr": lr_head, "weight_decay": 0.01},
        ]
    )
    warm = max(1, int(0.10 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warm
            if s < warm
            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
        ),
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0**12, enabled=use_amp)

    model.train()
    step, skipped, run_loss, run_n = 0, 0, 0.0, 0
    t0 = time.time()

    # Map prompt_id strings to integers for tensor comparison
    if p_np is not None:
        _, p_int_all = np.unique(p_np, return_inverse=True)
    else:
        p_int_all = None

    while step < total_steps:
        epoch_batches = _prompt_or_length_batches(ids, p_np, global_bs, rng)
        for gb in epoch_batches:
            if step >= total_steps:
                break
            opt.zero_grad(set_to_none=True)
            subs = [gb[i : i + micro_bs] for i in range(0, len(gb), micro_bs)]
            finite = True
            step_loss = 0.0
            for sb in subs:
                enc = tok.pad({"input_ids": [ids[i] for i in sb]}, return_tensors="pt")
                in_ids = enc["input_ids"].to(dev)
                mask = enc["attention_mask"].to(dev)
                yb = torch.tensor(y_np[sb], dtype=torch.long, device=dev)
                ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
                    if use_amp
                    else contextlib.nullcontext()
                )
                with ctx:
                    logits = model(in_ids, mask)
                    loss_ce = nn.functional.cross_entropy(
                        logits.float(), yb, label_smoothing=label_smoothing
                    )
                    loss = loss_ce
                    if pair_w > 0.0 and p_int_all is not None:
                        pb = torch.tensor(p_int_all[sb], dtype=torch.long, device=dev)
                        loss_pair = _same_prompt_pairwise_loss(logits, yb, pb, margin=pair_margin)
                        loss = (1.0 - pair_w) * loss_ce + pair_w * loss_pair
                scaled = loss * (len(sb) / max(1, len(gb)))
                if not torch.isfinite(scaled):
                    finite = False
                else:
                    scaler.scale(scaled).backward()
                    step_loss += float(scaled.detach().item())

            if not finite:
                opt.zero_grad(set_to_none=True)
                skipped += 1
                if use_amp and skipped >= 5:
                    use_amp = False
                    scaler = torch.amp.GradScaler("cuda", enabled=False)
                    print("[clique] switching to fp32 after 5 fp16 skips", flush=True)
            else:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_s = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if not scaler.is_enabled() or scaler.get_scale() >= old_s:
                    sched.step()
            step += 1
            if finite:
                run_loss += step_loss
                run_n += 1
            if step % log_every == 0 or step == total_steps:
                avg = run_loss / max(1, run_n)
                print(
                    f"[clique] step {step}/{total_steps} loss={avg:.4f} skipped={skipped} "
                    f"({time.time() - t0:.0f}s)",
                    flush=True,
                )
                run_loss, run_n = 0.0, 0
    return {"steps": step, "skipped": skipped, "seconds": round(time.time() - t0, 2)}


@torch.no_grad()
def predict_clique_logits(
    model: CliqueClassifier,
    tok,
    texts: list[str],
    *,
    bs: int = 16,
    max_len: int = 384,
    device=None,
) -> np.ndarray:
    dev = next(model.parameters()).device if device is None else device
    use_amp = dev.type == "cuda"
    model.eval()
    ids = _tokenize(tok, texts, max_len)
    order = np.argsort([len(x) for x in ids], kind="stable")
    n = len(ids)
    logits_out = None
    for s in range(0, n, bs):
        sb = order[s : s + bs]
        enc = tok.pad({"input_ids": [ids[i] for i in sb]}, return_tensors="pt")
        in_ids = enc["input_ids"].to(dev)
        mask = enc["attention_mask"].to(dev)
        ctx = (
            torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
            if use_amp
            else contextlib.nullcontext()
        )
        with ctx:
            lg = model(in_ids, mask).float().cpu().numpy()
        if logits_out is None:
            logits_out = np.zeros((n, lg.shape[1]), dtype=np.float32)
        logits_out[sb] = lg
    assert logits_out is not None
    return logits_out
