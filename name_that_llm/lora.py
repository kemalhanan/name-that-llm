"""Two-stage LoRA classifier on the first layers of a decoder LLM ("LoRA24" recipe).

Self-contained (torch + transformers only, no peft) so that kaggle_lora_train.py can copy it
verbatim into a Kaggle notebook. See references/lora-plan.md for the recipe and why.

* The backbone keeps only its first ``keep`` decoder layers; the final norm is switched off.
* Every linear layer inside them gets a LoRA adapter (fp32 parameters on frozen fp16 weights).
* A passage's features are its mean hidden state (first token left out) at several depths, each
  through its own LayerNorm, concatenated, then one linear layer to the classes. With
  ``pooling="last"`` they are the hidden states at the passage's last token instead, as an
  embedding model is read (Qwen3-Embedding: the final norm kept, ``load_trunk(final_norm=True)``).
* Training runs in fp16 autocast with loss scaling on T4s (no bf16 there); batches whose loss is
  not finite are skipped and counted.
* On TPU (PyTorch/XLA, see lora_ddp.py) the trunk is stored in bf16 and runs without autocast,
  and every batch is padded to a fixed set of shapes (``static=True``), because XLA compiles a new
  program for every new tensor shape.
"""

from collections import UserDict
import contextlib
import json
import math
import os
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update ``B @ A * alpha / r``."""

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
        # In x's dtype (fp16 under a T4's autocast), scaled at the rank-r bottleneck. Until
        # 10 December the input went to fp32 and autocast cast it straight back, and the scale
        # ran over the full output width: about 60 GB of memory traffic per 14B step. The fp16
        # numbers are the same but for a rare last bit where the LoRA product falls below fp16's
        # normal range (6e-5): 1 output in 230,400 with trained-size weights on a CPU test, more
        # while B is still near zero; none in bf16.
        a, b = self.lora_A.to(x.dtype), self.lora_B.to(x.dtype)
        delta = nn.functional.linear(nn.functional.linear(self.drop(x), a) * self.scale, b)
        return self.base(x) + delta


def add_lora(model: nn.Module, r: int, alpha: float, dropout: float) -> int:
    """Wrap every target linear layer of ``model`` in LoRALinear; returns how many."""
    targets = [
        (parent, name)
        for parent in model.modules()
        for name, child in parent.named_children()
        if isinstance(child, nn.Linear) and name in LORA_TARGETS
    ]
    for parent, name in targets:
        setattr(parent, name, LoRALinear(getattr(parent, name), r, alpha, dropout))
    return len(targets)


def unwrap_lora(model: nn.Module) -> int:
    """Restore ``base`` linear layers wrapped in ``LoRALinear``; preserves trunk device splits."""
    targets = [
        (parent, name)
        for parent in model.modules()
        for name, child in parent.named_children()
        if isinstance(child, LoRALinear)
    ]
    for parent, name in targets:
        setattr(parent, name, getattr(parent, name).base)
    return len(targets)


def _to_device(x, device):
    """``x`` with every tensor in it (also inside tuples, lists and dicts) on ``device``."""
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, (tuple, list)):
        return type(x)(_to_device(v, device) for v in x)
    if isinstance(x, dict):
        return {k: _to_device(v, device) for k, v in x.items()}
    return x


def split_trunk(trunk: nn.Module, device, device2) -> int:
    """Put the embeddings and the first decoder layers on ``device`` and the other layers on
    ``device2``, about half of the weights on each; returns how many layers stay on ``device``.
    Each moved layer first brings its inputs (hidden states, mask, rotary tables) to its device.

    The last layer on ``device`` sends its output on to ``device2`` itself. Gradient
    checkpointing saves and restores the random state only of the devices that hold a layer's
    positional inputs, so before 10 December the first layer on ``device2``, whose hidden states
    still arrived on ``device``, drew new dropout masks when it was recomputed in backward."""
    size = lambda m: sum(q.numel() * q.element_size() for q in m.parameters())
    half, used, first = size(trunk) / 2, size(trunk.embed_tokens), 0
    for layer in trunk.layers:
        if used + size(layer) > half and first > 0:
            break
        used, first = used + size(layer), first + 1
    trunk.embed_tokens.to(device)
    for i, layer in enumerate(trunk.layers):
        layer.to(device if i < first else device2)
        if i >= first:
            layer.register_forward_pre_hook(
                lambda mod, args, kwargs: (
                    (args, kwargs)
                    if getattr(trunk, "_manual_split", False)
                    else (_to_device(args, device2), _to_device(kwargs, device2))
                ),
                with_kwargs=True,
            )
    if first < len(trunk.layers):
        trunk.layers[first - 1].register_forward_hook(
            lambda mod, args, output: (
                output if getattr(trunk, "_manual_split", False) else _to_device(output, device2)
            )
        )
    trunk._split_info = (first, torch.device(device), torch.device(device2))
    return first


def load_trunk(
    base_dir: str,
    keep: int,
    dtype,
    device,
    attn_implementation=None,
    device2=None,
    final_norm: bool = False,
) -> nn.Module:
    """The first ``keep`` decoder layers of the base model, frozen, final norm switched off
    (kept with ``final_norm``: an embedding model's output is read after it).

    A multimodal checkpoint (Gemma 4 12B "Unified") gives its text decoder: its text config is
    cut, and the image and audio inputs are dropped. A text model's ``get_text_config()`` is
    the config itself, so Qwen, Llama and Mistral load as before.

    With ``device2`` (inference only), a trunk too large for ``device`` is split over the two
    (``split_trunk``): the 24-layer Qwen3-14B trunk is ~19 GB in fp16, a T4 holds 15 GB."""
    cfg = AutoConfig.from_pretrained(base_dir)
    text_cfg = cfg.get_text_config()
    text_cfg.num_hidden_layers, text_cfg.use_cache = keep, False
    if getattr(text_cfg, "layer_types", None) is not None:
        text_cfg.layer_types = text_cfg.layer_types[:keep]
    kw = {"attn_implementation": attn_implementation} if attn_implementation else {}
    trunk = AutoModel.from_pretrained(base_dir, config=cfg, dtype=dtype, **kw)
    if text_cfg is not cfg:
        trunk = trunk.language_model
    # .to(dtype) too: transformers before 4.56 ignores ``dtype=`` and would load fp32
    trunk = trunk.to(dtype=dtype)
    if not final_norm:
        trunk.norm = nn.Identity()
    trunk.requires_grad_(False)
    nbytes = sum(q.numel() * q.element_size() for q in trunk.parameters())
    room = None
    if device2 is not None and torch.device(device).type == "cuda":
        room = torch.cuda.get_device_properties(device).total_memory
    if device2 is not None and (room is None or nbytes > 0.8 * room):
        first = split_trunk(trunk, device, device2)
        print(f"trunk of {nbytes / 2**30:.1f} GiB split: embeddings and layers 0-{first - 1} "
              f"on {device}, layers {first}-{keep - 1} on {device2}")  # fmt: skip
        return trunk
    return trunk.to(device)


def no_autocast(device_type: str):
    """Autocast switched off (the head runs in fp32); XLA runs without autocast anyway."""
    if device_type in ("cuda", "cpu"):
        return torch.autocast(device_type=device_type, enabled=False)
    return contextlib.nullcontext()


class LoRAClassifier(nn.Module):
    def __init__(
        self,
        trunk: nn.Module,
        layers,
        n_classes: int,
        r=16,
        alpha=32,
        dropout=0.05,
        ckpt=True,
        pooling: str = "mean",
    ):
        super().__init__()
        assert pooling in ("mean", "last"), pooling
        self.trunk, self.layers, self.pooling = trunk, list(layers), pooling
        self.n_lora = add_lora(trunk, r, alpha, dropout) if r > 0 else 0
        # Gradient checkpointing recomputes each layer's forward in backward: far less memory,
        # but +50% work, since a frozen trunk's backward is one forward's worth (6P instead of 4P
        # FLOPs a token). lora_ddp.CheckpointPlan switches it off layer by layer where it fits.
        if ckpt:
            trunk.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        H = trunk.config.hidden_size
        dev = trunk.embed_tokens.weight.device
        self.norms = nn.ModuleList([nn.LayerNorm(H) for _ in self.layers]).to(dev)
        self.head = nn.Linear(H * len(self.layers), n_classes).to(dev)

    def extract_features(self, input_ids, attention_mask):
        hs = self.trunk(
            input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True
        ).hidden_states
        if self.pooling == "last":  # the hidden state at each passage's last real token
            pos = torch.arange(attention_mask.shape[1], device=attention_mask.device)
            last = (attention_mask * pos).argmax(1)  # right or left padding alike
            rows = torch.arange(len(last), device=last.device)
            with no_autocast(input_ids.device.type):
                return torch.cat(
                    [
                        nm(
                            hs[l][rows.to(hs[l].device), last.to(hs[l].device)]
                            .float()
                            .to(last.device)
                        )
                        for l, nm in zip(self.layers, self.norms)
                    ],
                    -1,
                )
        m = attention_mask.unsqueeze(-1).float()
        m[:, 0] = 0  # the first token is an attention sink; leave it out of the mean
        den = m.sum(1).clamp(min=1)
        with no_autocast(input_ids.device.type):
            return torch.cat(
                # .to: a split trunk returns its later hidden states on the second device
                [
                    nm((hs[l].to(m.device).float() * m).sum(1) / den)
                    for l, nm in zip(self.layers, self.norms)
                ],
                -1,
            )

    def forward(self, input_ids, attention_mask):
        return self.head(self.extract_features(input_ids, attention_mask))

    def trainable_state(self) -> dict:
        """Only what training changes: LoRA matrices, LayerNorms and the head."""
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}


def tokenize(tok, texts, max_len: int) -> list[list[int]]:
    """Token ids of each passage, ending in EOS, and starting with BOS if the tokenizer has one
    (Llama does; Qwen has none, so Qwen ids are just the text and EOS). At most ``max_len``."""
    bos = [] if tok.bos_token_id is None else [tok.bos_token_id]
    ids = tok(
        list(texts),
        add_special_tokens=False,
        truncation=True,
        max_length=max_len - 1 - len(bos),
    )
    return [bos + x + [tok.eos_token_id] for x in ids["input_ids"]]


def batches(ids, bs: int, shuffle: bool, rng=None):
    """Index batches of similar length (less padding); batch order shuffled when training."""
    if not shuffle:
        order = np.argsort([len(x) for x in ids], kind="stable")
    else:  # sort within random chunks of 50 batches so batches still differ between epochs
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


PAD_MULTIPLE = 64  # static shapes: sequence lengths are rounded up to a multiple of this


def static_len(ids, idx, max_len: int) -> int:
    """The padded length for a batch: its longest passage rounded up to ``PAD_MULTIPLE``, so XLA
    sees at most ``max_len / PAD_MULTIPLE`` sequence lengths."""
    longest = max(len(ids[i]) for i in idx)
    return min(max_len, -(-longest // PAD_MULTIPLE) * PAD_MULTIPLE)


def collate(tok, ids, idx, device, length: int | None = None):
    """Pad a batch to its longest passage, or to ``length`` (static shapes for XLA)."""
    feats = {"input_ids": [ids[i] for i in idx]}
    if length is None:
        enc = tok.pad(feats, return_tensors="pt")
    else:
        enc = tok.pad(feats, padding="max_length", max_length=length, return_tensors="pt")
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def train_stage(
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
    log=print,
):
    """One training stage; class-weighted CE, AdamW, 10% warm-up then cosine decay."""
    device = model.head.weight.device
    rng = np.random.default_rng(seed)
    ids = tokenize(tok, texts, max_len)
    y = torch.tensor(np.array(y), device=device)
    counts = torch.bincount(y, minlength=n_classes).float()
    class_w = (counts.sum() / (n_classes * counts.clamp(min=1))).to(device)

    per_epoch = math.ceil(len(ids) / bs)
    total = math.ceil(epochs * per_epoch)
    if max_steps is not None:
        total = min(total, max_steps)
    lora = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    opt = torch.optim.AdamW(
        [{"params": lora, "lr": lr_lora}, {"params": rest, "lr": lr_head}], weight_decay=0.01
    )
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
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    model.train()
    step, skipped, run_loss, run_n, t0 = 0, 0, 0.0, 0, time.time()
    while step < total:
        for idx in batches(ids, bs, shuffle=True, rng=rng):
            if step >= total:
                break
            input_ids, mask = collate(tok, ids, idx, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids, mask)
            loss = nn.functional.cross_entropy(logits.float(), y[idx], weight=class_w)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                skipped += 1  # fp16 overflow in the backbone; drop this batch
            else:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(lora + rest, 1.0)
                scaler.step(opt)
                scaler.update()
                run_loss += loss.item()
                run_n += 1
            sched.step()
            step += 1
            if step % log_every == 0 or step == total:
                el = time.time() - t0
                log(
                    f"step {step}/{total} loss {run_loss / max(1, run_n):.4f} "
                    f"{el / step:.2f}s/step, ~{el / step * (total - step) / 60:.0f} min left, "
                    f"skipped {skipped}"
                )
                run_loss, run_n = 0.0, 0
    model.eval()
    return {"steps": total, "skipped": skipped, "seconds": time.time() - t0}


@torch.no_grad()
def predict_logits(
    model, tok, texts, *, bs: int, max_len: int, amp_dtype, static: bool = False
) -> np.ndarray:
    """Logits for ``texts``. ``static=True`` (XLA) pads every batch to ``bs`` rows and a length
    from ``static_len``; the padding rows are dropped again."""
    device = model.head.weight.device
    ids = tokenize(tok, texts, max_len)
    out = np.zeros((len(ids), model.head.out_features), np.float32)
    model.eval()
    for idx in batches(ids, bs, shuffle=False):
        rows = idx
        if static and len(idx) < bs:
            rows = np.concatenate([idx, np.repeat(idx[-1:], bs - len(idx))])
        length = static_len(ids, rows, max_len) if static else None
        input_ids, mask = collate(tok, ids, rows, device, length)
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
        ):
            out[idx] = model(input_ids, mask).float().cpu().numpy()[: len(idx)]
    return out


@torch.no_grad()
def predict_features(
    model, tok, texts, *, bs: int, max_len: int, amp_dtype
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(logits_f32, features_f16)`` in a single forward pass."""
    device = model.head.weight.device
    ids = tokenize(tok, texts, max_len)
    logits = np.zeros((len(ids), model.head.out_features), np.float32)
    feats = np.zeros((len(ids), model.head.in_features), np.float16)
    model.eval()
    for idx in batches(ids, bs, shuffle=False):
        input_ids, mask = collate(tok, ids, idx, device)
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
        ):
            z = model.extract_features(input_ids, mask)
            out = model.head(z)
        logits[idx] = out.float().cpu().numpy()
        feats[idx] = z.half().cpu().numpy()
    return logits, feats


def fit_centered_head(
    feats: np.ndarray,
    y: np.ndarray,
    groups,
    n_classes: int,
    device,
    *,
    wd: float = 2.0,
    steps: int = 160,
    lr: float = 3e-2,
    label_smoothing: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit an L2-regularized linear head on prompt-group-centered features ``f - mean_g(f)``.

    Because the head is linear, scoring any new group partition ``G`` is exact using only the
    18-dim raw projections ``f @ W.T``: ``(f @ W.T) - mean_G(f @ W.T) + b``.
    """
    x = np.asarray(feats, dtype=np.float32).copy()
    _, inv, cnt = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    means = np.zeros((len(cnt), x.shape[1]), dtype=np.float32)
    np.add.at(means, inv, x)
    means /= cnt[:, None]
    x -= means[inv]
    xt = torch.from_numpy(x).to(device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    head = nn.Linear(x.shape[1], n_classes).to(device)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW(
        [
            {"params": [head.weight], "weight_decay": wd},
            {"params": [head.bias], "weight_decay": 0.0},
        ],
        lr=lr,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(head(xt), yt, label_smoothing=label_smoothing)
        loss.backward()
        opt.step()
        sched.step()
    w = head.weight.detach().float().cpu().numpy()
    b = head.bias.detach().float().cpu().numpy()
    del xt, yt, head, opt
    return w, b


def load_tokenizer(base_dir: str):
    tok = AutoTokenizer.from_pretrained(base_dir)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    assert tok.eos_token_id is not None, f"no eos_token_id in {base_dir}"
    return tok


def save_checkpoint(model, out_dir: str, meta: dict):
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    save_file(
        {k: v.contiguous() for k, v in model.trainable_state().items()},
        os.path.join(out_dir, "lora_classifier.safetensors"),
    )
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def load_checkpoint(model, ckpt_dir: str):
    from safetensors.torch import load_file

    state = load_file(os.path.join(ckpt_dir, "lora_classifier.safetensors"))
    missing = model.load_state_dict(state, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    return model


class MultiLoRALinear(nn.Module):
    """Frozen linear layer paired with ``k`` stacked inference-only LoRA adapters."""

    def __init__(self, base: nn.Linear, k: int, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.k = k
        self.scale = alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty(k, r, base.in_features, device=dev), requires_grad=False
        )
        self.lora_B = nn.Parameter(
            torch.zeros(k, base.out_features, r, device=dev), requires_grad=False
        )

    def forward(self, x):
        a, b_w = self.lora_A.to(x.dtype), self.lora_B.to(x.dtype)
        xk = x.reshape(self.k, -1, x.shape[-1])
        h = torch.bmm(xk, a.transpose(1, 2)) * self.scale
        delta = torch.bmm(h, b_w.transpose(1, 2)).reshape(*x.shape[:-1], b_w.shape[1])
        return self.base(x) + delta


def add_multi_lora(model: nn.Module, k: int, r: int, alpha: float) -> int:
    """Wrap every target linear layer of ``model`` in ``MultiLoRALinear``; returns how many."""
    targets = [
        (parent, name)
        for parent in model.modules()
        for name, child in parent.named_children()
        if isinstance(child, nn.Linear) and name in LORA_TARGETS
    ]
    for parent, name in targets:
        setattr(parent, name, MultiLoRALinear(getattr(parent, name), k, r, alpha))
    return len(targets)


class MultiLoRAClassifier(nn.Module):
    """Batched multi-adapter LoRAClassifier sharing one frozen trunk forward pass per batch."""

    def __init__(
        self,
        trunk: nn.Module,
        layers,
        n_classes: int,
        k: int,
        r: int = 16,
        alpha: float = 32,
        pooling: str = "mean",
    ):
        super().__init__()
        assert pooling in ("mean", "last"), pooling
        self.trunk, self.layers, self.pooling, self.k = trunk, list(layers), pooling, k
        self.n_lora = add_multi_lora(trunk, k, r, alpha)
        H = trunk.config.hidden_size
        dev = trunk.embed_tokens.weight.device
        self.norms = nn.ModuleList(
            [nn.ModuleList([nn.LayerNorm(H) for _ in self.layers]) for _ in range(k)]
        ).to(dev)
        self.heads = nn.ModuleList(
            [nn.Linear(H * len(self.layers), n_classes) for _ in range(k)]
        ).to(dev)

    def extract_features(self, input_ids, attention_mask):
        bsz, seqlen = input_ids.shape
        rep_ids = input_ids.repeat(self.k, 1)
        rep_mask = attention_mask.repeat(self.k, 1)
        hs = self.trunk(
            input_ids=rep_ids, attention_mask=rep_mask, output_hidden_states=True
        ).hidden_states
        dev = self.heads[0].weight.device
        if self.pooling == "last":
            pos = torch.arange(seqlen, device=attention_mask.device)
            last = (attention_mask * pos).argmax(1)
            rows = torch.arange(bsz, device=last.device)
            with no_autocast(input_ids.device.type):
                per_k = [[] for _ in range(self.k)]
                for li, layer_idx in enumerate(self.layers):
                    h_l = hs[layer_idx]
                    h_sel = (
                        h_l.view(self.k, bsz, seqlen, -1)[
                            :, rows.to(h_l.device), last.to(h_l.device)
                        ]
                        .float()
                        .to(dev)
                    )
                    for ki in range(self.k):
                        per_k[ki].append(self.norms[ki][li](h_sel[ki]))
                return torch.stack([torch.cat(chunks, -1) for chunks in per_k], dim=0)

        m = attention_mask.unsqueeze(-1).float().to(dev)
        m[:, 0] = 0
        den = m.sum(1).clamp(min=1)
        with no_autocast(input_ids.device.type):
            per_k = [[] for _ in range(self.k)]
            for li, layer_idx in enumerate(self.layers):
                pooled_l = (
                    hs[layer_idx].view(self.k, bsz, seqlen, -1).to(dev).float() * m.unsqueeze(0)
                ).sum(2) / den.unsqueeze(0)
                for ki in range(self.k):
                    per_k[ki].append(self.norms[ki][li](pooled_l[ki]))
            return torch.stack([torch.cat(chunks, -1) for chunks in per_k], dim=0)

    def forward(self, input_ids, attention_mask):
        feats = self.extract_features(input_ids, attention_mask)
        return torch.stack([self.heads[ki](feats[ki]) for ki in range(self.k)], dim=0)


def load_multi_states(model: MultiLoRAClassifier, states: list[dict[str, torch.Tensor]]):
    """Load ``k`` single-adapter ``trainable_state()`` dicts into ``MultiLoRAClassifier``."""
    assert len(states) == model.k, (len(states), model.k)
    params = dict(model.named_parameters())
    expected_lora = {name for name in params if name.endswith((".lora_A", ".lora_B"))}
    expected_other = {name for name in params if name.startswith(("norms.", "heads."))}
    loaded_slots: set[tuple[int, str]] = set()
    loaded_other: set[str] = set()

    with torch.no_grad():
        for ki, state in enumerate(states):
            for key, val in state.items():
                if key.endswith((".lora_A", ".lora_B")):
                    assert key in params, f"Unexpected LoRA key: {key}"
                    params[key][ki].copy_(
                        val.to(device=params[key].device, dtype=params[key].dtype)
                    )
                    loaded_slots.add((ki, key))
                elif key.startswith("norms."):
                    mapped = f"norms.{ki}." + key.removeprefix("norms.")
                    assert mapped in params, f"Unexpected norm key: {key}"
                    params[mapped].copy_(
                        val.to(device=params[mapped].device, dtype=params[mapped].dtype)
                    )
                    loaded_other.add(mapped)
                elif key.startswith("head."):
                    mapped = f"heads.{ki}." + key.removeprefix("head.")
                    assert mapped in params, f"Unexpected head key: {key}"
                    params[mapped].copy_(
                        val.to(device=params[mapped].device, dtype=params[mapped].dtype)
                    )
                    loaded_other.add(mapped)
                else:
                    raise KeyError(f"Unexpected state key: {key}")

    missing_lora = {(ki, name) for ki in range(model.k) for name in expected_lora} - loaded_slots
    missing_other = expected_other - loaded_other
    assert not missing_lora, f"Missing LoRA slots: {sorted(missing_lora)[:5]}"
    assert not missing_other, f"Missing norm/head keys: {sorted(missing_other)[:5]}"
    return model


def load_multi_checkpoints(model: MultiLoRAClassifier, ckpt_dirs: list[str]):
    """Load ``k`` saved ``lora_classifier.safetensors`` checkpoints into ``MultiLoRAClassifier``."""
    from safetensors.torch import load_file

    states = [load_file(os.path.join(d, "lora_classifier.safetensors")) for d in ckpt_dirs]
    return load_multi_states(model, states)


@torch.no_grad()
def predict_logits_multi(
    model: MultiLoRAClassifier, tok, texts, *, bs: int, max_len: int, amp_dtype
) -> np.ndarray:
    """Logits of shape ``(k, len(texts), n_classes)`` for ``texts`` in one trunk sweep."""
    device = model.heads[0].weight.device
    ids = tokenize(tok, texts, max_len)
    out = np.zeros((model.k, len(ids), model.heads[0].out_features), np.float32)
    model.eval()
    for idx in batches(ids, bs, shuffle=False):
        input_ids, mask = collate(tok, ids, idx, device)
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
        ):
            out[:, idx] = model(input_ids, mask).float().cpu().numpy()
    return out


def _normalize_soup_weights(n: int, weights: list[float] | None) -> list[float]:
    if weights is None:
        return [1.0 / n] * n
    assert len(weights) == n, (len(weights), n)
    w = [float(x) for x in weights]
    s = sum(w)
    assert s > 0, w
    return [x / s for x in w]


def soup_lora_states(
    states: list[dict[str, torch.Tensor]], weights: list[float] | None = None
) -> dict[str, torch.Tensor]:
    """Weighted float32 average of matching ``LoRAClassifier.trainable_state()`` dicts."""
    assert len(states) >= 1
    norm_w = _normalize_soup_weights(len(states), weights)
    keys = list(states[0].keys())
    for st in states[1:]:
        assert list(st.keys()) == keys, "Checkpoint state keys differ across adapters"
    out = {}
    for k in keys:
        acc = torch.zeros_like(states[0][k], dtype=torch.float32)
        for wk, st in zip(norm_w, states):
            assert st[k].shape == acc.shape, (k, st[k].shape, acc.shape)
            acc.add_(st[k].detach().float(), alpha=wk)
        out[k] = acc.to(states[0][k].dtype)
    return out


def load_souped_checkpoints(
    model: LoRAClassifier, ckpt_dirs: list[str], weights: list[float] | None = None
) -> LoRAClassifier:
    """Average saved adapters in ``ckpt_dirs`` directly in LoRA/norm/head parameter space."""
    from safetensors.torch import load_file

    states = [load_file(os.path.join(d, "lora_classifier.safetensors")) for d in ckpt_dirs]
    souped = soup_lora_states(states, weights=weights)
    missing = model.load_state_dict(souped, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    return model


def merge_souped_lora(
    trunk: nn.Module,
    states: list[dict[str, torch.Tensor]],
    layers,
    n_classes: int,
    r: int,
    alpha: float,
    pooling: str = "mean",
    weights: list[float] | None = None,
) -> LoRAClassifier:
    """Fold exact ``sum_k w_k (B_k @ A_k) * alpha / r`` deltas into ``trunk`` linear weights."""
    assert len(states) >= 1 and r > 0
    norm_w = _normalize_soup_weights(len(states), weights)
    scale = float(alpha) / float(r)
    keys = list(states[0].keys())
    for st in states[1:]:
        assert list(st.keys()) == keys, "Checkpoint state keys differ across adapters"

    a_keys = [k for k in keys if k.endswith(".lora_A")]
    consumed: set[str] = set()
    with torch.no_grad():
        for ak in a_keys:
            bk = ak[:-7] + ".lora_B"
            assert bk in states[0], f"Missing matching lora_B for {ak}"
            assert ak.startswith("trunk."), f"Expected trunk.* prefix, got {ak}"
            mod_path = ak[len("trunk.") : -len(".lora_A")]
            linear = trunk.get_submodule(mod_path)
            assert isinstance(linear, nn.Linear), (mod_path, type(linear))
            dev = linear.weight.device
            delta = torch.zeros_like(linear.weight, dtype=torch.float32, device=dev)
            for wk, st in zip(norm_w, states):
                a_t = st[ak].detach().to(device=dev, dtype=torch.float32)
                b_t = st[bk].detach().to(device=dev, dtype=torch.float32)
                delta.add_((b_t @ a_t) * (wk * scale))
            linear.weight.data.copy_((linear.weight.data.float() + delta).to(linear.weight.dtype))
            consumed.add(ak)
            consumed.add(bk)

    classifier = LoRAClassifier(
        trunk, layers, n_classes, r=0, alpha=alpha, dropout=0.0, ckpt=False, pooling=pooling
    )
    non_lora_states = [
        {k: v for k, v in st.items() if k.startswith(("norms.", "head."))} for st in states
    ]
    souped_head = soup_lora_states(non_lora_states, weights=norm_w)
    consumed.update(souped_head.keys())
    assert consumed == set(keys), f"Unconsumed keys in merge_souped_lora: {set(keys) - consumed}"
    missing = classifier.load_state_dict(souped_head, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    assert not any(k.startswith(("norms.", "head.")) for k in missing.missing_keys), (
        missing.missing_keys
    )
    return classifier


def merge_souped_checkpoints(
    trunk: nn.Module,
    ckpt_dirs: list[str],
    layers,
    n_classes: int,
    r: int,
    alpha: float,
    pooling: str = "mean",
    weights: list[float] | None = None,
) -> LoRAClassifier:
    """Load saved safetensors checkpoints and fold their exact souped LoRA deltas into ``trunk``."""
    from safetensors.torch import load_file

    states = [load_file(os.path.join(d, "lora_classifier.safetensors")) for d in ckpt_dirs]
    return merge_souped_lora(
        trunk, states, layers, n_classes, r=r, alpha=alpha, pooling=pooling, weights=weights
    )


@torch.no_grad()
def predict_logits_pipelined(
    model,
    tok,
    texts,
    *,
    bs: int,
    max_len: int,
    amp_dtype,
    static: bool = False,
    _allow_cpu_test: bool = False,
    _fallback=predict_logits,
) -> np.ndarray:
    """Single-threaded 2-stage ping-pong pipeline overlapping ``split_trunk`` over two GPUs."""
    split_info = getattr(model.trunk, "_split_info", None)
    if split_info is None:
        return _fallback(
            model, tok, texts, bs=bs, max_len=max_len, amp_dtype=amp_dtype, static=static
        )
    first, dev0, dev1 = split_info
    is_cuda = dev0.type == "cuda" and dev1.type == "cuda" and dev0 != dev1
    if first <= 0 or first >= len(model.trunk.layers) or (not is_cuda and not _allow_cpu_test):
        return _fallback(
            model, tok, texts, bs=bs, max_len=max_len, amp_dtype=amp_dtype, static=static
        )

    ids = tokenize(tok, texts, max_len)
    batch_list = batches(ids, bs, shuffle=False)
    if len(batch_list) < 2:
        return _fallback(
            model, tok, texts, bs=bs, max_len=max_len, amp_dtype=amp_dtype, static=static
        )

    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    trunk = model.trunk
    keep = len(trunk.layers)
    needed = set(model.layers)
    is_gemma4 = hasattr(trunk, "unique_layer_types") and "gemma4" in getattr(
        trunk.config, "model_type", ""
    )
    has_per_layer = bool(getattr(trunk, "hidden_size_per_layer_input", 0))
    layer_types = getattr(trunk.config, "layer_types", None) or ["full_attention"] * keep
    has_sliding = is_gemma4 or getattr(trunk, "has_sliding_layers", False)

    s0 = torch.cuda.Stream(device=dev0) if is_cuda else None
    s1 = torch.cuda.Stream(device=dev1) if is_cuda else None
    s0_head = torch.cuda.Stream(device=dev0) if is_cuda else None
    out = np.zeros((len(ids), model.head.out_features), np.float32)
    model.eval()

    def _stream(s):
        return torch.cuda.stream(s) if s is not None else contextlib.nullcontext()

    def _stage0(idx):
        rows = idx
        if static and len(idx) < bs:
            rows = np.concatenate([idx, np.repeat(idx[-1:], bs - len(idx))])
        length = static_len(ids, rows, max_len) if static else None
        input_ids, mask = collate(tok, ids, rows, dev0, length)
        seqlen = input_ids.shape[1]
        with _stream(s0), torch.autocast(device_type=dev0.type, dtype=amp_dtype, enabled=is_cuda):
            inputs_embeds = trunk.embed_tokens(input_ids)
            per_layer = None
            if is_gemma4 and has_per_layer:
                per_layer = trunk.project_per_layer_inputs(
                    inputs_embeds, trunk.get_per_layer_inputs(input_ids, inputs_embeds)
                )
            pos_ids = torch.arange(seqlen, device=dev0).unsqueeze(0)
            mask_kw = {
                "config": trunk.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": mask,
                "past_key_values": None,
                "position_ids": pos_ids,
            }
            causal_map = {"full_attention": create_causal_mask(**mask_kw)}
            if has_sliding:
                causal_map["sliding_attention"] = create_sliding_window_causal_mask(**mask_kw)
            if is_gemma4:
                pos_emb = {
                    lt: trunk.rotary_emb(inputs_embeds, pos_ids, lt)
                    for lt in trunk.unique_layer_types
                }
            else:
                pos_emb = trunk.rotary_emb(inputs_embeds, pos_ids)

            hidden = inputs_embeds
            shared_kv = UserDict() if is_gemma4 else None
            hs_map = {0: hidden} if 0 in needed else {}
            for i in range(first):
                lt = layer_types[i]
                if is_gemma4:
                    kw = {
                        "shared_kv_states": shared_kv,
                        "position_embeddings": pos_emb[lt],
                        "attention_mask": causal_map[lt],
                        "position_ids": pos_ids,
                    }
                    if has_per_layer:
                        kw["per_layer_input"] = per_layer[:, :, i, :]
                    hidden = trunk.layers[i](hidden, **kw)
                else:
                    hidden = trunk.layers[i](
                        hidden,
                        attention_mask=causal_map[lt],
                        position_embeddings=pos_emb,
                        position_ids=pos_ids,
                    )
                if isinstance(hidden, tuple):
                    hidden = hidden[0]
                if (i + 1) in needed:
                    hs_map[i + 1] = hidden
            ev0 = s0.record_event() if s0 is not None else None

        return {
            "idx": idx,
            "mask": mask,
            "seqlen": seqlen,
            "hidden": hidden,
            "causal_map": causal_map,
            "pos_emb": pos_emb,
            "pos_ids": pos_ids,
            "per_layer": per_layer,
            "shared_kv": shared_kv,
            "hs_map": hs_map,
            "ev0": ev0,
        }

    def _stage1_and_head(st):
        with _stream(s1):
            if s1 is not None and st["ev0"] is not None:
                s1.wait_event(st["ev0"])
            with torch.autocast(device_type=dev1.type, dtype=amp_dtype, enabled=is_cuda):
                hidden = _to_device(st["hidden"], dev1)
                causal_map = _to_device(st["causal_map"], dev1)
                pos_emb = _to_device(st["pos_emb"], dev1)
                pos_ids = _to_device(st["pos_ids"], dev1)
                per_layer = (
                    _to_device(st["per_layer"][:, :, first:, :], dev1)
                    if st["per_layer"] is not None
                    else None
                )
                shared_kv = (
                    UserDict({k: _to_device(v, dev1) for k, v in st["shared_kv"].items()})
                    if st["shared_kv"] is not None
                    else None
                )
                hs_map = st["hs_map"]
                for i in range(first, keep):
                    lt = layer_types[i]
                    if is_gemma4:
                        kw = {
                            "shared_kv_states": shared_kv,
                            "position_embeddings": pos_emb[lt],
                            "attention_mask": causal_map[lt],
                            "position_ids": pos_ids,
                        }
                        if has_per_layer:
                            kw["per_layer_input"] = per_layer[:, :, i - first, :]
                        hidden = trunk.layers[i](hidden, **kw)
                    else:
                        hidden = trunk.layers[i](
                            hidden,
                            attention_mask=causal_map[lt],
                            position_embeddings=pos_emb,
                            position_ids=pos_ids,
                        )
                    if isinstance(hidden, tuple):
                        hidden = hidden[0]
                    if (i + 1) in needed:
                        hs_map[i + 1] = hidden
                hidden = trunk.norm(hidden)
                if keep in needed:
                    hs_map[keep] = hidden
            ev1 = s1.record_event() if s1 is not None else None

        mask = st["mask"]
        hs_map = st["hs_map"]
        with _stream(s0_head):
            if s0_head is not None:
                if st["ev0"] is not None:
                    s0_head.wait_event(st["ev0"])
                if ev1 is not None:
                    s0_head.wait_event(ev1)
            with torch.autocast(device_type=dev0.type, dtype=amp_dtype, enabled=is_cuda):
                if model.pooling == "last":
                    pos = torch.arange(st["seqlen"], device=dev0)
                    last = (mask * pos).argmax(1)
                    r_idx = torch.arange(len(last), device=dev0)
                    with no_autocast(dev0.type):
                        feat = torch.cat(
                            [
                                nm(
                                    hs_map[l][
                                        r_idx.to(hs_map[l].device), last.to(hs_map[l].device)
                                    ]
                                    .float()
                                    .to(dev0)
                                )
                                for l, nm in zip(model.layers, model.norms)
                            ],
                            -1,
                        )
                else:
                    m = mask.unsqueeze(-1).float()
                    m[:, 0] = 0
                    den = m.sum(1).clamp(min=1)
                    with no_autocast(dev0.type):
                        feat = torch.cat(
                            [
                                nm((hs_map[l].to(dev0).float() * m).sum(1) / den)
                                for l, nm in zip(model.layers, model.norms)
                            ],
                            -1,
                        )
                logits = model.head(feat)
            return logits.float().cpu().numpy()[: len(st["idx"])]

    trunk._manual_split = True
    try:
        prev = None
        for idx in batch_list:
            cur = _stage0(idx)
            if prev is not None:
                out[prev["idx"]] = _stage1_and_head(prev)
            prev = cur
        if prev is not None:
            out[prev["idx"]] = _stage1_and_head(prev)
    finally:
        trunk._manual_split = False
        if is_cuda:
            torch.cuda.synchronize(dev0)
            torch.cuda.synchronize(dev1)
    return out
