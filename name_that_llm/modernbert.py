"""Two-stage ModernBERT-large multi-depth classifier for Name That LLM.

Self-contained module (stdlib, numpy, torch, transformers, safetensors only) so both
``kaggle_modernbert_train.py`` and ``kaggle_notebook.py`` can copy it verbatim into offline
Kaggle notebooks.

Architecture:
  * Full ModernBERT-large bidirectional encoder (28 layers, hidden 1024, ``reference_compile=False``
    and ``attn_implementation="sdpa"`` for T4 SM 7.5 compatibility).
  * Multi-depth masked mean-pooling readout over 4 depths (default ``[7, 14, 21, 28]``), each
    followed by a ``LayerNorm(hidden)``, concatenated and passed through ``Dropout(0.1)`` and a
    linear 18-class head.
"""

import json
import os
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

DEFAULT_DEPTHS = (7, 14, 21, 28)


def load_tokenizer(base: str):
    """Load the ModernBERT tokenizer offline."""
    return AutoTokenizer.from_pretrained(base, local_files_only=True)


def load_encoder(base: str, grad_ckpt: bool = False):
    """Load the ModernBERT encoder offline with T4-safe SDPA attention and no torch.compile."""
    cfg = AutoConfig.from_pretrained(base, local_files_only=True)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    try:
        enc = AutoModel.from_pretrained(
            base,
            config=cfg,
            local_files_only=True,
            attn_implementation="sdpa",
            torch_dtype=torch.float32,
        )
    except (ValueError, ImportError, RuntimeError):
        enc = AutoModel.from_pretrained(
            base,
            config=cfg,
            local_files_only=True,
            attn_implementation="eager",
            torch_dtype=torch.float32,
        )
    if grad_ckpt and hasattr(enc, "gradient_checkpointing_enable"):
        try:
            enc.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            enc.gradient_checkpointing_enable()
    return enc


class ModernBertMultiDepthClassifier(nn.Module):
    """ModernBERT encoder + LayerNorm-normalized mean pooling across selected hidden depths."""

    def __init__(
        self, encoder: nn.Module, depths: tuple[int, ...], num_classes: int, drop: float = 0.1
    ):
        super().__init__()
        self.encoder = encoder
        n_layers = int(encoder.config.num_hidden_layers)
        # Keep only valid 1-indexed hidden state depths (hidden_states[0] is embeddings)
        self.depths = tuple(sorted({min(max(1, int(d)), n_layers) for d in depths}))
        hidden = int(encoder.config.hidden_size)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in self.depths])
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(hidden * len(self.depths), num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        hs = out.hidden_states
        mask = attention_mask.unsqueeze(-1).to(hs[-1].dtype)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = []
        for d, norm in zip(self.depths, self.norms):
            h = hs[d]
            mean_h = (h * mask).sum(dim=1) / denom
            pooled.append(norm(mean_h.float()))
        feat = torch.cat(pooled, dim=-1)
        return self.head(self.drop(feat))


def tokenize_texts(tok, texts, max_len: int) -> list[list[int]]:
    """Tokenize ``texts`` to lists of input_ids (no padding yet; padded dynamically per batch)."""
    out = tok(
        [str(t) if t is not None else "" for t in texts],
        truncation=True,
        max_length=max_len,
        padding=False,
        add_special_tokens=True,
    )
    return out["input_ids"]


def collate_batch(ids_list: list[list[int]], pad_id: int, labels=None):
    """Pad a batch of token id lists to the longest sequence in the batch (multiple of 8)."""
    max_l = max(len(x) for x in ids_list)
    width = ((max_l + 7) // 8) * 8
    n = len(ids_list)
    inp = torch.full((n, width), pad_id, dtype=torch.long)
    att = torch.zeros((n, width), dtype=torch.long)
    for r, seq in enumerate(ids_list):
        L = len(seq)
        inp[r, :L] = torch.tensor(seq, dtype=torch.long)
        att[r, :L] = 1
    if labels is None:
        return inp, att
    return inp, att, torch.tensor(labels, dtype=torch.long)


def make_length_batches(
    lengths: np.ndarray, batch_size: int, rng: np.random.Generator, drop_last: bool = False
) -> list[np.ndarray]:
    """Length-bucketed batches with jitter for fast, low-padding training."""
    noisy = lengths.astype(np.float64) + rng.normal(0.0, 24.0, size=len(lengths))
    order = np.argsort(noisy, kind="stable")
    chunks = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if drop_last and chunks and len(chunks[-1]) < batch_size:
        chunks.pop()
    perm = rng.permutation(len(chunks))
    return [chunks[i] for i in perm]


def save_checkpoint(model: nn.Module, out_dir: str | Path, meta: dict):
    """Save model weights in fp16 safetensors alongside ``meta.json``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model
    state = {
        k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
        for k, v in raw.state_dict().items()
    }
    save_file(state, str(out / "model.safetensors"))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


def load_checkpoint(model: nn.Module, ckpt_dir: str | Path, device: torch.device):
    """Load safetensors checkpoint into ``model`` (casts fp16 back to model's parameter dtype)."""
    state = load_file(os.path.join(str(ckpt_dir), "model.safetensors"), device="cpu")
    raw = model.module if hasattr(model, "module") else model
    target_dtype = next(raw.parameters()).dtype
    casted = {
        k: v.to(dtype=target_dtype) if v.is_floating_point() else v for k, v in state.items()
    }
    raw.load_state_dict(casted, strict=True)
    raw.to(device)


@torch.inference_mode()
def predict_logits(
    model: nn.Module,
    tok,
    texts,
    batch_size: int = 32,
    max_len: int = 512,
    device: torch.device | None = None,
    amp_dtype: torch.dtype = torch.float16,
) -> np.ndarray:
    """Predict ``(len(texts), num_classes)`` float32 logits with length-sorted batching."""
    raw = model.module if hasattr(model, "module") else model
    raw.eval()
    if device is None:
        device = next(raw.parameters()).device
    ids = tokenize_texts(tok, texts, max_len)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    order = np.argsort([len(x) for x in ids], kind="stable")
    n = len(ids)
    num_classes = raw.head.out_features
    logits = np.empty((n, num_classes), dtype=np.float32)
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        inp, att = collate_batch([ids[i] for i in idx], pad_id)
        inp, att = inp.to(device, non_blocking=True), att.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            out = raw(inp, att)
        logits[idx] = out.float().cpu().numpy()
    return logits
