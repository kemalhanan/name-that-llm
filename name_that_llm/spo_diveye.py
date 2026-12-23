"""Paired same-prompt SPO (ImBD, arXiv:2412.10432) + DivEye (arXiv:2509.18880) extractor.

Self-contained (stdlib + numpy + torch + transformers only, no ``peft``) so
``kaggle_spo_diveye.py`` and future submission notebooks can embed it verbatim.

Shares ONE frozen causal LM trunk (e.g., ``Qwen3-1.7B-Base``) in VRAM between the
reference policy ``p_ref`` (LoRA disabled) and the SPO-aligned style policy ``p_theta``
(LoRA enabled) via ``set_lora_enabled``. Computes per-axis:
  * ``spo_llr_mean``, ``spo_llr_clipped``
  * Closed-form Fast-DetectGPT ``Style-CPC`` curvature z-score under ``p_ref``
  * ``DivEye`` higher-order surprisal & token-LLR trajectory moments (14 cols each)
"""

import contextlib
import math

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

SPO_AXES = (
    "claude_vs_glm",
    "kimi_vs_confusers",
    "gem37_vs_gem38",
    "gpt_luna_vs_sol",
    "gpt_sol_vs_terra",
)

DIVEYE_STAT_NAMES = (
    "mean",
    "std",
    "skew",
    "kurt",
    "q10",
    "q50",
    "q90",
    "d1_mean",
    "d1_std",
    "d1_abs",
    "d2_std",
    "d2_abs",
    "head_tail_delta",
    "tok_len",
)


class LoRALinear(nn.Module):
    """Frozen linear base plus toggleable rank-r LoRA update ``B @ A * alpha / r``."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.scale = float(alpha) / float(r)
        self.enabled = True
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def reset_lora(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        out = self.base(x)
        if not self.enabled:
            return out
        a, b = self.lora_A.to(x.dtype), self.lora_B.to(x.dtype)
        delta = nn.functional.linear(nn.functional.linear(self.drop(x), a) * self.scale, b)
        return out + delta


def add_lora(model: nn.Module, r: int, alpha: float, dropout: float) -> int:
    targets = [
        (parent, name)
        for parent in model.modules()
        for name, child in parent.named_children()
        if isinstance(child, nn.Linear) and name in LORA_TARGETS
    ]
    for parent, name in targets:
        setattr(parent, name, LoRALinear(getattr(parent, name), r, alpha, dropout))
    return len(targets)


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = bool(enabled)


def reset_lora_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.reset_lora()


def lora_trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if "lora_" in k}


def load_lora_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    missing = model.load_state_dict(state, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys


def load_spo_tokenizer(base_dir: str):
    tok = AutoTokenizer.from_pretrained(base_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def load_spo_lm(base_dir: str, dtype, device, ckpt: bool = False):
    cfg = AutoConfig.from_pretrained(base_dir)
    cfg.use_cache = False
    lm = AutoModelForCausalLM.from_pretrained(base_dir, config=cfg, dtype=dtype)
    lm = lm.to(dtype=dtype)
    lm.requires_grad_(False)
    if ckpt:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lm.enable_input_require_grads()
    return lm.to(device)


def tokenize_texts(tok, texts, max_len: int) -> list[list[int]]:
    bos = [] if tok.bos_token_id is None else [tok.bos_token_id]
    ids = tok(
        list(texts),
        add_special_tokens=False,
        truncation=True,
        max_length=max_len - 1 - len(bos),
    )
    return [bos + x + [tok.eos_token_id] for x in ids["input_ids"]]


def collate_ids(tok, ids, idx, device):
    enc = tok.pad({"input_ids": [ids[i] for i in idx]}, return_tensors="pt")
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def _trajectory_moments(vals: np.ndarray) -> np.ndarray:
    """Compute 14 DivEye higher-order trajectory stats on a 1D per-token sequence."""
    n = len(vals)
    if n == 0:
        return np.zeros(14, dtype=np.float32)
    x = np.asarray(vals, dtype=np.float64)
    mu = float(x.mean())
    std = float(x.std())
    if std > 1e-8 and n >= 3:
        z = (x - mu) / std
        skew = float(np.mean(z**3))
        kurt = float(np.mean(z**4))
    else:
        skew, kurt = 0.0, 0.0
    q10, q50, q90 = [float(v) for v in np.quantile(x, (0.10, 0.50, 0.90))]
    if n >= 2:
        d1 = np.diff(x)
        d1_mean = float(d1.mean())
        d1_std = float(d1.std())
        d1_abs = float(np.abs(d1).mean())
    else:
        d1_mean = d1_std = d1_abs = 0.0
    if n >= 3:
        d2 = np.diff(x, n=2)
        d2_std = float(d2.std())
        d2_abs = float(np.abs(d2).mean())
    else:
        d2_std = d2_abs = 0.0
    half = max(1, n // 3)
    head_tail = float(x[:half].mean() - x[-half:].mean())
    out = np.array(
        [
            mu,
            std,
            np.clip(skew, -20.0, 20.0),
            np.clip(kurt, 0.0, 100.0),
            q10,
            q50,
            q90,
            d1_mean,
            d1_std,
            d1_abs,
            d2_std,
            d2_abs,
            head_tail,
            float(n),
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def build_spo_pairs(
    models: np.ndarray, prompt_ids: np.ndarray, seed: int = 0
) -> dict[str, list[tuple[int, int]]]:
    """Construct matched same-prompt (win_idx, lose_idx) pairs for all 5 surgical axes."""
    rng = np.random.default_rng(seed)
    by_prompt: dict[str, dict[str, list[int]]] = {}
    for idx, (m, p) in enumerate(zip(models, prompt_ids)):
        by_prompt.setdefault(str(p), {}).setdefault(str(m), []).append(int(idx))

    pairs: dict[str, list[tuple[int, int]]] = {ax: [] for ax in SPO_AXES}
    kimi_confusers = (
        "gpt-5.5",
        "claude-fable-5",
        "glm-5.3",
        "gpt-5.6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
    )
    claude_all = (
        "claude-fable-5",
        "claude-opus-4-6",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
    )
    glm_all = ("glm-5.3", "glm-5.3-flash")

    for p_map in by_prompt.values():
        # 1. claude_vs_glm (claude-fable-5 upweighted 2x)
        glms = [i for g in glm_all for i in p_map.get(g, ())]
        if glms:
            for c in claude_all:
                mult = 2 if c == "claude-fable-5" else 1
                for wi in p_map.get(c, ()):
                    for li in glms:
                        for _ in range(mult):
                            pairs["claude_vs_glm"].append((wi, li))

        # 2. kimi_vs_confusers
        kimis = p_map.get("kimi-k3", ())
        for wi in kimis:
            for conf in kimi_confusers:
                for li in p_map.get(conf, ()):
                    pairs["kimi_vs_confusers"].append((wi, li))

        # 3. gem37_vs_gem38 (+ 3.6-flash vs 3.7/3.8)
        g37 = p_map.get("gemini-3.7-flash", ())
        g38 = p_map.get("gemini-3.8-flash", ())
        g36 = p_map.get("gemini-3.6-flash", ())
        for wi in g37:
            for li in g38:
                pairs["gem37_vs_gem38"].append((wi, li))
                pairs["gem37_vs_gem38"].append((wi, li))  # 2x direct focus
            for li in g36:
                pairs["gem37_vs_gem38"].append((wi, li))

        # 4. gpt_luna_vs_sol
        for wi in p_map.get("gpt-5.6-luna", ()):
            for li in p_map.get("gpt-5.6-sol", ()):
                pairs["gpt_luna_vs_sol"].append((wi, li))

        # 5. gpt_sol_vs_terra (+ gpt-5.5)
        for wi in p_map.get("gpt-5.6-sol", ()):
            for li in p_map.get("gpt-5.6-terra", ()):
                pairs["gpt_sol_vs_terra"].append((wi, li))
            for li in p_map.get("gpt-5.5", ()):
                pairs["gpt_sol_vs_terra"].append((wi, li))

    for ax in SPO_AXES:
        arr = pairs[ax]
        if arr:
            perm = rng.permutation(len(arr))
            pairs[ax] = [arr[int(i)] for i in perm]
    return pairs


def _mean_log_prob_chunked(lm, input_ids, attention_mask, chunk_size: int = 64):
    """Per-passage length-normalized mean log-prob ``mean_t log p(x_t | x_<t)``."""
    out = lm.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = out.last_hidden_state[:, :-1, :]
    targets = input_ids[:, 1:]
    mask = attention_mask[:, 1:].float()
    B, T = targets.shape
    V = lm.lm_head.out_features
    sum_lp = torch.zeros(B, dtype=torch.float32, device=input_ids.device)
    for s in range(0, T, chunk_size):
        e = min(s + chunk_size, T)
        logits_c = lm.lm_head(hidden[:, s:e, :]).float()
        nll_c = nn.functional.cross_entropy(
            logits_c.reshape(-1, V), targets[:, s:e].reshape(-1), reduction="none"
        ).view(B, e - s)
        sum_lp = sum_lp - (nll_c * mask[:, s:e]).sum(dim=1)
    tok_cnt = mask.sum(dim=1).clamp(min=1.0)
    return sum_lp / tok_cnt


@torch.no_grad()
def precompute_ref_nll(
    lm,
    tok,
    texts: list[str],
    *,
    bs: int = 16,
    max_len: int = 384,
    chunk_size: int = 64,
    amp_dtype=torch.float16,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute reference mean log-probs and 14 DivEye surprisal stats (LoRA disabled)."""
    lm.eval()
    set_lora_enabled(lm, False)
    dev = next(lm.parameters()).device
    use_amp = dev.type == "cuda"
    ids = tokenize_texts(tok, texts, max_len)
    n = len(ids)
    ref_mean_ll = np.zeros(n, dtype=np.float32)
    ref_feats = np.zeros((n, len(DIVEYE_STAT_NAMES)), dtype=np.float32)
    order = np.argsort([len(x) for x in ids], kind="stable")

    for s0 in range(0, n, bs):
        idx = order[s0 : s0 + bs]
        input_ids, mask = collate_ids(tok, ids, idx, dev)
        with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            out = lm.model(input_ids=input_ids, attention_mask=mask, use_cache=False)
        hidden = out.last_hidden_state[:, :-1, :]
        targets = input_ids[:, 1:]
        m_shift = mask[:, 1:]
        B, T = targets.shape
        V = lm.lm_head.out_features
        surp = np.zeros((B, T), dtype=np.float32)
        for s in range(0, T, chunk_size):
            e = min(s + chunk_size, T)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                logits_c = lm.lm_head(hidden[:, s:e, :]).float()
            nll_c = nn.functional.cross_entropy(
                logits_c.reshape(-1, V), targets[:, s:e].reshape(-1), reduction="none"
            ).view(B, e - s)
            surp[:, s:e] = nll_c.cpu().numpy()
        m_np = m_shift.cpu().numpy().astype(bool)
        for bi, orig_i in enumerate(idx):
            seq = surp[bi, m_np[bi]]
            ref_mean_ll[orig_i] = float(-seq.mean()) if len(seq) else 0.0
            ref_feats[orig_i] = _trajectory_moments(seq)
    return ref_mean_ll, ref_feats


def train_spo_adapter(
    lm,
    tok,
    texts: list[str],
    ref_mean_ll: np.ndarray,
    pairs: list[tuple[int, int]],
    *,
    beta: float = 5.0,
    epochs: int = 3,
    lr: float = 1e-4,
    global_bs: int = 8,
    micro_bs: int = 1,
    max_len: int = 384,
    chunk_size: int = 64,
    amp_dtype=torch.float16,
    seed: int = 0,
) -> dict:
    """Train LoRA adapter with exact ImBD SPO loss (arXiv:2412.10432)."""
    dev = next(lm.parameters()).device
    use_amp = dev.type == "cuda"
    use_scaler = use_amp and amp_dtype == torch.float16
    set_lora_enabled(lm, True)
    reset_lora_weights(lm)
    lm.train()

    ids = tokenize_texts(tok, texts, max_len)
    lora_params = [p for n, p in lm.named_parameters() if p.requires_grad and "lora_" in n]
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    total_steps = max(1, epochs * math.ceil(len(pairs) / max(1, global_bs)))
    warm = max(1, int(0.10 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warm
            if s < warm
            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
        ),
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0**12, enabled=use_scaler)

    step, skipped, loss_acc, margin_acc, n_acc = 0, 0, 0.0, 0.0, 0
    for _ in range(epochs):
        perm = rng.permutation(len(pairs))
        for start in range(0, len(perm), global_bs):
            gb = [pairs[int(j)] for j in perm[start : start + global_bs]]
            if not gb:
                continue
            opt.zero_grad(set_to_none=True)
            finite = True
            step_loss = 0.0
            step_margin = 0.0
            for sb_s in range(0, len(gb), micro_bs):
                sb = gb[sb_s : sb_s + micro_bs]
                w_idx = [p[0] for p in sb]
                l_idx = [p[1] for p in sb]
                w_ids, w_mask = collate_ids(tok, ids, w_idx, dev)
                l_ids, l_mask = collate_ids(tok, ids, l_idx, dev)
                rw = torch.tensor(ref_mean_ll[w_idx], dtype=torch.float32, device=dev)
                rl = torch.tensor(ref_mean_ll[l_idx], dtype=torch.float32, device=dev)
                amp_ctx = (
                    torch.autocast(device_type=dev.type, dtype=amp_dtype)
                    if use_amp
                    else contextlib.nullcontext()
                )
                with amp_ctx:
                    lp_w = _mean_log_prob_chunked(lm, w_ids, w_mask, chunk_size)
                    lp_l = _mean_log_prob_chunked(lm, l_ids, l_mask, chunk_size)
                    margin = (lp_w - rw) - (lp_l - rl)
                    loss = -nn.functional.logsigmoid(float(beta) * margin).mean()
                loss_s = loss * (len(sb) / len(gb))
                if not torch.isfinite(loss_s):
                    finite = False
                else:
                    scaler.scale(loss_s).backward()
                    step_loss += float(loss_s.detach().item())
                    step_margin += float(margin.detach().mean().item()) * (len(sb) / len(gb))

            if not finite:
                opt.zero_grad(set_to_none=True)
                skipped += 1
            else:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                old_sc = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if not scaler.is_enabled() or scaler.get_scale() >= old_sc:
                    sched.step()
                loss_acc += step_loss
                margin_acc += step_margin
                n_acc += 1
            step += 1

    return {
        "steps": int(step),
        "skipped": int(skipped),
        "mean_loss": round(loss_acc / max(1, n_acc), 4),
        "mean_margin": round(margin_acc / max(1, n_acc), 4),
    }


def axis_feature_names(axis_name: str) -> list[str]:
    base = [
        f"{axis_name}__spo_llr_mean",
        f"{axis_name}__spo_llr_clipped",
        f"{axis_name}__style_cpc",
    ]
    surp = [f"{axis_name}__surp_{s}" for s in DIVEYE_STAT_NAMES]
    llr = [f"{axis_name}__llr_{s}" for s in DIVEYE_STAT_NAMES]
    return base + surp + llr


@torch.no_grad()
def extract_spo_axis_features(
    lm,
    tok,
    texts: list[str],
    *,
    bs: int = 8,
    max_len: int = 384,
    chunk_size: int = 64,
    clip_val: float = 5.0,
    amp_dtype=torch.float16,
) -> np.ndarray:
    """Extract 31 SPO/Style-CPC/DivEye features per text (1 ref pass + 1 SPO pass)."""
    lm.eval()
    dev = next(lm.parameters()).device
    use_amp = dev.type == "cuda"
    ids = tokenize_texts(tok, texts, max_len)
    n = len(ids)
    feats = np.zeros((n, 3 + 2 * len(DIVEYE_STAT_NAMES)), dtype=np.float32)
    order = np.argsort([len(x) for x in ids], kind="stable")

    for s0 in range(0, n, bs):
        idx = order[s0 : s0 + bs]
        input_ids, mask = collate_ids(tok, ids, idx, dev)
        amp_ctx = (
            torch.autocast(device_type=dev.type, dtype=amp_dtype)
            if use_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            set_lora_enabled(lm, False)
            ref_h = lm.model(
                input_ids=input_ids, attention_mask=mask, use_cache=False
            ).last_hidden_state[:, :-1, :]
            set_lora_enabled(lm, True)
            spo_h = lm.model(
                input_ids=input_ids, attention_mask=mask, use_cache=False
            ).last_hidden_state[:, :-1, :]

        targets = input_ids[:, 1:]
        m_shift = mask[:, 1:]
        B, T = targets.shape

        surp_spo = np.zeros((B, T), dtype=np.float32)
        llr_tok = np.zeros((B, T), dtype=np.float32)
        cpc_num = np.zeros(B, dtype=np.float64)
        cpc_den = np.zeros(B, dtype=np.float64)

        for s in range(0, T, chunk_size):
            e = min(s + chunk_size, T)
            with amp_ctx:
                ref_logp = torch.log_softmax(lm.lm_head(ref_h[:, s:e, :]).float(), dim=-1)
                spo_logp = torch.log_softmax(lm.lm_head(spo_h[:, s:e, :]).float(), dim=-1)
            ref_p = ref_logp.exp()
            mu_t = (ref_p * spo_logp).sum(dim=-1)
            var_t = (ref_p * (spo_logp - mu_t.unsqueeze(-1)) ** 2).sum(dim=-1).clamp(min=0.0)

            tc = targets[:, s:e].unsqueeze(-1)
            tok_ref_lp = ref_logp.gather(-1, tc).squeeze(-1)
            tok_spo_lp = spo_logp.gather(-1, tc).squeeze(-1)
            mc = m_shift[:, s:e].float()

            surp_spo[:, s:e] = (-tok_spo_lp).cpu().numpy()
            llr_tok[:, s:e] = (tok_spo_lp - tok_ref_lp).cpu().numpy()
            cpc_num += ((tok_spo_lp - mu_t) * mc).sum(dim=1).cpu().numpy()
            cpc_den += (var_t * mc).sum(dim=1).cpu().numpy()

        m_np = m_shift.cpu().numpy().astype(bool)
        for bi, orig_i in enumerate(idx):
            mb = m_np[bi]
            s_seq = surp_spo[bi, mb]
            l_seq = llr_tok[bi, mb]
            llr_m = float(l_seq.mean()) if len(l_seq) else 0.0
            llr_c = float(np.clip(l_seq, -clip_val, clip_val).mean()) if len(l_seq) else 0.0
            cpc = float(cpc_num[bi] / math.sqrt(max(cpc_den[bi], 1e-8)))
            feats[orig_i, 0] = llr_m
            feats[orig_i, 1] = llr_c
            feats[orig_i, 2] = float(np.clip(cpc, -50.0, 50.0))
            feats[orig_i, 3 : 3 + len(DIVEYE_STAT_NAMES)] = _trajectory_moments(s_seq)
            feats[orig_i, 3 + len(DIVEYE_STAT_NAMES) :] = _trajectory_moments(l_seq)

    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
