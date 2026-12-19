"""Token-trajectory feature extractor for DivEye, Binoculars, and Fast-DetectGPT curvature.

Self-contained (stdlib + numpy + torch + transformers only) so both
``kaggle_traj_extract.py`` and future submission notebooks can embed it verbatim.

Runs one chunked forward pass per passage on an ``(observer, performer)`` pair sharing
a tokenizer (e.g., Base on ``cuda:0`` + Instruct on ``cuda:1``) and extracts exact
per-token surprisal moments, entropy, Fast-DetectGPT z-curvature, log-rank, top-k hit
rates, Binoculars cross-perplexity ratios, and cross-family ratios.
"""

import gc
import math

import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

DIV_STATS = (
    "mean",
    "std",
    "skew",
    "kurtosis",
    "q10",
    "q25",
    "q50",
    "q75",
    "q90",
    "iqr",
    "clip10_mean",
    "diff1_mean",
    "diff1_std",
    "diff1_abs_mean",
    "diff1_skew",
    "diff2_std",
    "diff2_abs_mean",
    "first32_mean",
    "last32_mean",
    "slope_first_last",
)


def _safe_skew(arr: np.ndarray) -> float:
    if len(arr) < 3:
        return 0.0
    mu = float(arr.mean())
    d = arr - mu
    var = float((d * d).mean())
    if var < 1e-12:
        return 0.0
    return float((d**3).mean() / (var**1.5))


def _safe_kurtosis(arr: np.ndarray) -> float:
    if len(arr) < 4:
        return 0.0
    mu = float(arr.mean())
    d = arr - mu
    var = float((d * d).mean())
    if var < 1e-12:
        return 0.0
    return float((d**4).mean() / (var * var) - 3.0)


def _surprisal_moments(nll: np.ndarray, prefix: str) -> dict[str, float]:
    """DivEye-style surprisal distribution and local-difference moments for one sequence."""
    n = len(nll)
    if n == 0:
        return {f"{prefix}__{k}": 0.0 for k in DIV_STATS}
    q10, q25, q50, q75, q90 = np.quantile(nll, [0.10, 0.25, 0.50, 0.75, 0.90])
    d1 = np.diff(nll) if n >= 2 else np.zeros(0, dtype=np.float64)
    d2 = np.diff(d1) if len(d1) >= 2 else np.zeros(0, dtype=np.float64)
    k_win = min(32, n)
    first32 = float(nll[:k_win].mean())
    last32 = float(nll[-k_win:].mean())
    return {
        f"{prefix}__mean": float(nll.mean()),
        f"{prefix}__std": float(nll.std()),
        f"{prefix}__skew": _safe_skew(nll),
        f"{prefix}__kurtosis": _safe_kurtosis(nll),
        f"{prefix}__q10": float(q10),
        f"{prefix}__q25": float(q25),
        f"{prefix}__q50": float(q50),
        f"{prefix}__q75": float(q75),
        f"{prefix}__q90": float(q90),
        f"{prefix}__iqr": float(q75 - q25),
        f"{prefix}__clip10_mean": float(np.clip(nll, 0.0, 10.0).mean()),
        f"{prefix}__diff1_mean": float(d1.mean()) if len(d1) else 0.0,
        f"{prefix}__diff1_std": float(d1.std()) if len(d1) else 0.0,
        f"{prefix}__diff1_abs_mean": float(np.abs(d1).mean()) if len(d1) else 0.0,
        f"{prefix}__diff1_skew": _safe_skew(d1),
        f"{prefix}__diff2_std": float(d2.std()) if len(d2) else 0.0,
        f"{prefix}__diff2_abs_mean": float(np.abs(d2).mean()) if len(d2) else 0.0,
        f"{prefix}__first32_mean": first32,
        f"{prefix}__last32_mean": last32,
        f"{prefix}__slope_first_last": last32 - first32,
    }


def load_traj_tokenizer(base_dir: str):
    tok = AutoTokenizer.from_pretrained(base_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def load_traj_lm(base_dir: str, dtype, device):
    cfg = AutoConfig.from_pretrained(base_dir)
    cfg.use_cache = False
    lm = AutoModelForCausalLM.from_pretrained(base_dir, config=cfg, dtype=dtype)
    lm = lm.to(dtype=dtype)
    lm.requires_grad_(False)
    lm.eval()
    return lm.to(device)


def tokenize_traj_texts(tok, texts, max_len: int) -> list[list[int]]:
    bos = [] if tok.bos_token_id is None else [tok.bos_token_id]
    enc = tok(
        list(texts),
        add_special_tokens=False,
        truncation=True,
        max_length=max_len - 1 - len(bos),
    )
    eos = [] if tok.eos_token_id is None else [tok.eos_token_id]
    return [bos + x + eos for x in enc["input_ids"]]


def _token_stats_from_logits(logits_c: torch.Tensor, target_c: torch.Tensor):
    """Exact fp32 per-token nll, ent, fdg_z, logrank, top1, top5, and log_p + probs."""
    log_p = torch.log_softmax(logits_c.float(), dim=-1)
    probs = torch.exp(log_p)
    tgt_lp = log_p.gather(-1, target_c.unsqueeze(-1)).squeeze(-1)
    nll = -tgt_lp
    ent = -(probs * log_p).sum(dim=-1)
    e_lp2 = (probs * (log_p * log_p)).sum(dim=-1)
    var = torch.clamp(e_lp2 - ent * ent, min=1e-8)
    fdg_z = (tgt_lp + ent) / torch.sqrt(var)

    tgt_logit = logits_c.gather(-1, target_c.unsqueeze(-1))
    ranks = (logits_c > tgt_logit).sum(dim=-1)
    logrank = torch.log1p(ranks.float())
    top1 = (ranks == 0).float()
    top5 = (ranks < 5).float()
    return nll, ent, fdg_z, logrank, top1, top5, log_p, probs


@torch.no_grad()
def extract_pair_features(
    obs_dir: str,
    perf_dir: str,
    texts,
    *,
    tag: str,
    obs_device,
    perf_device,
    dtype,
    bs: int = 8,
    max_len: int = 384,
    chunk_size: int = 64,
    log_every: int = 50,
) -> pd.DataFrame:
    """Run single forward pass per passage on (observer, performer) and return DataFrame."""
    tok = load_traj_tokenizer(obs_dir)
    ids = tokenize_traj_texts(tok, texts, max_len)
    n_texts = len(ids)

    obs_lm = load_traj_lm(obs_dir, dtype=dtype, device=obs_device)
    perf_lm = load_traj_lm(perf_dir, dtype=dtype, device=perf_device)
    obs_dev = torch.device(obs_device)
    perf_dev = torch.device(perf_device)

    rows_out: list[dict[str, float] | None] = [None] * n_texts
    order = np.argsort([len(x) for x in ids], kind="stable")
    n_batches = math.ceil(n_texts / bs)

    for bi, s in enumerate(range(0, n_texts, bs), start=1):
        sb = order[s : s + bs]
        enc = tok.pad({"input_ids": [ids[i] for i in sb]}, return_tensors="pt")
        in_ids_cpu = enc["input_ids"]
        mask_cpu = enc["attention_mask"]
        B, T = in_ids_cpu.shape
        if T <= 1:
            for r_i, idx in enumerate(sb):
                rec = _surprisal_moments(np.zeros(0, dtype=np.float64), f"{tag}__obs")
                rec.update(_surprisal_moments(np.zeros(0, dtype=np.float64), f"{tag}__perf"))
                for name in (
                    "n_tok",
                    "obs_ent",
                    "perf_ent",
                    "obs_fdg_z",
                    "perf_fdg_z",
                    "obs_logrank",
                    "perf_logrank",
                    "obs_top1",
                    "perf_top1",
                    "obs_top5",
                    "perf_top5",
                    "x_ppl",
                    "bino_ratio",
                    "bino_clip_ratio",
                    "obs_lrr",
                    "perf_lrr",
                ):
                    rec[f"{tag}__{name}"] = 0.0
                rows_out[int(idx)] = rec
            continue

        obs_in = in_ids_cpu.to(obs_dev)
        obs_m = mask_cpu.to(obs_dev)
        perf_in = in_ids_cpu.to(perf_dev)
        perf_m = mask_cpu.to(perf_dev)

        with torch.autocast(device_type=obs_dev.type, dtype=dtype, enabled=obs_dev.type == "cuda"):
            obs_h = obs_lm.model(input_ids=obs_in, attention_mask=obs_m, use_cache=False)
            obs_h = obs_h.last_hidden_state[:, :-1, :]
        with torch.autocast(
            device_type=perf_dev.type, dtype=dtype, enabled=perf_dev.type == "cuda"
        ):
            perf_h = perf_lm.model(input_ids=perf_in, attention_mask=perf_m, use_cache=False)
            perf_h = perf_h.last_hidden_state[:, :-1, :]

        tgt_obs = obs_in[:, 1:]
        tgt_perf = perf_in[:, 1:]
        valid_len = int(T - 1)

        obs_nll_all = torch.zeros((B, valid_len), dtype=torch.float32)
        perf_nll_all = torch.zeros((B, valid_len), dtype=torch.float32)
        x_ce_all = torch.zeros((B, valid_len), dtype=torch.float32)
        obs_ent_sum = torch.zeros(B, dtype=torch.float32)
        perf_ent_sum = torch.zeros(B, dtype=torch.float32)
        obs_fdg_sum = torch.zeros(B, dtype=torch.float32)
        perf_fdg_sum = torch.zeros(B, dtype=torch.float32)
        obs_lr_sum = torch.zeros(B, dtype=torch.float32)
        perf_lr_sum = torch.zeros(B, dtype=torch.float32)
        obs_t1_sum = torch.zeros(B, dtype=torch.float32)
        perf_t1_sum = torch.zeros(B, dtype=torch.float32)
        obs_t5_sum = torch.zeros(B, dtype=torch.float32)
        perf_t5_sum = torch.zeros(B, dtype=torch.float32)

        for cs in range(0, valid_len, chunk_size):
            ce = min(cs + chunk_size, valid_len)
            m_cpu = mask_cpu[:, 1 + cs : 1 + ce].float()
            with torch.autocast(
                device_type=obs_dev.type, dtype=dtype, enabled=obs_dev.type == "cuda"
            ):
                obs_lc = obs_lm.lm_head(obs_h[:, cs:ce, :])
            o_nll, o_ent, o_fdg, o_lr, o_t1, o_t5, _, o_prob = _token_stats_from_logits(
                obs_lc, tgt_obs[:, cs:ce]
            )
            with torch.autocast(
                device_type=perf_dev.type, dtype=dtype, enabled=perf_dev.type == "cuda"
            ):
                perf_lc = perf_lm.lm_head(perf_h[:, cs:ce, :])
            p_nll, p_ent, p_fdg, p_lr, p_t1, p_t5, p_lp, _ = _token_stats_from_logits(
                perf_lc, tgt_perf[:, cs:ce]
            )
            if o_prob.shape[-1] != p_lp.shape[-1]:
                v_min = min(o_prob.shape[-1], p_lp.shape[-1])
                o_prob = o_prob[..., :v_min]
                p_lp = p_lp[..., :v_min]
            x_ce = -(o_prob.to(perf_dev) * p_lp).sum(dim=-1).cpu()

            obs_nll_all[:, cs:ce] = o_nll.cpu()
            perf_nll_all[:, cs:ce] = p_nll.cpu()
            x_ce_all[:, cs:ce] = x_ce

            obs_ent_sum += (o_ent.cpu() * m_cpu).sum(dim=1)
            perf_ent_sum += (p_ent.cpu() * m_cpu).sum(dim=1)
            obs_fdg_sum += (o_fdg.cpu() * m_cpu).sum(dim=1)
            perf_fdg_sum += (p_fdg.cpu() * m_cpu).sum(dim=1)
            obs_lr_sum += (o_lr.cpu() * m_cpu).sum(dim=1)
            perf_lr_sum += (p_lr.cpu() * m_cpu).sum(dim=1)
            obs_t1_sum += (o_t1.cpu() * m_cpu).sum(dim=1)
            perf_t1_sum += (p_t1.cpu() * m_cpu).sum(dim=1)
            obs_t5_sum += (o_t5.cpu() * m_cpu).sum(dim=1)
            perf_t5_sum += (p_t5.cpu() * m_cpu).sum(dim=1)

        mask_valid = mask_cpu[:, 1:].bool().numpy()
        obs_np = obs_nll_all.numpy()
        perf_np = perf_nll_all.numpy()
        xce_np = x_ce_all.numpy()

        for r_i, idx in enumerate(sb):
            vm = mask_valid[r_i]
            o_seq = obs_np[r_i, vm].astype(np.float64)
            p_seq = perf_np[r_i, vm].astype(np.float64)
            x_seq = xce_np[r_i, vm].astype(np.float64)
            cnt = max(1, len(o_seq))

            rec = _surprisal_moments(o_seq, f"{tag}__obs")
            rec.update(_surprisal_moments(p_seq, f"{tag}__perf"))

            o_lr_m = float(obs_lr_sum[r_i].item() / cnt)
            p_lr_m = float(perf_lr_sum[r_i].item() / cnt)
            x_ppl = float(x_seq.mean()) if len(x_seq) else 0.0
            x_clip = float(np.clip(x_seq, 0.0, 10.0).mean()) if len(x_seq) else 0.0

            rec[f"{tag}__n_tok"] = float(cnt)
            rec[f"{tag}__obs_ent"] = float(obs_ent_sum[r_i].item() / cnt)
            rec[f"{tag}__perf_ent"] = float(perf_ent_sum[r_i].item() / cnt)
            rec[f"{tag}__obs_fdg_z"] = float(obs_fdg_sum[r_i].item() / cnt)
            rec[f"{tag}__perf_fdg_z"] = float(perf_fdg_sum[r_i].item() / cnt)
            rec[f"{tag}__obs_logrank"] = o_lr_m
            rec[f"{tag}__perf_logrank"] = p_lr_m
            rec[f"{tag}__obs_top1"] = float(obs_t1_sum[r_i].item() / cnt)
            rec[f"{tag}__perf_top1"] = float(perf_t1_sum[r_i].item() / cnt)
            rec[f"{tag}__obs_top5"] = float(obs_t5_sum[r_i].item() / cnt)
            rec[f"{tag}__perf_top5"] = float(perf_t5_sum[r_i].item() / cnt)
            rec[f"{tag}__x_ppl"] = x_ppl
            rec[f"{tag}__bino_ratio"] = rec[f"{tag}__perf__mean"] / max(x_ppl, 1e-6)
            rec[f"{tag}__bino_clip_ratio"] = rec[f"{tag}__perf__clip10_mean"] / max(x_clip, 1e-6)
            rec[f"{tag}__obs_lrr"] = rec[f"{tag}__obs__mean"] / max(o_lr_m, 1e-6)
            rec[f"{tag}__perf_lrr"] = rec[f"{tag}__perf__mean"] / max(p_lr_m, 1e-6)
            rows_out[int(idx)] = rec

        if log_every and (bi % log_every == 0 or bi == n_batches):
            print(f"[traj:{tag}] batch {bi}/{n_batches}", flush=True)

    del obs_lm, perf_lm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return pd.DataFrame(rows_out).astype(np.float32)


def add_cross_family_traj_ratios(df: pd.DataFrame, tags: tuple[str, str] = ("llama", "qwen")):
    """Append cross-family ratios between two extracted trajectory tag blocks."""
    a, b = tags
    out = df.copy()
    out["cross_obs_nll_ratio"] = out[f"{a}__obs__mean"] / np.maximum(out[f"{b}__obs__mean"], 1e-6)
    out["cross_perf_nll_ratio"] = out[f"{a}__perf__mean"] / np.maximum(
        out[f"{b}__perf__mean"], 1e-6
    )
    out["cross_obs_clip_ratio"] = out[f"{a}__obs__clip10_mean"] / np.maximum(
        out[f"{b}__obs__clip10_mean"], 1e-6
    )
    out["cross_perf_clip_ratio"] = out[f"{a}__perf__clip10_mean"] / np.maximum(
        out[f"{b}__perf__clip10_mean"], 1e-6
    )
    out["cross_bino_diff"] = out[f"{a}__bino_ratio"] - out[f"{b}__bino_ratio"]
    out["cross_ntok_ratio"] = out[f"{a}__n_tok"] / np.maximum(out[f"{b}__n_tok"], 1e-6)
    return out
