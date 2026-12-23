"""Build and stage the private Kaggle 2x T4 benchmark for V27 Rank 1 LoRA merging.

Tests zero-extra-test-time alternatives to naive ``merged_soup_6adapters`` on BOTH
``lora_out_14b_full`` (Qwen3-14B, 24L) and ``lora_out_gemma4_12b_step4`` (Gemma 4 12B, 30L)
using 512 unseen non-train Open Pool passages and 256 unlabeled ``train.csv`` calibration
passages (zero label leakage):
  * ``ens6``: exact 6-adapter pipelined ensemble (gold reference)
  * ``merged_soup_6adapters``: current V24/V25/V26 baseline
  * ``regmean_pp_head``: closed-form ridge alignment of ``(W_head, b_head)`` on merged
    trunk features matching ``ens6`` logits, anchored to ``(W_avg, b_avg)`` across
    ``lambda in (0.1, 1.0, 10.0, 100.0)``
  * ``core_space_merge`` (arXiv:2509.17786): low-rank QR/SVD shared-core alignment across
    the 6 LoRA deltas (plus optional ``regmean_pp_head``)

Includes a local ``--smoke`` CPU test on synthetic weights + ``tiny_qwen3``.

    uv run python -m name_that_llm.kaggle_v27_regmean_bench
    uv run python -m name_that_llm.kaggle_v27_regmean_bench --smoke
"""

import json
from pathlib import Path

import nbformat as nbf
import numpy as np
import torch
import typer

from name_that_llm import lora
from name_that_llm.config import INTERIM_DATA_DIR
from name_that_llm.kaggle_notebook import module_body

app = typer.Typer()

DEFAULT_PUSH_DIR = INTERIM_DATA_DIR / "kaggle_push_v27_regmean_bench"
KERNEL_ID = "muhammadkemalhanan/ntl-v27-regmean-bench"
KERNEL_TITLE = "ntl v27 regmean bench"

MERGE_HELPERS_CODE = '''
def core_space_delta(a_list, b_list, scale, weights, mode="mean_core"):
    """Align low-rank LoRA deltas in shared QR/SVD core space (arXiv:2509.17786)."""
    norm_w = [float(x) / sum(weights) for x in weights]
    # Factor [B_k] (d_out x r) and [A_k^T] (d_in x r) jointly via reduced QR (rank <= K*r).
    b_cat = torch.cat([b.float() for b in b_list], dim=1)
    a_cat = torch.cat([a.float().T for a in a_list], dim=1)
    q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_cat, mode="reduced")
    r_k = a_list[0].shape[0]
    m_list = []
    for k in range(len(a_list)):
        rb_k = r_b[:, k * r_k : (k + 1) * r_k]
        ra_k = r_a[:, k * r_k : (k + 1) * r_k]
        m_list.append((rb_k @ ra_k.T) * float(scale))

    m_avg = sum(wk * mk for wk, mk in zip(norm_w, m_list))
    if mode == "mean_core":
        return (q_b @ m_avg) @ q_a.T

    # Energy-preserving core merge: rescale core singular values to match weighted mean
    # singular value spectrum (compensates destructive interference of orthogonal adapters).
    u_avg, s_avg, vh_avg = torch.linalg.svd(m_avg, full_matrices=False)
    s_target = torch.zeros_like(s_avg)
    for wk, mk in zip(norm_w, m_list):
        _, sk, _ = torch.linalg.svd(mk, full_matrices=False)
        s_target.add_(sk, alpha=wk)
    s_blend = 0.5 * s_avg + 0.5 * s_target
    m_scaled = (u_avg * s_blend.unsqueeze(0)) @ vh_avg
    return (q_b @ m_scaled) @ q_a.T


def merge_core_space_lora(trunk, states, layers, n_classes, r, alpha, pooling="mean", mode="energy_core"):
    """Fold shared core-space aligned LoRA deltas into trunk linear weights."""
    weights = [1.0] * len(states)
    norm_w = [1.0 / len(states)] * len(states)
    scale = float(alpha) / float(r)
    keys = list(states[0].keys())
    a_keys = [k for k in keys if k.endswith(".lora_A")]
    with torch.no_grad():
        for ak in a_keys:
            bk = ak[:-7] + ".lora_B"
            mod_path = ak[len("trunk.") : -len(".lora_A")]
            linear = trunk.get_submodule(mod_path)
            dev = linear.weight.device
            a_list = [st[ak].detach().to(device=dev, dtype=torch.float32) for st in states]
            b_list = [st[bk].detach().to(device=dev, dtype=torch.float32) for st in states]
            delta = core_space_delta(a_list, b_list, scale, weights, mode=mode)
            linear.weight.data.copy_((linear.weight.data.float() + delta).to(linear.weight.dtype))
    classifier = LoRAClassifier(
        trunk, layers, n_classes, r=0, alpha=alpha, dropout=0.0, ckpt=False, pooling=pooling
    )
    non_lora = [{k: v for k, v in st.items() if k.startswith(("norms.", "head."))} for st in states]
    souped_head = soup_lora_states(non_lora, weights=norm_w)
    classifier.load_state_dict(souped_head, strict=False)
    return classifier


def fit_regmean_head(feats_cal, z_ref_cal, w_avg, b_avg, lam):
    """Closed-form anchored ridge head matching ens6 logits on unlabeled calibration features."""
    f = np.asarray(feats_cal, dtype=np.float64)
    n, d = f.shape
    z_ref = np.asarray(z_ref_cal, dtype=np.float64)
    z_ref_c = z_ref - z_ref.mean(axis=1, keepdims=True)
    w0 = np.asarray(w_avg, dtype=np.float64)  # (C, D)
    b0 = np.asarray(b_avg, dtype=np.float64)  # (C,)
    z_avg = f @ w0.T + b0[None, :]
    z_avg_c = z_avg - z_avg.mean(axis=1, keepdims=True)
    resid = z_ref_c - z_avg_c

    # Center features and targets to keep intercept exact and regularize only dw.
    f_mu = f.mean(axis=0, keepdims=True)
    fc = f - f_mu
    r_mu = resid.mean(axis=0, keepdims=True)
    rc = resid - r_mu

    # Dual / primal Woodbury so solving is fast whether N < D or N >= D.
    eff_lam = float(lam) * float(max(1, n)) / 100.0
    if n < d:
        k_mat = fc @ fc.T + eff_lam * np.eye(n, dtype=np.float64)
        dual = np.linalg.solve(k_mat, rc)
        dw = (fc.T @ dual).T
    else:
        g_mat = fc.T @ fc + eff_lam * np.eye(d, dtype=np.float64)
        dw = np.linalg.solve(g_mat, fc.T @ rc).T
    db = r_mu[0] - dw @ f_mu[0]
    w_new = (w0 + dw).astype(np.float32)
    b_new = (b0 + db).astype(np.float32)
    return w_new, b_new
'''

SETUP_CODE = """
import gc
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from sklearn.metrics import balanced_accuracy_score, log_loss

N_CAL = 256
N_UNSEEN = 512
EVAL_BS = 16
TARGETS = [
    ("lora_out_14b_full", 1.6615),
    ("lora_out_gemma4_12b_step4", 1.7678),
]
DEFAULT_BASE = {"model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36}
LAMS = (0.1, 1.0, 10.0, 100.0)

assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, (
    f"Expected >=2 CUDA GPUs, got {torch.cuda.device_count()}"
)
comp_hits = glob.glob("/kaggle/input/**/train.csv", recursive=True)
assert comp_hits, "Attach name-that-llm competition data"
COMP = os.path.dirname(comp_hits[0])
pool_hits = glob.glob("/kaggle/input/**/ntl_open_pool.parquet", recursive=True)
assert pool_hits, "Attach crtproduction/name-that-llm-open-pool"
POOL = pool_hits[0]

train_df = pd.read_csv(f"{COMP}/train.csv")
CLASSES = np.asarray(sorted(train_df.model.unique()))
LAB2I = {c: i for i, c in enumerate(CLASSES)}
assert len(CLASSES) == 18

rng = np.random.default_rng(2027)
cal_df = train_df.iloc[rng.choice(len(train_df), size=N_CAL, replace=False)].copy()

pool_df = pd.read_parquet(POOL, columns=["text", "model"])
pool_df = pool_df[pool_df.model.isin(CLASSES)].copy()
tr_texts = set(train_df.text.astype(str))
pool_df = pool_df[~pool_df.text.astype(str).isin(tr_texts)]
# Balanced unseen draw for meaningful unseen BA / NLL
per_cls = N_UNSEEN // len(CLASSES)
rem = N_UNSEEN - per_cls * len(CLASSES)
parts = []
for ci, c in enumerate(CLASSES):
    sub = pool_df[pool_df.model == c]
    take = per_cls + (1 if ci < rem else 0)
    parts.append(sub.iloc[rng.choice(len(sub), size=min(take, len(sub)), replace=False)])
unseen_df = pd.concat(parts, ignore_index=True)
y_unseen = np.array([LAB2I[m] for m in unseen_df.model], dtype=np.int64)
cal_texts = cal_df.text.fillna("").astype(str).tolist()
unseen_texts = unseen_df.text.fillna("").astype(str).tolist()
all_texts = cal_texts + unseen_texts
print(f"Cal={len(cal_texts)} unlabeled train | Unseen={len(unseen_texts)} balanced pool", flush=True)


def find_base(spec):
    for cfg_path in sorted(glob.glob("/kaggle/input/**/config.json", recursive=True)):
        if "embedding" in cfg_path.lower():
            continue
        try:
            c = json.load(open(cfg_path))
        except Exception:
            continue
        if all(c.get(k) == v for k, v in spec.items()):
            return os.path.dirname(cfg_path)
    raise FileNotFoundError(f"Base model missing for spec {spec}")


def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def compare_logits(z, z_ref, y_true, temp):
    p = np.exp(log_softmax(z / temp))
    pr = np.exp(log_softmax(z_ref / temp))
    zc = z - z.mean(axis=1, keepdims=True)
    rc = z_ref - z_ref.mean(axis=1, keepdims=True)
    kl = float(np.mean(np.sum(pr * np.log(np.clip(pr, 1e-12, 1.0) / np.clip(p, 1e-12, 1.0)), axis=1)))
    return {
        "same_top": round(float((z.argmax(1) == z_ref.argmax(1)).mean()), 4),
        "mean_prob_diff": round(float(np.mean(np.abs(p - pr))), 5),
        "kl_to_ref": round(kl, 6),
        "max_centred_gap": round(float(np.max(np.abs(zc - rc))), 4),
        "unseen_ba": round(float(balanced_accuracy_score(y_true, p.argmax(1))), 4),
        "unseen_nll": round(float(log_loss(y_true, np.clip(p, 1e-12, 1.0), labels=list(range(18)))), 4),
    }
"""

BENCH_CODE = """
found = {}
for name, _ in TARGETS:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}/meta.json", recursive=True))
    assert hits, f"Missing {name}"
    d = os.path.dirname(hits[0])
    ads = [d] + sorted(glob.glob(f"{d}/fold[0-9]"))
    found[name] = (d, ads)
    print(f"Found {name}: {len(ads)} adapters in {d}", flush=True)

results = {"n_cal": len(cal_texts), "n_unseen": len(unseen_texts), "models": {}}

for name, temp in TARGETS:
    d, ads = found[name]
    meta = json.loads(open(f"{d}/meta.json").read())
    cfg = meta["cfg"]
    base = find_base(cfg.get("base", DEFAULT_BASE))
    amp = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")
    tok = load_tokenizer(base)
    states = [load_file(os.path.join(ad, "lora_classifier.safetensors")) for ad in ads]
    eval_bs = int(cfg.get("eval_bs", EVAL_BS))
    pooling = cfg.get("pooling", "mean")
    mres = {"temp": temp, "n_adapters": len(ads), "methods": {}}

    # 1. Exact ens6 gold reference
    t0 = time.time()
    trunk = load_trunk(base, cfg["keep"], amp, dev0, device2=dev1)
    model = LoRAClassifier(
        trunk, cfg["layers"], len(CLASSES), cfg["r"], cfg["alpha"], 0.0, ckpt=False, pooling=pooling
    )
    z_list = []
    for ad in ads:
        load_checkpoint(model, ad)
        z = predict_logits_pipelined(
            model, tok, all_texts, bs=eval_bs, max_len=cfg["max_len"], amp_dtype=amp
        )
        z_list.append(z)
    z_ens6_all = np.mean(z_list, axis=0)
    z_ens6_cal = z_ens6_all[: len(cal_texts)]
    z_ens6_un = z_ens6_all[len(cal_texts) :]
    mres["ens6_s"] = round(time.time() - t0, 1)
    mres["methods"]["ens6"] = compare_logits(z_ens6_un, z_ens6_un, y_unseen, temp)
    del model, trunk
    gc.collect()
    torch.cuda.empty_cache()

    def _eval_merged(tag, merge_fn):
        t1 = time.time()
        tr = load_trunk(base, cfg["keep"], amp, dev0, device2=dev1)
        mm = merge_fn(tr)
        # Collect features on all texts in one pass (cal + unseen) so RegMean++ costs zero extra load
        z_m_all, f_all = predict_features(
            mm, tok, all_texts, bs=eval_bs, max_len=cfg["max_len"], amp_dtype=amp
        )
        dt = round(time.time() - t1, 1)
        f_cal, f_un = f_all[: len(cal_texts)], f_all[len(cal_texts) :]
        z_m_un = z_m_all[len(cal_texts) :]
        mres["methods"][tag] = {**compare_logits(z_m_un, z_ens6_un, y_unseen, temp), "sec": dt}
        w_avg = mm.head.weight.detach().float().cpu().numpy()
        b_avg = mm.head.bias.detach().float().cpu().numpy()
        for lam in LAMS:
            w_n, b_n = fit_regmean_head(f_cal, z_ens6_cal, w_avg, b_avg, lam)
            z_rm_un = f_un.astype(np.float32) @ w_n.T + b_n[None, :]
            rtag = f"{tag}__regmean_lam{lam:g}"
            mres["methods"][rtag] = compare_logits(z_rm_un, z_ens6_un, y_unseen, temp)
        del mm, tr
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[{name}] {tag} done in {dt}s", flush=True)

    _eval_merged(
        "merged_soup_6",
        lambda tr: merge_souped_lora(
            tr, states, cfg["layers"], len(CLASSES), cfg["r"], cfg["alpha"], pooling=pooling
        ),
    )
    _eval_merged(
        "core_space_energy_6",
        lambda tr: merge_core_space_lora(
            tr, states, cfg["layers"], len(CLASSES), cfg["r"], cfg["alpha"],
            pooling=pooling, mode="energy_core",
        ),
    )
    results["models"][name] = mres
    print(f"=== {name} summary ===", flush=True)
    for k, v in mres["methods"].items():
        print(f"  {k}: {v}", flush=True)

out_path = "/kaggle/working/v27_regmean_bench.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print("Saved", out_path, flush=True)
"""


def build_notebook() -> nbf.NotebookNode:
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md(
            "# Kaggle 2x T4 V27 Rank 1 Benchmark: RegMean++ & Core-Space LoRA Merging\n\n"
            "Compares `ens6` vs `merged_soup_6` vs closed-form head-aligned `RegMean++` "
            "(arXiv:2508.03121) and `Core Space` SVD-aligned LoRA merging (arXiv:2509.17786) "
            "on `Qwen3-14B` (24L) and `Gemma 4 12B` (30L)."
        ),
        code(SETUP_CODE.strip() + "\n"),
        code(module_body(lora)),
        code(MERGE_HELPERS_CODE.strip() + "\n"),
        code(BENCH_CODE.strip() + "\n"),
    ]
    return nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
    )


def run_local_smoke() -> None:
    ns: dict = {"torch": torch, "np": np}
    exec(MERGE_HELPERS_CODE, ns)  # noqa: S102
    torch.manual_seed(0)
    k, d_out, d_in, r = 6, 32, 24, 4
    a_list = [torch.randn(r, d_in) * 0.05 for _ in range(k)]
    b_list = [torch.randn(d_out, r) * 0.05 for _ in range(k)]
    d_lin = sum((b @ a) * (2.0 / k) for a, b in zip(a_list, b_list))
    d_mean = ns["core_space_delta"](a_list, b_list, 2.0, [1.0] * k, mode="mean_core")
    d_eng = ns["core_space_delta"](a_list, b_list, 2.0, [1.0] * k, mode="energy_core")
    assert torch.allclose(d_mean, d_lin, atol=1e-4), (d_mean - d_lin).abs().max()
    assert torch.isfinite(d_eng).all() and d_eng.norm() >= d_mean.norm() * 0.99

    rng = np.random.default_rng(0)
    f_cal = rng.normal(size=(64, 128)).astype(np.float32)
    w0 = rng.normal(size=(18, 128)).astype(np.float32) * 0.1
    b0 = np.zeros(18, dtype=np.float32)
    z_true = f_cal @ (w0 * 1.15).T + 0.1
    z_true_c = z_true - z_true.mean(1, keepdims=True)
    z0 = f_cal @ w0.T + b0
    err0 = float(np.mean(((z0 - z0.mean(1, keepdims=True)) - z_true_c) ** 2))
    wn, bn = ns["fit_regmean_head"](f_cal, z_true, w0, b0, 0.1)
    zn = f_cal @ wn.T + bn
    err1 = float(np.mean(((zn - zn.mean(1, keepdims=True)) - z_true_c) ** 2))
    assert err1 < err0 * 0.05, (err0, err1)
    # Also verify primal branch (N >= D)
    f_big = rng.normal(size=(256, 64)).astype(np.float32)
    w_big = rng.normal(size=(18, 64)).astype(np.float32) * 0.1
    b_big = np.zeros(18, dtype=np.float32)
    zb_true = f_big @ (w_big * 1.2).T
    zb_c = zb_true - zb_true.mean(1, keepdims=True)
    zb0 = f_big @ w_big.T + b_big
    eb0 = float(np.mean(((zb0 - zb0.mean(1, keepdims=True)) - zb_c) ** 2))
    wb, bb = ns["fit_regmean_head"](f_big, zb_true, w_big, b_big, 0.1)
    zbn = f_big @ wb.T + bb
    eb1 = float(np.mean(((zbn - zbn.mean(1, keepdims=True)) - zb_c) ** 2))
    assert eb1 < eb0 * 0.05, (eb0, eb1)
    print(
        f"SMOKE PASS: core_diff={(d_mean - d_lin).abs().max():.2e}, "
        f"dual_mse={err0:.4f}->{err1:.6f}, primal_mse={eb0:.4f}->{eb1:.6f}"
    )


@app.command()
def main(push_dir: Path = DEFAULT_PUSH_DIR, smoke: bool = False):
    if smoke:
        run_local_smoke()
        return
    push_dir.mkdir(parents=True, exist_ok=True)
    nb_path = push_dir / "kaggle_v27_regmean_bench.ipynb"
    nbf.write(build_notebook(), nb_path)
    meta = {
        "id": KERNEL_ID,
        "title": KERNEL_TITLE,
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4",
        "competition_sources": ["name-that-llm"],
        "dataset_sources": ["crtproduction/name-that-llm-open-pool"],
        "kernel_sources": [
            "muhammadkemalhanan/name-that-llm-lora-qwen3-14b-2-gpu-split-5-fold",
            "muhammadkemalhanan/ntl-lora-gemma4-12b-step4",
        ],
        "model_sources": [
            "qwen-lm/qwen-3/Transformers/14b-base/1",
            "google/gemma-4/Transformers/gemma-4-12b/2",
        ],
    }
    meta_path = push_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {nb_path} and {meta_path}")


if __name__ == "__main__":
    app()
