"""Build and stage the Kaggle 2x T4 notebook for 5-fold SPO + Style-CPC + DivEye features.

Trains 5 surgical same-prompt SPO adapters (``Qwen3-1.7B-Base``) per ``GroupKFold(5)`` fold
(folds ``[0, 1, 2]`` on ``cuda:0``, folds ``[3, 4]`` on ``cuda:1`` in parallel) and extracts
14 reference DivEye stats + 5 x 31 SPO/Style-CPC/DivEye features (169 total columns) on OOF
validation rows. Includes a ``--smoke`` CPU check on ``data/interim/tiny_qwen3``.

    uv run python -m name_that_llm.kaggle_spo_diveye --smoke
    uv run python -m name_that_llm.kaggle_spo_diveye
"""

import json
from pathlib import Path
import tempfile

import nbformat as nbf
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
import typer

from name_that_llm import spo_diveye
from name_that_llm.config import INTERIM_DATA_DIR, PROJ_ROOT, RAW_DATA_DIR
from name_that_llm.kaggle_notebook import module_body

app = typer.Typer()

DEFAULT_PUSH_DIR = INTERIM_DATA_DIR / "kaggle_push_spo_diveye_5fold"
NOTEBOOK_PATH = PROJ_ROOT / "notebooks" / "kaggle_spo_diveye_5fold.ipynb"
KERNEL_ID = "muhammadkemalhanan/ntl-spo-diveye-5fold"
KERNEL_TITLE = "ntl spo diveye 5fold"
MODEL_SOURCE = "qwen-lm/qwen-3/Transformers/1.7b-base/1"

RUNNER_SOURCE = '''
"""Per-GPU worker running assigned GroupKFold(5) folds of SPO + Style-CPC + DivEye."""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from safetensors.torch import save_file
from sklearn.model_selection import GroupKFold
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spo_diveye


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta", type=float, default=5.0)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--global-bs", type=int, default=8)
    ap.add_argument("--micro-bs", type=int, default=1)
    ap.add_argument("--eval-bs", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.gpu >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        dev = torch.device(f"cuda:{args.gpu}")
        amp = (
            torch.bfloat16
            if torch.cuda.get_device_capability(args.gpu)[0] >= 8
            else torch.float16
        )
    else:
        dev = torch.device("cpu")
        amp = torch.float32

    t0 = time.time()
    train_df = pd.read_csv(args.train_csv, dtype={"id": str, "text": str, "prompt_id": str})
    train_df["text"] = train_df["text"].fillna("")
    tok = spo_diveye.load_spo_tokenizer(args.base)
    lm = spo_diveye.load_spo_lm(args.base, dtype=amp, device=dev, ckpt=True)
    n_lora = spo_diveye.add_lora(lm.model, r=args.r, alpha=args.alpha, dropout=0.05)
    print(f"[spo gpu={args.gpu}] loaded {args.base}, n_lora={n_lora}, amp={amp}", flush=True)

    # Precompute frozen reference NLL + 14 DivEye stats once over train_df
    ref_mean_ll, ref_feats = spo_diveye.precompute_ref_nll(
        lm, tok, train_df["text"].tolist(), bs=max(args.eval_bs, 16), max_len=args.max_len, amp_dtype=amp
    )
    print(
        f"[spo gpu={args.gpu}] ref NLL done in {time.time() - t0:.1f}s (mean={ref_mean_ll.mean():.3f})",
        flush=True,
    )

    fold_splits = list(
        GroupKFold(n_splits=5).split(train_df["text"], train_df["model"], train_df["prompt_id"])
    )
    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    ref_cols = [f"ref__surp_{s}" for s in spo_diveye.DIVEYE_STAT_NAMES]

    for fold in folds:
        tf0 = time.time()
        tr_idx, va_idx = fold_splits[fold]
        tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
        va_df = train_df.iloc[va_idx].reset_index(drop=True)
        tr_texts = tr_df["text"].tolist()
        va_texts = va_df["text"].tolist()
        tr_ref = ref_mean_ll[tr_idx]

        pairs_map = spo_diveye.build_spo_pairs(
            tr_df["model"].to_numpy(), tr_df["prompt_id"].to_numpy(), seed=100 + fold
        )
        fold_df = pd.DataFrame(
            {
                "id": va_df["id"].astype(str),
                "model": va_df["model"].astype(str),
                "prompt_id": va_df["prompt_id"].astype(str),
                "fold": fold,
            }
        )
        for j, c in enumerate(ref_cols):
            fold_df[c] = ref_feats[va_idx, j]

        fold_meta = {"fold": fold, "axes": {}}
        f_dir = os.path.join(args.out_dir, f"fold{fold}")
        os.makedirs(f_dir, exist_ok=True)
        for ai, ax in enumerate(spo_diveye.SPO_AXES):
            ta0 = time.time()
            ax_pairs = pairs_map[ax]
            assert len(ax_pairs) > 0, f"No pairs for axis {ax} fold {fold}"
            use_amp = amp
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            lm.enable_input_require_grads()
            info = spo_diveye.train_spo_adapter(
                lm,
                tok,
                tr_texts,
                tr_ref,
                ax_pairs,
                beta=args.beta,
                epochs=args.epochs,
                lr=args.lr,
                global_bs=args.global_bs,
                micro_bs=args.micro_bs,
                max_len=args.max_len,
                amp_dtype=use_amp,
                seed=1000 * fold + ai,
            )
            if info["skipped"] >= 5 and use_amp == torch.float16:
                print(
                    f"[spo gpu={args.gpu}] fold {fold} {ax} had {info['skipped']} fp16 skips; retrying fp32",
                    flush=True,
                )
                lm.float()
                info = spo_diveye.train_spo_adapter(
                    lm,
                    tok,
                    tr_texts,
                    tr_ref,
                    ax_pairs,
                    beta=args.beta,
                    epochs=args.epochs,
                    lr=args.lr,
                    global_bs=args.global_bs,
                    micro_bs=args.micro_bs,
                    max_len=args.max_len,
                    amp_dtype=torch.float32,
                    seed=1000 * fold + ai,
                )
                lm.to(dtype=amp)
                info["retried_fp32"] = True

            save_file(spo_diveye.lora_trainable_state(lm), os.path.join(f_dir, f"{ax}.safetensors"))
            lm.gradient_checkpointing_disable()
            va_feats = spo_diveye.extract_spo_axis_features(
                lm, tok, va_texts, bs=args.eval_bs, max_len=args.max_len, amp_dtype=amp
            )
            for j, cname in enumerate(spo_diveye.axis_feature_names(ax)):
                fold_df[cname] = va_feats[:, j]
            fold_meta["axes"][ax] = {
                "n_pairs": len(ax_pairs),
                **info,
                "elapsed_s": round(time.time() - ta0, 1),
            }
            print(
                f"[spo gpu={args.gpu}] fold {fold} {ax}: pairs={len(ax_pairs)} "
                f"loss={info['mean_loss']:.4f} margin={info['mean_margin']:.4f} "
                f"skip={info['skipped']} in {time.time() - ta0:.1f}s",
                flush=True,
            )

        out_pq = os.path.join(args.out_dir, f"fold{fold}_spo_diveye.parquet")
        fold_df.to_parquet(out_pq, index=False)
        fold_meta["fold_s"] = round(time.time() - tf0, 1)
        with open(os.path.join(f_dir, "meta.json"), "w") as f:
            json.dump(fold_meta, f, indent=2)
        print(f"[spo gpu={args.gpu}] fold {fold} COMPLETE in {fold_meta['fold_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
'''

LAUNCH_CODE = """
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

OUT_DIR = "/kaggle/working/spo_diveye_5fold"
os.makedirs(OUT_DIR, exist_ok=True)
comp_hits = glob.glob("/kaggle/input/**/train.csv", recursive=True)
assert comp_hits, "Attach name-that-llm competition data"
TRAIN_CSV = comp_hits[0]

bases = []
for cp in sorted(glob.glob("/kaggle/input/**/config.json", recursive=True)):
    if "embedding" in cp.lower():
        continue
    try:
        c = json.load(open(cp))
    except Exception:
        continue
    if (
        c.get("model_type") == "qwen3"
        and c.get("hidden_size") == 2048
        and c.get("num_hidden_layers") == 28
    ):
        bases.append(os.path.dirname(cp))
assert bases, "Attach qwen-lm/qwen-3/Transformers/1.7b-base/1"
BASE = bases[0]
print(f"Using BASE={BASE}, TRAIN_CSV={TRAIN_CSV}", flush=True)

n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
specs = [(0, "0,1,2"), (1, "3,4")] if n_gpus >= 2 else [(0 if n_gpus == 1 else -1, "0,1,2,3,4")]
t0 = time.time()
env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
procs = []
for gpu, flist in specs:
    log_p = os.path.join(OUT_DIR, f"worker_gpu{gpu}.log")
    cmd = [
        sys.executable, "-u", "/kaggle/temp/spo/spo_runner.py",
        "--base", BASE,
        "--train-csv", TRAIN_CSV,
        "--out-dir", OUT_DIR,
        "--folds", flist,
        "--gpu", str(gpu),
        "--epochs", "3",
        "--lr", "1e-4",
        "--beta", "5.0",
        "--r", "16",
        "--alpha", "32.0",
        "--max-len", "384",
        "--global-bs", "8",
        "--micro-bs", "1",
        "--eval-bs", "8",
    ]
    print(f"Launching GPU {gpu} folds [{flist}] -> {log_p}", flush=True)
    lf = open(log_p, "w")
    procs.append((gpu, subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env), lf))

codes = {}
for gpu, p, lf in procs:
    codes[gpu] = p.wait()
    lf.close()
    print(f"GPU {gpu} exited with code {codes[gpu]}", flush=True)
assert all(c == 0 for c in codes.values()), f"Worker failures: {codes}"

train_df = pd.read_csv(TRAIN_CSV, dtype={"id": str})
id_ord = {str(tid): i for i, tid in enumerate(train_df["id"].astype(str))}
frames = [pd.read_parquet(os.path.join(OUT_DIR, f"fold{k}_spo_diveye.parquet")) for k in range(5)]
oof = pd.concat(frames, ignore_index=True)
oof["_ord"] = oof["id"].astype(str).map(id_ord)
oof = oof.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
assert len(oof) == len(train_df) and list(oof["id"].astype(str)) == list(train_df["id"].astype(str))
num_cols = [c for c in oof.columns if c not in ("id", "model", "prompt_id", "fold")]
assert np.isfinite(oof[num_cols].to_numpy(dtype=np.float64)).all(), "Non-finite OOF features!"
oof_p = os.path.join(OUT_DIR, "oof_spo_diveye_features.parquet")
oof.to_parquet(oof_p, index=False)

meta = {
    "base": BASE,
    "n_rows": int(len(oof)),
    "n_features": int(len(num_cols)),
    "feature_cols": num_cols,
    "codes": codes,
    "total_s": round(time.time() - t0, 1),
    "folds": {str(k): json.load(open(os.path.join(OUT_DIR, f"fold{k}", "meta.json"))) for k in range(5)},
}
with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
print(f"DONE: {oof_p} shape={oof.shape} in {meta['total_s']}s", flush=True)
"""


def build_notebook() -> nbf.NotebookNode:
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md(
            "# Name That LLM: 5-Fold SPO (ImBD) + Style-CPC + DivEye Feature Extraction\n\n"
            "Trains 5 surgical same-`prompt_id` SPO adapters (`Qwen3-1.7B-Base`) per `GroupKFold(5)` fold "
            "and extracts 169 `Style-CPC` + `DivEye` surprisal/LLR trajectory features on both T4 GPUs."
        ),
        code("import os; os.makedirs('/kaggle/temp/spo', exist_ok=True)\n"),
        code("%%writefile /kaggle/temp/spo/spo_diveye.py\n" + module_body(spo_diveye)),
        code("%%writefile /kaggle/temp/spo/spo_runner.py\n" + RUNNER_SOURCE.strip() + "\n"),
        code(LAUNCH_CODE.strip() + "\n"),
    ]
    return nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
    )


def run_smoke() -> None:
    tiny = INTERIM_DATA_DIR / "tiny_qwen3"
    df = pd.read_csv(RAW_DATA_DIR / "train.csv", dtype={"id": str, "text": str, "prompt_id": str})
    fold_splits = list(GroupKFold(n_splits=5).split(df["text"], df["model"], df["prompt_id"]))
    tr_idx, va_idx = fold_splits[0]
    tr_df = df.iloc[tr_idx].reset_index(drop=True)
    pairs_map = spo_diveye.build_spo_pairs(
        tr_df["model"].to_numpy(), tr_df["prompt_id"].to_numpy(), seed=0
    )
    pair_counts = {k: len(v) for k, v in pairs_map.items()}
    assert all(c > 0 for c in pair_counts.values()), pair_counts
    print("Pair counts (fold 0):", pair_counts)

    # Run tiny forward/backward + extraction on a small slice
    sub_texts = tr_df["text"].fillna("").str.slice(0, 120).tolist()[:24]
    tok = spo_diveye.load_spo_tokenizer(str(tiny))
    lm = spo_diveye.load_spo_lm(str(tiny), dtype=torch.float32, device=torch.device("cpu"))
    n_lora = spo_diveye.add_lora(lm.model, r=4, alpha=8.0, dropout=0.0)
    assert n_lora > 0
    ref_ll, ref_f = spo_diveye.precompute_ref_nll(
        lm, tok, sub_texts, bs=8, max_len=48, chunk_size=16, amp_dtype=torch.float32
    )
    assert np.isfinite(ref_ll).all() and np.isfinite(ref_f).all() and ref_f.shape == (24, 14)
    tiny_pairs = [(i, i + 1) for i in range(0, 8, 2)]
    info = spo_diveye.train_spo_adapter(
        lm,
        tok,
        sub_texts,
        ref_ll,
        tiny_pairs,
        epochs=1,
        global_bs=4,
        micro_bs=2,
        max_len=48,
        chunk_size=16,
        amp_dtype=torch.float32,
    )
    assert info["skipped"] == 0 and np.isfinite(info["mean_loss"])
    with tempfile.TemporaryDirectory() as td:
        del td
        va_f = spo_diveye.extract_spo_axis_features(
            lm, tok, sub_texts[:8], bs=4, max_len=48, chunk_size=16, amp_dtype=torch.float32
        )
    assert np.isfinite(va_f).all() and va_f.shape == (8, 31)
    assert len(va_idx) > 0
    print(f"SMOKE PASS: n_lora={n_lora}, info={info}, ref_f={ref_f.shape}, va_f={va_f.shape}")


@app.command()
def main(push_dir: Path = DEFAULT_PUSH_DIR, smoke: bool = False):
    if smoke:
        run_smoke()
        return
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    push_dir.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    nbf.write(nb, NOTEBOOK_PATH)
    nb_push = push_dir / NOTEBOOK_PATH.name
    nbf.write(nb, nb_push)
    meta = {
        "id": KERNEL_ID,
        "title": KERNEL_TITLE,
        "code_file": nb_push.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4",
        "competition_sources": ["name-that-llm"],
        "model_sources": [MODEL_SOURCE],
    }
    meta_path = push_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}, {nb_push}, and {meta_path}")


if __name__ == "__main__":
    app()
