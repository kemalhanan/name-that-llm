"""Build and stage the private Kaggle 2x T4 benchmark for LoRA souping & 2-GPU pipelining.

Builds a self-contained Kaggle diagnostic notebook in ``data/interim/kaggle_push_lora_t4_bench``
(plus ``kernel-metadata.json``) that benchmarks sequential ``predict_logits`` against:
  * 2-GPU split-trunk microbatch pipelining (``predict_logits_pipelined``)
  * Naive LoRA parameter souping (``load_souped_checkpoints``)
  * Exact fused-delta LoRA weight souping (``merge_souped_checkpoints``, single + pipelined)
  * Compute-bound roofline check (``MultiLoRAClassifier`` / ``predict_logits_multi`` at ``bs=4``)

Tests BOTH ``lora_out_14b_full`` (Qwen3-14B, 24L) and ``lora_out_gemma4_12b_step4`` (Gemma 4
12B, 30L) over 128 ``train.csv`` passages + 256 unseen Open Pool passages and writes aggregate-only
timings and ensemble agreement metrics to ``/kaggle/working/lora_t4_speed_bench.json``.

    uv run python -m name_that_llm.kaggle_lora_speed_bench
"""

import json
from pathlib import Path

import nbformat as nbf
import typer

from name_that_llm import lora
from name_that_llm.config import INTERIM_DATA_DIR
from name_that_llm.kaggle_notebook import module_body

app = typer.Typer()

DEFAULT_PUSH_DIR = INTERIM_DATA_DIR / "kaggle_push_lora_t4_bench"
KERNEL_ID = "muhammadkemalhanan/ntl-lora-t4-speed-bench"
KERNEL_TITLE = "ntl lora t4 speed bench"

SETUP_CODE = """
import gc
import glob
import json
import os
import re
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

N_TRAIN = 96
N_UNSEEN = 192
EVAL_BS = 16
REPLAY_PER_FOLD = 24
TARGETS = [
    ('lora_out_14b_full', 1.6615),
    ('lora_out_gemma4_12b_step4', 1.7678),
]
DEFAULT_BASE = {'model_type': 'qwen3', 'hidden_size': 2560, 'num_hidden_layers': 36}

assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, (
    f'Expected >=2 CUDA GPUs on Kaggle, got {torch.cuda.device_count()}'
)
print('GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])

comp_hits = glob.glob('/kaggle/input/**/train.csv', recursive=True)
assert comp_hits, 'Attach name-that-llm competition data'
COMP = os.path.dirname(comp_hits[0])

pool_hits = glob.glob('/kaggle/input/**/ntl_open_pool.parquet', recursive=True)
assert pool_hits, 'Attach crtproduction/name-that-llm-open-pool'
POOL = pool_hits[0]

train_df = pd.read_csv(f'{COMP}/train.csv')
CLASSES = np.asarray(sorted(train_df.model.unique()))
assert len(CLASSES) == 18

rng = np.random.default_rng(999)
tr_idx = rng.choice(len(train_df), size=N_TRAIN, replace=False)
bench_train = train_df.iloc[tr_idx].copy()

pool_df = pd.read_parquet(POOL, columns=['text', 'model'])
tr_texts = set(train_df.text.astype(str))
unseen_df = pool_df[~pool_df.text.astype(str).isin(tr_texts)]
un_idx = rng.choice(len(unseen_df), size=N_UNSEEN, replace=False)
bench_unseen = unseen_df.iloc[un_idx].copy()

texts_all = bench_train.text.astype(str).tolist() + bench_unseen.text.astype(str).tolist()
print(f'Benchmark set: {len(bench_train)} train + {len(bench_unseen)} unseen = {len(texts_all)} passages')


def find_base(spec):
    for cfg_path in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):
        if 'embedding' in cfg_path.lower():
            continue
        try:
            c = json.load(open(cfg_path))
        except Exception:
            continue
        if all(c.get(k) == v for k, v in spec.items()):
            return os.path.dirname(cfg_path)
    raise FileNotFoundError(f'Base model missing for spec {spec}')


found = {}
for p in sorted(glob.glob('/kaggle/input/**/lora_classifier.safetensors', recursive=True)):
    d = os.path.dirname(p)
    if re.search(r'fold\\d+$', d):
        continue
    key = os.path.basename(d).replace('-', '_')
    found[key] = d
print('Found adapter roots:', found)
for name, _ in TARGETS:
    assert name in found, f'Missing {name} in {found}'
"""

BENCH_CODE = """
def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def replay_probes(oof_path):
    if not os.path.exists(oof_path):
        return {}
    oof = pd.read_parquet(oof_path)
    by_id = train_df.set_index(train_df.id.astype(str))
    ids = oof.id.astype(str)
    oof['text'] = by_id.text.reindex(ids).to_numpy()
    assert oof.text.notna().all()
    probes = {}
    for k, d in oof.groupby('fold'):
        d = d.iloc[np.argsort(d.text.str.len().to_numpy(), kind='stable')]
        d = d.iloc[np.unique(np.linspace(0, len(d) - 1, REPLAY_PER_FOLD).round().astype(int))]
        probes[int(k)] = (d.text.tolist(), d[list(CLASSES)].to_numpy(np.float64), d.model.to_numpy())
    return probes


def compare_logits(got_z, ref_lp, temp):
    got_lp = log_softmax(got_z / temp)
    p_got = np.exp(got_lp)
    p_ref = np.exp(ref_lp)
    kl = float(np.mean(np.sum(p_ref * (ref_lp - got_lp), axis=1)))
    prob_diff = float(np.abs(p_got - p_ref).sum(axis=1).mean() / 2.0)
    max_gap = float(np.abs((got_lp - got_lp.mean(1, keepdims=True)) - (ref_lp - ref_lp.mean(1, keepdims=True))).max())
    same_top = float((got_lp.argmax(1) == ref_lp.argmax(1)).mean())
    return {
        'same_top': round(same_top, 4),
        'mean_prob_diff': round(prob_diff, 5),
        'kl_to_ref': round(kl, 5),
        'max_centred_gap': round(max_gap, 4),
    }


def split_metrics(got_z, ens6_lp, temp):
    return {
        f'all_{N_TRAIN + N_UNSEEN}': compare_logits(got_z, ens6_lp, temp),
        f'train_{N_TRAIN}': compare_logits(got_z[:N_TRAIN], ens6_lp[:N_TRAIN], temp),
        f'unseen_{N_UNSEEN}': compare_logits(got_z[N_TRAIN:], ens6_lp[N_TRAIN:], temp),
    }


device0, device1 = torch.device('cuda:0'), torch.device('cuda:1')
amp = torch.float16
bench_results = {'n_train': N_TRAIN, 'n_unseen': N_UNSEEN, 'eval_bs': EVAL_BS, 'models': {}}

for name, temp in TARGETS:
    print(f'\\n=== Benchmarking {name} (T={temp}) ===', flush=True)
    lora_dir = found[name]
    meta = json.load(open(f'{lora_dir}/meta.json'))
    assert meta['labels'] == list(CLASSES), f'{name}: label order mismatch'
    cfg = meta['cfg']
    pooling = cfg.get('pooling', 'mean')
    base = find_base(cfg.get('base', DEFAULT_BASE))
    adapters = [lora_dir] + sorted(glob.glob(os.path.join(lora_dir, 'fold[0-9]')))
    fold_adapters = [a for a in adapters if re.search(r'fold\\d+$', a)]
    assert len(adapters) == 6 and len(fold_adapters) == 5, adapters
    print(f'{name}: base={base}, keep={cfg["keep"]}, max_len={cfg["max_len"]}, pooling={pooling}', flush=True)

    tok = load_tokenizer(base)
    res = {
        'keep': int(cfg['keep']),
        'layers': list(cfg['layers']),
        'max_len': int(cfg['max_len']),
        'pooling': pooling,
        'temp': float(temp),
        'n_adapters': len(adapters),
    }

    # 1. Load split trunk + standard LoRAClassifier
    t_load0 = time.time()
    trunk = load_trunk(base, cfg['keep'], amp, device0, device2=device1)
    model = LoRAClassifier(trunk, cfg['layers'], len(CLASSES), cfg['r'], cfg['alpha'], 0.0, ckpt=False, pooling=pooling)
    res['load_s'] = round(time.time() - t_load0, 2)

    # Sequential bs=16 across all 6 adapters + replay probes
    probes = replay_probes(f'{lora_dir}/oof_logits.parquet')
    seq_logits, seq_times, pairs = [], [], []
    for ad in adapters:
        load_checkpoint(model, ad)
        t1 = time.time()
        z = predict_logits(model, tok, texts_all, bs=EVAL_BS, max_len=cfg['max_len'], amp_dtype=amp)
        dt = time.time() - t1
        assert np.isfinite(z).all()
        seq_logits.append(z)
        seq_times.append(dt)
        m_fold = re.search(r'fold(\\d+)$', ad)
        if m_fold and int(m_fold.group(1)) in probes:
            fk = int(m_fold.group(1))
            r_texts, r_want, _ = probes[fk]
            r_got = predict_logits(model, tok, r_texts, bs=EVAL_BS, max_len=cfg['max_len'], amp_dtype=amp)
            pairs.append((fk, r_got, r_want))

    ens6_lp = log_softmax(np.mean([log_softmax(z / temp) for z in seq_logits], axis=0))
    ens5_lp = log_softmax(np.mean([log_softmax(z / temp) for z in seq_logits[1:]], axis=0))
    seq_total_s = float(sum(seq_times))
    seq_per_adapter_s = float(np.mean(seq_times))
    res['sequential_bs16_6adapters'] = {
        'total_s': round(seq_total_s, 2),
        'mean_per_adapter_s': round(seq_per_adapter_s, 2),
        's_per_passage_per_adapter': round(seq_per_adapter_s / len(texts_all), 4),
        'per_adapter_s': [round(x, 2) for x in seq_times],
        'full_only_vs_ens6': split_metrics(seq_logits[0], ens6_lp, temp),
        'ens5_vs_ens6': {
            'all_same_top': round(float((ens5_lp.argmax(1) == ens6_lp.argmax(1)).mean()), 4),
            'unseen_same_top': round(float((ens5_lp[N_TRAIN:].argmax(1) == ens6_lp[N_TRAIN:].argmax(1)).mean()), 4),
        },
    }
    if pairs:
        r_got = np.concatenate([p[1] for p in pairs])
        r_want = np.concatenate([p[2] for p in pairs])
        res['replay_probes'] = {
            'rows': int(len(r_want)),
            'same_top': round(float((r_got.argmax(1) == r_want.argmax(1)).mean()), 4),
            'mean_prob_diff': round(float(np.abs(np.exp(log_softmax(r_got)) - np.exp(log_softmax(r_want))).sum(1).mean() / 2.0), 4),
        }
    print(f'{name} sequential 6-adapter: {seq_total_s:.2f}s ({seq_per_adapter_s:.2f}s/adapter)', flush=True)

    # 2. Pipelined 2-GPU predict_logits_pipelined parity & speed on adapters[0] and adapters[1]
    try:
        pipe_times, pipe_diffs = [], []
        for idx_ad in (0, 1):
            load_checkpoint(model, adapters[idx_ad])
            t1 = time.time()
            z_pipe = predict_logits_pipelined(model, tok, texts_all, bs=EVAL_BS, max_len=cfg['max_len'], amp_dtype=amp)
            dt = time.time() - t1
            finite_count = int(np.isfinite(z_pipe).all(axis=1).sum())
            ref_z = seq_logits[idx_ad]
            if finite_count < len(texts_all):
                raise RuntimeError(f'non-finite pipelined rows: {finite_count}/{len(texts_all)} on adapter {idx_ad}')
            pipe_times.append(dt)
            diff = np.abs(z_pipe - ref_z)
            st = float((z_pipe.argmax(1) == ref_z.argmax(1)).mean())
            mpd = float(np.abs(np.exp(log_softmax(z_pipe / temp)) - np.exp(log_softmax(ref_z / temp))).sum(1).mean() / 2.0)
            pipe_diffs.append({'max_abs_diff': round(float(diff.max()), 5), 'same_top': round(st, 4), 'mean_prob_diff': round(mpd, 6)})
        pipe_mean_s = float(np.mean(pipe_times))
        res['pipelined_2gpu_bs16'] = {
            'per_adapter_s': [round(x, 2) for x in pipe_times],
            'mean_per_adapter_s': round(pipe_mean_s, 2),
            's_per_passage_per_adapter': round(pipe_mean_s / len(texts_all), 4),
            'speedup_vs_seq_single': round(seq_per_adapter_s / pipe_mean_s, 3),
            'projected_6adapter_s': round(6.0 * pipe_mean_s, 2),
            'parity_vs_seq': pipe_diffs,
        }
        print(f'{name} pipelined: {pipe_mean_s:.2f}s/adapter ({seq_per_adapter_s / pipe_mean_s:.2f}x vs seq)', flush=True)
    except Exception as exc:
        res['pipelined_2gpu_bs16'] = {'error': repr(exc)}
        print(f'{name} pipelined error: {exc!r}', flush=True)

    # 3. Naive LoRA Parameter Soup (6-adapter & 5-fold), sequential & pipelined
    load_souped_checkpoints(model, adapters)
    t1 = time.time()
    z_ns6_seq = predict_logits(model, tok, texts_all, bs=EVAL_BS, max_len=cfg['max_len'], amp_dtype=amp)
    t_ns6_seq = time.time() - t1
    ns6_entry = {
        'seq_s': round(t_ns6_seq, 2),
        'speedup_seq_vs_6x': round(seq_total_s / t_ns6_seq, 2),
        'vs_ens6': split_metrics(z_ns6_seq, ens6_lp, temp),
    }
    try:
        t2 = time.time()
        z_ns6_pipe = predict_logits_pipelined(model, tok, texts_all, bs=EVAL_BS, max_len=cfg['max_len'], amp_dtype=amp)
        t_ns6_pipe = time.time() - t2
        assert np.isfinite(z_ns6_pipe).all()
        ns6_entry['pipe_s'] = round(t_ns6_pipe, 2)
        ns6_entry['speedup_pipe_vs_6x'] = round(seq_total_s / t_ns6_pipe, 2)
        ns6_entry['pipe_same_top_vs_seq'] = round(float((z_ns6_pipe.argmax(1) == z_ns6_seq.argmax(1)).mean()), 4)
    except Exception as exc:
        ns6_entry['pipe_error'] = repr(exc)
    res['naive_soup_6adapters'] = ns6_entry

    load_souped_checkpoints(model, fold_adapters)
    t3 = time.time()
    z_ns5_seq = predict_logits(model, tok, texts_all, bs=EVAL_BS, max_len=cfg['max_len'], amp_dtype=amp)
    t_ns5_seq = time.time() - t3
    ns5_entry = {
        'seq_s': round(t_ns5_seq, 2),
        'speedup_seq_vs_6x': round(seq_total_s / t_ns5_seq, 2),
        'vs_ens6': split_metrics(z_ns5_seq, ens6_lp, temp),
    }
    try:
        t3b = time.time()
        z_ns5_pipe = predict_logits_pipelined(model, tok, texts_all, bs=EVAL_BS, max_len=cfg['max_len'], amp_dtype=amp)
        t_ns5_pipe = time.time() - t3b
        assert np.isfinite(z_ns5_pipe).all()
        ns5_entry['pipe_s'] = round(t_ns5_pipe, 2)
        ns5_entry['speedup_pipe_vs_6x'] = round(seq_total_s / t_ns5_pipe, 2)
        ns5_entry['pipe_same_top_vs_seq'] = round(float((z_ns5_pipe.argmax(1) == z_ns5_seq.argmax(1)).mean()), 4)
    except Exception as exc:
        ns5_entry['pipe_error'] = repr(exc)
    res['naive_soup_5folds'] = ns5_entry

    # 4. Sequential bs=4 64-passage baseline for MultiLoRAClassifier roofline check
    sub_texts = texts_all[:64]
    t4 = time.time()
    for ad in adapters:
        load_checkpoint(model, ad)
        _ = predict_logits(model, tok, sub_texts, bs=4, max_len=cfg['max_len'], amp_dtype=amp)
    t_seq_bs4_64 = time.time() - t4

    del model, trunk
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Optional MultiLoRAClassifier bs=4 on 64 passages (confirm compute-bound roofline empirically)
    try:
        trunk_m = load_trunk(base, cfg['keep'], amp, device0, device2=device1)
        m_model = MultiLoRAClassifier(trunk_m, cfg['layers'], len(CLASSES), k=len(adapters), r=cfg['r'], alpha=cfg['alpha'], pooling=pooling)
        load_multi_checkpoints(m_model, adapters)
        t5 = time.time()
        z_multi = predict_logits_multi(m_model, tok, sub_texts, bs=4, max_len=cfg['max_len'], amp_dtype=amp)
        t_multi_bs4_64 = time.time() - t5
        max_m_diff = float(np.abs(z_multi.mean(0) - np.mean([z[:64] for z in seq_logits], axis=0)).max())
        res['multi_lora_roofline_bs4_64passages'] = {
            'seq_bs4_s': round(t_seq_bs4_64, 2),
            'multi_bs4_s': round(t_multi_bs4_64, 2),
            'speedup': round(t_seq_bs4_64 / max(t_multi_bs4_64, 1e-6), 3),
            'max_mean_diff': round(max_m_diff, 5),
        }
        del m_model, trunk_m
    except Exception as exc:
        res['multi_lora_roofline_bs4_64passages'] = {'seq_bs4_s': round(t_seq_bs4_64, 2), 'error': repr(exc)}
    gc.collect()
    torch.cuda.empty_cache()

    # 6. Exact Merged-Delta Soup (6 adapters fused into trunk linear weights) + pipelined
    trunk_s = load_trunk(base, cfg['keep'], amp, device0, device2=device1)
    merged_model = merge_souped_checkpoints(
        trunk_s, adapters, cfg['layers'], len(CLASSES), r=cfg['r'], alpha=cfg['alpha'], pooling=pooling
    )
    t6 = time.time()
    z_ms_seq = predict_logits(merged_model, tok, texts_all, bs=EVAL_BS, max_len=cfg['max_len'], amp_dtype=amp)
    t_ms_seq = time.time() - t6
    ms_entry = {
        'seq_s': round(t_ms_seq, 2),
        's_per_passage_seq': round(t_ms_seq / len(texts_all), 4),
        'speedup_seq_vs_6x': round(seq_total_s / t_ms_seq, 2),
        'vs_ens6': split_metrics(z_ms_seq, ens6_lp, temp),
    }
    try:
        t7 = time.time()
        z_ms_pipe = predict_logits_pipelined(merged_model, tok, texts_all, bs=EVAL_BS, max_len=cfg['max_len'], amp_dtype=amp)
        t_ms_pipe = time.time() - t7
        assert np.isfinite(z_ms_pipe).all()
        ms_entry['pipe_s'] = round(t_ms_pipe, 2)
        ms_entry['s_per_passage_pipe'] = round(t_ms_pipe / len(texts_all), 4)
        ms_entry['speedup_pipe_vs_6x'] = round(seq_total_s / t_ms_pipe, 2)
        ms_entry['pipe_same_top_vs_seq'] = round(float((z_ms_pipe.argmax(1) == z_ms_seq.argmax(1)).mean()), 4)
    except Exception as exc:
        ms_entry['pipe_error'] = repr(exc)
    res['merged_soup_6adapters'] = ms_entry
    print(
        f'{name} merged_soup seq: {t_ms_seq:.2f}s ({seq_total_s / t_ms_seq:.2f}x vs 6x seq), '
        f'unseen same_top={ms_entry["vs_ens6"][f"unseen_{N_UNSEEN}"]["same_top"]}',
        flush=True,
    )
    del merged_model, trunk_s
    gc.collect()
    torch.cuda.empty_cache()

    bench_results['models'][name] = res

out_path = '/kaggle/working/lora_t4_speed_bench.json'
with open(out_path, 'w') as f:
    json.dump(bench_results, f, indent=1)
print('Saved aggregate benchmark to', out_path)
"""


def build_notebook() -> nbf.NotebookNode:
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md(
            "# Kaggle 2x T4 LoRA Inference Speed & Souping Benchmark\n\n"
            "Benchmarks `lora.py` sequential vs 2-GPU pipelined vs LoRA parameter/merged-delta "
            "souping on `Qwen3-14B` (24L) and `Gemma 4 12B` (30L) across 384 real passages."
        ),
        code(SETUP_CODE.strip() + "\n"),
        code(module_body(lora)),
        code(BENCH_CODE.strip() + "\n"),
    ]
    return nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
    )


@app.command()
def main(push_dir: Path = DEFAULT_PUSH_DIR):
    push_dir.mkdir(parents=True, exist_ok=True)
    nb_path = push_dir / "kaggle_lora_t4_speed_bench.ipynb"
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
