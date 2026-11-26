"""CHEN Han's (concyclics) native multi-depth WeMM-Embedding-4B expert, the second expert of his
concyclics/0-679 study. The fold states and calibration are CHEN Han's, from
lightningv08/ntl-olmo2-native24-final-inference-assets (ntl-native-wemm4-fivefold-0679/); the
base is Tencent's WeMM-Embedding-4B (Kaggle model dangkhoa2016/tencent-wemm-embedding-4b), a
Qwen3.5 hybrid with linear attention.

This worker follows native_q8.py and reproduces CHEN Han's own WeMM4 inference code from the
0-679 notebook (stage7_models.py: the WeMM template and last-token pooling; stage27: the eight
depths and the plain/centered heads; native_cloud_inference_v3.py: FP16 with strict matmuls,
expanded GQA heads and the memory-efficient SDPA kernel; stage81: the Torch fallbacks of the
gated-delta and causal-conv kernels). Its output file has the same layout as native_q8.py's, so
the notebook calibrates both experts the same way.

When ``--folds`` is omitted and at least two CUDA GPUs are visible (or when ``--parallel-gpus`` is
passed), the worker spawns two child processes (``cuda:0`` for folds 0,1,2 and ``cuda:1`` for folds
3,4), merges completed folds into ``--out`` in sorted fold order, and preserves strict
``batch_size=1`` FP16 determinism.

``python native_wemm4.py --base <WeMM-Embedding-4B> --assets <fold states> --query test.csv --out x.npz``
"""

import argparse
from contextlib import contextmanager
import gc
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd

RELATIVE_DEPTHS = (2, 4, 6, 8, 12, 16, 20, 24)
LORA_SUFFIXES = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_a",
    "in_proj_b",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "query",
    "key",
    "value",
    "dense",
}
RANK = 16
SCALE = 2.0  # lora_alpha 32 / rank 16
TOKEN_LIMIT = 512
USER = "<|im_start|>user\n"
SUFFIX = "<|im_end|><embedding>"
LAYERS = 32


def selected_depths(layers):
    values = tuple(math.ceil(d * layers / 24) for d in RELATIVE_DEPTHS)
    assert len(set(values)) == 8 and values[-1] == layers, values
    return values


def wemm_tokens(tokenizer, texts):
    """CHEN Han's WeMM template: user turn, text cut to fit, then <|im_end|><embedding>."""
    suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)
    assert tokenizer.convert_tokens_to_ids("<embedding>") == suffix[-1], (
        "WeMM embedding token missing"
    )
    content = tokenizer(
        [USER + str(t) for t in texts],
        add_special_tokens=False,
        truncation=True,
        max_length=TOKEN_LIMIT - len(suffix),
    )["input_ids"]
    return [list(c) + suffix for c in content]


@contextmanager
def portable(torch):
    """The precision and kernel choices CHEN Han qualified on T4s: strict FP16 matmuls, Torch
    fallbacks for the linear-attention kernels, grouped-query heads expanded before SDPA."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    names = [
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
        "causal_conv1d_fn",
        "causal_conv1d_update",
    ]
    original = {n: getattr(mq, n) for n in names if getattr(mq, n, None) is not None}
    keys = (
        "allow_tf32",
        "allow_fp16_reduced_precision_reduction",
        "allow_bf16_reduced_precision_reduction",
    )
    previous = {k: getattr(torch.backends.cuda.matmul, k) for k in keys}
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def attention(query, key, value, *args, **kwargs):
        if kwargs.pop("enable_gqa", False):
            assert query.shape[-3] % key.shape[-3] == 0 and key.shape[-3] == value.shape[-3]
            rep = query.shape[-3] // key.shape[-3]
            key = key.repeat_interleave(rep, dim=-3)
            value = value.repeat_interleave(rep, dim=-3)
        return sdpa(query, key, value, *args, **kwargs)

    try:
        for n, f in original.items():
            fallback = inspect.unwrap(f)
            if getattr(fallback, "__module__", None) == mq.__name__:
                setattr(mq, n, fallback)
        for k in keys:
            setattr(torch.backends.cuda.matmul, k, False)
        torch.backends.cudnn.allow_tf32 = False
        torch.nn.functional.scaled_dot_product_attention = attention
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            yield
    finally:
        torch.nn.functional.scaled_dot_product_attention = sdpa
        for k, v in previous.items():
            setattr(torch.backends.cuda.matmul, k, v)
        for n, f in original.items():
            setattr(mq, n, f)


class NativeWeMM4:
    def __init__(self, base, assets, work, log=print, device="cuda:0"):
        import torch
        from torch import nn
        from transformers import AutoConfig, AutoTokenizer, Qwen3_5TextModel

        self.torch, self.nn, self.log, self.device = torch, nn, log, device
        torch.set_num_threads(2)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.set_device(device)
        self.assets = Path(assets)
        self.labels = json.loads((self.assets / "manifest.json").read_text())["classes"]
        base = Path(base)
        ref = json.loads((self.assets / "base" / "config.json").read_text())
        got = json.loads((base / "config.json").read_text())
        assert ref.get("text_config") == got.get("text_config"), (
            "the WeMM base differs from the one the folds were trained on"
        )
        for k in range(5):
            assert (self.assets / f"fold{k}" / "trainables.safetensors").is_file(), k
        self.tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        config = AutoConfig.from_pretrained(base, local_files_only=True)
        text = config.text_config
        text.use_cache = False
        self.model, info = Qwen3_5TextModel.from_pretrained(
            base,
            config=text,
            key_mapping={r"^model\.language_model\.": ""},
            dtype=torch.float16,
            local_files_only=True,
            output_loading_info=True,
            attn_implementation="sdpa",
            device_map={"": device},
        )
        assert not any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")), (
            info
        )
        self.layers, self.hidden = text.num_hidden_layers, text.hidden_size
        assert self.layers == LAYERS
        self.depths = selected_depths(self.layers)
        self.loras = {}
        for name, mod in list(self.model.named_modules()):
            if (
                isinstance(mod, nn.Linear)
                and name.rsplit(".", 1)[-1] in LORA_SUFFIXES
                and "layers." in name
            ):
                wrapped = self._lora(mod)
                parent, attr = name.rsplit(".", 1)
                setattr(self.model.get_submodule(parent), attr, wrapped)
                self.loras[name] = wrapped
        assert self.loras
        self.norms = nn.ModuleList(
            [nn.LayerNorm(self.hidden, device=device, dtype=torch.float32) for _ in self.depths]
        )
        self.plain = nn.Linear(
            self.hidden * len(self.depths), 18, device=device, dtype=torch.float32
        )
        self.centered = nn.Linear(
            self.hidden * len(self.depths), 18, device=device, dtype=torch.float32
        )
        self.model.requires_grad_(False).eval()
        for m in (self.norms, self.plain, self.centered):
            m.requires_grad_(False).eval()
        self.expected = {}
        for name, mod in self.loras.items():
            self.expected[f"encoder.backbone.base_model.model.{name}.lora_A.default.weight"] = (
                mod.a.weight
            )
            self.expected[f"encoder.backbone.base_model.model.{name}.lora_B.default.weight"] = (
                mod.b.weight
            )
        for prefix, m in (
            ("norms", self.norms),
            ("plain", self.plain),
            ("centered", self.centered),
        ):
            self.expected.update({f"{prefix}.{n}": p for n, p in m.named_parameters()})
        self.current = None
        log(f"wemm4 [{device}]: {len(self.loras)} LoRA projections, depths {self.depths}")

    def _lora(self, base):
        torch, nn = self.torch, self.nn

        class TaskLoRA(nn.Module):
            def __init__(self, layer):
                super().__init__()
                self.base_layer = layer
                dev = layer.weight.device
                self.a = nn.Linear(
                    layer.in_features, RANK, bias=False, device=dev, dtype=torch.float32
                )
                self.b = nn.Linear(
                    RANK, layer.out_features, bias=False, device=dev, dtype=torch.float32
                )

            def forward(self, x):
                result = self.base_layer(x)
                return (result + self.b(self.a(x.float())) * SCALE).to(result.dtype)

        return TaskLoRA(base)

    def load_fold(self, fold):
        if self.current == fold:
            return
        from safetensors.torch import load_file

        torch = self.torch
        state = load_file(str(self.assets / f"fold{fold}" / "trainables.safetensors"))
        assert set(state) == set(self.expected), (
            sorted(set(state) - set(self.expected))[:3],
            sorted(set(self.expected) - set(state))[:3],
        )
        with torch.inference_mode():
            for name, param in self.expected.items():
                assert state[name].shape == param.shape, name
                assert torch.isfinite(state[name]).all(), name
                param.copy_(state[name].to(device=param.device, dtype=param.dtype))
        del state
        gc.collect()
        self.current = fold

    def _features(self, seqs, idx):
        torch = self.torch
        batch = self.tokenizer.pad(
            {"input_ids": [seqs[i] for i in idx]}, padding=True, return_tensors="pt"
        )
        batch = {
            k: v.to(self.device) for k, v in batch.items() if k in ("input_ids", "attention_mask")
        }
        out = self.model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
        assert len(out.hidden_states) == self.layers + 1
        pos = batch["attention_mask"].sum(1) - 1  # right padding: the last real token
        rows = torch.arange(len(idx), device=self.device)
        parts = []
        for depth, norm in zip(self.depths, self.norms):
            hs = out.last_hidden_state if depth == self.layers else out.hidden_states[depth]
            pooled = hs[rows, pos].float()
            if depth == self.layers:
                pooled = self.nn.functional.normalize(pooled, dim=-1)
            parts.append(norm(pooled))
        return torch.cat(parts, dim=-1)

    def predict(self, texts, folds=range(5), batch_size=1, deadline=None, on_fold=None):
        torch = self.torch
        seqs = wemm_tokens(self.tokenizer, texts)
        order = sorted(range(len(seqs)), key=lambda i: (len(seqs[i]), seqs[i]))
        n = len(texts)
        res = {"plain": [], "centered": [], "centered_bias": [], "folds": []}
        finite = np.ones(n, dtype=bool)
        for fold in folds:
            if deadline is not None and time.time() > deadline:
                self.log(f"wemm4: deadline reached before fold {fold}")
                break
            self.load_fold(fold)
            t0 = time.time()
            vals = {"plain": np.zeros((n, 18)), "centered": np.zeros((n, 18))}
            with torch.inference_mode(), portable(torch):
                for s in range(0, len(order), batch_size):
                    idx = order[s : s + batch_size]
                    try:
                        feats = self._features(seqs, idx)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        feats = torch.cat([self._features(seqs, [i]) for i in idx], 0)
                    ok = torch.isfinite(feats).all(1).cpu().numpy()
                    if not ok.all():
                        for i, good in zip(idx, ok):
                            if not good:
                                finite[i] = False
                        feats = torch.nan_to_num(feats)
                    for name, head in (("plain", self.plain), ("centered", self.centered)):
                        vals[name][idx] = head(feats).float().cpu().numpy().astype(np.float64)
                    del feats
            for name in ("plain", "centered"):
                res[name].append(vals[name])
            res["centered_bias"].append(
                self.centered.bias.detach().cpu().numpy().astype(np.float64).copy()
            )
            res["folds"].append(int(fold))
            self.log(
                f"wemm4 [{self.device}]: fold {fold} done, {n} rows, {time.time() - t0:.0f}s, "
                f"non-finite rows {int((~finite).sum())}"
            )
            if on_fold is not None:
                on_fold(_pack_results(res, n), finite)
        return _pack_results(res, n), finite


def _pack_results(res, n):
    if not res["folds"]:
        return {
            "plain": np.empty((0, n, 18), dtype=np.float64),
            "centered": np.empty((0, n, 18), dtype=np.float64),
            "centered_bias": np.empty((0, 18), dtype=np.float64),
            "folds": np.asarray([], dtype=np.int64),
        }
    return {
        k: np.stack(v) if k != "folds" else np.asarray(v, dtype=np.int64) for k, v in res.items()
    }


def save(path, ids, labels, res, finite):
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + ".tmp.npz"
    np.savez(
        tmp,
        ids=np.asarray(ids, dtype=str),
        labels=np.asarray(labels),
        finite=np.asarray(finite, dtype=bool),
        **res,
    )
    os.replace(tmp, out_path)


def parse_folds(spec):
    if spec is None or not str(spec).strip():
        return [0, 1, 2, 3, 4]
    folds = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"empty fold entry in {spec!r}")
        fold = int(part)
        if not 0 <= fold < 5:
            raise ValueError(f"fold out of range 0..4: {fold}")
        if fold in folds:
            raise ValueError(f"duplicate fold: {fold}")
        folds.append(fold)
    return folds


def split_folds_for_gpus(folds, devices=("cuda:0", "cuda:1")):
    assert len(devices) == 2 and len(folds) >= 2
    mid = (len(folds) + 1) // 2
    return [(devices[0], list(folds[:mid])), (devices[1], list(folds[mid:]))]


def merge_parts(part_paths, out_path):
    """Merge partial fold .npz outputs into out_path in ascending fold order.

    Returns ``(sorted_folds, combined_finite)`` or ``None`` if no part has completed folds yet.
    """
    ids = None
    labels = None
    finite = None
    plain_parts, cent_parts, bias_parts, fold_parts = [], [], [], []
    seen_folds = set()
    for path in part_paths:
        p = Path(path)
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            part_folds = np.asarray(z["folds"], dtype=np.int64)
            if len(part_folds) == 0:
                continue
            part_ids = np.asarray(z["ids"], dtype=str)
            part_labels = np.asarray(z["labels"], dtype=str)
            part_finite = np.asarray(z["finite"], dtype=bool)
            part_plain = np.asarray(z["plain"], dtype=np.float64)
            part_cent = np.asarray(z["centered"], dtype=np.float64)
            part_bias = np.asarray(z["centered_bias"], dtype=np.float64)
        if ids is None:
            ids = part_ids
            labels = part_labels
            finite = part_finite.copy()
        else:
            assert np.array_equal(ids, part_ids), f"ids mismatch in {p}"
            assert np.array_equal(labels, part_labels), f"labels mismatch in {p}"
            assert part_finite.shape == finite.shape, f"finite shape mismatch in {p}"
            finite &= part_finite
        for f in part_folds.tolist():
            assert f not in seen_folds, f"duplicate fold {f} across parts"
            seen_folds.add(f)
        plain_parts.append(part_plain)
        cent_parts.append(part_cent)
        bias_parts.append(part_bias)
        fold_parts.append(part_folds)
    if not fold_parts:
        return None
    folds = np.concatenate(fold_parts, axis=0)
    order = np.argsort(folds, kind="stable")
    res = {
        "plain": np.concatenate(plain_parts, axis=0)[order],
        "centered": np.concatenate(cent_parts, axis=0)[order],
        "centered_bias": np.concatenate(bias_parts, axis=0)[order],
        "folds": folds[order],
    }
    save(out_path, ids, labels, res, finite)
    return res["folds"].tolist(), finite


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--assets", required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--deadline", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--folds", default="", help="Comma-separated fold indices, e.g. '0,1,2'")
    p.add_argument(
        "--parallel-gpus",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run folds in parallel across cuda:0 and cuda:1 "
        "(default: auto when --folds is omitted and >=2 GPUs are available)",
    )
    return p


def should_parallel(args, gpu_count):
    folds = parse_folds(args.folds)
    if len(folds) < 2 or gpu_count < 2:
        return False
    if args.parallel_gpus is not None:
        return bool(args.parallel_gpus)
    return not str(args.folds or "").strip()


def _kill_proc(proc):
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                return
    else:
        for sig, wait_s in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                proc.wait(timeout=wait_s)
                break
            except subprocess.TimeoutExpired:
                continue


def _file_sig(path):
    p = Path(path)
    if not p.is_file():
        return None
    st = p.stat()
    return (st.st_mtime_ns, st.st_size)


def _run_parallel(args, folds, log):
    shards = split_folds_for_gpus(folds)
    work_dir = Path(args.work)
    work_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.out).stem
    part_paths = [work_dir / f"{stem}.gpu{i}.npz" for i in range(len(shards))]
    for p in part_paths:
        for candidate in (p, Path(str(p) + ".tmp.npz")):
            if candidate.exists():
                candidate.unlink()

    popen_kwargs = {}
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    script = str(Path(__file__).resolve())
    procs = []
    log(
        "wemm4: starting 2-GPU parallel mode:",
        ", ".join(f"{dev}=folds {fs}" for dev, fs in shards),
    )

    prev_sigterm = None
    if hasattr(signal, "SIGTERM"):

        def _on_sigterm(_signum, _frame):
            raise SystemExit(143)

        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)

    try:
        for i, ((dev, shard_folds), part_path) in enumerate(zip(shards, part_paths)):
            cmd = [
                sys.executable,
                "-u",
                script,
                "--base",
                args.base,
                "--assets",
                args.assets,
                "--query",
                args.query,
                "--out",
                str(part_path),
                "--work",
                str(work_dir / f"gpu{i}"),
                "--batch",
                str(args.batch),
                "--deadline",
                str(args.deadline),
                "--limit",
                str(args.limit),
                "--device",
                dev,
                "--folds",
                ",".join(str(f) for f in shard_folds),
                "--no-parallel-gpus",
            ]
            procs.append((dev, shard_folds, subprocess.Popen(cmd, **popen_kwargs)))

        last_sigs = [None] * len(part_paths)
        while any(p.poll() is None for _, _, p in procs):
            time.sleep(1.0)
            sigs = [_file_sig(p) for p in part_paths]
            if sigs != last_sigs:
                last_sigs = sigs
                try:
                    merged = merge_parts(part_paths, args.out)
                    if merged is not None:
                        log(f"wemm4: checkpoint merged folds {merged[0]} -> {args.out}")
                except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                    log(f"wemm4: incremental merge deferred ({exc!r})")
    except BaseException:
        for _, _, p in procs:
            _kill_proc(p)
        try:
            merged = merge_parts(part_paths, args.out)
            if merged is not None:
                log(f"wemm4: saved partial folds {merged[0]} on shutdown -> {args.out}")
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
            log(f"wemm4: partial merge on shutdown failed ({exc!r})")
        raise
    finally:
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)

    codes = [(dev, p.wait()) for dev, _, p in procs]
    for dev, code in codes:
        if code != 0:
            log(f"wemm4: warning: worker {dev} exited with code {code}")

    merged = merge_parts(part_paths, args.out)
    assert merged is not None and len(merged[0]), f"no fold finished (worker exit codes: {codes})"
    merged_folds, finite = merged
    for p in part_paths:
        if p.exists():
            p.unlink()
    log(
        "wemm4: saved",
        args.out,
        "folds",
        merged_folds,
        f"non-finite rows {int((~finite).sum())}",
    )


def main():
    a = build_parser().parse_args()
    T0 = time.time()

    def log(*x):
        print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)

    folds = parse_folds(a.folds)
    import torch

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if should_parallel(a, gpu_count):
        _run_parallel(a, folds, log)
        return
    if a.parallel_gpus is True and gpu_count < 2:
        log(
            f"wemm4: --parallel-gpus requested but only {gpu_count} GPU(s) visible; "
            f"running on {a.device}"
        )

    frame = pd.read_csv(a.query, dtype={"id": str})
    assert frame.id.is_unique and len(frame)
    if a.limit:
        frame = frame.iloc[: a.limit]
    texts = frame.text.fillna("").astype(str).tolist()
    import transformers

    log(
        f"wemm4 [{a.device}]: folds {folds}, torch {torch.__version__}, "
        f"transformers {transformers.__version__}, "
        f"fla {'present' if importlib.util.find_spec('fla') else 'absent (Torch fallback)'}, "
        f"causal_conv1d {'present' if importlib.util.find_spec('causal_conv1d') else 'absent'}"
    )
    model = NativeWeMM4(a.base, a.assets, a.work, log=log, device=a.device)
    log(f"wemm4 [{a.device}]: backbone and heads built")
    res, finite = model.predict(
        texts,
        folds=folds,
        batch_size=a.batch,
        deadline=a.deadline or None,
        on_fold=lambda r, f: save(a.out, frame.id.values, model.labels, r, f),
    )
    assert len(res["folds"]), "no fold finished"
    save(a.out, frame.id.values, model.labels, res, finite)
    log(f"wemm4 [{a.device}]: saved", a.out, "folds", res["folds"].tolist())


if __name__ == "__main__":
    main()
