# Training Time Optimization Review (2026-12-10)

Across the training pipelines in this repository, **all neural runs currently operate at 11.5%–28.7% Model FLOPs Utilization (MFU)**, and the non-neural pipelines repeat redundant work across folds. Because 90%+ of compute is spent in Stage 1 of the large LoRA models (`14b-step4`, `gemma4-12b-step4`), the biggest wins come from fixing low-level PyTorch/LoRA/parallelism bottlenecks in `lora.py`, `lora_ddp.py`, and `modernbert*.py`, followed by batching and pipeline-architecture changes.

---

## 1. Measured Baseline & Roofline Diagnosis

Computing achieved vs. peak Tensor Core TFLOPs from the saved `meta.json` and Kaggle logs (using $6P$ FLOPs/token for frozen-base LoRA with gradient checkpointing: $2P$ fwd + $2P$ recompute + $2P$ backward $dX$; $8P$ for full-FT ModernBERT with checkpointing; mean passage length $\approx 152$–$155$ tokens on `step4` pool):

| Pipeline & Hardware | Active GPUs | Batch / Seq | Measured `s/step` | Achieved TFLOPS | Effective MFU | Peak VRAM (used / avail) |
|---|---:|---:|---:|---:|---:|---|
| `Qwen3-4B` 24L (`2× T4 DDP`) | 2 | `bs=8` (4/GPU) | `0.865` | 18.9 / 130 | **14.6%** | `6.2 / 15.0 GiB` |
| `Qwen3-8B` 24L (`2× T4 DDP`) | 2 | `bs=8` (4/GPU) | `1.373` | 24.9 / 130 | **19.2%** | ~11 / 15.0 GiB |
| `Qwen3-14B` 24L (`2× T4 split`) | **1 at a time** | `bs=8` | `4.020` | 15.0 / 130 | **11.5%** (23% of 1 GPU) | ~9 / 15.0 GiB/GPU |
| `Gemma-4-12B` 30L (`2× T4 split`) | **1 at a time** | `bs=8` | `3.480` | 15.6 / 130 | **12.0%** (24% of 1 GPU) | **`8.3 + 9.2 / 30 GiB`** |
| `Qwen3-14B` 24L (`Colab 1× L4`) | 1 | `bs=8` | `1.805` | 33.4 / 121 | **27.6%** | `18.3 / 24.0 GiB` |
| `Mistral-7B` 24L (`Colab 1× A100`) | 1 | `bs=8` | `0.479` | 89.4 / 312 | **28.7%** | ~16 / 40.0 GiB |
| `ModernBERT-large` (`2× T4 DDP`) | 2 | `bs=64` (`mbs=16`) | `1.925` | 17.6 / 130 | **13.6%** | ~9 / 15.0 GiB |
| `SVM CV` (`pool5500_w1`, CPU) | — | 5 folds + full | `13,273 s` (`3.7 h`) | — | Single-core, 6× refeaturize | — |
| `GLM-5.3` train (`2× T4`) | 2 | `seq_batch=8` | `14,143 s` (`3.9 h`) | — | No prefetch/pack/pipeline | — |

---

## 2. Tier 1 — Drop-In Optimizations (Zero Accuracy / Replay Risk)

These preserve identical training math and checkpoint layout (`lora_classifier.safetensors` / `model.safetensors`), requiring no new dependencies.

### 2.1 Fix `LoRALinear.forward` wasted FP32 activation round-trip & post-`B` scaling
**Where:** [lora.py](../name_that_llm/lora.py#L46-L48)
```python
delta = self.drop(x).to(self.lora_A.dtype) @ self.lora_A.T @ self.lora_B.T
return self.base(x) + (delta * self.scale).to(x.dtype)
```
Verified against local `torch 2.15.0`:
1. `self.drop(x).to(self.lora_A.dtype)` allocates and writes the **entire** `(B, L, in_features)` tensor in **fp32** (up to `in_features = 17,408` on `down_proj`!), and then `torch.autocast` on `@` immediately downcasts it **back** to `fp16`/`bf16`. On every step across 168–224 wrapped projections × 3 passes (forward, checkpoint recompute, backward), this creates **~180–220 GB/step of wasted HBM traffic** on 14B/12B (~600–750 ms/step on T4/L4's 300 GB/s HBM!).
2. On TPU/XLA (where `autocast` is disabled), that cast actually forces both LoRA GEMMs onto fp32 instead of bf16 MXUs (~4× slower).
3. `delta * self.scale` multiplies the huge `(B, L, out_features)` output instead of the `(B, L, 16)` bottleneck (**~1,000× more elements**).
4. `x @ lora_A.T` runs batched/broadcast matmul instead of `F.linear` (which flattens to 2D cuBLAS TN GEMM).

**Fix:**
```python
def forward(self, x):
    w_a = self.lora_A.to(x.dtype)
    w_b = self.lora_B.to(x.dtype)
    delta = F.linear(F.linear(self.drop(x), w_a) * self.scale, w_b)
    return self.base(x) + delta
```
*(Or under CUDA `autocast`, plain `F.linear(F.linear(self.drop(x), self.lora_A) * self.scale, self.lora_B)` keeps fp32 master weights while casting only the tiny `16 × H` weights (~160 KB vs ~111 MB activations).)*  
**Estimated gain:** **1.15×–1.35×** across all LoRA runs (largest on T4/L4 where HBM bandwidth is 300 GB/s, and on 4B/8B where base GEMMs are smaller relative to activation traffic).

### 2.2 Eliminate 3–4 GPU→CPU synchronizations per step
**Where:** [lora_ddp.py](../name_that_llm/lora_ddp.py#L472), [lora_ddp.py](../name_that_llm/lora_ddp.py#L562-L570), [modernbert_ddp.py](../name_that_llm/modernbert_ddp.py#L236)
- `lora_ddp.py:472` calls `if torch.isfinite(loss):` **before** `.backward()` — forcing a full `cudaStreamSynchronize` stall between forward and backward on every single micro-batch.
- `lora_ddp.py:562–569` then calls `torch.isfinite(sub_loss)`, `sub_loss.item()`, and `ok.item()` — **3 more host syncs per step**, even on **bf16 (Colab L4/A100)** where fp16 overflow cannot occur, and even though `skipped == 0` across every completed run on disk.
- `modernbert_ddp.py:236` calls `float(loss.detach().cpu())` **inside the inner gradient-accumulation loop**, stalling the GPU between micro-batches.

**Fix:**
- Accumulate `run_loss` as a **GPU scalar tensor** (`run_loss += loss.detach()`) and call `.item()` only every `log_every` steps (like the XLA branch already does at [lora_ddp.py](../name_that_llm/lora_ddp.py#L610)).
- Drop `if torch.isfinite(loss):` and the `ok` all-reduce: on bf16, overflow does not occur; on fp16, `GradScaler` already detects inf/NaN gradients in fused CUDA kernels during `scaler.unscale_()` / `scaler.step()` and safely skips/retries the step without breaking forward→backward pipelining.
- Also lower `GradScaler(init_scale=2048.0)` on fp16 ([lora_ddp.py](../name_that_llm/lora_ddp.py#L432)) to avoid 5–8 wasted full-step redos at the start of every stage/fold on Gemma 4 / 14B.

**Estimated gain:** **5–12%** (higher on fast steps like A100 `0.48 s/step` and ModernBERT).

### 2.3 Disable or selectively apply gradient checkpointing where VRAM sits empty
**Where:** [lora.py](../name_that_llm/lora.py#L156), [lora.py](../name_that_llm/lora.py#L163-L166), [kaggle_modernbert_train.py](../name_that_llm/kaggle_modernbert_train.py#L185)
- A key subtlety in the code comment (`lora.py:163`, *"~30% more time"*): `+33%` is for **full fine-tuning** ($8P / 6P$). For **frozen-base LoRA**, backward computes only $dX$ (not $dW_{\text{base}}$), so gradient checkpointing raises compute from $4P \to 6P$ — a **+50% FLOP and weight-read penalty** (turning it off cuts step time by **~30–33%**!).
- Yet `ckpt=True` is hardcoded on GPU even when huge VRAM is free:
  - **A100 40 GB** (`14b-step4`, `gemma4-12b-step4`, `mistral7b`): **23–25 GiB free** after weights. Full activations at `bs=8` (~1.2k tokens) take only **~4.3–5.5 GiB** (once `LoRALinear` stops duplicating fp32 activations). **`ckpt=False` fits easily with >15 GiB spare!**
  - **2× T4 DDP `Qwen3-4B`** (`6.2 / 15 GiB`) and **2× T4 split `Gemma-4-12B` / `Qwen3-14B`** (`8.3 + 9.2 / 30 GiB`): **6–9 GiB free per GPU** — enough for **`ckpt=False`** at `bs=8` (or checkpointing only every 2nd/3rd layer to keep peak memory under 13 GiB on longest 384-token batches!).
  - **Colab L4 24 GB** (`14b` `18.3 GiB`, `gemma4` `~17 GiB`): **~6–8.5 GiB free** — supports **selective/partial checkpointing** (checkpointing ~50–60% of layers instead of 100%, saving ~15–20% FLOPs!).
  - **`ModernBERT-large` on 2× T4** (`395M` params = `6.4 GiB` weights+grads+AdamW, `8.6 GiB` free): activations at `micro_bs=16` take only **~2.5 GiB** — **`grad_ckpt=False` fits directly** and saves **~25% FLOPs**!

**Fix:** Make checkpointing configurable by fraction (`ckpt_every` / `ckpt_layers` or `ckpt=False` when VRAM headroom allows) instead of all-or-nothing `True`.  
**Estimated gain:** **1.35×–1.48×** when `ckpt=False` (A100, 4B, ModernBERT, split-T4); **1.15×–1.22×** with partial checkpointing (L4).

### 2.4 Fix `split_trunk` redundant PCIe transfers (36×/step) & 3D hidden-state gather
**Where:** [lora.py](../name_that_llm/lora.py#L86-L93), [lora.py](../name_that_llm/lora.py#L196-L202)
1. `split_trunk` registers `_to_device(..., device2)` as a forward pre-hook on **every** layer `i >= first` (14 layers on 14B, 18 layers on Gemma 4). Because `Qwen3Model.forward` and `Gemma4UnifiedTextModel.forward` construct `attention_mask`, `position_embeddings = (cos, sin)`, and `position_ids` once on `cuda:0` and pass those same `cuda:0` tensors into every layer in the loop (`transformers/models/gemma4_unified/modeling_gemma4_unified.py:648-657`), the hook **re-copies them over PCIe 14–18× in forward + 14–18× in checkpoint recompute = 28–36 redundant cross-GPU transfers per step**.
2. In `extract_features` (`lora.py:199`), `hs[l].to(m.device)` copies the **entire 3D `(B, L, H)` hidden states** (~65 MB across 4 layers on 14B) from `cuda:1` back to `cuda:0` *before* mean-pooling, instead of pooling on `cuda:1` and transferring only the 2D `(B, H)` vectors (**~155× less PCIe traffic** in forward and backward!).
3. Passing `output_hidden_states=True` ([lora.py](../name_that_llm/lora.py#L174), [modernbert.py](../name_that_llm/modernbert.py#L84)) retains all 25–37 `(B, L, H)` layer tensors until the end of the forward pass instead of hooking only the 4–8 tapped layers and pooling immediately.

**Fix:** Cache the `device2` copies of `attention_mask` / `position_embeddings` / `position_ids` once per forward at layer `first` (keyed by tensor `id` or stored on the trunk during `forward`), and pool tapped layers on their own device via lightweight forward hooks.  
**Estimated gain:** **5–15% faster + ~1–2 GiB lower peak VRAM** on `split_trunk` runs (and lower VRAM on all LoRA/ModernBERT runs).

### 2.5 Enable `fused=True` AdamW, `allow_tf32=True`, `torch.compile`, and `flex_attention`
**Where:** [lora_ddp.py](../name_that_llm/lora_ddp.py#L335-L340), [lora_ddp.py](../name_that_llm/lora_ddp.py#L415-L417), [modernbert_ddp.py](../name_that_llm/modernbert_ddp.py#L157), [lora.py](../name_that_llm/lora.py#L119-L120)
- **TF32:** `lora_ddp.py` never sets `torch.backends.cuda.matmul.allow_tf32 = True` or `torch.backends.cudnn.allow_tf32 = True` (only `modernbert_ddp.py:282` does). Free speedup on L4/A100 for fp32 head/norm ops.
- **Fused AdamW:** `0` uses of `fused=True` in the entire repo. Passing `fused=True` (when on CUDA; PyTorch 2.x supports multi-device parameter lists too, or enable on single-device/DDP) fuses 170–430 per-parameter kernel launches into 1 kernel per step (especially big on ModernBERT's 395M full parameters and 25,774 LoRA steps).
- **`torch.compile` + bucketed lengths (Colab L4 / A100):** PyTorch 2.15 + Triton is already locked in `uv.lock`. Rounding batch sequence lengths up to multiples of 32 or 64 (`pad_to_multiple_of=32`, only ~8–10 shapes total, <4% extra padding) and compiling each decoder layer (`torch.compile(layer, dynamic=False)` or `torch.compile(trunk, dynamic=True)`) fuses RMSNorm, RoPE, SwiGLU/GeGLU, residual adds, and LoRA projections — cutting the elementwise HBM traffic that currently holds L4/A100 at 28% MFU.
- **Attention backend (`flex_attention` / `flash_attention_2` on L4 & A100):** Verified in local `transformers 5.22.1` that `Qwen3Model`, `Gemma4UnifiedModel` (`transformers/models/gemma4_unified/modeling_gemma4_unified.py:538-543`), and `ModernBertModel` all set `_supports_flash_attn = True` and `_supports_flex_attn = True` (and Gemma 4 has **no** logit softcapping!). Under default `"sdpa"`, **every padded batch** AND **all 25 of Gemma 4's `sliding_attention` layers** (`transformers/models/gemma4_unified/modeling_gemma4_unified.py:633`) materialize dense 4D masks `(B, 1, L, L)` and disable FlashAttention. Switching to `attn_implementation="flex_attention"` (built into PyTorch 2.15, zero extra installs) or `"flash_attention_2"` on L4/A100 keeps attention fused and avoids 4D mask traffic.

**Estimated gain:** **1.25×–1.55×** on Colab L4/A100 (`torch.compile` + `flex_attention` + `fused=True` + `TF32`); **~5–10%** on T4 (`fused=True` alone, since T4 lacks FA2/TF32).

### 2.6 Fix Data Loading, Pinned Memory, Tokenization, and Async Checkpointing
**Where:** [lora.py](../name_that_llm/lora.py#L255-L262), [lora_ddp.py](../name_that_llm/lora_ddp.py#L400), [lora_ddp.py](../name_that_llm/lora_ddp.py#L490-L506), [kaggle_lora_train.py](../name_that_llm/kaggle_lora_train.py#L281), [remote_train.py](../name_that_llm/remote_train.py#L144)
- **`TOKENIZERS_PARALLELISM='false'` stalls startup/resume by 75–103 s:** Logged directly in `ntl-modernbert-large-step4.log` (`103 s` to tokenize 206k rows) and `ntl-lora-gemma4-12b-step4.log` (`~76 s`). Because `lora_ddp.py` and `modernbert_ddp.py` spawn processes cleanly before tokenizing (not `fork()` after tokenizing), Rust fast tokenizers can run multi-threaded (`TOKENIZERS_PARALLELISM='true'`) safely — cutting tokenization from ~90 s to ~8–12 s! Even better: save/cache tokenized `ids` (or in `MODE == "timing"` slice the pool *before* tokenizing all 206k rows!), and pre-tokenize `train.text` once instead of 6+ times across folds.
- **Synchronous `tok.pad` + unpinned H2D copies:** Replace `tok.pad` with a lightweight NumPy/PyTorch `DataLoader(..., num_workers=2, pin_memory=True, prefetch_factor=2)` (or a 1-thread background prefetch queue writing into pinned memory) and `.to(device, non_blocking=True)`. Move `y` to GPU once (as `lora.py:287` does, unlike `lora_ddp.py:441` which copies `y[sub]` synchronously every micro-batch).
- **Async resume saves:** `save_resume` ([lora_ddp.py](../name_that_llm/lora_ddp.py#L490-L506)) stalls GPU training while serializing ~500 MB of model + AdamW state every 10 min on Colab; cloning state to CPU and writing in a background thread eliminates the stall.

---

## 3. Tier 2 — Parallelism & Hardware-Architecture Refactors (Biggest Structural Gains)

### 3.1 Eliminate the 50% Idle Bubble in `split_trunk` on Kaggle 2× T4 (12B–14B)
**Where:** [lora.py](../name_that_llm/lora.py#L75-L93), [lora_ddp.py](../name_that_llm/lora_ddp.py#L558-L565)

On Kaggle 2× T4, `14b-step4` and `gemma4-12b-step4` run `split=True` with `world=1` and a single batch of 8. While `cuda:0` executes layers `0..11`, `cuda:1` is **100% idle**; while `cuda:1` executes layers `12..29`, `cuda:0` is **100% idle** (same in backward). Half of the Kaggle GPU hardware sits unused for 30 hours.

Two clean ways to unlock both T4s:
1. **Option A — 2-Stage GPipe / 1F1B Pipelining (Zero accuracy risk, exact fp16, zero new deps):**
   - Split a step into $M$ micro-batches (e.g., `bs=16` or `32` as $M = 4$ or $8$ micro-batches of 4), running `cuda:0` and `cuda:1` concurrently on separate CUDA streams: while `cuda:1` computes micro-batch $m$, `cuda:0` computes micro-batch $m+1$ (and overlaps backward similarly).
   - Pipeline efficiency jumps from **$50\% \to M/(M+1)$** (`80%` at $M=4$, `89%` at $M=8$) — a **1.55×–1.75× wall-clock speedup** on Kaggle 2× T4 with bit-equivalent fp16 weights and identical inference checkpoints.
2. **Option B — 8-bit / 4-bit Frozen Base Weights (QLoRA) + Full 2-GPU DDP:**
   - The base trunk is **frozen**. Quantizing frozen weights to 8-bit (~7.5–8.3 GiB) or 4-bit NF4 (~4.2–4.6 GiB) shrinks 14B and Gemma 4 12B to fit on **one** 15 GiB T4, completely eliminating `split_trunk` and enabling full **2× T4 DDP** (both GPUs 100% busy + larger batches).
   - *Trade-offs to test carefully:* requires `bitsandbytes` (needs internet on or wheel dataset on Kaggle; trivial on Colab), NF4 on-the-fly dequantization adds overhead at large batches on T4 (check net gain in `MODE='timing'`), and merging/loading a QLoRA adapter onto an fp16 base at inference introduces a small quantization shift that must pass the replay check (`--replay-rows 24`).

### 3.2 Dynamic Token-Budget Batching & Sequence Packing (Padding-Free Training)
**Where:** [lora.py](../name_that_llm/lora.py#L226-L242), [kaggle_lora_train.py](../name_that_llm/kaggle_lora_train.py#L530), [remote_train.py](../name_that_llm/remote_train.py#L102)

Every LoRA variant inherits `bs = 8` from the very first single-T4 `4b` notebook. Look at what fixed `bs = 8` does on the actual passage-length distribution (Q05 = 45 words / ~60 tokens, Q25 = 67 words / ~90 tokens, median = 101 words / ~136 tokens):
- On **2× T4 DDP**, each GPU gets `4` passages — on the shortest 25% of batches that's only **240–360 tokens/GPU**, falling right near/below the T4 compute ridge point (~217 FLOPs/byte) and triggering **25,774 PCIe DDP AllReduces** (~140–168 MB each over non-NVLink PCIe!) and 25,774 optimizer steps.
- On **Colab L4** (ridge point ~403 FLOPs/byte) and **A100** (108 SMs needing large M-dimension tiles), `bs = 8` severely under-occupies the GPU.
- **Meanwhile, CHEN Han's strongest model (`Q8` in [study.json](../data/external/native_q8/study.json#L19), `0.6516` plain / `0.6817` centered)** trained Stage 1 at **`warmup_effective_batch = 64`** (`adapter_lr = 2e-4`, `6,132` steps instead of `25,774`).

**Fix:**
1. **Dynamic token-budget batching** (`max_tokens = 4096`–`6144` per GPU, or `bs = 32`–`64` with micro-batching / `no_sync()`): short 60-token passages batch 64+ at a time (keeping every GEMM compute-bound), while long 300-token passages batch 16–20 (no OOM spikes), cutting optimizer steps and DDP PCIe AllReduces by **4×–8×**. *(Requires scaling `lr_lora` from `1e-4` → `1.5e-4`–`2e-4`, matching CHEN Han's `study.json`, validated once on 4B.)*
2. **Sequence packing (padding-free `B = 1, L = 4096–8192`):** Concatenating multiple passages into a single 1D packed sequence with block-diagonal attention masks (`flex_attention` or `flash_attention_2` `cu_seq_lens_q` — natively supported by `Qwen3`, `Gemma 4`, and `ModernBERT` in `transformers 5.22.1`) + segment-ID mean-pooling (`scatter_add` / `index_add_`). Eliminates **100%** of padding and **eliminates shape-change recompilations** for `torch.compile` (every single step has the exact same static shape `(1, 4096)`!).

### 3.3 ModernBERT-Large Specific Quick Wins (currently `3.82 h`, 13.6% MFU)
**Where:** [modernbert.py](../name_that_llm/modernbert.py#L111-L137), [modernbert_ddp.py](../name_that_llm/modernbert_ddp.py#L157-L465)

Every single one of these is a direct, verified bug/inefficiency in the ModernBERT trainer:
1. **Length jitter `std = 24.0` wastes 27.8% of all compute on pad tokens** ([modernbert.py](../name_that_llm/modernbert.py#L131)): measured directly on `pool_capped_match_weight.parquet` (`25.5%` raw, `27.8%` with mult-8 padding). Tightening jitter `24.0 → 4.0` (or using `lora.py`'s chunk-sort) slashes padding overhead to **~5–6%** — an immediate **~20% speedup**!
2. **`find_unused_parameters=True` in DDP** ([modernbert_ddp.py](../name_that_llm/modernbert_ddp.py#L332), [L406](../name_that_llm/modernbert_ddp.py#L406)): the run log itself (`data/interim/modernbert_step4_dl/ntl-modernbert-large-step4.log:40`) warns that zero unused parameters exist and this forces an extra autograd-graph traversal on every single step. Set `find_unused_parameters=False` (or `static_graph=True`).
3. **`grad_ckpt=True` on a 395M model** ([kaggle_modernbert_train.py](../name_that_llm/kaggle_modernbert_train.py#L185)): fits easily in 15 GiB T4 with `grad_ckpt=False` (~9 GiB peak vs 15 GiB), cutting FLOPs by **25%**.
4. **Per-microbatch `.cpu()` sync** ([modernbert_ddp.py](../name_that_llm/modernbert_ddp.py#L236)), **non-fused AdamW on 395M params** ([L157](../name_that_llm/modernbert_ddp.py#L157)), **missing `pin_memory()`** (rendering `non_blocking=True` at [L223-L225](../name_that_llm/modernbert_ddp.py#L223-L225) a no-op), and **reloading encoder + `stage1` weights from disk 5× across folds** ([L399-L407](../name_that_llm/modernbert_ddp.py#L399-L407)) instead of restoring `stage1_state` in RAM like `lora_ddp.py` does.

**Combined ModernBERT speedup on 2× T4:** **~1.7×–2.2×** (`3.82 h` → **~1.7–2.2 h**).

---

## 4. Tier 3 — Foundational Training Recipe & Pipeline Optimizations

These change what is trained (so gate them with a quick 4B OOF check before applying to 12B–14B runs):

1. **Drop the redundant 6th Stage-2 fit (`stage2_all`):**
   - [lora_ddp.py](../name_that_llm/lora_ddp.py#L1155-L1234) trains a 6th adapter on 100% of `train.csv` after all 5 folds (`+17–20%` of Stage-2 training time: `45 min` on 14B/Gemma 4 on 2× T4). Neither CHEN Han (`Q8`/`WeMM4`) nor `ModernBERT` trains a 6th full-data model — the 5 folds already cover 100% of `train.csv`, `stage2_all` is unmeasured in OOF, and dropping it also frees **~13–19 min per member** inside the tight 9 h Kaggle submission budget (plan §33 Catch 5).
2. **Freeze the bottom $k$ transformer layers from LoRA (e.g., layers `0..5` of 24–30):**
   - Today, `add_lora` ([lora.py](../name_that_llm/lora.py#L51-L61)) puts LoRA on every layer starting at Layer 0, forcing backward $dX$ (and checkpoint recompute) all the way back to Layer 0.
   - If layers `0..k-1` have no LoRA (running under `torch.no_grad()` while still tapping their early-layer hidden states for the multi-depth head), backward stops at layer `k` — cutting **2/3 of the compute** on those bottom `k` layers (`~17–20%` total FLOPs saved when freezing the bottom 25–30% of layers, plus freeing VRAM so more of the remaining layers can run without gradient checkpointing!). Worth a cheap 4B ablation first to confirm no OOF drop.
3. **Parallelize Stage-2 fold validation across DDP ranks & fix `prompt_batches` padding (if centered loss returns):**
   - Rank 0 currently scores held-out folds alone while rank 1 blocks idle at `comm.barrier` ([lora_ddp.py](../name_that_llm/lora_ddp.py#L1039-L1144)). Sharding validation across ranks halves eval wall time (especially impactful if `fit_centered_head` scores train+val features).
   - If `prompt_batches` / `prompt_backward` ([lora_ddp.py](../name_that_llm/lora_ddp.py#L193-L278)) is ever revisited, sorting passages by length *within* each prompt before slicing into `micro_bs=6` cuts padding overhead from **70.9% → 25.4%** (~1.36× faster), and caching collated `(input_ids, mask)` between pass 1 and pass 2 avoids calling `collate()` twice ([L257, L272](../name_that_llm/lora_ddp.py#L257)).
4. **What is *not* worth chasing for LoRA Stage 1:**
   - Lowering `max_len` from `384 → 256` saves only ~3–5% of total tokens (median passage is ~136 tokens, p95 is ~302 tokens, 0% exceed 384) and risks losing closing-sentence style cues.
   - Dropping MLP LoRA (`gate/up/down`) alone does *not* cut frozen-base $dX$ FLOPs (backward still passes through MLPs to reach earlier attention LoRAs), though it would cut trainable params & DDP AllReduce bytes by ~3×; fixing `LoRALinear` + increasing `bs` captures almost all of that overhead without sacrificing MLP LoRA capacity.
5. **Re-evaluating Kaggle TPU v5e-8 (free 20 h/week quota, if queues clear):**
   - Look at why the TPU path ([lora_ddp.py](../name_that_llm/lora_ddp.py#L537-L552), [L687-L704](../name_that_llm/lora_ddp.py#L687-L704)) underperformed: it hardcoded `attn_implementation="eager"`, ran `bs=8` across 8 chips (**`bs=1` per chip**, starving 128×128 MXUs), ran `LoRALinear` in **fp32** (no autocast on XLA!), and replicated weights per chip instead of `FSDP`/`SPMD` across the **128 GB** combined HBM. Fixing `bs=64`, bf16 `LoRALinear`, and `SPMD` makes TPU viable for 4B–14B models at zero GPU/Colab cost (subject to Kaggle TPU queue wait times).

---

## 5. Tier 4 — Non-Neural Pipelines (SVM & GLM-5.3 Feature Extraction)

### 5.1 Local SVM CV Pipeline (`3.69 h` for `pool5500_w1` → target `< 30–45 min`)
**Where:** [modeling/train.py](../name_that_llm/modeling/train.py#L152-L160), [features.py](../name_that_llm/features.py#L41-L107)
1. **6× redundant featurization of the Open Pool:** `fit_with_pool` fits `TfidfVectorizer` (300k char 1–5-grams + word 1–2-grams) and `StyleFeatures` over all 36k–96k identical pool passages **6 separate times** (5 folds + final fit), even though the pool is 97% of the rows and never changes across folds! Precomputing raw `CountVectorizer` term counts + `StyleFeatures` for the pool once and combining with each fold's 2,160 `train.csv` counts (applying fold-exact IDF + L2 norm + `StandardScaler` so there is zero leakage!) eliminates **~80% of total CPU time**.
2. **Double validation transform:** [modeling/train.py](../name_that_llm/modeling/train.py#L154-L157) calls both `m.predict(X.iloc[va])` and `m.decision_function(X.iloc[va])`, re-featurizing validation texts twice per fold. Derive `oof[va]` directly from `decision_function.argmax(1)`.
3. **20 sequential pandas regex passes in `style_features`:** [features.py](../name_that_llm/features.py#L45-L59) runs 17 separate `.str.count(pat)` scans (most of which are literal single characters like `—`, `;`, `:`, `,`, `!`, `(`, `'`, `"`, where C-level `str.count` in one pass over texts is ~10–15× faster!).
4. **Zero parallelism:** `FeatureUnion(..., n_jobs=1)` ([features.py](../name_that_llm/features.py#L78)) and the 5-fold CV loop both run single-core.

### 5.2 GLM-5.3 Feature Extraction (`3.93 h` on `train.csv` & ~3 h inside submission)
**Where:** [kaggle_glm_features.py](../name_that_llm/kaggle_glm_features.py#L138-L141), [kaggle_notebook.py](../name_that_llm/kaggle_notebook.py#L360-L363)
- `glm_ll/run_pipeline.py` ([L142-L145](../name_that_llm/glm_ll/run_pipeline.py#L142-L145)) **already implements** `--prefetch` (overlaps reading the 14–22 GB GGUF segments from disk with GPU compute), `--ubatch-div 2` (2-GPU pipeline parallelism across both T4s instead of serial split-mid), and `--pack` (length-sorted packed decodes).
- Neither `kaggle_glm_features.py` nor `kaggle_notebook.py` passes any of them (all saved `*_timing.json` show `pack=False, ubatch_div=1, prefetch=False`).
- `--prefetch` and `--ubatch-div 2` do **not** alter which passages share a batch (preserving feature agreement with stored train features), and together cut ~30–45 min off both `train.csv` extraction and the tight 9 h submission budget. *(Check `--pack` separately against the 8-row replay check because GLM-5.3's sparse attention shifts slightly with batch composition.)*

---

## 6. Projected Speedups & Recommended Action Plan

Accounting for overlapping effects honestly (not naively multiplying every term):

| Target Run | Current Wall Time | With Tier 1 Only (Zero Risk) | With Tier 1 + Tier 2 |
|---|---|---|---|
| **Gemma 4 12B / Qwen3-14B on Colab A100** | ~6–7 h (~60–70 units) | **~3.2–4.0 h** (~1.7–1.9×) | **~2.0–2.6 h** (**~2.5–3.2×**, ~25 units) |
| **Gemma 4 12B / Qwen3-14B on Colab L4** | ~13–15 h (~45 units) | **~8.5–10 h** (~1.5×) | **~6.0–7.5 h** (**~2.0–2.3×**, ~20 units) |
| **Gemma 4 12B / Qwen3-14B on Kaggle 2× T4** | ~28–34 h (3–4 sessions) | **~16–20 h** (~1.6–1.8×) | **~10–13 h** (**~2.5–3.0×**, ~1 session!) |
| **Qwen3-4B / 8B on Kaggle 2× T4 DDP** | ~6–8 h | **~3.5–4.8 h** (~1.6–1.7×) | **~2.5–3.5 h** (**~2.0–2.5×**) |
| **ModernBERT-large on Kaggle 2× T4 DDP** | 3.82 h | **~2.0–2.3 h** (~1.7–1.9×) | **~1.7–2.0 h** (**~2.0–2.2×**) |
| **Local SVM CV (`pool5500_w1`)** | 3.69 h | **~25–45 min** (**~5–8×**) | — |

### Highest-ROI Sequence (Especially Before Launching Gemma 4 12B on Colab)
1. **Immediate ~30-minute patch before launching Gemma 4 12B on Colab** (all Tier 1, zero accuracy/replay risk, works identically on Colab A100/L4 and Kaggle fallback):
   - Fix `LoRALinear.forward` ([lora.py](../name_that_llm/lora.py#L46-L48)) to drop the fp32 activation copy, scale at rank `r`, and use `F.linear`.
   - Remove per-step host syncs (`torch.isfinite` / `.item()`) in [lora_ddp.py](../name_that_llm/lora_ddp.py#L472) & [L562-L570](../name_that_llm/lora_ddp.py#L562-L570), enable `allow_tf32=True`, `fused=True` AdamW, and `TOKENIZERS_PARALLELISM='true'`.
   - Allow `ckpt=False` on A100 (and partial layer checkpointing on L4 / split T4), plus optional `torch.compile` + `attn_implementation="flex_attention"` on Ampere/Ada GPUs (verify cleanly in `MODE='timing'`).
   - Optionally skip `stage2_all` (`skip_full=True`) to save 45 min of training and ~13 min of test inference.
2. **Next (before any future Kaggle 2× T4 12B–14B or ModernBERT run):**
   - Fix `split_trunk` cached cross-GPU metadata + on-device pooling + 2-stage GPipe micro-batch pipelining in `lora.py` / `lora_ddp.py`.
   - Apply the ModernBERT quick fixes (`jitter=4.0`, `grad_ckpt=False`, `find_unused_parameters=False`, `fused=True`, drop per-microbatch `.cpu()` sync, reuse model across folds).
   - Rebuild the notebooks that embed `lora.py`, `lora_ddp.py`, `modernbert.py`, and `modernbert_ddp.py` (`AGENTS.md` rule) and verify via CPU smoke test + `MODE='timing'`.
3. **Optional 4B ablation (~1–2 h on Kaggle):**
   - Validate dynamic token-budget batching (`bs=32/64` or sequence packing at `lr_lora=1.5e-4..2e-4`) and freezing bottom 6 layers so future Stage-1 runs get the full 2.5×–3.5× multiplier.
