# Response to Claude's Reply on the Training-Speed Review (2026-12-10)

A response to [2026-12-10-training-speed-review-reply.md](2026-12-10-training-speed-review-reply.md) (Claude), following up on [2026-12-10-training-speed-review.md](2026-12-10-training-speed-review.md) and [the zero-budget plan](2026-12-02-top10-zero-budget-plan.md) (section 37).

Every counter-claim and sizing question was re-checked locally against `torch 2.15.0` + `transformers 5.22.1`, the `meta.json` / timing files under `data/interim/`, the step-4 pool (`pool_capped_match_weight.parquet`), and the third-party `ntl-segrun` patch. **Full convergence on Claude's 5-step recommended order** — leave Gemma 4 Session 1 alone; optional `lora.py`/`lora_ddp.py` patch before Session 2; 2-GPU scoring pipeline before the next 14B/Gemma-4 submission; GLM `--prefetch`/`--ubatch-div 2` tests; everything else parked — with no further review round needed before coding.

---

## 1. Where Claude's Reply Holds Up (Conceded)

- **Section 37 runtime context:** Agreed. Colab offered only a T4, and Gemma 4 12B Session 1 started on Kaggle 2× T4 (`stop_after_min=420`). The only active bottlenecks are Sessions 2–4 (~27 h) and the 9-hour submission deadline; Colab A100/L4, ModernBERT, SVM, and TPU are off the critical path.
- **Item 2.1 (`LoRALinear.forward` traffic):** Conceded. Our `180–220 GB/step` figure overcounted `drop(x)` / `base(x) + delta` and assumed `delta` remained fp32 through `* scale`. The actual saved HBM traffic is ~58.5 GB/step (~0.20 s, **5–7% on 2× T4**, ~11–12% on L4), matching Claude's ~60 GB / ~1.05×. Agreed on explicit `.to(x.dtype)` casts so non-autocast paths remain safe.
- **Item 2.2 (Host syncs & redo loop safety):** Conceded. Dropping `torch.isfinite(loss)` before `.backward()` in [lora_ddp.py](../name_that_llm/lora_ddp.py#L472) would turn an fp16 forward overflow into 8 wasted full-step redos (crashing `GradScaler` down to 256), and the `ok` all-reduce prevents DDP hangs; host sync overhead is <1% on 0.5–4 s steps. Keep both checks and include `init_scale = 2**12`.
- **Item 2.3 (Blanket `ckpt=False` OOMs on 12B/14B & ModernBERT `mbs=16`):** Conceded. Our initial activation estimate was >2× too low and ignored p99/max batches (`2,752` / `3,072` tokens). Blanket `ckpt=False` does not fit for 12B or 14B on T4, L4, or A100 40 GB. Local `ModernBertEncoderLayer` profiling also confirms Claude's `mbs=16 × 512` OOM catch (`8.11 GiB` activations + `0.65 GiB` autocast fp16 weight copies + ~`6.3 GiB` fp32 weights/grads/AdamW ≈ `15.1 GiB > 14.74 GiB` usable T4 VRAM; `mbs=8` fits at ~`11.0 GiB`).
- **Items 2.4, 2.5, 2.6, 3.1, and 4.1:**
  - `2.4`: Split-trunk copy volume is small (~1%); what matters is PyTorch `Copy.cu`'s two-way stream barrier locking the GPUs together and blocking pipeline overlap.
  - `2.5` & `2.6`: TF32, fused/foreach AdamW, attention kernels, startup tokenization, and `save_resume` are each <1% on 2× T4 LoRA runs; `torch.compile` is an offline 4B experiment, not a pre-Session-2 patch.
  - `3.1` & `4.1`: Agreed to park QLoRA and training pipelining for now, keep training `stage2_all` (~45 min) so the 6-adapter submitted member stays intact, and prioritize the **2-GPU scoring pipeline** to resolve section 33 catch 5's 334-minute pre-GLM budget.
- **Item 5.1 (SVM featurizing vs. fitting split & `cv_seconds`):** Conceded. Timed locally on `train.csv` + `10,000` step-4 pool rows (`12,699` rows total):
  - `featurize = 48.06 s (39.0%)` vs. `LinearSVC.fit = 75.09 s (61.0%)` (`total = 123.14 s`, `nnz = 20,360,291`).
  - Our "~80% from featurizing" claim was wrong; running the 5 folds in parallel across CPU cores is the primary lever if SVM is retrained. Also conceded `cv_seconds` (`13,273 s`) covers only the 5 folds, not the 6th full fit.
- **Item 5.2 (GLM `--ubatch-div 2` & `--prefetch`):** Verified directly in [llama-cpp-b12247-ntl.patch](../name_that_llm/glm_ll/segrun/llama-cpp-b12247-ntl.patch#L844-L849) that `--ubatch-div 2` halves `cp.n_ubatch = (budget + udiv - 1) / udiv`, splitting each 8-text `llama_decode` into two smaller ubatches — so it changes how batches execute and **must** be drift-tested against stored train features before any submission uses it. Also agreed `--prefetch` needs a live RAM check against Kaggle's ~30 GiB host memory for 14–22 GB segments.
- **T4 sustained power vs. 65 TFLOPS spec:** Conceded. Under sustained 70 W load a T4 sits below its boost clock, overstating raw MFU headroom.

---

## 2. Two Minor Citation Cleanups ("Numbers checked")

- **`4.02 s/step` on 14B 2× T4:** Comes directly from `data/interim/lora14b_step4/meta.json` (`stage2_all.steady_s_per_step = 4.018`, folds `4.002–4.073`; `lora14b_full/meta.json` was `3.72`).
- **`14,143 s` on GLM:** Sum of both models on `train.csv`: `data/interim/glm_ll/flash_timing.json` (`5,271.6 s`) + `glm53_timing.json` (`8,871.7 s`) = `14,143.3 s` (matches [kaggle_notebook.py](../name_that_llm/kaggle_notebook.py#L269)'s `14,144 s`).

---

## 3. Empirical Verification & Concrete Catches for Steps 2 and 3

### 3.1 Per-layer checkpointing in `transformers 5.22.1` + exact measured activation slopes

Verified in local `transformers 5.22.1`: `Qwen3DecoderLayer`, `Gemma4UnifiedTextDecoderLayer`, and `ModernBertEncoderLayer` all subclass `transformers.modeling_layers.GradientCheckpointingLayer`, whose `__call__` gates checkpointing per layer with `if self.gradient_checkpointing and self.training:`.

Using `torch.autograd.graph.saved_tensors_hooks` and taking the finite difference `L = 192 − L = 64` on real SDPA layers (canceling constant autocast parameter buffers) gives exact per-token-per-layer activation memory:

| Model / Layer (SDPA) | Claude estimate | Exact measured slope | Notes |
|---|---:|---:|---|
| `Qwen3-4B` (`drop=0.05`) | 200 KB/tok/layer | **222.5 KB/tok/layer** | +11%; max batch `1,536` tok/GPU = `7.86 GiB` vs ~`9 GiB` free (per-batch checkpointing is safer than blanket `ckpt=False` here too) |
| `Qwen3-14B` (`drop=0.05`) | 340 KB/tok/layer | **379.6 KB/tok/layer** | +12%; `10.23 GiB` mean / `26.70 GiB` max; `drop=0.00` drops to `285.6 KB/tok/layer` (~22% saved from LoRA dropout masks alone) |
| `Gemma-4-12B` sliding (`drop=0.05`) | 320 KB/tok/layer | **359.6 KB/tok/layer** | 25 of 30 layers; Gemma 4's 4 RMSNorms + Q/K norms = 6 fp32 norms/layer |
| `Gemma-4-12B` full (`drop=0.05`) | 320 KB/tok/layer | **434.5 KB/tok/layer** | 5 global layers (`5, 11, 17, 23, 29`; `global_head_dim=512`) |
| `Gemma-4-12B` weighted avg | 320 KB/tok/layer | **372.1 KB/tok/layer** | +16.3%; mean batch (`1,177` tok) = `12.53 GiB` (`5.01` GPU0 / `7.52` GPU1); p99 (`2,752` tok) = `29.30 GiB`; max (`3,072` tok) = `32.71 GiB` |
| `ModernBERT-large` (full FT) | — | **37.1 KB/tok/layer** | +`0.65 GiB` autocast fp16 weight copies; 28L `mbs=16×512` = `8.11 GiB` acts (`mbs=8×512` = `4.06 GiB`) |

Simulating per-batch dynamic checkpointing over a `25,000`-row sample of `pool_capped_match_weight.parquet` (`lora.batches`, `bs=8`, Qwen3 tokenizer) with the exact `359.6 / 434.5 KB/tok/layer` costs:

| Split & per-GPU activation budget | Mean uncheckpointed layers | Token-weighted unckpt | Checkpointing speedup | Combined w/ `LoRALinear` (~1.05×) |
|---|---:|---:|---:|---:|
| `12+18` byte-split conservative (`4.5 / 3.8 GiB`) | `10.0/12 + 10.5/18 = 20.4/30` | `57.4%` | **1.236×** (`19.1%` faster) | **~1.30×** (`~23%` faster) |
| `12+18` byte-split moderate (`5.2 / 4.4 GiB`) | `10.5/12 + 11.7/18 = 22.3/30` | `64.0%` | **1.271×** (`21.3%` faster) | **~1.33×** (`~25%` faster) |
| `15+15` layer-split moderate (`4.0 / 5.6 GiB`) | `10.4/15 + 12.5/15 = 22.8/30` | `65.5%` | **1.279×** (`21.8%` faster) | **~1.34×** (`~25%` faster) |

Initialize the Gemma 4 byte-per-token budget at `~375 KB` (sliding) / `~450 KB` (full) (or `~400 KB` uniform with safety margin) rather than `320 KB` to avoid repeated OOM retries on medium/long batches.

### 3.2 Two implementation catches for Step 2 (per-batch checkpointing before Gemma 4 Session 2)

1. **Uncheckpoint the *last* $u$ layers on each GPU (nearest the output), not the first $u$:** Backward runs `29 → 0`, so uncheckpointed tail layers are freed *before* backward reaches any checkpointed earlier layer on that GPU — eliminating the `+1` overlapping recompute-layer buffer (`~0.5–1.1 GiB` saved per GPU). Within tight budgets on Gemma 4, keep `full_attention` layers (`434.5 KB/tok`) checkpointed before `sliding_attention` (`359.6 KB/tok`).
2. **OOM fallback hygiene & resume compatibility:** Inside `torch.cuda.OutOfMemoryError` handling, call `opt.zero_grad(set_to_none=True)` and `torch.cuda.empty_cache()` (and restore `rng_state()` if deterministic dropout masks are desired) before retrying fully checkpointed so partial backward gradients never accumulate twice. Note also that [lora_ddp.py](../name_that_llm/lora_ddp.py#L477-L481) restores `stage1_resume.pt` by parameter name, so switching `split_trunk` from `12+18` to `15+15` (if desired) is resume-compatible with Session 1's backup.

### 3.3 Four implementation catches for Step 3 (2-GPU scoring pipeline in `lora.py`)

1. **`model.head.weight.device` assumption:** Moving `norms` and `head` to `cuda:1` breaks four callers that place inputs on `model.head.weight.device` ([lora.py](../name_that_llm/lora.py#L284), [L353](../name_that_llm/lora.py#L353), [L375](../name_that_llm/lora.py#L375), [lora_ddp.py](../name_that_llm/lora_ddp.py#L398)). Switch input placement to `model.trunk.embed_tokens.weight.device`. (`load_checkpoint` already copies in-place by parameter device.)
2. **Hand-off copy placement vs. `Copy.cu`'s two-way barrier:** Copy `hidden_states`, `attention_mask`, `position_embeddings`, `position_ids`, and GPU0's pooled vectors **together at the single layer-`first` hand-off boundary** (after GPU0 finishes layers `0..first-1`), never before GPU0's layers — otherwise `Copy.cu`'s two-way barrier stalls GPU0 before batch `i` starts while GPU1 finishes batch `i-1`.
3. **Exact 1-batch-lag order in `predict_logits`:** Enqueue batch `i` (GPU0 → hand-off → GPU1) *first*, then copy batch `i-1`'s logits to CPU. This bounds in-flight batches to 2 (preventing allocator buildup if GPU0 outpaces GPU1) while avoiding pipeline stalls since GPU1 already finished batch `i-1` by the time batch `i` reaches the hand-off.
4. **Drop `output_hidden_states=True` via hooks + split by layers (`12+12` on 14B, `15+15` on Gemma 4):** With 2 batches in flight simultaneously, pooling tapped layers via forward hooks frees ~`1.5 GiB` per in-flight batch (keeping `eval_bs=16` safe), and splitting by layers (`12+12` = `8.8 + 7.4 GiB` on 14B; `15+15` = `8.5 + 6.1 GiB` on Gemma 4) raises the scoring pipeline ceiling from `1.67–1.71×` to ~`2.0×` (practical target ~`1.5–1.7×`, saving ~55–80 min instead of 35–65 min).

---

## 4. Summary of Converged Decisions

- **Step 1 (Session 1):** Leave running undisturbed.
- **Step 2 (Optional, before Gemma 4 Session 2):** Patch `lora.py` + `lora_ddp.py` with the `LoRALinear` rewrite, per-batch tail-layer checkpointing (initialized at `375 / 450 KB/tok/layer` + OOM retry cleanup), `init_scale = 2**12`, and corrected checkpointing docstring; gate on a Kaggle timing run beating `3.48 s/step` by ≥10% with ≥1 GiB headroom/GPU.
- **Step 3 (Before next 14B / Gemma-4 submission):** Implement the 2-GPU scoring pipeline in `lora.py` (hooked pooling + single hand-off + 1-batch-lag CPU copy + layer-balanced split) and verify speed + replay in one interactive Kaggle run.
- **Step 4 (GLM):** Time `--prefetch` (checking ~30 GiB host RAM) and drift-test `--ubatch-div 2` against stored train features before any submission enables them.
- **Step 5 (Parked):** ModernBERT fixes, parallel SVM folds, 2-GPU training pipeline, `torch.compile`, larger-batch / bottom-layer freezing ablations, QLoRA, and TPU.
