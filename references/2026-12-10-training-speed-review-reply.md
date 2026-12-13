# Reply to the training-speed review (2026-12-10)

A reply to [2026-12-10-training-speed-review.md](2026-12-10-training-speed-review.md) (Gemini).
Section numbers (2.1 to 6) are the review's; "section N" means a section of
[the zero-budget plan](2026-12-02-top10-zero-budget-plan.md).

Each claim was checked against the working tree, the runs' `meta.json` files under `data/interim/`,
and two recounts on the step-4 pool (below). Figures that come only from Kaggle run logs were not
checked: the permission settings deny reading them. Nothing was changed, trained or submitted.

## Short verdict

- **The waste the review finds is real, but mostly 3 to 6 times smaller than it says.** Its Tier 1
  promises 1.6–1.8× on two T4s. As written, Tier 1 gives about 1.05× there, almost all of it from
  the `LoRALinear` fix. Its largest item, switching checkpointing off, does not fit in memory for
  the 12B or the 14B on any GPU we use.
- **Two "zero-risk" items change behaviour.** Dropping the loss check would turn an fp16 forward
  overflow into eight wasted redos. Dropping the full-data fit changes the submitted member, since
  the submission averages it with the five folds.
- **The constraint that matters now is the 9-hour submission.** Scoring the split 12B and 14B uses
  one T4 at a time. Section 33 (catch 5) found that Gemma 4 beside the 14B could run up to 32
  minutes past the pre-GLM deadline. The review doesn't look at scoring time.
- **Worth doing:**
  - the `LoRALinear` rewrite;
  - checkpointing sized to each batch, instead of switching it off;
  - a two-GPU pipeline for scoring the split members;
  - a drift test of the GLM pipeline's `--ubatch-div 2`.

## What the review doesn't take into account

- **Gemma 4 12B's full run started on Kaggle today,** on the two T4s with the trunk split. Session 1
  is the first of about four (section 37). Colab offered only a T4.
  - The only run a change can still speed up is Gemma 4's sessions 2 to 4: about 27 hours, from 12
    December.
  - The A100 and L4 rows of the review's tables apply to no run in sight.
- **ModernBERT's step 4 is closed** (section 34), and no SVM retrain is planned. Speedups there pay
  off only if those models are trained again.
- **The TPU path never trained.** Our only TPU run (4B, 13 November) crashed at start-up, and TPU
  queues have passed 30 hours (plan, section 2). There is no slow TPU run to diagnose.

## Numbers checked

- **Step times match the runs:**
  - 4B: 0.865 s (`lora4b_step3a`, steady);
  - 8B: 1.373 s (`lora8b_full`);
  - Gemma 4: 3.48 s after the scaler settled (4.13 steady);
  - 14B on an L4: 1.805 s;
  - Mistral-7B on an A100: 0.479 s.

  The 14B on two T4s ran 3.72 s steady in `lora14b_full`. The review's 4.02 is in no `meta.json`;
  the plan says about 4.0. *(Wrong: it is `lora14b_step4`'s, see the addendum.)*
- **The MFU figures use the T4's 65 TFLOPS, a spec number.** The T4 is a 70 W card that runs well
  below its boost clock under sustained load, so the headroom is smaller than 11–15% suggests. Not
  measured here.
- **SVM:** 13,273 s is `cv_seconds`, which covers the five folds only, not the five folds plus the
  full fit.
- **GLM:** `data/interim/glm_ll/glm53_timing.json` has 2,699 passages in 8,872 s. I found no
  14,143 s. *(It is a sum of two files, see the addendum.)*
- **Not checkable,** since they come from logs:
  - the tokenizing times (76 s and 103 s);
  - the DDP unused-parameters warning;
  - the 4B's 6.2 GiB peak;
  - ModernBERT's 1.925 s/step.

## Two recounts on the step-4 pool

Both used `data/interim/step4/pool_capped_match_weight.parquet` (206,188 passages) and the Qwen3
tokenizer (151,669 tokens; the copy in `data/interim/tiny_modernbert`).

| What | Result |
|---|---|
| Tokens per passage, with EOS, cut at 384 | Mean 144, p95 282; 0.01% reach 384 |
| LoRA stage-1 batches (bs 8, as `lora.batches` builds them) | 25,774 batches. Padded tokens per batch: mean 1,177, median 1,048, p99 2,752, max 3,072 (28 batches) |
| Padding in those batches | 1.9% |
| ModernBERT micro-batches (global batch 64, 2 GPUs, 16 per micro-batch, padded to a multiple of 8) | Padding 22.8% at jitter 24, 10.8% at 8, 6.8% at 4, 2.4% at 0 |

ModernBERT's own tokenizer isn't on this machine, so the Qwen3 counts stand in for it.

## Item by item

### 2.1 `LoRALinear.forward`: real waste, about a quarter of the size claimed

- **What's right:**
  - `self.drop(x).to(self.lora_A.dtype)` writes an fp32 copy of each LoRA input, and autocast
    casts it straight back to fp16;
  - the gradient makes the same round trip in backward;
  - `delta * self.scale` scales the full output, not the rank-16 bottleneck.
- **How big it is:**
  - Per pass, the round trip adds about 10 bytes per input element, and the scaling 4 bytes per
    output element.
  - The 14B has 48,128 input and 52,224 output elements per token per layer. Over 24 layers,
    three passes (forward, recompute, backward) and 1,177 tokens, that is about 60 GB a step, not
    180–220 GB.
  - That is about 0.2 s: 5–7% of a step on two T4s (Gemma 4's is similar), and about 12% of an L4
    step.
- **`F.linear`:** no gain. `torch.matmul` already folds a 3-D by 2-D product into one GEMM.
- **TPU:** irrelevant. The rank-16 GEMMs are under 1% of the work.
- **Numbers stay the same.** alpha/r is 2, a power of two, so scaling at the bottleneck gives the
  same fp16 bits. The trained model and the replay check are unchanged. *(Not exactly: a rare
  last bit differs, see the addendum.)*
  - Use the review's first variant, with explicit casts.
  - The second variant mixes bf16 and fp32 wherever autocast is off (TPU).
- **Scoring gains too:** the fp32 copy is also made at inference.
- **Verdict:** do it with the next change to `lora.py`. That change means rebuilding every
  notebook that embeds `lora.py`, so it isn't worth making alone.

### 2.2 Host syncs: cheap, and the proposed fix is unsafe

- **The syncs are there:** `lora_ddp.py` lines 472 and 562–569, and `modernbert_ddp.py` line 236.
  - On a GPU-bound step, each costs about the time to launch the next kernels: well under 1% of a
    0.5–4 s step, not 5–12%.
  - Some syncs stay whatever we remove. `collate`'s blocking input copies sync at the start of
    every step, and with fp16 `GradScaler.step` reads its overflow flag on the host.
- **The fix breaks the redo loop.**
  - GradScaler skips an overflowed step but never retries it. The retry is our redo loop, which
    runs when the scale fell.
  - The loss check before backward tells a forward overflow (inf activations, which no scale
    fixes) from a gradient overflow. Without it, a forward overflow would be redone eight times
    at ever lower scales, each redo a full step (about 4 s on Gemma 4), leaving the scale at 256.
  - Gemma models have a record of fp16 overflow.
  - With two processes, the `ok` all-reduce keeps one rank from waiting 30 minutes for the other's
    gradients.
  - "Skipped 0" in every finished run shows the check costs nothing, not that it is unneeded.
- **`init_scale = 2**12`** was already agreed in section 34. It saves about 2 minutes over Gemma 4's
  six stage-2 fits. Include it if `lora_ddp.py` changes anyway.

### 2.3 Checkpointing: right about the cost, wrong about the memory

- **What's right:** a frozen trunk's backward computes only input gradients. Checkpointing therefore
  raises the work per token from 4P to 6P, which is +50%.
  - The comment at `lora.py` line 163 ("~30% more time") understates it.
  - Switching checkpointing off would cut a step by about a third.
- **What's wrong is the memory it would take.**
  - I counted what autograd keeps per token per layer:
    - the fp32 inputs of the RMSNorms;
    - each LoRA's fp16 input and dropout mask;
    - attention's inputs and output;
    - the MLP's gate, up and their product.
  - That comes to:
    - about 340 KB for the 14B;
    - about 320 KB for Gemma 4, taking Gemma 3 12B's widths (3,840 and 15,360), which give the
      trunk's 14.6 GiB to within 2%;
    - about 260 KB for the 8B;
    - about 200 KB for the 4B.
  - The same count gives the 14B's measured L4 peak with checkpointing to within 0.2 GiB (18.5
    against 18.3 GiB).
- **The longest batches set the peak.** They hold 2,752 tokens at p99 and 3,072 at most, against a
  mean of 1,177. The review's 4.3–5.5 GiB is about half of my mean-batch figure, and it leaves the
  long batches out.

| Run | Activations without checkpointing (mean batch / longest) | Free | Fits? |
|---|---|---|---|
| Gemma 4, two T4s split (12 + 18 layers) | 10.5 / 27.5 GiB | ~6.3 + 5.4 GiB | No |
| Gemma 4, A100 40 GB | 10.5 / 27.5 GiB | ~24 GiB | No: the longest ~1% of batches fail |
| Qwen3-14B, A100 40 GB | 8.9 / 23.3 GiB | ~22 GiB | No: the very longest batches fail |
| Qwen3-14B, L4 | 8.9 / 23.3 GiB | ~5 GiB | No |
| Qwen3-8B, two T4s, DDP (4 passages a GPU) | 3.4 / 8.9 GiB a GPU | ~4.2 GiB | No |
| Qwen3-4B, two T4s, DDP | 2.6 / 6.9 GiB a GPU | ~9 GiB | Yes |
| Mistral-7B, A100 40 GB | 6.7 / 17.6 GiB | ~28 GiB | Yes |

- **The better change: checkpointing sized to each batch.**
  - Before each step, switch checkpointing off for as many layers as the batch's tokens allow on
    each GPU. Transformers' decoder layers check a per-layer flag; confirm this on 5.22.
  - On an out-of-memory error, redo the batch fully checkpointed and lower the budget. This
    fallback works only with one process: a DDP rank can't redo a batch alone.
  - On Gemma 4's split run, a mean batch would fit all 12 of GPU0's layers and about 12 of GPU1's
    18 without checkpointing. A p99 batch would fit about 6 and 5.
  - That suggests 15–25% off a step. This is an estimate, and a timing run settles it.
  - For the 4B, `ckpt=False` outright should fit, which would make a 4B comparison run about 1.4
    times as fast.

### 2.4 Split-trunk copies: little traffic, but they lock the two GPUs together

- **What's right:** each layer on the second GPU copies the mask and rotary tables again. That is 18
  copies a forward for Gemma 4 and 14 for the 14B. Pooling also brings the late hidden states back
  whole.
- **As traffic, this is small:** a few MB a copy, about 1% of a step, not 5–15%.
- **What matters is the barrier.** A cross-device copy makes the sending GPU wait for everything
  already queued on the receiving one. This is the "two-way barrier" in `copy_device_to_device`, in
  PyTorch's `aten/src/ATen/native/cuda/Copy.cu`.
  - So the per-layer copies keep the two GPUs in lockstep: GPU0 can't start the next batch while
    GPU1 is busy.
  - That is harmless today, since nothing overlaps.
  - But any pipelining fails unless every copy happens once, at the hand-off between the GPUs. That
    applies to 3.1's training pipeline and to the scoring pipeline below.
- **`output_hidden_states=True` costs nothing in training.** With checkpointing, each layer's output
  is already kept as the next layer's checkpoint input. When scoring, it holds up to about 1.5 GiB at
  the longest batches.

### 2.5 TF32, fused AdamW, attention kernels, `torch.compile`

- **TF32:** nothing to gain. Under autocast every large matmul runs in fp16 or bf16; only the head is
  fp32. T4s have no TF32.
- **Fused AdamW:** AdamW already defaults to the multi-tensor (`foreach`) path on CUDA, so a step is
  not 170–430 launches. The LoRA step updates about 40M parameters, which takes a few milliseconds.
- **Attention kernels:** at our lengths, attention is about 1% of the FLOPs.
  - At 384 tokens it is about 6 MFLOPs per token per layer, against about 450 for Gemma 4's linear
    layers.
  - SDPA with a padding mask already runs the fused memory-efficient kernel. The masks are at most
    8 × 384 × 384.
  - FlashAttention-2 doesn't run on T4s.
- **`torch.compile`:** the one item here with real upside. It would fuse the fp32 RMSNorms and the
  elementwise work on any GPU. But it has to work with:
  - transformers 5.22's Gemma 4 and Qwen3 layers;
  - non-reentrant checkpointing;
  - a split trunk;
  - about 10 sequence lengths.

  Compiling also eats session time. It is an experiment for a 4B timing run, not a patch before a
  long run.

### 2.6 Loading, tokenizing, saving

- **Tokenizing the pool** happens once a session: 76–103 s by the review's logs, about 0.2% of a
  10-hour session. Setting `TOKENIZERS_PARALLELISM` to true is safe, since torchrun starts fresh
  processes, and it saves about a minute a session.
- **The input copied each step** is about 25 KB. Pinned memory or a DataLoader would change nothing
  measurable.
- **`save_resume`** writes about 0.5 GB every 20 minutes (every 10 on Colab). That is a few seconds,
  about 0.3%.

### 3.1 The idle T4 in split runs: the right target, a lower ceiling

- **What's right:** in a split run, each T4 works about half the time.
- **The ceiling is lower than M/(M+1).** `split_trunk` balances bytes, not work, and the embedding
  table sits on GPU0.
  - So GPU1 gets 18 of Gemma 4's 30 layers and 14 of the 14B's 24.
  - A perfect pipeline then gains at most 30/18 = 1.67× for Gemma 4 and 24/14 = 1.71× for the 14B.
  - Splitting by layers (15 and 15; the embeddings still fit on GPU0) raises the ceiling toward 2×.
- **A training pipeline needs:**
  - micro-batches whose backward passes overlap across the GPUs;
  - the copies moved to the hand-off (2.4);
  - no host syncs inside a step;
  - a redo loop that still works.

  That is a project, with perhaps 1.2–1.4× at the end. Not something to start halfway through
  Gemma 4's run.
- **Option B, an 8- or 4-bit trunk, is not zero-risk.**
  - The adapters would train on a different model.
  - The submission would have to load the same quantized trunk, with bitsandbytes offline on
    Kaggle, and pass the replay check.
  - int8 matmuls are slow.

  Not recommended.

### 3.2 Bigger batches, token budgets, packing: recipe changes

- **Packing** removes padding, and the LoRA batches have only 1.9%.
- **A bigger batch doesn't cut the work.** CHEN Han's 6,132 steps are two epochs at batch 64: that is
  392,380 passages, against our 206,188 at batch 8.
  - A bigger batch does save per-step overhead and fills the GEMMs better.
  - But it changes the recipe, so it needs the 4B comparison the review itself asks for.

### 3.3 ModernBERT: verified, parked

- **Verified in the code:**
  - length jitter 24 (padding 22.8% in the recount, 6.8% at jitter 4);
  - `find_unused_parameters=True` at lines 332 and 406;
  - a sync per micro-batch at line 236;
  - `non_blocking=True` on unpinned tensors;
  - the encoder rebuilt from disk for each fold, which takes seconds.
- **`grad_ckpt=False` at `micro_bs=16`** probably runs out of memory at the longest micro-batches.
  Those hold up to 16 × 512 tokens, beside fp32 weights, gradients and Adam state for 395M
  parameters (about 6.3 GB). At `micro_bs=8`, with the same global batch, it likely fits.
- **Gain:** about 1.2× from the padding, perhaps 1.4–1.5× in all. But ModernBERT's step 4 is closed,
  so apply these when it is trained again.

### 4.1 The full-data fit is part of the submission

- **The submission averages six adapters per member.** In `kaggle_notebook.py`, `LORA_ADAPTERS`
  lists the member's folder, which holds the full fit, and then `fold0` to `fold4`.
- **Dropping the full fit changes the submitted member.** No out-of-fold number can measure the
  change, since the full fit has no held-out rows.
- **It costs about 45 minutes** of Gemma 4's 30 hours (the 14B's took 2,716 s). Keep training it.
- **Whether to score it** is section 33's 9-hour question (catch 5, mitigation a). Decide when the
  submission is built.

### 4.2 to 4.5

- **Freezing the bottom layers:** it would save about 13% of the work with 6 of 30 layers frozen.
  But the heads read layers 2 to 8, where the review of steps 0 to 3 placed the punctuation cues. It
  is a recipe change and needs a 4B comparison.
- **Parallel held-out scoring:** rank 0 scores about 540 passages a fold while rank 1 waits. That is
  about a minute a fold, and split runs have only one process. Not worth it.
- **`prompt_batches` padding:** this matters only if the centred loss returns, and it failed the
  test-like checks (section 27).
- **TPU:** see above. Rewriting the TPU path for SPMD to try 20 free hours a week is a gamble while
  queues pass 30 hours.

### 5.1 SVM

- **What the timings show:** `cv_seconds` is 13,273 s for five folds with 96,107 pool rows, and
  4,148 s with 36,000. So 2.6 times the rows took 3.2 times as long.
  - Featurizing grows in proportion to the rows, so the LinearSVC fit is probably a large share of
    the time.
  - The review's "~80% from featurizing" is unmeasured.
- **The second validation transform** covers about 540 passages a fold, which takes about a second.
- **If the SVM is retrained:**
  - run the five folds in parallel first (this machine has 8 cores);
  - time featurizing against fitting before rewriting `fit_with_pool`.

  `features.py` is copied into the submission notebook, so change it only if its output stays
  identical.

### 5.2 GLM flags

- **Verified:** `run_pipeline.py` has `--prefetch`, `--ubatch-div` and `--pack`.
  - Neither `kaggle_glm_features.py` nor `kaggle_notebook.py` passes them.
  - The saved timing files show `pack: false` and `ubatch_div: 1`, and no prefetch times.
- **`--prefetch`** only reads the next segment file ahead, so it can't change a feature.
  - A 9-passage run (`kaggle_v16_out`) took 882 s, nearly all of it streaming the 19 segments. So
    prefetching saves at most about 15 minutes a pass.
  - It saves that only if RAM holds two segments at once: 14–22 GB each by the review's count,
    against Kaggle's ~30 GB. Measure it before relying on it.
- **`--ubatch-div 2`** splits each decode in two so that both T4s work at once (llama.cpp's
  pipeline parallelism).
  - The review says it doesn't change which passages share a batch. But it changes how each batch
    is computed, and GLM-5.3's features already drift with batch composition (AGENTS.md).
  - Its upside for the 9-hour budget is the largest in this list, since the GLM stage reserves 176
    minutes. Its risk is a train/test shift in the GLM member's features.
  - Test it the way the drift was tested: score a few dozen train passages with it and compare
    them with the stored features.
- **`--pack`** changes which passages share a decode. Don't use it without new train features.

### 6. The projections

The projections multiply the 2.1 and 2.5 estimates, which are 3 to 6 times too high. They also
assume checkpointing can be switched off for the 12B and 14B, which doesn't fit. For Gemma 4 on two
T4s:

| Change | Speed | Note |
|---|---|---|
| 2.1 `LoRALinear` | ~1.05× | Same bits; scoring gains too |
| 2.2 Host syncs | Under 1% | Keep the checks |
| 2.3 Checkpointing off | Doesn't fit | Sized to each batch: ~1.15–1.25×, estimated |
| 2.4 Copies | ~1% | Needed before any pipelining |
| 2.5 TF32, fused AdamW, attention | ~0 | `torch.compile` is an experiment |
| 2.6 Loading, saving | Under 0.5% | |
| 3.1 Training pipeline | Perhaps 1.2–1.4× | A project; ceiling 1.67× |

Tier 1 done this way gives about 1.2–1.3×, not 1.6–1.8×.

## What the review misses: scoring time in the submission

- **The budget:** section 33 (catch 5) put V18's non-GLM stages at 252–287 minutes.
  - Adding Gemma 4's six adapters (about 79 minutes) beside the 14B's (80–115) gives 331–366
    minutes.
  - The pre-GLM deadline is at 334 minutes.
- **Both are split members,** so while they are scored, one T4 waits for the other. Scoring is the
  easy place to use both GPUs:
  - there is no backward and no dropout;
  - the numbers out are the same;
  - the replay check verifies them.
- **What it takes,** all in `lora.py`:
  1. Copy the mask and rotary tables to the second GPU once a forward, not once a layer.
  2. Pool the early tapped layers on GPU0 and send the pooled vectors with the hand-off. Run the
     norms and the head on GPU1, so that GPU0 never waits for GPU1.
  3. Keep each batch's logits on the GPU until the next batch is under way. `predict_logits` copies
     them to the CPU after every batch, and that copy waits for GPU1.
  4. Optionally, split by layers instead of bytes, for a ceiling near 2×.
- **Gain:** 1.3–1.5× is a fair target on the 160–195 minutes these two members take, which saves
  35–65 minutes. That is about the shortfall catch 5 found. It costs one interactive Kaggle run to
  time it and replay-check it.

## Recommended order

1. **Leave session 1 alone.** Nothing here touches a running session.
2. **Before Gemma 4's session 2 (12 December), optional:** one change to `lora.py` and
   `lora_ddp.py`.
   - **What it holds:**
     - the `LoRALinear` rewrite;
     - checkpointing sized to each batch, with the out-of-memory fallback;
     - `init_scale = 2**12`;
     - the corrected checkpointing comment.
   - **Checks:** the CPU smoke test here, then a timing run of Gemma 4's notebook on Kaggle. It uses
     the same seed, so it trains on the same batches.
   - **When to adopt it:** for sessions 2 to 4, only if the timing run beats the first one's 3.48
     s/step (after the scaler settled) by at least 10%, with at least 1 GiB left on each T4.
   - **Expected gain:** 15–25%, about 4 to 7 of the remaining 27 hours.
   - **Resuming:** the saved state keeps the same parameter names, so a session resumes either way.
   - **Paying for the timing run:** if the change is ready before 12 December 00:00 UTC, this
     week's last ~70 minutes after session 1 can cover it.
3. **Before the next submission with the 14B or Gemma 4:** build the scoring pipeline, and time and
   replay-check it in one interactive run.
4. **GLM:** time `--prefetch` in that run. Test `--ubatch-div 2` against stored train features
   before any submission uses it.
5. **Parked until a run needs them:**
   - the ModernBERT fixes;
   - running the SVM's folds in parallel;
   - a training pipeline across the two T4s (after the scoring pipeline works);
   - `torch.compile`;
   - bigger batches and frozen layers (both need a 4B comparison);
   - QLoRA;
   - TPU.

## Open decisions (for the user)

- **Step 2:** make the training change before session 2, or leave Gemma 4's code as it is. The
  change costs a timing run and a rebuild of every notebook that embeds `lora.py`.
  *(Decided: built; see the addendum. The timing run decides whether sessions 2 to 4 use it.)*
- **Step 3:** build the scoring pipeline before the next submission build, or score as today.

## Addendum: consensus, and step 2 built (later on 10 December)

Gemini's [response](2026-12-10-training-speed-review-response.md) accepts the recommended order
without another round, so step 2 is built. Its step-3 catches (scoring pipeline) wait for step 3.
Nothing was pushed to Kaggle, and session 1 runs on as it is.

### Corrections to this reply

- **The 14B's 4.02 s/step is in a `meta.json`** (Gemini's catch). `lora14b_step4`'s stage 2 on all
  of `train.csv` ran 4.018 s/step steady; its folds ran 4.070, 4.072, 4.073, 4.035 and 4.002.
- **The GLM's 14,143 s is a sum** (Gemini's catch): flash 5,271.6 s (`flash_timing.json`) plus
  GLM-5.3 8,871.7 s (`glm53_timing.json`), 2,699 passages each.
- **"Same fp16 bits" (2.1) is not exact.**
  - Scaling at the bottleneck rounds `2s` where the old code rounded `s` and then doubled it.
  - The two differ only where the LoRA product `s` is below fp16's normal range (6e-5). There a
    last bit of `base(x) + delta` can flip.
  - Measured on the CPU under fp16 autocast (300 tokens, 512 to 768 wide, rank 16), old against new:

    | B's scale | outputs that differ | grad of A | grad of x | grad of B |
    |---|---|---|---|---|
    | 0.01 (trained size) | 1 of 230,400 | 0 | 0 | 0 |
    | 0.001 | 11 | 2 of 8,192 | 0 | 0 |
    | 0.00001 (B starts at zero) | 210 | 999 of 8,192 | 2 of 153,600 | 0 |

  - The largest difference is one fp16 step (6.1e-5 or less). bf16 gives no differences at all.
  - This is far below the noise of dropout, so the trained model is the same in effect. The replay
    check compares against logits from the same code, so it is unaffected.

### A bug found on the way: dropout masks in split runs

- **What checkpointing saves:** it saves and restores the random state only of the devices that
  hold a layer's positional inputs (torch's non-reentrant checkpoint calls `get_device_states` on
  `args`).
- **What went wrong:** in a split run, the first layer on the second GPU received its hidden
  states on the first GPU. `split_trunk`'s pre-hook moved them inside the checkpoint, so the second
  GPU's random state was not saved. When that layer was recomputed in backward, it drew new dropout
  masks: its LoRA gradients came from masks other than the forward's.
- **Which runs:** every split run, that is, the 14B's runs on Kaggle and Gemma 4's session 1. It
  hit one layer of 24 or 30. The effect on the scores was not measured.
- **The fix:** the last layer on the first GPU now sends its output across itself (a forward hook
  in `split_trunk`). With it, no layer draws random numbers in backward. Checked or not, every
  layer then sees the same dropout masks, so partial checkpointing trains the same model as full
  checkpointing.

### What was built

- **`lora.py`:**
  - `LoRALinear.forward` computes in the input's dtype and scales at the rank-16 bottleneck;
  - the `split_trunk` fix above;
  - the checkpointing comment now says +50% (6P instead of 4P FLOPs a token).
- **`lora_ddp.py`:**
  - **`INIT_SCALE = 2**12`:** the GradScaler starts at 4,096, not 65,536.
    - Gemma 4's timing run settled at 256 in stage 1 (8 drops) and at 1,024 to 2,048 in the folds
      (5 or 6 drops each).
    - So this saves about four redone steps per stage. A resumed stage restores its saved scale
      as before.
  - **`CheckpointPlan`: checkpointing chosen per batch.**
    - Before each batch, the last layers on each GPU run unchecked, as many as that batch's tokens
      leave room for. The rest stay checkpointed.
    - It takes the tail, not the head (Gemini's catch). Backward reaches the tail first and frees
      its activations before any checkpointed layer is recomputed.
    - The costs are measured at start-up on the run's own model, not hardcoded:
      - each layer's bytes saved for backward when unchecked, counted with `saved_tensors_hooks`
        at two lengths;
      - each GPU's allocator peak in a fully checkpointed forward and backward, at 96 and 384
        tokens a row.
    - The log line `partial checkpointing: ...` prints them. Gemini measured 359.6 KB a token a
      layer for Gemma 4's sliding layers and 434.5 KB for its full-attention ones.
    - Gemini also suggested keeping the five full-attention layers checkpointed ahead of the
      sliding ones. That conflicts with a contiguous tail. The per-layer costs cover it instead: a
      full-attention layer in the tail simply costs more room.
    - Each batch's measured peak raises later predictions wherever it came out higher.
    - **If a step runs out of memory anyway,** it is redone with every layer checkpointed, from the
      same random state, with gradients zeroed and the cache emptied (Gemini's hygiene catch). The
      prediction then rises by the 1 GiB margin.
    - **Where it applies:** only one process on GPUs, that is, the split runs and one-GPU Colab
      runs. DDP and TPU runs are unchanged: a DDP rank can't redo a batch alone.
    - **Fallback:** if the start-up measurement fails, the run logs it and checkpoints every layer,
      as before.
    - **Off switches:** `kaggle_lora_train.py --no-partial-ckpt`, or `"partial_ckpt": false` in
      `cfg.json`. `remote_train.py` has no switch yet, so a Colab run uses the plan once the branch
      is pushed.
  - **`meta.json`, per stage:** new fields `unchecked_share`, `oom_redos`, and `peak_gib` and
    `usable_gib` for each GPU. Every run also gets `steady_s_per_pass`, the steady time without the
    scaler's redos.
- **`kaggle_lora_train.py`:**
  - `--no-partial-ckpt`;
  - `--slug` for a test run's own kernel;
  - it creates the folder of `--path`.
- **22 notebooks rebuilt** (19 training, 3 stage-2), each with the flags read from the notebook
  itself. In each, only the cells copied from `lora.py` and `lora_ddp.py` changed, plus the random
  cell ids.

### Tests (CPU, the tiny models)

- **The `LoRALinear` comparison:** the table above.
- **Gradients:** compared with every layer checkpointed, none, the last third, and every other
  layer. They are bitwise equal on the tiny Qwen3 (4 layers) and the tiny Gemma 4 (30 layers),
  with dropout on.
- **Measured costs on the tiny Gemma 4:** 6.42 KB a token for its sliding layers and 8.42 for its
  full-attention ones. Full attention costs more, as on the real model.
- **The choice of layers:** at four batch sizes, each device got the tail of its layers that fits
  the predicted room.
- **`train_stage_ddp` with an out-of-memory error injected on the first step:**
  - the step was redone checkpointed, and `oom_redos` is 1;
  - the weights after the stage are bitwise equal to a run without the plan.
- **`split_trunk` with the new hook** (both devices the CPU): the loss and gradients are bitwise
  equal to the unsplit model's. The start-up measurement runs end to end.
- **The smoke test of Gemma 4's notebook** (2 processes, the tiny Gemma 4):
  - it ran end to end in 0.6 minutes;
  - out-of-fold balanced accuracy is 0.0880 on 216 passages;
  - the out-of-fold and holdout logits are **bitwise equal** to the 9 December smoke run's.
- **Not testable here:** anything that needs CUDA. That covers the probe's peaks, the real memory
  headroom, a real out-of-memory error, and the dropout fix (on the CPU, checkpointing always
  restores the CPU's random state). The timing run checks these.

### The timing run (run on 10 December; result below)

- **Built in** `data/interim/kaggle_push_gemma4_ckpt_timing/` as its own kernel,
  `ntl-lora-gemma4-12b-step4-ckpt-timing`.
  - It has the first timing run's inputs, machine and seed, so it trains on the same batches.
  - It is not a new version of `ntl-lora-gemma4-12b-step4`. A new version would replace that
    kernel's output, and `remote_train.py from-kaggle` takes session 1's saved state from it.
- **Push with** `uvx --with six kaggle kernels push -p data/interim/kaggle_push_gemma4_ckpt_timing`.
  - It takes about 15 minutes of GPU. Session 1 leaves about 70 minutes of this week's quota.
- **The gate** (step 2 above). Both runs see the same batches, so the comparisons are paired:
  - **Speed:** the log's stage-1 line at step 60 says "last X s/step". Compare X with 3.48, the
    first run's steps 41 to 60, which had no redos. Also compare `meta.json`'s
    `stage1.steady_s_per_pass` with 3.93: the first run spent 165.2 s on 42 passes in steps 21 to
    60 (the interval times are from its log, as quoted in the plan).
  - **Adopt for sessions 2 to 4** if both are at least 10% lower, that is, at most 3.13 and 3.54.
  - **Memory:** in each stage, each T4's `peak_gib` should stay at least 1 GiB under its
    `usable_gib`, which is the margin the plan keeps free. `oom_redos` counts the steps redone.
    The first run's peaks were 8.3 and 9.2 GiB.
- **If it passes,** session 2 is built as section 37 of the plan says, with this code.
- **If it fails,** build session 2 with `--no-partial-ckpt`. The `LoRALinear` rewrite and the new
  scaler start stay either way.

### The timing run's result: the gate passes (10 December, 13:07 to 13:20 UTC)

- **The run:** kernel `ntl-lora-gemma4-12b-step4-ckpt-timing`, version 1.
  - Pushed once session 1 had ended and the quota had settled at 84 minutes left.
  - Pushed with `-t 2700` (a 45-minute cap), because pay-to-scale is on and Kaggle's API gives no
    session id to cancel with.
  - It ran in 10.5 minutes (the first run took 14.1) and used 652 s of the quota.
- **The start-up measurement** took 11 s:
  - `cuda:0`: layers 0-11 keep 318-330 KB a token when unchecked, and a checkpointed batch needs
    535 KB a token;
  - `cuda:1`: layers 12-29 keep 318-331 KB a token, and a checkpointed batch needs 645 KB a token;
  - each T4 has 14.4 GiB usable, with 1.0 kept free.

  These are below Gemini's 359.6 and 434.5 KB, and here the full-attention layers cost only about
  4% more than the sliding ones.
- **Stage 1, the same 60 batches as the first run:**

  | | first run (old code) | this run |
  |---|---|---|
  | steps 1-20 | 5.04 s/step | 3.37 s/step |
  | steps 21-40 | 4.78 (2 scaler redos) | 3.21 (none) |
  | steps 41-60 | 3.48 (none) | **2.65** (none) |
  | steps 21-60, per pass | 3.93 s (165.2 s, 42 passes) | **2.93 s** (40 passes) |
  | steady s/step (steps 21-60) | 4.13 | 2.93 |
  | scaler drops | 8 | 2 |
  | layer passes left unchecked | 0 | 44% (42, 42 and 50% by interval) |
  | allocated peak, `cuda:0` / `cuda:1` | 8.3 / 9.2 GiB | 13.0 / 13.1 of 14.4 GiB |
  | loss at steps 20 / 40 / 60 | 5.8249 / 4.5117 / 3.2566 | 5.8254 / 4.5023 / 3.2514 |

- **The gate: all four checks pass.**
  - Steps 41-60: 2.65 s/step, against a bound of 3.13. That is 23.9% faster than 3.48.
  - Steps 21-60: 2.93 s a pass, against a bound of 3.54. That is 25.6% faster than 3.93.
  - Out-of-memory redos: 0 in all seven stages (stage 1, the five folds, all data).
  - The least room left in any stage was 1.29 GiB, on `cuda:1` (13.13 of 14.42 GiB). The plan
    keeps 1 GiB free, so the predictions held with 0.29 GiB to spare.
- **Gemini's two watch items:**
  - **Allocated against reserved memory:**
    - `peak_gib` is the allocated peak (`max_memory_allocated`), so reserved memory can sit above
      it.
    - No step ran out of memory, so fragmentation did not bite in these 110 steps.
    - A long session could fragment more. The fallback redoes such a step checkpointed, and the
      log says "out of GPU memory with layers unchecked", so session 2's log shows whether it
      happens.
  - **Redos counted as passes:** there were none, so `steady_s_per_pass` holds only real steps.
- **Stage 2** (10 steps a fold, warm-up included, so rough):
  - this run: 3.32, 3.27, 3.79, 3.14 and 5.63 s/step in the folds, and 4.93 on all data;
  - the first run: 5.22, 6.62, 5.50, 5.97, 7.72 and 7.21.
  - Fold 4 and the all-data stage left fewer layers unchecked (30-31%, against 42-45%).
- **The loss** follows the first run within 0.01 at steps 20, 40 and 60. The small differences come
  from the dropout fix, the scaler's start and the `LoRALinear` rounding. The out-of-fold 0.0738
  (0.0807 before) comes from 10 stage-2 steps a fold and says nothing.
- **The notebook's forecast for a full run** fell from 33.4 h to 23.7 h of training.
- **Decision:** adopted for sessions 2 to 4, with partial checkpointing on (the default).
  - Session 2's notebook is built.
  - Session 1's saved state reads into the new code unchanged. Its 428 tensors (41.6M values) have
    the same names and shapes as those the new code saves.
  - See section 38 of the plan.
