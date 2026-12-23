# V28: fork of the public 0.766 Bi-Cluster pipeline

Written 2026-12-22. Built and tested on the CPU. Not pushed to Kaggle, not run on a GPU, not submitted.

## Why

V27b (0.749) forked the public pipeline when it stood at 0.754. The same line has since reached 0.766.
The scores below are the authors' own reports; we have not reproduced them.

| Notebook | Change | Public score |
|---|---|---:|
| lightningv08, V2 | Kimi weight 0.08, cross-family ATLAS review, Flash pair review (evereschen, via maratsaratov) | 0.758 |
| omerfarukmerey, V1 | five L24 LoRA readers replaced by two Bi-Cluster readers, share 0.7 | 0.764 |
| lightningv08 | the same readers at share 0.6, Kimi 0.08 | 0.766 |
| banany338, V39 (copied by ozertuu) | the same readers at share 0.6, Kimi 0.07 | 0.766 |

The two readers are Phi-4 and Qwen3-14B LoRAs by stupidxie, yangkuangou, derrickkwan and isahht
(`stupidxie/ntl-v24-assets`, CC0). Each reads up to four answers to one prompt together, without a causal
mask. On 1,460 passages newer than every checkpoint (kirderf/ntl-proxy-gens, 12 of 18 classes),
omerfarukmerey measured the base stage at 0.728 with the old readers and 0.768 / 0.779 / 0.777 with the
new ones at share 0.3 / 0.5 / 0.7. Claude Fable 5 and Qwen3.8-Max are not covered.

## What was built

`name_that_llm/kaggle_fork_bicl.py` takes lightningv08's notebook (sha256 `8c51ac14...`) and applies:

- the V27b and V27c changes, unmodified: one 8.5 h deadline for the late stages, a minimum time per stage,
  the GPT reader before Kimi, 7 min left for ATLAS, the base blend kept when native Q8 fails;
- **no stop when the 27B reader fails.** Upstream raises there and leaves no submission. V28 logs the
  failure and blends the other members;
- **a time limit for the three GPU readers of the base.** Upstream removed the 27B reader's 1.15 h cap. V28
  stops it 11,500 s before the late-stage deadline and each Bi-Cluster reader 9,000 s before it, which
  leaves room for native Q8 (4,300 s on the slowest run seen) and GLM (4,400 s minimum).

No weight, temperature or decision rule is changed. Five source cells differ from upstream, all by these edits.

## Time

| Step | V27c's slow practice run | V28 on the same machine |
|---|---:|---|
| Five L24 readers | 10,542 s (2.93 h) | removed |
| Two Bi-Cluster readers | - | about 30 min (omerfarukmerey's figure) |
| Base ensemble ends at | 22,296 s (6.19 h) | about 3.8 h (estimate) |
| GLM ends at | 30,194 s (8.39 h) | about 6.0 h (estimate) |

GLM would then have about 2.5 h to spare instead of 406 s. Kimi was killed after 8,274 s on that machine,
so it could still be cut there. omerfarukmerey's scored run took 6 h 37 min. The estimate leaves out two
costs: the 27B reader now copies its shards to local disk first and no longer truncates long passages.

lightningv08's V3 hit the 9 h limit, so the upstream line still times out sometimes.

## Tests

`uv run python -m name_that_llm.fork_bicl_stage_test`: 17 cases, all passing in under 2 min. They run V28's
own late-stage cells with stub workers (full run; refused, cut and crashed stages), with the cross-family
and Flash reviews included, and the end of infer.py with a failing native worker, a 27B reader that runs
out of time and a failing Bi-Cluster reader. **Not tested:** the real readers, GPU memory, disk speed and
real stage times. `--practice` builds the timing kernel for that.

## Inputs and licences

Two inputs are new against V27b: `stupidxie/ntl-v24-assets` (CC0) and
`jagatkiran/microsoft-phi-4/transformers/nyxkrage-uploaded/1`. The Kaggle page of that Phi-4 copy names the
Microsoft Research License ("msrla"), which restricts commercial use. Microsoft later released Phi-4 under
MIT, as far as we know; check this before relying on V28 for a prize.

## Dropped: a Gemini 3.7 / 3.8 specialist

It was proposed again on 2026-12-22 and dropped: `reports/phase2_modernbert_eval.json` already has a 5-fold
Gemini-Flash specialist that changed the blend by -0.0006, and omerfarukmerey's own changed only 1-2 answers.
The 27B reader's training data is undocumented; the new notebook gives it 0.716 alone on fresh passages.
