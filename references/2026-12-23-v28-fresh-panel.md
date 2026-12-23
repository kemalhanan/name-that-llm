# Fresh-passage test for V28

Built 2026-12-23. **Not run on a GPU yet:** the weekly quota is used up until 26 December 00:00 UTC. It is step 3 and 4
of `2026-12-23-v28-path-to-080.md`.

V28 inherited its blend weights from a pipeline with different members. To set them, we need passages that no member
was trained on. Two CC0 sets are newer than every checkpoint: kirderf/ntl-proxy-gens (rows from 12 December on) and
coltondowning/ntl-passages-non-claude-classes.

## Pieces

| File | What it does |
|---|---|
| `name_that_llm/fresh_panel.py` | builds the labelled test set |
| `name_that_llm/kaggle_fresh_panel.py` | builds the notebook: V28's cells up to the base ensemble, plus the saves |
| `name_that_llm/modeling/fresh_panel_tune.py` | rebuilds V28's decision from the saves, checks it, tunes the weights |
| `name_that_llm/fresh_panel_test.py` | CPU tests |

The panel has 6,958 passages, 713 prompts and 16 classes. Each prompt's answers are split into groups of one to four
(50% / 28% / 14% / 8% of passages), because joint readers gain from every extra answer. That mix is our assumption
about the hidden test, so the tuner also reports scores by group size.

The run also saves readers V28 does not have: both v23 versions, and V28's two readers with the answers in reverse order.

## Commands

    uv run python -m name_that_llm.kaggle_fresh_panel
    uv run python -m name_that_llm.fresh_panel_test
    uvx --with six kaggle kernels push -p data/interim/kaggle_push_v28_fresh_panel
    uvx --with six kaggle kernels output muhammadkemalhanan/ntl-v28-fresh-panel -p data/interim/v28_fresh_panel_out
    uv run python -m name_that_llm.modeling.fresh_panel_tune

Expected cost: about 8 GPU hours of the 45 a week. This is an estimate from V27c's practice run. Submit V28 first.

## Rules set before seeing any result

1. The rebuilt V28 decision must equal the kernel's on every passage.
2. Phi-4, Qwen3-14B and the 27B must score within 0.04 of 0.745 / 0.737 / 0.716 on kirderf's 12 classes. These are
   omerfarukmerey's figures, made the same way. Otherwise nothing is tuned.
3. Prompts are cut in two halves, and each half is scored with the weights tuned on the other. New weights are recommended
   only if that gain is at least 2 paired standard errors and no class loses more than 0.03 recall by the same test.
4. "extra" results need one or two more reader runs in the submission. Check the time budget before using them.

## Limits

- Claude Fable 5 and Qwen3.8-Max are in neither set, so a change that hurts them would not show.
- Gemini 3.7, both GLMs and Kimi K3 have 90 passages each, all at minimal reasoning effort.
- The late stages (GLM, GPT reader, Kimi, ATLAS, Flash) do not run. They may already make some of the same corrections,
  so a gain here can shrink in the full pipeline.
- GPU memory and run time have not been tested.
