# V27 parallel-agent brief (2026-12-19)

Goal: a V27 submission that scores above **0.720 public** (best so far: V25, 0.712).
Twelve agents work in parallel, one workstream each (`ws01` … `ws12`). This file holds the rules
they all share. Each agent's own task is in its prompt.

## Where things stand

- **V25 = 0.712 public** (best). TF-IDF-grouped OOF 0.7572, plain OOF 0.7424, mean drifted
  `testlike` 0.7451. Builder: `kaggle_notebook.py`. Notebook:
  `notebooks/kaggle_submission_v25_cal_14b_gemma4late_atlas4b_mbert18_q8_wemm4_tfidfgroup_pb115hybrid_soup_pipe.ipynb`.
- **V26 = 0.704 public.** V25 + A3b conformal top-k + A3a routed stacker. It scored OOF 0.7602
  (+0.003) and drifted 0.7463, but it **failed the OOD length/confidence shift** and lost 0.008
  on the board. Lesson: a +0.003 OOF gain is noise. Group-dependent steps have lost before
  (−0.006, −0.021).
- **V27 candidates tested so far are all null** (|Δ| ≤ 0.0004 BA): Gemma-4 early-abstention
  cascade, GLM w18 cap, DistPFN-T, DPL+LATTA TTA, and SPO / Style-CPC / DivEye
  (`reports/v27_rank1_rank5_eval.json`, `reports/v27_spo_diveye_eval.json`). Do not repeat them,
  and do not repeat the closed doors in `references/2026-12-14-major-error-clusters-plan.md` §2.
- In flight or finished but not judged:
  - ATLAS-8B GenCE 5-fold failed: `AssertionError: ATLAS 5-fold failed with codes [1]`,
    `data/interim/atlas_qwen8b_gence_err_out/`; stage 1 is saved in
    `data/interim/kaggle_ds_atlas_qwen8b_gence_stage1/`.
  - Llama-3B SimPO ATLAS: `reports/tier_b1_llama3b_eval.json`. Error correlation with
    Qwen-4B ATLAS is 0.34, with 126 rescues of its own.
  - DeBERTa clique verifier: `reports/tier_b3_clique_eval.json`.
  - RegMean merge bench: `name_that_llm/kaggle_v27_regmean_bench.py`.
- Biggest error clusters (V18): GPT within-family 177, Gemini within-family 165,
  Claude↔GLM 122 (mostly passages under 100 words), Claude within-family 101, GPT↔Kimi 45,
  Kimi↔Claude/GLM 40.

## Evaluation gate (every candidate)

Reuse the harness in `name_that_llm/modeling/tier_a_v25_eval.py`, `calibrated_blend.py` and
`v27_rank1_rank5_eval.py`: `_build_v25_components`, `STRESS_STRUCTURES[:3]` with
`calibrate_native_rows(..., st.native_cent)` per draw, `make_prompt_bootstrap` (2,000 prompts),
`paired_ci`, `_nll_paired_ci`, the Dirichlet prior shifts, and the `<10`-token OOD clamp.

Report all of these against **V25** (not V26):

1. TF-IDF OOF BA with its paired prompt-bootstrap 95% CI.
2. Plain OOF BA with its CI.
3. Post-blend NLL with its CI.
4. Mean drifted `testlike` and each of its three structures.
5. Prior-shift BA and minimum recall.
6. OOD short-passage / length-shift BA.

A candidate is **promotable** only if it meets the ws02 gate. This replaces the earlier +0.005 rule;
the evidence is in `references/2026-12-19-v27-ws02-lb-transfer.md`.

- **Plain OOF BA gains at least +0.012 over V25, with the CI lower bound above 0.** That gives
  about a 70% chance of 0.720 or better on the public board. A +0.005 gain gives only about 35%.
  Any TF-IDF gain beyond the plain gain does not count.
- Mean drifted `testlike` gains at least +0.006, and no structure loses more than 1 SE.
- The `<10`-token clamp loses no more than 0.005 beyond V25's −0.0026, and the confidence shift
  (members ×0.75 / ×1.33) loses no more than 0.003 beyond V25.
- It fits the Kaggle 2×T4 time budget (`DEADLINE_S` = 8.5 h, with the GLM reserve; about 104 min
  of headroom per ws07).

All CV is `GroupKFold(5)` by `prompt_id`, using the existing folds.

## File and safety rules

- **Write only new files carrying your workstream id**:
  - `name_that_llm/modeling/v27_wsNN_*.py` or `name_that_llm/v27_wsNN_*.py`
  - `reports/v27_wsNN_*.json`
  - `references/2026-12-19-v27-wsNN-*.md`
  - scratch under `data/interim/v27_wsNN_*`
- Do not edit existing files unless your prompt assigns them to you. The working tree holds
  uncommitted changes (`atlas.py`, `kaggle_atlas_train.py`, `kaggle_notebook.py`, `README.md`):
  never revert, reformat or overwrite them. Propose changes to shared files as a diff in your
  report.
- **No git commits or pushes, no competition submissions, no Colab and no paid compute, never
  Google Drive.**
  - Kaggle GPU pushes are allowed only for the workstreams whose prompt says so. Check first
    that a version is not already running (`uvx --with six kaggle kernels status <id>`). Never
    cancel a run you did not start.
  - Back up outputs to **private** Kaggle datasets only.
- Never read or print credentials (`.env`, `~/.kaggle/kaggle.json`, `KAGGLE_API_TOKEN`).
- Never modify `glm_ll/` or the other third-party files.
- Python: `.venv/Scripts/python.exe` or `uv run python -m ...`, from the repo root, Windows /
  Git Bash. Eleven other agents share this machine's CPU, so keep `n_jobs` at 4 or below.
- Module docstrings follow AGENTS.md (what, why, exact command), and ruff must pass on your new
  files (`uv run ruff check <file>`, `uv run ruff format <file>`).

## Final report (under 350 words, returned to the orchestrator)

1. **Verdict:** promotable, not promotable, or pending a GPU run (give the kernel id and
   version).
2. The gate numbers against V25, with their CIs.
3. Its Kaggle test-time cost in minutes.
4. The files you created.
5. The exact integration step for V27: flags or a diff to the builder.
6. Your honest estimate of its public-board effect.
