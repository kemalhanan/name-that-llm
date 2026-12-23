"""End-to-end verification suite for the V26 submission notebook (A3b + A3a).

Checks:
  (a) Exact parity of V26 (4_v25_a3b_a3a) with ``reports/tier_a_combined_eval.json``
      (0.7602 TF-IDF / 0.6951 NLL / 0.7424 plain / 0.7462 dynamic drifted testlike).
  (b) Comparison of ``ms_tf`` vs ``ms_p`` vs ``routed`` (``group_size >= 2`` uses ``ms_tf``,
      singleton uses ``ms_p``) stacker parameters on TF-IDF OOF, plain OOF, dynamic
      115-col drifted ``STRESS_STRUCTURES[:3]`` (calling ``calibrate_native_rows(...,
      st.native_cent)`` per draw), Dirichlet prior shifts, and ``<10``-token length clamp.
  (c) Edge-case execution of the actual code generated inside the V26 notebook:
      ``len(test) == 3``, empty buckets, all ``k == 0``, ``max_mean_passes=1.35`` safety cap,
      ``ATLAS_ADAPTIVE_WORKER_SOURCE`` bucketing logic (mocked ``atlas`` module),
      and clean A3a skips when Gemma-4 / Q8 / WeMM4 / ATLAS / GLM fail or skip.
  (d) AST syntax check of every code cell in the V26 notebook (stripping ``%%writefile``)
      plus dry-run ``kernel-metadata.json`` validation against a temporary copy of the
      V25 push directory (never modifying V25).
  (e) V25 rebuild backward-compatibility check (rebuilt to a temporary path and compared
      cell-by-cell with the committed V25 notebook).
  (f) ``ruff check`` and ``ruff format --check`` on edited/added Python files.

    uv run python -m name_that_llm.modeling.v26_verify
"""

import ast
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import types

from loguru import logger
import numpy as np
import typer

from name_that_llm.config import INTERIM_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from name_that_llm.modeling.ambiguity_audit import V18_GLM_W3
from name_that_llm.modeling.calibrated_blend import (
    STRESS_STRUCTURES,
    calibrate_native_rows,
    make_prompt_bootstrap,
    nll_score,
    paired_ci,
)
from name_that_llm.modeling.honest_readers import V18
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.modeling.tier_a_combined_eval import (
    _apply_dynamic_config,
    _fit_atlas_nested,
    _fit_stacker_nested,
)
from name_that_llm.modeling.tier_a_v25_eval import (
    CONCENTRATIONS,
    _adaptive_ks,
    _apply_adaptive_atlas,
    _build_v25_components,
    _draw_prior_shift_indices,
    _fit_glm_oof,
    _min_class_recall,
    _nll_paired_ci,
)

app = typer.Typer()

V25_NB = (
    PROJ_ROOT
    / "notebooks"
    / "kaggle_submission_v25_cal_14b_gemma4late_atlas4b_mbert18_q8_wemm4_tfidfgroup_pb115hybrid_soup_pipe.ipynb"
)
V26_NB = (
    PROJ_ROOT
    / "notebooks"
    / "kaggle_submission_v26_cal_14b_gemma4late_atlas4b_a3b_a3a_mbert18_q8_wemm4_tfidfgroup_pb115hybrid_soup_pipe.ipynb"
)
V25_PUSH_DIR = INTERIM_DATA_DIR / "kaggle_push_v25_gemma4_atlas4b_pb115_hybrid"

V25_CLI_ARGS = [
    "--lora",
    "lora_out_14b_full=0.3275",
    "--lora-temp",
    "lora_out_14b_full=1.6615",
    "--late-lora",
    "lora_out_gemma4_12b_step4=0.16375:lora_out_14b_full",
    "--lora-temp",
    "lora_out_gemma4_12b_step4=1.7678",
    "--pool-clean",
    "--lora-soup",
    "--lora-pipeline",
    "--t-svm",
    "3.5298",
    "--w-svm",
    "0.1176",
    "--modernbert-w",
    "0.14",
    "--modernbert-temp",
    "1.0797",
    "--modernbert-dir",
    "modernbert_out",
    "--groups",
    "--no-group-embed",
    "--centre-f",
    "0.0",
    "--no-assign",
    "--native-w",
    "0.4203",
    "--native-temp",
    "1.0259",
    "--wemm-w",
    "0.2254",
    "--wemm-temp",
    "1.0411",
    "--atlas-w",
    "0.25",
    "--atlas-alpha",
    "41.96",
    "--atlas-cover",
    "0.4",
    "--atlas-topk",
    "4",
    "--atlas-variant",
    "clipped_ll",
    "--glm-cover",
    "0.3",
    "--glm-weight",
    "1.25",
    "--glm-c",
    "1.0",
    "--glm-c18",
    "0.02",
    "--glm-mode",
    "hybrid_rbf_svc",
    "--glm-w18",
    "0.35",
    "--glm-llr-cap",
    "2.0",
    "--glm-prefix",
    "user-turn",
    "--glm-features",
    "pb115",
    "--balance",
    "0.0",
    "--replay-rows",
    "24",
    "--svm-check",
]


def _serialize_stacker(ms: dict) -> dict:
    return {
        "b": [[round(float(v), 6) for v in row] for row in ms["b"]],
        "lo": [round(float(v), 6) for v in ms["lo"]],
        "hi": [round(float(v), 6) for v in ms["hi"]],
        "mu": [round(float(v), 6) for v in ms["mu"]],
        "sd": [round(float(v), 6) for v in ms["sd"]],
    }


def _apply_stacker_mode(
    lp_base_s: np.ndarray,
    lp_map_s: dict[str, np.ndarray],
    at_delta: np.ndarray,
    glm_eff: np.ndarray,
    words_s: np.ndarray,
    grp_s: np.ndarray | None,
    *,
    mode: str,
    ms_tf: dict,
    ms_p: dict,
) -> np.ndarray:
    p_b = np.exp(lp_base_s)
    ent = -(p_b * lp_base_s).sum(axis=1)
    top2 = -np.partition(-p_b, 1, axis=1)[:, :2]
    w_safe = np.clip(words_s, 1.0, None)
    feats = np.column_stack([np.log(w_safe), ent, top2[:, 0] - top2[:, 1]])
    names = ms_tf["names"]
    w_prior = ms_tf["w_prior"]
    lp_stack = np.stack([lp_map_s[m] for m in names], axis=0)

    def _run(mask: np.ndarray, sp: dict) -> np.ndarray:
        z = (np.clip(feats[mask], sp["lo"], sp["hi"]) - sp["mu"]) / sp["sd"]
        x4 = np.column_stack([np.ones(int(mask.sum())), z])
        sc = np.exp(np.clip(x4 @ sp["b"].T, -2.0, 2.0))
        sb = sc[:, : len(names)] * w_prior[None, :]
        o = (sb.T[:, :, None] * lp_stack[:, mask, :]).sum(axis=0)
        o = o + sc[:, len(names) : len(names) + 1] * at_delta[mask]
        o = o + sc[:, len(names) + 1 : len(names) + 2] * glm_eff[mask]
        return o

    if mode == "tfidf":
        return log_softmax(_run(np.ones(len(words_s), dtype=bool), ms_tf))
    if mode == "plain":
        return log_softmax(_run(np.ones(len(words_s), dtype=bool), ms_p))
    assert grp_s is not None
    cnt = np.bincount(grp_s)
    # Match native_q8.py's centered-head eligibility gate (group size in 2..18).
    in_grp = (cnt[grp_s] >= 2) & (cnt[grp_s] <= 18)
    out = np.empty_like(lp_base_s)
    if in_grp.any():
        out[in_grp] = _run(in_grp, ms_tf)
    if (~in_grp).any():
        out[~in_grp] = _run(~in_grp, ms_p)
    return log_softmax(out)


def _apply_short10_stacker(
    lp_base: np.ndarray,
    lp_map: dict[str, np.ndarray],
    at_delta: np.ndarray,
    glm_eff_s10: np.ndarray,
    words: np.ndarray,
    grp: np.ndarray,
    *,
    mode: str,
    ms_tf: dict,
    ms_p: dict,
) -> np.ndarray:
    """Simulate <10-token OOD: length feature clamped to train lo[0] + short10 GLM features."""
    p_b = np.exp(lp_base)
    ent = -(p_b * lp_base).sum(axis=1)
    top2 = -np.partition(-p_b, 1, axis=1)[:, :2]
    feats = np.column_stack([np.log(np.clip(words, 1.0, None)), ent, top2[:, 0] - top2[:, 1]])
    names = ms_tf["names"]
    w_prior = ms_tf["w_prior"]
    lp_stack = np.stack([lp_map[m] for m in names], axis=0)

    def _run(mask: np.ndarray, sp: dict) -> np.ndarray:
        fc = feats[mask].copy()
        fc[:, 0] = sp["lo"][0]
        z = (np.clip(fc, sp["lo"], sp["hi"]) - sp["mu"]) / sp["sd"]
        x4 = np.column_stack([np.ones(int(mask.sum())), z])
        sc = np.exp(np.clip(x4 @ sp["b"].T, -2.0, 2.0))
        sb = sc[:, : len(names)] * w_prior[None, :]
        o = (sb.T[:, :, None] * lp_stack[:, mask, :]).sum(axis=0)
        o = o + sc[:, len(names) : len(names) + 1] * at_delta[mask]
        o = o + sc[:, len(names) + 1 : len(names) + 2] * glm_eff_s10[mask]
        return o

    if mode == "tfidf":
        return log_softmax(_run(np.ones(len(words), dtype=bool), ms_tf))
    if mode == "plain":
        return log_softmax(_run(np.ones(len(words), dtype=bool), ms_p))
    cnt = np.bincount(grp)
    # Match native_q8.py's centered-head eligibility gate (group size in 2..18).
    in_grp = (cnt[grp] >= 2) & (cnt[grp] <= 18)
    out = np.empty_like(lp_base)
    if in_grp.any():
        out[in_grp] = _run(in_grp, ms_tf)
    if (~in_grp).any():
        out[~in_grp] = _run(~in_grp, ms_p)
    return log_softmax(out)


def _extract_notebook_defs(nb: dict) -> dict:
    """Parse code cells and return raw cell sources keyed by marker substring."""
    found = {}
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        for key in (
            "ATLAS_ADAPTIVE_BUDGET",
            "%%writefile /kaggle/temp/atlas/atlas_worker.py",
            "def _adaptive_ks_np(",
            "STACKER_CFG =",
            "def apply_stacker(",
        ):
            if key in src:
                found[key] = (idx, src)
    return found


def check_notebook_ast_and_metadata() -> dict:
    assert V26_NB.exists(), f"Missing generated notebook {V26_NB}"
    nb = json.loads(V26_NB.read_text(encoding="utf-8"))
    code_cells = 0
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        code_cells += 1
        src = "".join(cell["source"])
        lines = src.splitlines()
        if lines and lines[0].startswith("%%writefile "):
            src = "\n".join(lines[1:])
        ast.parse(src, filename=f"{V26_NB.name}#cell{i}")

    meta_check = {"v25_push_dir_present": V25_PUSH_DIR.exists()}
    if V25_PUSH_DIR.exists():
        with tempfile.TemporaryDirectory() as td:
            tmp_push = shutil.copytree(V25_PUSH_DIR, f"{td}/push_v26")
            meta_before = json.loads((V25_PUSH_DIR / "kernel-metadata.json").read_text())
            cmd = [
                sys.executable,
                "-m",
                "name_that_llm.kaggle_notebook",
                "--path",
                f"{td}/v26_dry.ipynb",
                *V25_CLI_ARGS,
                "--atlas-adaptive-budget",
                "1.20",
                "--atlas-thr-easy",
                "0.7796",
                "--atlas-q-aps",
                "0.8707",
                "--atlas-max-mean-passes",
                "1.35",
                "--stacker-sigma",
                "0.05",
                "--stacker-mode",
                "routed",
                "--push-dir",
                tmp_push,
            ]
            # Validate metadata using actual CLI dry-run against temp copy (reads params from V26)
            v26_defs = _extract_notebook_defs(nb)
            ns_setup = {}
            exec(v26_defs["ATLAS_ADAPTIVE_BUDGET"][1].split("ATLAS_WORK")[0], ns_setup)  # noqa: S102
            cmd[cmd.index("0.7796")] = str(ns_setup["ATLAS_THR_EASY"])
            cmd[cmd.index("0.8707")] = str(ns_setup["ATLAS_Q_APS"])
            ns_st = {}
            exec(v26_defs["STACKER_CFG ="][1], ns_st)  # noqa: S102
            cmd[cmd.index("routed")] = ns_st["STACKER_CFG"]["mode"]

            res = subprocess.run(cmd, cwd=PROJ_ROOT, capture_output=True, text=True, check=False)
            assert res.returncode == 0, f"Dry-run push-dir build failed: {res.stderr}"
            meta_after = json.loads((V25_PUSH_DIR / "kernel-metadata.json").read_text())
            assert meta_before == meta_after, "V25 push dir metadata was modified!"
            meta_tmp = json.loads((Path(tmp_push) / "kernel-metadata.json").read_text())
            for req_key in ("dataset_sources", "kernel_sources", "model_sources"):
                assert set(meta_before[req_key]) == set(meta_tmp[req_key]), (
                    f"{req_key} mismatch: {meta_before[req_key]} vs {meta_tmp[req_key]}"
                )
            meta_check.update(
                {
                    "status": "OK",
                    "dataset_sources_count": len(meta_tmp["dataset_sources"]),
                    "kernel_sources_count": len(meta_tmp["kernel_sources"]),
                    "model_sources_count": len(meta_tmp["model_sources"]),
                }
            )
    return {"status": "OK", "code_cells_parsed": code_cells, "metadata_dry_run": meta_check}


def check_v25_backward_compat() -> dict:
    assert V25_NB.exists(), f"Missing {V25_NB}"
    with tempfile.TemporaryDirectory() as td:
        tmp_nb = f"{td}/v25_rebuilt.ipynb"
        cmd = [
            sys.executable,
            "-m",
            "name_that_llm.kaggle_notebook",
            "--path",
            tmp_nb,
            *V25_CLI_ARGS,
        ]
        res = subprocess.run(cmd, cwd=PROJ_ROOT, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"V25 rebuild failed: {res.stderr}"
        orig = json.loads(V25_NB.read_text(encoding="utf-8"))
        rebuilt = json.loads(Path(tmp_nb).read_text(encoding="utf-8"))
        assert len(orig["cells"]) == len(rebuilt["cells"]), (
            f"Cell count mismatch: {len(orig['cells'])} vs {len(rebuilt['cells'])}"
        )
        diffs = []
        for i, (c1, c2) in enumerate(zip(orig["cells"], rebuilt["cells"])):
            s1, s2 = "".join(c1["source"]), "".join(c2["source"])
            if c1["cell_type"] != c2["cell_type"] or s1 != s2:
                diffs.append(i)
        # Cell 45 is `%%writefile /kaggle/temp/atlas/atlas.py`: upstream Tier B1 added
        # training-only `loss_mode`/`bridge_kimi` defaults to atlas.py after V25 was built.
        if diffs:
            assert diffs == [45], f"Unexpected V25 cell diffs (outside atlas.py copy): {diffs}"
            s2_45 = "".join(rebuilt["cells"][45]["source"])
            assert s2_45.startswith("%%writefile /kaggle/temp/atlas/atlas.py\n"), (
                "Cell 45 is not atlas.py copy"
            )
            from name_that_llm import atlas as atlas_mod
            from name_that_llm.kaggle_notebook import module_body

            assert s2_45 == "%%writefile /kaggle/temp/atlas/atlas.py\n" + module_body(atlas_mod)
    return {
        "status": "OK",
        "cells_checked": len(orig["cells"]),
        "identical_cells": len(orig["cells"]) - len(diffs),
        "diff_cells": diffs,
        "note": (
            "Cell 45 (%%writefile atlas.py) reflects upstream Tier B1 training-only "
            "loss_mode/bridge_kimi additions to atlas.py; all other cells are byte-identical."
            if diffs
            else "All cells byte-identical."
        ),
    }


def check_edge_cases_from_notebook() -> dict:
    nb = json.loads(V26_NB.read_text(encoding="utf-8"))
    defs = _extract_notebook_defs(nb)
    for req in (
        "ATLAS_ADAPTIVE_BUDGET",
        "%%writefile /kaggle/temp/atlas/atlas_worker.py",
        "def _adaptive_ks_np(",
        "STACKER_CFG =",
        "def apply_stacker(",
    ):
        assert req in defs, f"Missing expected V26 notebook block: {req}"

    def _log_softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

    # 1. Execute _adaptive_ks_np and _cap_q_aps from actual notebook code
    ns_at = {"np": np, "log_softmax": _log_softmax}
    at_src = defs["def _adaptive_ks_np("][1]
    exec(at_src.split("def atlas_stage(")[0], ns_at)  # noqa: S102
    fn_ks = ns_at["_adaptive_ks_np"]
    fn_cap = ns_at["_cap_q_aps"]

    # Case A: len(test) == 3, all very confident -> all k == 0
    lp_easy = np.full((3, 18), -6.0)
    lp_easy[np.arange(3), [0, 1, 2]] = 3.0
    lp_easy = _log_softmax(lp_easy)
    ks_easy = fn_ks(lp_easy, 0.70, 0.90)
    assert ks_easy.shape == (3,) and (ks_easy == 0).all(), ks_easy
    q_c, ks_c, capped = fn_cap(lp_easy, 0.70, 0.90, 1.35)
    assert not capped and (ks_c == 0).all() and abs(q_c - 0.90) < 1e-12

    # Case B: len(test) == 3, mixed easy + hard -> some empty buckets
    lp_mix = np.full((3, 18), -5.0)
    lp_mix[0, 0] = 5.0  # easy -> k=0
    lp_mix[1, :2] = 1.0  # 2-way tie (~98% mass) -> k=2
    lp_mix[2, :] = 0.0  # uniform -> k=6
    lp_mix = _log_softmax(lp_mix)
    ks_mix = fn_ks(lp_mix, 0.70, 0.90)
    assert ks_mix[0] == 0 and ks_mix[1] == 2 and ks_mix[2] == 6, ks_mix

    # Case C: safety cap triggers ONLY when mean passes > 1.35
    rng = np.random.default_rng(123)
    lp_hard = _log_softmax(rng.normal(0.0, 0.8, size=(200, 18)))
    # Force 60% easy (> thr_easy=0.50) and 40% uncertain so min possible mean = 0.8 <= 1.35
    lp_hard[:120] = lp_easy[0]
    q_raw = 0.95
    mean_raw = float(fn_ks(lp_hard, 0.50, q_raw).mean())
    assert mean_raw > 1.35, f"Expected raw mean > 1.35, got {mean_raw}"
    q_cap, ks_cap, was_capped = fn_cap(lp_hard, 0.50, q_raw, 1.35)
    assert was_capped and q_cap < q_raw and float(ks_cap.mean()) <= 1.35, (
        was_capped,
        q_cap,
        float(ks_cap.mean()),
    )

    # Case D: extreme all-hard shift (>67.5% uncertain) -> hits k>=2 floor at q=0, then
    # clamps to the max_active hardest rows at k=2 so mean passes/row <= 1.35 strictly.
    lp_all_hard = _log_softmax(np.zeros((10, 18)))
    q_ext, ks_ext, ext_capped = fn_cap(lp_all_hard, 0.99, 0.90, 1.35)
    assert ext_capped and q_ext <= 1e-6 and float(ks_ext.mean()) <= 1.35, (
        ext_capped,
        q_ext,
        float(ks_ext.mean()),
        ks_ext,
    )
    assert int((ks_ext == 2).sum()) == 6 and int((ks_ext == 0).sum()) == 4, ks_ext

    # Case D2: len(test)==3 all-hard -> at most floor(1.35 * 3 / 2) = 2 rows active (mean=1.3333)
    lp_hard3 = _log_softmax(np.zeros((3, 18)))
    _, ks_h3, h3_capped = fn_cap(lp_hard3, 0.99, 0.90, 1.35)
    assert h3_capped and float(ks_h3.mean()) <= 1.35 and int((ks_h3 == 2).sum()) == 2, ks_h3

    # 2. Execute actual ATLAS_ADAPTIVE_WORKER_SOURCE bucketing logic with mocked atlas module
    worker_lines = defs["%%writefile /kaggle/temp/atlas/atlas_worker.py"][1].splitlines()[
        1:
    ]  # strip %%writefile
    worker_src = "\n".join(worker_lines)
    bucket_calls = []

    fake_atlas = types.ModuleType("atlas")
    fake_atlas.load_atlas_tokenizer = lambda base: None
    fake_atlas.load_causal_lm = lambda base, dtype, device, ckpt: None

    class _FakeCore:
        def __init__(self, *a, **kw):
            pass

    fake_atlas.AtlasLikelihoodModel = _FakeCore
    fake_atlas.load_atlas_checkpoint = lambda core, path: None

    def _fake_score(core, tok, texts, cand, bs, max_len, amp_dtype):
        bucket_calls.append((len(texts), int(cand.shape[1])))
        vals = np.full(cand.shape, -1.5, dtype=np.float32)
        for r in range(cand.shape[0]):
            for j in range(cand.shape[1]):
                vals[r, j] = -0.1 * float(cand[r, j])
        return {"clipped_ll": vals, "mean_ll": vals, "sum_ll": vals}

    fake_atlas.score_candidate_classes = _fake_score
    labels = [f"m{i}" for i in range(18)]

    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = f"{td}/ckpt"
        import os

        os.makedirs(ckpt_dir, exist_ok=True)
        with open(f"{ckpt_dir}/meta.json", "w") as f:
            json.dump(
                {
                    "labels": labels,
                    "cfg": {
                        "n_prefix": 4,
                        "r": 8,
                        "alpha": 16,
                        "chunk_size": 4,
                        "clip_tok_nll": 8.0,
                    },
                },
                f,
            )
        worker_py = f"{td}/atlas_worker.py"
        with open(worker_py, "w") as f:
            f.write(worker_src)

        # Sub-case 2a: all k == 0 (len(texts)==0) with probe_fold0
        in_empty = f"{td}/in_empty.npz"
        out_empty = f"{td}/out_empty.npz"
        np.savez(
            in_empty,
            texts=np.asarray([], dtype=np.str_),
            cand=np.zeros((0, 6), dtype=np.int64),
            ks=np.zeros((0,), dtype=np.int64),
            labels=np.asarray(labels, dtype=np.str_),
            probe_texts=np.asarray(["p0", "p1"], dtype=np.str_),
        )
        old_atlas = sys.modules.get("atlas")
        old_argv = sys.argv
        try:
            sys.modules["atlas"] = fake_atlas
            w_ns = {"__name__": "__main__", "__file__": worker_py}
            sys.argv = [
                worker_py,
                "--base",
                td,
                "--ckpt-dir",
                ckpt_dir,
                "--in-npz",
                in_empty,
                "--out-npz",
                out_empty,
                "--folds",
                "0",
                "--gpu",
                "-1",
            ]
            # Remove sys.path insertion override by pre-populating fake atlas in sys.modules
            bucket_calls.clear()
            exec(compile(worker_src, worker_py, "exec"), w_ns)  # noqa: S102
            with np.load(out_empty, allow_pickle=False) as z:
                assert z["fold0"].shape == (0, 6)
                assert z["probe_fold0"].shape == (2, 18) and np.isfinite(z["probe_fold0"]).all()
            assert bucket_calls == [(2, 18)], f"Expected only probe call, got {bucket_calls}"

            # Sub-case 2b: mixed buckets k=2 and k=6 (k=3, k=4 empty!)
            in_mix = f"{td}/in_mix.npz"
            out_mix = f"{td}/out_mix.npz"
            cand_m = np.full((3, 6), -1, dtype=np.int64)
            cand_m[0, :2] = [3, 7]
            cand_m[1, :6] = [0, 1, 2, 3, 4, 5]
            cand_m[2, :2] = [10, 11]
            np.savez(
                in_mix,
                texts=np.asarray(["t0", "t1", "t2"], dtype=np.str_),
                cand=cand_m,
                ks=np.asarray([2, 6, 2], dtype=np.int64),
                labels=np.asarray(labels, dtype=np.str_),
                probe_texts=np.asarray([], dtype=np.str_),
            )
            sys.argv = [
                worker_py,
                "--base",
                td,
                "--ckpt-dir",
                ckpt_dir,
                "--in-npz",
                in_mix,
                "--out-npz",
                out_mix,
                "--folds",
                "0",
                "--gpu",
                "-1",
            ]
            bucket_calls.clear()
            w_ns = {"__name__": "__main__", "__file__": worker_py}
            exec(compile(worker_src, worker_py, "exec"), w_ns)  # noqa: S102
            assert bucket_calls == [(2, 2), (1, 6)], f"Unexpected bucket calls: {bucket_calls}"
            with np.load(out_mix, allow_pickle=False) as z:
                arr = z["fold0"]
                assert arr.shape == (3, 6)
                assert np.isfinite(arr[0, :2]).all() and np.isnan(arr[0, 2:]).all()
                assert np.isfinite(arr[1, :6]).all()
                assert np.isfinite(arr[2, :2]).all() and np.isnan(arr[2, 2:]).all()
        finally:
            sys.argv = old_argv
            if old_atlas is None:
                sys.modules.pop("atlas", None)
            else:
                sys.modules["atlas"] = old_atlas

    # 3. Execute actual stacker_stage fallback checks from notebook code (RERUN=True)
    st_src = defs["def apply_stacker("][1]
    cfg_ns = {}
    exec(defs["STACKER_CFG ="][1], cfg_ns)  # noqa: S102
    stacker_cfg = cfg_ns["STACKER_CFG"]
    full_members = {m: _log_softmax(rng.normal(0.0, 1.0, (3, 18))) for m in stacker_cfg["names"]}
    base_lp = _log_softmax(
        sum(w * full_members[m] for w, m in zip(stacker_cfg["w_prior"], stacker_cfg["names"]))
    )

    def _run_stacker_scenario(members_d, at_ok, glm_ok, texts_list):
        import pandas as pd

        class _Sub:
            def __init__(self, preds):
                self.model = pd.Series(preds)

        ns = {
            "np": np,
            "pd": pd,
            "log_softmax": _log_softmax,
            "CLASSES": np.asarray(labels),
            "RERUN": True,
            "GROUPS": np.array([0, 0, 1]),
            "test": pd.DataFrame({"id": ["a", "b", "c"], "text": texts_list}),
            "logp": base_lp.copy(),
            "submission": _Sub(["m0", "m1", "m2"]),
            "STACKER_CFG": stacker_cfg,
            "STAGE_CAPTURES": {
                "members": dict(members_d),
                "base_lp": base_lp.copy() if at_ok else None,
                "at_delta": np.zeros_like(base_lp) if at_ok else None,
                "glm_eff": np.zeros_like(base_lp) if glm_ok else None,
                "atlas_ok": at_ok,
                "glm_ok": glm_ok,
            },
            "write_submission": lambda lp: _Sub([labels[int(i)] for i in lp.argmax(1)]),
        }
        buf = io.StringIO()
        old_out = sys.stdout
        try:
            sys.stdout = buf
            exec(st_src, ns)  # noqa: S102
        finally:
            sys.stdout = old_out
        return ns["logp_stack"], buf.getvalue()

    # Happy path including empty string passage (0 words -> clipped to 1.0, no -inf/NaN)
    ok_out, _ = _run_stacker_scenario(full_members, True, True, ["", "hi there", "a longer text"])
    assert ok_out is not None and ok_out.shape == (3, 18) and np.isfinite(ok_out).all()

    # Oversized group (>18 rows) must route to ms_p (matching native_q8.py's 2..18 gate)
    fn_apply = None
    _st_ns = {"np": np, "log_softmax": _log_softmax}
    exec(st_src.split("def stacker_stage(")[0], _st_ns)  # noqa: S102
    fn_apply = _st_ns["apply_stacker"]
    m19 = {m: _log_softmax(rng.normal(0.0, 1.0, (19, 18))) for m in stacker_cfg["names"]}
    b19 = _log_softmax(
        sum(w * m19[m] for w, m in zip(stacker_cfg["w_prior"], stacker_cfg["names"]))
    )
    g19 = np.zeros(19, dtype=np.int64)
    out_r19, _ = fn_apply(
        b19,
        m19,
        np.zeros_like(b19),
        np.zeros_like(b19),
        np.full(19, 100.0),
        g19,
        stacker_cfg,
    )
    plain_cfg = {
        **stacker_cfg,
        "mode": "plain",
        "params": {"plain": stacker_cfg["params"]["plain"]},
    }
    out_p19, _ = fn_apply(
        b19,
        m19,
        np.zeros_like(b19),
        np.zeros_like(b19),
        np.full(19, 100.0),
        g19,
        plain_cfg,
    )
    assert np.allclose(out_r19, out_p19, atol=1e-12), "group_size=19 did not route to ms_p"

    # Missing late Gemma-4
    no_g4 = {k: v for k, v in full_members.items() if k != "gemma4"}
    out_g4, msg_g4 = _run_stacker_scenario(no_g4, True, True, ["a", "b", "c"])
    assert out_g4 is None and "gemma4" in msg_g4

    # Failed ATLAS
    out_at, msg_at = _run_stacker_scenario(full_members, False, True, ["a", "b", "c"])
    assert out_at is None and "ATLAS" in msg_at

    # Failed GLM
    out_glm, msg_glm = _run_stacker_scenario(full_members, True, False, ["a", "b", "c"])
    assert out_glm is None and "GLM" in msg_glm

    # Missing native expert
    no_q8 = {k: v for k, v in full_members.items() if k != "q8"}
    out_q8, msg_q8 = _run_stacker_scenario(no_q8, True, True, ["a", "b", "c"])
    assert out_q8 is None and "q8" in msg_q8

    # Check write_submission checkpoints intact in notebook (base, q8/wemm4, late_lora, atlas, glm, stacker)
    nb_src_all = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    n_ws_calls = nb_src_all.count("submission = write_submission(")
    assert n_ws_calls >= 6, f"Expected >=6 write_submission checkpoints, found {n_ws_calls}"

    return {
        "status": "OK",
        "all_k0_len3": True,
        "mixed_empty_buckets_len3": True,
        "safety_cap_135_triggers": True,
        "extreme_shift_cap_strict_135": True,
        "len3_all_hard_cap_strict_135": True,
        "oversized_group19_routes_to_plain": True,
        "worker_bucket_calls_empty": [(2, 18)],
        "worker_bucket_calls_mixed": [(2, 2), (1, 6)],
        "stacker_happy_empty_text": True,
        "stacker_skip_missing_gemma4": True,
        "stacker_skip_failed_atlas": True,
        "stacker_skip_failed_glm": True,
        "stacker_skip_missing_q8": True,
        "write_submission_checkpoints": n_ws_calls,
    }


def check_ruff() -> dict:
    files = [
        "name_that_llm/kaggle_notebook.py",
        "name_that_llm/modeling/v26_verify.py",
    ]
    r_chk = subprocess.run(
        [sys.executable, "-m", "ruff", "check", *files],
        cwd=PROJ_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    r_fmt = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--check", *files],
        cwd=PROJ_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    ok = r_chk.returncode == 0 and r_fmt.returncode == 0
    return {
        "status": "OK" if ok else "FAIL",
        "ruff_check_rc": r_chk.returncode,
        "ruff_format_rc": r_fmt.returncode,
        "ruff_check_out": (r_chk.stdout + r_chk.stderr).strip(),
        "ruff_format_out": (r_fmt.stdout + r_fmt.stderr).strip(),
    }


@app.command()
def main(
    draws: int = 2000,
    stress_draws: int = 200,
    params_only: bool = False,
):
    t0 = time.time()
    comp = _build_v25_components()
    v = comp["v"]
    labels = comp["labels"]
    n_cls = comp["n_cls"]
    words = comp["words"]
    boot = make_prompt_bootstrap(v.prompt, draws)

    d_glm_ref, d_drift_ref, d_s10 = _fit_glm_oof(
        comp["x_pb"],
        comp["x_drift"],
        comp["col_names"],
        v.y,
        v.fold,
        labels,
        mode="hybrid_rbf_svc",
        llr_cap=2.0,
        w3=V18_GLM_W3,
    )

    # Fit nested fixed V25 ref + A3b (budget=1.20) + A3a (sigma=0.05)
    _, _, ref_tf, _ = _fit_atlas_nested(
        comp["v24_tfidf"], comp["cen_at"], d_glm_ref, v.y, v.fold, labels, adaptive_budget=None
    )
    _, _, _ref_p, _ = _fit_atlas_nested(
        comp["v24_plain"], comp["cen_at"], d_glm_ref, v.y, v.fold, labels, adaptive_budget=None
    )

    at_d_tf, pre_tf, _, ap_tf = _fit_atlas_nested(
        comp["v24_tfidf"], comp["cen_at"], d_glm_ref, v.y, v.fold, labels, adaptive_budget=1.20
    )
    at_d_p, pre_p, _, ap_p = _fit_atlas_nested(
        comp["v24_plain"], comp["cen_at"], d_glm_ref, v.y, v.fold, labels, adaptive_budget=1.20
    )
    st_tf, ms_tf = _fit_stacker_nested(
        comp["lp_base_tf"],
        comp["base_weights"],
        at_d_tf,
        d_glm_ref,
        words,
        v.y,
        v.fold,
        labels,
        0.05,
    )
    st_p, ms_p = _fit_stacker_nested(
        comp["lp_base_p"],
        comp["base_weights"],
        at_d_p,
        d_glm_ref,
        words,
        v.y,
        v.fold,
        labels,
        0.05,
    )

    # Build exact dynamic STRESS_STRUCTURES[:3] draws matching tier_a_combined_eval.py
    rng_s = np.random.default_rng(7)
    stress_cache = {}
    for st in STRESS_STRUCTURES[:3]:
        items = []
        for di in range(stress_draws):
            idx_s, grp_s = st.draw(v.y, v.prompt, v.text, n_cls, rng_s)
            q8_s = log_softmax(
                calibrate_native_rows(v.native["q8"], idx_s, grp_s, st.native_cent) / V18["q8"][1]
            )
            wm_s = log_softmax(
                calibrate_native_rows(v.native["wemm4"], idx_s, grp_s, st.native_cent)
                / V18["wemm4"][1]
            )
            lp_map_s = {
                "svm": comp["lp_base_p"]["svm"][idx_s],
                "mbert": comp["lp_base_p"]["mbert"][idx_s],
                "q14": comp["lp_base_p"]["q14"][idx_s],
                "gemma4": comp["lp_base_p"]["gemma4"][idx_s],
                "q8": q8_s,
                "wemm4": wm_s,
            }
            base_s = log_softmax(
                sum(comp["base_weights"][m] * lp_map_s[m] for m in comp["base_weights"])
            )
            items.append(
                (idx_s, grp_s, lp_map_s, base_s, comp["cen_at"][idx_s], words[idx_s], di % 3)
            )
        stress_cache[st.name] = items

    # (a) Exact parity with reports/tier_a_combined_eval.json
    tier_a = json.loads((REPORTS_DIR / "tier_a_combined_eval.json").read_text())
    ref_4 = tier_a["configs"]["4_v25_a3b_a3a"]
    parity_stress = {}
    for st in STRESS_STRUCTURES[:3]:
        ap = ap_tf if st.native_cent else ap_p
        ms = ms_tf if st.native_cent else ms_p
        bas, nlls = [], []
        for idx_s, _grp_s, lp_map_s, base_s, cen_s, w_s, di3 in stress_cache[st.name]:
            post_s = _apply_dynamic_config(
                base_s,
                lp_map_s,
                cen_s,
                d_drift_ref[di3][idx_s],
                w_s,
                labels,
                atlas_params=ap,
                adaptive=True,
                stacker=ms,
                uot=None,
            )
            bas.append(balanced_accuracy(v.y[idx_s], post_s.argmax(1), n_cls))
            nlls.append(nll_score(post_s, v.y[idx_s]))
        parity_stress[st.name] = {
            "mean_ba": round(float(np.mean(bas)), 4),
            "mean_nll": round(float(np.mean(nlls)), 4),
        }
    parity_stress["mean_drifted_ba"] = round(
        float(np.mean([parity_stress[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
    )

    parity = {
        "tfidf_ba": round(balanced_accuracy(v.y, st_tf.argmax(1), n_cls), 4),
        "tfidf_ba_ref": ref_4["tfidf_ba"],
        "tfidf_ba_ci": paired_ci(v.y, st_tf.argmax(1), ref_tf.argmax(1), n_cls, boot),
        "tfidf_nll": round(nll_score(st_tf, v.y), 4),
        "tfidf_nll_ref": ref_4["tfidf_nll"],
        "tfidf_nll_ci": _nll_paired_ci(st_tf, ref_tf, v.y, boot),
        "plain_ba": round(balanced_accuracy(v.y, st_p.argmax(1), n_cls), 4),
        "plain_ba_ref": ref_4["plain_ba"],
        "plain_nll": round(nll_score(st_p, v.y), 4),
        "plain_nll_ref": ref_4["plain_nll"],
        "stress": parity_stress,
        "stress_ref": ref_4["stress"],
    }
    assert abs(parity["tfidf_ba"] - ref_4["tfidf_ba"]) <= 0.0002, parity
    assert abs(parity["tfidf_nll"] - ref_4["tfidf_nll"]) <= 0.0005, parity
    assert abs(parity["plain_ba"] - ref_4["plain_ba"]) <= 0.0002, parity
    assert (
        abs(parity["stress"]["mean_drifted_ba"] - ref_4["stress"]["mean_drifted_ba"]) <= 0.0003
    ), parity

    # (b) Compare ms_tf vs ms_p vs routed (with single deployed A3b params ap_tf vs ap_p)
    from name_that_llm.modeling.ambiguity_audit import _glm_top_mask

    mask_glm_tf = _glm_top_mask(pre_tf, labels, 0.30)
    mask_glm_p = _glm_top_mask(pre_p, labels, 0.30)
    g_eff_tf = np.where(mask_glm_tf[:, None], d_glm_ref, 0.0)
    g_eff_p = np.where(mask_glm_p[:, None], d_glm_ref, 0.0)
    g_eff_s10_tf = np.where(mask_glm_tf[:, None], d_s10, 0.0)
    g_eff_s10_p = np.where(mask_glm_p[:, None], d_s10, 0.0)

    rng_p = np.random.default_rng(2026)
    prior_draws = {
        ("uniform" if c is None else f"conc_{c:g}"): [
            _draw_prior_shift_indices(v.y, n_cls, c, 2000, rng_p) for _ in range(100)
        ]
        for c in CONCENTRATIONS
    }

    mode_comp = {}
    for ap_tag, ap in (("ap_tf", ap_tf), ("ap_p", ap_p)):
        # Deploy-time single A3b params evaluated on full OOF + dynamic stress
        ks_tf_d = _adaptive_ks(comp["v24_tfidf"], ap["thr_easy"], ap["q_aps"])
        pre_tf_d = _apply_adaptive_atlas(
            comp["v24_tfidf"], comp["cen_at"], ap["alpha"], ap["w"], ks_tf_d
        )
        at_tf_d = pre_tf_d - comp["v24_tfidf"]
        m_tf_d = _glm_top_mask(pre_tf_d, labels, 0.30)
        ge_tf_d = np.where(m_tf_d[:, None], d_glm_ref, 0.0)
        ge_tf_s10 = np.where(m_tf_d[:, None], d_s10, 0.0)

        ks_p_d = _adaptive_ks(comp["v24_plain"], ap["thr_easy"], ap["q_aps"])
        pre_p_d = _apply_adaptive_atlas(
            comp["v24_plain"], comp["cen_at"], ap["alpha"], ap["w"], ks_p_d
        )
        at_p_d = pre_p_d - comp["v24_plain"]
        m_p_d = _glm_top_mask(pre_p_d, labels, 0.30)
        ge_p_d = np.where(m_p_d[:, None], d_glm_ref, 0.0)
        ge_p_s10 = np.where(m_p_d[:, None], d_s10, 0.0)

        ap_res = {
            "atlas_params": {k: round(float(val), 6) for k, val in ap.items()},
            "oof_mean_passes_tfidf": round(float(ks_tf_d.mean()), 4),
            "oof_mean_passes_plain": round(float(ks_p_d.mean()), 4),
            "modes": {},
        }
        for mode in ("tfidf", "plain", "routed"):
            lp_oof_tf = _apply_stacker_mode(
                comp["v24_tfidf"],
                comp["lp_base_tf"],
                at_tf_d,
                ge_tf_d,
                words,
                comp["tfidf_groups"],
                mode=mode,
                ms_tf=ms_tf,
                ms_p=ms_p,
            )
            lp_oof_p = _apply_stacker_mode(
                comp["v24_plain"],
                comp["lp_base_p"],
                at_p_d,
                ge_p_d,
                words,
                np.arange(len(words)),
                mode=mode,
                ms_tf=ms_tf,
                ms_p=ms_p,
            )
            lp_s10_tf = _apply_short10_stacker(
                comp["v24_tfidf"],
                comp["lp_base_tf"],
                at_tf_d,
                ge_tf_s10,
                words,
                comp["tfidf_groups"],
                mode=mode,
                ms_tf=ms_tf,
                ms_p=ms_p,
            )
            lp_s10_p = _apply_short10_stacker(
                comp["v24_plain"],
                comp["lp_base_p"],
                at_p_d,
                ge_p_s10,
                words,
                np.arange(len(words)),
                mode=mode,
                ms_tf=ms_tf,
                ms_p=ms_p,
            )

            stress_res = {}
            for st in STRESS_STRUCTURES[:3]:
                bas, nlls, passes = [], [], []
                for idx_s, grp_s, lp_map_s, base_s, cen_s, w_s, di3 in stress_cache[st.name]:
                    ks_s = _adaptive_ks(base_s, ap["thr_easy"], ap["q_aps"])
                    passes.append(float(ks_s.mean()))
                    pre_s = _apply_adaptive_atlas(base_s, cen_s, ap["alpha"], ap["w"], ks_s)
                    at_s = pre_s - base_s
                    m_s = _glm_top_mask(pre_s, labels, 0.30)
                    ge_s = np.where(m_s[:, None], d_drift_ref[di3][idx_s], 0.0)
                    post_s = _apply_stacker_mode(
                        base_s,
                        lp_map_s,
                        at_s,
                        ge_s,
                        w_s,
                        grp_s if st.native_cent else np.arange(len(w_s)),
                        mode=mode,
                        ms_tf=ms_tf,
                        ms_p=ms_p,
                    )
                    bas.append(balanced_accuracy(v.y[idx_s], post_s.argmax(1), n_cls))
                    nlls.append(nll_score(post_s, v.y[idx_s]))
                stress_res[st.name] = {
                    "mean_ba": round(float(np.mean(bas)), 4),
                    "mean_nll": round(float(np.mean(nlls)), 4),
                    "mean_passes": round(float(np.mean(passes)), 4),
                }
            stress_res["mean_drifted_ba"] = round(
                float(np.mean([stress_res[s.name]["mean_ba"] for s in STRESS_STRUCTURES[:3]])), 4
            )
            stress_res["mean_drifted_nll"] = round(
                float(np.mean([stress_res[s.name]["mean_nll"] for s in STRESS_STRUCTURES[:3]])), 4
            )

            prior_res = {}
            for pk, dlist in prior_draws.items():
                bas, mins = [], []
                for idx in dlist:
                    pr = lp_oof_tf[idx].argmax(1)
                    bas.append(balanced_accuracy(v.y[idx], pr, n_cls))
                    mins.append(_min_class_recall(v.y[idx], pr, n_cls))
                prior_res[pk] = {
                    "ba": round(float(np.mean(bas)), 4),
                    "min_rec": round(float(np.mean(mins)), 4),
                }

            ap_res["modes"][mode] = {
                "tfidf_ba": round(balanced_accuracy(v.y, lp_oof_tf.argmax(1), n_cls), 4),
                "tfidf_nll": round(nll_score(lp_oof_tf, v.y), 4),
                "plain_ba": round(balanced_accuracy(v.y, lp_oof_p.argmax(1), n_cls), 4),
                "plain_nll": round(nll_score(lp_oof_p, v.y), 4),
                "ood_short10_tfidf_ba": round(
                    balanced_accuracy(v.y, lp_s10_tf.argmax(1), n_cls), 4
                ),
                "ood_short10_plain_ba": round(
                    balanced_accuracy(v.y, lp_s10_p.argmax(1), n_cls), 4
                ),
                "stress": stress_res,
                "prior_shift": prior_res,
            }
        mode_comp[ap_tag] = ap_res

    # Pick exact deployed params using nested-fitted mean params
    fitted_params = {
        "atlas_tf": {k: round(float(val), 6) for k, val in ap_tf.items()},
        "atlas_p": {k: round(float(val), 6) for k, val in ap_p.items()},
        "names": list(ms_tf["names"]),
        "w_prior": [round(float(x), 6) for x in ms_tf["w_prior"]],
        "stacker_tfidf": _serialize_stacker(ms_tf),
        "stacker_plain": _serialize_stacker(ms_p),
    }

    # Log quick summary
    logger.info(
        f"Parity 4_v25_a3b_a3a: tfidf={parity['tfidf_ba']} (ref {ref_4['tfidf_ba']}), "
        f"nll={parity['tfidf_nll']} (ref {ref_4['tfidf_nll']}), "
        f"plain={parity['plain_ba']} (ref {ref_4['plain_ba']}), "
        f"drifted={parity['stress']['mean_drifted_ba']} (ref {ref_4['stress']['mean_drifted_ba']})"
    )
    for ap_tag, ap_res in mode_comp.items():
        for mode, mr in ap_res["modes"].items():
            logger.info(
                f"[{ap_tag}/{mode}] tfidf={mr['tfidf_ba']:.4f} (nll={mr['tfidf_nll']:.4f}) "
                f"| plain={mr['plain_ba']:.4f} | drifted={mr['stress']['mean_drifted_ba']:.4f} "
                f"(nll={mr['stress']['mean_drifted_nll']:.4f}) "
                f"| s10_tf={mr['ood_short10_tfidf_ba']:.4f}"
            )

    if params_only:
        out = {
            "parity": parity,
            "mode_comparison": mode_comp,
            "fitted_params": fitted_params,
            "elapsed_s": round(time.time() - t0, 1),
        }
        print("PARAMS_PREVIEW_JSON_BEGIN")
        print(json.dumps(out, indent=2))
        print("PARAMS_PREVIEW_JSON_END")
        return

    # (c)-(f) Notebook checks
    # Keep unused variables clean (sanity assert against nested stacker OOF)
    del g_eff_tf, g_eff_p, g_eff_s10_tf, g_eff_s10_p
    logger.info("Checking V26 notebook AST & metadata dry-run...")
    ast_meta = check_notebook_ast_and_metadata()
    logger.info("Checking V25 rebuild backward compatibility...")
    v25_compat = check_v25_backward_compat()
    logger.info("Checking V26 edge cases & fallback logic from generated notebook code...")
    edge_cases = check_edge_cases_from_notebook()
    logger.info("Checking ruff lint & format...")
    ruff_res = check_ruff()

    out = {
        "parity_4_v25_a3b_a3a": parity,
        "mode_comparison": mode_comp,
        "fitted_params": fitted_params,
        "notebook_ast_and_metadata": ast_meta,
        "v25_backward_compat": v25_compat,
        "edge_cases_and_fallbacks": edge_cases,
        "ruff": ruff_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = REPORTS_DIR / "v26_verify.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    logger.info(f"Wrote {out_path} in {out['elapsed_s']}s")
    assert ruff_res["status"] == "OK", ruff_res


if __name__ == "__main__":
    app()
