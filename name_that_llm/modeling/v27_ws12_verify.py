"""Verify the V27 submission-builder flags (ws12) without a GPU or Kaggle.

V27 branches from V25 (0.712 public), not V26 (0.704). This checks, in-process through the
builder's CLI (``kaggle_notebook.app``), and writes ``reports/v27_ws12_verify.json``:

  (a) flags off: ``--preset v27`` equals the committed V25 notebook cell by cell, apart from the
      ``%%writefile atlas.py`` copy (cell 45: training-only additions to ``atlas.py`` since V25;
      the functions ATLAS-4B inference calls are compared one by one), and equals the legacy V25
      command line and ``--blend-params reports/v27_ws12_params_example.json`` byte for byte;
      command-line options override the preset and the JSON; bad inputs are refused.
  (b) each flag on: every code cell parses (AST, ``%%writefile`` stripped), and only the
      expected cells change against the V27 base.
  (c) the generated code runs on mocked inputs: the extra-reranker stage (real worker
      subprocesses over a fake ``atlas`` module; second / average / replace maths, 2-worker
      fold split, the 8B split worker, commit probe check, missing checkpoint / base-model skips
      and the Qwen3-Embedding-8B decoy, no-time skip, deadline kill with merge of the folds
      done), the exact-ensemble LoRA loops (main and late, with the time budget), and
      ``glm_inputs`` on alternative segments.
  (d) a ``--push-dir`` dry run on a temporary copy of the V25 push dir (V25's is not touched).
  (e) ruff check and ruff format --check on the files ws12 touched.

    uv run python -m name_that_llm.modeling.v27_ws12_verify
"""

import ast
import contextlib
import glob as glob_mod
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import types

from loguru import logger
import numpy as np
import pandas as pd
import typer
from typer.testing import CliRunner

from name_that_llm import atlas as atlas_mod
from name_that_llm import kaggle_notebook as kn
from name_that_llm.config import INTERIM_DATA_DIR, PROJ_ROOT, REPORTS_DIR

app = typer.Typer()

V25_NB = (
    PROJ_ROOT
    / "notebooks"
    / "kaggle_submission_v25_cal_14b_gemma4late_atlas4b_mbert18_q8_wemm4_tfidfgroup_pb115hybrid_soup_pipe.ipynb"
)
V25_PUSH_DIR = INTERIM_DATA_DIR / "kaggle_push_v25_gemma4_atlas4b_pb115_hybrid"
EXAMPLE_JSON = REPORTS_DIR / "v27_ws12_params_example.json"
OUT_DIR = INTERIM_DATA_DIR / "v27_ws12_build"
V25_CLI_ARGS = [
    *("--lora", "lora_out_14b_full=0.3275", "--lora-temp", "lora_out_14b_full=1.6615"),
    *("--late-lora", "lora_out_gemma4_12b_step4=0.16375:lora_out_14b_full"),
    *("--lora-temp", "lora_out_gemma4_12b_step4=1.7678", "--pool-clean", "--lora-soup"),
    *("--lora-pipeline", "--t-svm", "3.5298", "--w-svm", "0.1176", "--modernbert-w", "0.14"),
    *("--modernbert-temp", "1.0797", "--modernbert-dir", "modernbert_out", "--groups"),
    *("--no-group-embed", "--centre-f", "0.0", "--no-assign", "--native-w", "0.4203"),
    *("--native-temp", "1.0259", "--wemm-w", "0.2254", "--wemm-temp", "1.0411"),
    *("--atlas-w", "0.25", "--atlas-alpha", "41.96", "--atlas-cover", "0.4"),
    *("--atlas-topk", "4", "--atlas-variant", "clipped_ll", "--glm-cover", "0.3"),
    *("--glm-weight", "1.25", "--glm-c", "1.0", "--glm-c18", "0.02"),
    *("--glm-mode", "hybrid_rbf_svc", "--glm-w18", "0.35", "--glm-llr-cap", "2.0"),
    *("--glm-prefix", "user-turn", "--glm-features", "pb115", "--balance", "0.0"),
    *("--replay-rows", "24", "--svm-check"),
]
# the functions ATLAS-4B and the extra rerankers call at test time
ATLAS_INFER_FNS = (
    "LoRALinear",
    "add_lora",
    "load_atlas_tokenizer",
    "AtlasLikelihoodModel",
    "tokenize_texts",
    "collate_ids",
    "load_atlas_checkpoint",
    "score_candidate_classes",
)
LABELS = [f"m{i:02d}" for i in range(18)]
RUNNER = CliRunner()


# ---------------------------------------------------------------- builds


def build(args: list[str], out: Path) -> dict:
    res = RUNNER.invoke(kn.app, ["--path", str(out), *args])
    if res.exit_code != 0:
        raise RuntimeError(f"build {args} failed: {res.exception!r}\n{res.output[-2000:]}")
    return json.loads(out.read_text(encoding="utf-8"))


def build_fails(args: list[str], out: Path) -> str:
    res = RUNNER.invoke(kn.app, ["--path", str(out), *args])
    assert res.exit_code != 0, f"build {args} should have failed"
    return repr(res.exception)[:160]


def src_of(cell: dict) -> str:
    return "".join(cell["source"])


def diff_cells(a: dict, b: dict) -> list[int]:
    assert len(a["cells"]) == len(b["cells"]), (len(a["cells"]), len(b["cells"]))
    return [
        i
        for i, (x, y) in enumerate(zip(a["cells"], b["cells"]))
        if x["cell_type"] != y["cell_type"] or src_of(x) != src_of(y)
    ]


def parse_all(nb: dict, tag: str) -> int:
    n = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        s = src_of(c)
        if s.startswith("%%writefile "):
            s = s.split("\n", 1)[1]
        ast.parse(s, filename=f"{tag}#cell{i}")
        n += 1
    return n


def find_cell(nb: dict, marker: str) -> str:
    hits = [src_of(c) for c in nb["cells"] if c["cell_type"] == "code" and marker in src_of(c)]
    assert len(hits) == 1, (marker, len(hits))
    return hits[0]


def top_defs(src: str) -> dict:
    """Top-level functions, and AtlasLikelihoodModel's methods as 'AtlasLikelihoodModel.<name>'."""
    tree = ast.parse(src)
    out = {}
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            out[n.name] = ast.dump(n)
        elif isinstance(n, ast.ClassDef):
            out[n.name] = ast.dump(n)
            for m in n.body:
                if isinstance(m, ast.FunctionDef):
                    seg = textwrap.dedent(ast.get_source_segment(src, m))
                    out[f"{n.name}.{m.name}"] = ast.dump(ast.parse(seg))
                    out[f"{n.name}.{m.name}#single_device"] = _single_device(seg)
    return out


def _single_device(seg: str) -> str:
    """score_batch_ll gained moves to lm_head's device (out_dev) and back (ret_dev) for a model
    split over two GPUs; on one device they are no-ops. The AST with those moves taken out."""
    seg = seg.replace(".to(out_dev)", "").replace(".to(ret_dev)", "")
    seg = seg.replace("device=out_dev", "device=input_ids.device")
    seg = "\n".join(
        ln for ln in seg.splitlines() if "out_dev = " not in ln and "ret_dev = " not in ln
    )
    return ast.dump(ast.parse(seg))


def check_flags_off(tmp: Path) -> tuple[dict, dict]:
    v25 = json.loads(V25_NB.read_text(encoding="utf-8"))
    base = build(["--preset", "v27"], OUT_DIR / "v27_base.ipynb")
    d = diff_cells(v25, base)
    assert d == [45], f"V27 base differs from V25 outside the atlas.py copy: {d}"
    s45 = src_of(base["cells"][45])
    assert s45 == "%%writefile /kaggle/temp/atlas/atlas.py\n" + kn.module_body(atlas_mod)
    old_defs = top_defs(src_of(v25["cells"][45]).split("\n", 1)[1])
    new_defs = top_defs(s45.split("\n", 1)[1])
    same = {f: old_defs.get(f) == new_defs.get(f) for f in ATLAS_INFER_FNS}
    # inference touches the class's __init__, trainable_state's keys and score_batch_ll, not
    # forward (training loss); score_batch_ll must match once the split-device moves are removed
    cls = "AtlasLikelihoodModel"
    for m in ("__init__", "trainable_state"):
        same[f"{cls}.{m}"] = old_defs.get(f"{cls}.{m}") == new_defs.get(f"{cls}.{m}")
    m = f"{cls}.score_batch_ll#single_device"
    same[m] = old_defs.get(m) == new_defs.get(m)
    same.pop(cls)
    assert all(same.values()), same
    changed = sorted(
        f
        for f in set(old_defs) | set(new_defs)
        if "#" not in f and old_defs.get(f) != new_defs.get(f)
    )

    legacy = build(V25_CLI_ARGS, tmp / "v25_legacy.ipynb")
    assert diff_cells(base, legacy) == [], "legacy V25 command line differs from --preset v27"
    via_json = build(["--blend-params", str(EXAMPLE_JSON)], tmp / "v25_json.ipynb")
    assert diff_cells(base, via_json) == [], "--blend-params example differs from --preset v27"

    # precedence: defaults < preset < JSON < command line
    over_cli = build(["--preset", "v27", "--glm-cover", "0.35"], tmp / "over_cli.ipynb")
    d_cli = diff_cells(base, over_cli)
    glm_setup = find_cell(over_cli, "GLM_COVER, GLM_WEIGHT")
    assert "GLM_COVER, GLM_WEIGHT, GLM_C, GLM_C18 = 0.35, 1.25" in glm_setup
    js = json.loads(EXAMPLE_JSON.read_text())
    js["params"]["glm_cover"] = 0.33
    js["params"]["lora_ens6"] = ["lora_out_14b_full"]
    p_js = tmp / "p.json"
    p_js.write_text(json.dumps(js))
    over_js = build(["--preset", "v27", "--blend-params", str(p_js)], tmp / "over_js.ipynb")
    assert "= 0.33, 1.25" in find_cell(over_js, "GLM_COVER, GLM_WEIGHT")
    assert "LORA_ENS6, LORA_ENS6_MAX_S = ['lora_out_14b_full'], 7200.0" in src_of(
        over_js["cells"][1]
    )
    both = build(
        ["--preset", "v27", "--blend-params", str(p_js), "--glm-cover", "0.31"],
        tmp / "over_both.ipynb",
    )
    assert "= 0.31, 1.25" in find_cell(both, "GLM_COVER, GLM_WEIGHT")

    bad = {}
    bad["v27_with_a3a"] = build_fails(
        ["--preset", "v27", "--stacker-sigma", "0.05"], tmp / "bad.ipynb"
    )
    for tag, doc in (
        ("bad_schema", {"schema": "x", "params": {"t_svm": 1.0}}),
        ("unknown_key", {"schema": kn.BLEND_PARAMS_SCHEMA, "params": {"t_svn": 1.0}}),
        ("forbidden_key", {"schema": kn.BLEND_PARAMS_SCHEMA, "params": {"push_dir": "x"}}),
        ("wrong_type", {"schema": kn.BLEND_PARAMS_SCHEMA, "params": {"atlas_topk": 4.5}}),
    ):
        pb = tmp / f"{tag}.json"
        pb.write_text(json.dumps(doc))
        bad[tag] = build_fails(["--preset", "v27", "--blend-params", str(pb)], tmp / "bad.ipynb")
    bad["average_without_atlas4b"] = build_fails(
        [
            "--preset",
            "v27",
            "--atlas-w",
            "0",
            "--atlas8b-w",
            "0.2",
            "--atlas8b-alpha",
            "30",
            "--atlas8b-mode",
            "average",
        ],
        tmp / "bad.ipynb",
    )
    bad["atlas8b_without_alpha"] = build_fails(
        ["--preset", "v27", "--atlas8b-w", "0.2"], tmp / "bad.ipynb"
    )
    bad["ens6_unknown_member"] = build_fails(
        ["--preset", "v27", "--lora-ens6", "lora_out_nope"], tmp / "bad.ipynb"
    )
    return base, {
        "status": "OK",
        "cells": len(base["cells"]),
        "v27_vs_v25_diff_cells": d,
        "cell45_note": "%%writefile atlas.py copy: atlas.py gained training-only code after V25; "
        f"inference code identical: {sorted(f for f, ok in same.items() if ok)}; "
        "AtlasLikelihoodModel.forward (training loss modes) and score_batch_ll's split-device "
        "moves (no-ops on one GPU) are the only class changes",
        "atlas_py_defs_changed_since_v25": changed,
        "legacy_v25_cli_equals_v27_base": True,
        "example_json_equals_v27_base": True,
        "cli_override_glm_cover_diff_cells": d_cli,
        "precedence_preset_json_cli": "OK",
        "refused": bad,
    }


FLAG_SETS = {
    "atlas8b_second": ["--atlas8b-w", "0.1", "--atlas8b-alpha", "40.0"],
    "atlas8b_average": [
        "--atlas8b-w",
        "0.25",
        "--atlas8b-alpha",
        "40.0",
        "--atlas8b-mode",
        "average",
        "--atlas8b-mix",
        "0.5",
    ],
    "atlas8b_replace": [
        "--atlas8b-w",
        "0.25",
        "--atlas8b-alpha",
        "40.0",
        "--atlas8b-mode",
        "replace",
        "--atlas8b-folds",
        "0,1,2",
    ],
    "llama3b_second": ["--llama3b-w", "0.0378"],
    "glm_cover_quant": [
        "--glm-cover",
        "0.35",
        "--glm-segments",
        "__SEG__",
        "--glm-fixed-s",
        "1500",
        "--glm-per-passage-s",
        "3.9",
        "--glm-check-tol",
        "0.15",
    ],
    "ens6_14b_gemma4": [
        "--lora-ens6",
        "lora_out_14b_full",
        "--lora-ens6",
        "lora_out_gemma4_12b_step4",
        "--lora-ens6-max-h",
        "1.5",
    ],
    "blend_params_json": ["--blend-params", "__JSON__"],
    "atlas4b_top3_glm025": ["--atlas-topk", "3", "--glm-cover", "0.25"],
    "json_atlas8b_average_top3_glm025": ["--blend-params", "__JSON8B__"],
}
# ws01/ws03/ws05: ATLAS-8B average with nested w/alpha from the params JSON, ATLAS-4B at top-3
# and GLM cover 0.25 to make room for it (values here are placeholders, not fitted)
JSON_8B_PARAMS = {
    "atlas_topk": 3,
    "glm_cover": 0.25,
    "atlas8b_w": 0.3,
    "atlas8b_alpha": 38.5,
    "atlas8b_mode": "average",
    "atlas8b_mix": 0.5,
}
ALT_SEGMENTS = {
    "someone/glm53-q2k-segs": [["glm53_q2k-seg00.gguf", 11], ["glm53_q2k-seg01.gguf", 13]],
    "someone/glm53-flash-q2k-segs": [["flash_q2k-seg00.gguf", 7]],
}


def check_flags_on(base: dict, tmp: Path) -> tuple[dict, dict]:
    seg_p = tmp / "segments.json"
    seg_p.write_text(json.dumps(ALT_SEGMENTS))
    js = json.loads(EXAMPLE_JSON.read_text())
    js["params"].update({"atlas_w": 0.2281, "glm_weight": 1.1, "native_w": 0.43})
    json_p = tmp / "params.json"
    json_p.write_text(json.dumps(js))
    js8 = json.loads(EXAMPLE_JSON.read_text())
    js8["params"].update(JSON_8B_PARAMS)
    json8_p = tmp / "params_8b.json"
    json8_p.write_text(json.dumps(js8))
    nbs, out = {}, {}
    for tag, flags in FLAG_SETS.items():
        args = [
            a.replace("__SEG__", str(seg_p))
            .replace("__JSON__", str(json_p))
            .replace("__JSON8B__", str(json8_p))
            for a in flags
        ]
        nb = build(["--preset", "v27", *args], OUT_DIR / f"v27_{tag}.ipynb")
        nbs[tag] = nb
        n_code = parse_all(nb, tag)
        rec = {"code_cells_parsed": n_code, "cells": len(nb["cells"])}
        if len(nb["cells"]) == len(base["cells"]):
            rec["changed_cells"] = diff_cells(base, nb)
        out[tag] = rec
    # expected changes against the base
    n0 = len(base["cells"])
    assert out["atlas8b_second"]["cells"] == n0 + 6  # pre cell + markdown + 4 code cells
    assert out["llama3b_second"]["cells"] == n0 + 6
    assert out["atlas8b_average"]["cells"] == n0 + 6
    assert out["atlas8b_replace"]["cells"] == n0 + 6 - 5  # ATLAS-4B's 5 cells dropped
    rep = "\n".join(src_of(c) for c in nbs["atlas8b_replace"]["cells"])
    assert "def atlas_stage(" not in rep and "def rr_stage(" in rep
    assert out["glm_cover_quant"]["changed_cells"] == [0, 29, 30, 48], out["glm_cover_quant"]
    assert out["ens6_14b_gemma4"]["changed_cells"] == [1, 19, 42], out["ens6_14b_gemma4"]
    assert out["blend_params_json"]["changed_cells"] == [0, 30, 36, 37, 43, 44], out[
        "blend_params_json"
    ]
    assert out["atlas4b_top3_glm025"]["changed_cells"] == [0, 30, 43, 44], out[
        "atlas4b_top3_glm025"
    ]
    assert "= 0.25, 1.25" in find_cell(nbs["atlas4b_top3_glm025"], "GLM_COVER, GLM_WEIGHT")
    assert "0.4, 3, 'clipped_ll'" in find_cell(nbs["atlas4b_top3_glm025"], "ATLAS_W, ATLAS_ALPHA")
    nb8 = nbs["json_atlas8b_average_top3_glm025"]
    assert len(nb8["cells"]) == n0 + 6
    ns8 = {}
    exec(find_cell(nb8, "RR_STAGES = ").split("RR_WORK =")[0], ns8)  # noqa: S102
    st8 = ns8["RR_STAGES"]
    assert len(st8) == 1 and st8[0]["name"] == "atlas8b" and st8[0]["mode"] == "average"
    assert (st8[0]["weight"], st8[0]["alpha"], st8[0]["mix"], st8[0]["topk"]) == (
        0.3,
        38.5,
        0.5,
        3,
    )
    assert st8[0]["split"] and st8[0]["out_leaf"] == "atlas_qwen8b_gence_5fold"
    assert st8[0]["base_spec"]["hidden_size"] == 4096 and st8[0]["max_min"] == 120.0
    assert "= 0.25, 1.25" in find_cell(nb8, "GLM_COVER, GLM_WEIGHT")
    assert "0.4, 3, 'clipped_ll'" in find_cell(nb8, "ATLAS_W, ATLAS_ALPHA")
    out["json_atlas8b_average_top3_glm025"]["rr_stage"] = {
        k: st8[0][k]
        for k in (
            "name",
            "mode",
            "weight",
            "alpha",
            "mix",
            "cover",
            "topk",
            "folds",
            "max_min",
            "sec_per_pass",
            "split",
        )
    }
    g = find_cell(nbs["glm_cover_quant"], "GLM_COVER, GLM_WEIGHT")
    assert "GLM_FIXED_S, GLM_PER_PASSAGE_S, GLM_SAFETY = 1500.0, 3.9, 1.25" in g
    assert json.dumps(ALT_SEGMENTS) in g
    assert "index('flash:lp_mean')]).max() < 0.15" in find_cell(
        nbs["glm_cover_quant"], "def glm_stage("
    )
    return nbs, {"status": "OK", "builds": out}


# ---------------------------------------------------------------- mocked reranker stage

FAKE_ATLAS = """
import os
import time

import numpy as np

FOLD = [None]


def _log(msg):
    p = os.environ.get("FAKE_ATLAS_LOG")
    if p:
        with open(p, "a") as f:
            f.write(msg + "\\n")


def load_atlas_tokenizer(base):
    return None


def load_causal_lm(base, dtype, device, ckpt=False, device2=None, force_split=False):
    _log(f"load {base}")
    return None


class AtlasLikelihoodModel:
    def __init__(self, lm, **kw):
        pass


def load_atlas_checkpoint(core, path):
    FOLD[0] = int(os.path.basename(path)[4:])
    sleep_from = os.environ.get("FAKE_ATLAS_SLEEP_FROM_FOLD")
    if sleep_from is not None and FOLD[0] >= int(sleep_from):
        time.sleep(600)


def fake_score(text, c, fold):
    return -0.01 * len(text) - 0.1 * c + 0.02 * fold * ((c % 3) - 1)


def score_candidate_classes(core, tok, texts, cand, bs=16, max_len=384, amp_dtype=None):
    arr = np.array(
        [[fake_score(t, int(c), FOLD[0]) for c in row] for t, row in zip(texts, cand)],
        dtype=np.float32,
    ).reshape(len(texts), cand.shape[1])
    return {"clipped_ll": arr, "mean_ll": arr + 0.5, "sum_ll": arr * 10.0}
"""


def fake_score(text: str, c: int, fold: int) -> float:
    return -0.01 * len(text) - 0.1 * c + 0.02 * fold * ((c % 3) - 1)


def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


class _Sub:
    def __init__(self, lp):
        self.model = pd.Series(np.asarray(LABELS)[lp.argmax(1)])


def make_inputs(root: Path, which: list[str], base_dir_exists: bool = False) -> None:
    """Fake /kaggle/input: reranker outputs, their base models, and decoys of the same shape."""
    tr = pd.DataFrame(
        {
            "id": [f"tr{i}" for i in range(60)],
            "text": [f"train passage {i} " * (1 + i % 4) for i in range(60)],
        }
    )
    for name in which:
        reg = kn.RERANKERS[name]
        d = root / "notebooks" / reg["kernel"] / reg["out_leaf"]
        for k in range(5):
            (d / f"fold{k}").mkdir(parents=True, exist_ok=True)
        base_trained = "/kaggle/input/models/never/mounted/here"
        (d / "meta.json").write_text(
            json.dumps(
                {
                    "labels": LABELS,
                    "cfg": {
                        "base_dir": base_trained,
                        "n_prefix": 4,
                        "r": 16,
                        "alpha": 32.0,
                        "chunk_size": 64,
                        "clip_tok_nll": 10.0,
                        "eval_bs": 8,
                        "max_len": 384,
                    },
                }
            )
        )
        rows = []
        for i, t in tr.iterrows():
            r = {"id": t["id"], "fold": i % 5}
            for c, lab in enumerate(LABELS):
                r[f"clipped_ll__{lab}"] = fake_score(t["text"], c, 0)
            rows.append(r)
        pd.DataFrame(rows).to_parquet(d / "oof_atlas_scores.parquet", index=False)
    cfgs = {
        "models/qwen-lm/qwen-3/transformers/8b-base/1": ("qwen3", 4096, 36),
        "models/qwen-lm/qwen-3-embedding/transformers/8b/1": ("qwen3", 4096, 36),  # decoy
        "models/qwen-lm/qwen-3/transformers/8b/1": ("qwen3", 4096, 36),  # decoy: not base
        "models/hark99/unsloth-llama-3-2-3b/transformers/default/1/llama-3.2-3b": (
            "llama",
            3072,
            28,
        ),
        "models/meta/llama-3.2-3b-embedding/1": ("llama", 3072, 28),  # decoy
    }
    for rel, (mt, h, n) in cfgs.items():
        if "8b-base" in rel and "atlas8b" not in which:
            continue
        if "unsloth" in rel and "llama3b" not in which:
            continue
        (root / rel).mkdir(parents=True, exist_ok=True)
        (root / rel / "config.json").write_text(
            json.dumps({"model_type": mt, "hidden_size": h, "num_hidden_layers": n})
        )


def run_rr(
    nb: dict,
    work: Path,
    inp: Path,
    *,
    rerun: bool,
    logp: np.ndarray,
    test: pd.DataFrame,
    extra: dict | None = None,
    n_gpus: int = 0,
    stage_over: dict | None = None,
    t_start: float | None = None,
    env: dict | None = None,
) -> tuple[dict, str]:
    """Run the notebook's reranker cells in a namespace with mocked globals."""
    setup = find_cell(nb, "RR_STAGES = ")
    worker = find_cell(nb, "%%writefile /kaggle/temp/rerank/rerank_worker.py").split("\n", 1)[1]
    stage = find_cell(nb, "def rr_stage(")
    work.mkdir(parents=True, exist_ok=True)
    (work / "rerank_worker.py").write_text(worker, encoding="utf-8")
    (work / "atlas.py").write_text(FAKE_ATLAS, encoding="utf-8")
    tr = pd.DataFrame(
        {
            "id": [f"tr{i}" for i in range(60)],
            "text": [f"train passage {i} " * (1 + i % 4) for i in range(60)],
        }
    )
    torch_mock = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: n_gpus > 0, device_count=lambda: n_gpus, empty_cache=lambda: None
        )
    )
    saved = {}
    ns = {
        "np": np,
        "pd": pd,
        "glob": glob_mod,
        "os": os,
        "json": json,
        "time": time,
        "gc": __import__("gc"),
        "torch": torch_mock,
        "Path": lambda s: Path(str(s).replace("/kaggle/temp/rerank", str(work))),
        "test": test,
        "train": tr,
        "CLASSES": np.asarray(LABELS),
        "RERUN": rerun,
        "T_START": time.time() if t_start is None else t_start,
        "DEADLINE_S": 8.5 * 3600,
        "GLM_SAFETY": 1.25,
        "GLM_FIXED_S": 10.0,
        "GLM_PER_PASSAGE_S": 0.01,
        "GLM_COVER": 0.3,
        "logp": logp.copy(),
        "log_softmax": log_softmax,
        "write_submission": lambda lp: _Sub(lp),
        "submission": _Sub(logp),
        "replay_save": lambda name, info: saved.__setitem__(name, info),
        **(extra or {}),
    }
    exec(setup, ns)  # noqa: S102
    ns["RR_WORK"], ns["RR_INPUT_ROOT"] = work, inp.as_posix()
    for s in ns["RR_STAGES"]:
        s.update(stage_over or {})
    old_env = dict(os.environ)
    os.environ.update(env or {})
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(stage, ns)  # noqa: S102
    finally:
        os.environ.clear()
        os.environ.update(old_env)
    ns["_saved"] = saved
    return ns, buf.getvalue()


def expected(base_lp, logp, cfg, folds, texts, keep, w):
    n_sel = min(len(texts), max(1, round(cfg["cover"] * len(texts))))
    sel = np.argsort(np.exp(base_lp).max(axis=1), kind="stable")[:n_sel]
    cand = np.argsort(-base_lp[sel], axis=1, kind="stable")[:, : cfg["topk"]]
    ll = np.mean(
        [
            [[fake_score(texts[i], int(c), k) for c in row] for i, row in zip(sel, cand)]
            for k in folds
        ],
        axis=0,
    )
    delta = np.zeros_like(logp)
    delta[sel[:, None], cand] = cfg["alpha"] * (ll - ll.mean(axis=1, keepdims=True))
    return log_softmax(base_lp + keep * (logp - base_lp) + w * delta)


def check_rerank_mocks(nbs: dict, tmp: Path) -> dict:
    rng = np.random.default_rng(0)
    n = 12
    test = pd.DataFrame(
        {
            "id": [f"t{i}" for i in range(n)],
            "text": [f"passage {i} " * (1 + i % 5) for i in range(n)],
        }
    )
    texts = test.text.tolist()
    pre = log_softmax(rng.normal(0, 1.5, (n, 18)))
    post4b = log_softmax(pre + rng.normal(0, 0.3, (n, 18)))  # stands for ATLAS-4B's result
    res = {}

    # 1. Llama-3B 'second', interactive=False rerun, 2 mocked GPUs -> 2 workers (folds 0-2, 3-4)
    inp = tmp / "inp_llama"
    make_inputs(inp, ["llama3b"])
    log_p = tmp / "llama.log"
    ns, out = run_rr(
        nbs["llama3b_second"],
        tmp / "w1",
        inp,
        rerun=True,
        logp=post4b,
        test=test,
        extra={"LOGP_PRE_ATLAS": pre, "logp_atlas": post4b},
        n_gpus=2,
        env={"FAKE_ATLAS_LOG": str(log_p)},
    )
    cfg = ns["RR_STAGES"][0]
    want = expected(pre, post4b, cfg, range(5), texts, 1.0, cfg["weight"])
    assert np.allclose(ns["logp"], want, atol=1e-5), out
    loads = log_p.read_text().splitlines()
    assert len(loads) == 2 and all("unsloth-llama-3-2-3b" in x for x in loads), loads
    assert "'gpu': 0" not in out and "codes={0: 0, 1: 0}" in out, out
    res["llama3b_second_2workers"] = {
        "max_abs_err": float(np.abs(ns["logp"] - want).max()),
        "workers": 2,
        "base_chosen": loads[0].split()[-1][-40:],
    }

    # 2. ATLAS-8B 'average', commit run (probe check), split worker; decoys of the 8B shape
    inp8 = tmp / "inp_8b"
    make_inputs(inp8, ["atlas8b"])
    log8 = tmp / "a8.log"
    ns, out = run_rr(
        nbs["atlas8b_average"],
        tmp / "w2",
        inp8,
        rerun=False,
        logp=post4b,
        test=test,
        extra={"LOGP_PRE_ATLAS": pre, "logp_atlas": post4b},
        env={"FAKE_ATLAS_LOG": str(log8)},
    )
    cfg = ns["RR_STAGES"][0]
    assert cfg["split"] and "--split" in find_cell(nbs["atlas8b_average"], "def rr_stage(")
    want = expected(pre, post4b, cfg, range(5), texts, 1 - cfg["mix"], cfg["mix"] * cfg["weight"])
    assert np.allclose(ns["logp"], want, atol=1e-5), out
    base8 = log8.read_text().splitlines()
    assert len(base8) == 1 and "8b-base" in base8[0] and "embedding" not in base8[0], base8
    assert ns["_saved"]["atlas8b_fold0"]["status"] == "OK", ns["_saved"]
    res["atlas8b_average_commit_probe"] = {
        "max_abs_err": float(np.abs(ns["logp"] - want).max()),
        "probe": ns["_saved"]["atlas8b_fold0"],
        "base_chosen_is_8b_base": True,
    }

    # 3. 'average' with ATLAS-4B failed -> ATLAS-8B alone at its full weight
    ns, out = run_rr(
        nbs["atlas8b_average"],
        tmp / "w3",
        inp8,
        rerun=True,
        logp=pre,
        test=test,
        extra={"LOGP_PRE_ATLAS": pre, "logp_atlas": None},
    )
    want = expected(pre, pre, cfg, range(5), texts, 1.0, cfg["weight"])
    assert np.allclose(ns["logp"], want, atol=1e-5), out
    res["atlas8b_average_4b_failed_full_weight"] = True

    # 4. 'replace', folds 0,1,2 only
    ns, out = run_rr(
        nbs["atlas8b_replace"],
        tmp / "w4",
        inp8,
        rerun=True,
        logp=pre,
        test=test,
        extra={"LOGP_PRE_ATLAS": pre},
    )
    cfg = ns["RR_STAGES"][0]
    want = expected(pre, pre, cfg, [0, 1, 2], texts, 1.0, cfg["weight"])
    assert np.allclose(ns["logp"], want, atol=1e-5), out
    res["atlas8b_replace_folds012"] = True

    # 5. missing checkpoint / base model: skip in the rerun, raise in the commit
    empty = tmp / "inp_empty"
    empty.mkdir()
    ns, out = run_rr(
        nbs["llama3b_second"],
        tmp / "w5",
        empty,
        rerun=True,
        logp=post4b,
        test=test,
        extra={"LOGP_PRE_ATLAS": pre, "logp_atlas": post4b},
    )
    assert np.array_equal(ns["logp"], post4b) and "stage skipped" in out, out
    try:
        run_rr(
            nbs["llama3b_second"],
            tmp / "w5",
            empty,
            rerun=False,
            logp=post4b,
            test=test,
            extra={"LOGP_PRE_ATLAS": pre, "logp_atlas": post4b},
        )
        raise AssertionError("commit run should fail on a missing checkpoint")
    except FileNotFoundError:
        pass
    only_decoys = tmp / "inp_decoys"
    make_inputs(only_decoys, ["atlas8b"])
    shutil.rmtree(only_decoys / "models/qwen-lm/qwen-3/transformers/8b-base")
    ns, out = run_rr(
        nbs["atlas8b_second"],
        tmp / "w6",
        only_decoys,
        rerun=True,
        logp=post4b,
        test=test,
        extra={"LOGP_PRE_ATLAS": pre, "logp_atlas": post4b},
    )
    assert np.array_equal(ns["logp"], post4b) and "attach the base model" in out, out
    res["missing_ckpt_skip_rerun_raise_commit"] = True
    res["embedding_and_non_base_decoys_rejected"] = True

    # 6. no time left before the GLM reserve -> skipped, blend unchanged
    ns, out = run_rr(
        nbs["llama3b_second"],
        tmp / "w7",
        inp,
        rerun=True,
        logp=post4b,
        test=test,
        extra={"LOGP_PRE_ATLAS": pre, "logp_atlas": post4b},
        t_start=time.time() - 8.5 * 3600,
    )
    assert np.array_equal(ns["logp"], post4b) and "stage skipped" in out, out
    res["no_time_skip"] = True

    # 7. per-stage budget: folds >= 1 hang, the stage stops at its deadline and keeps fold 0
    t0 = time.time()
    ns, out = run_rr(
        nbs["llama3b_second"],
        tmp / "w8",
        inp,
        rerun=True,
        logp=post4b,
        test=test,
        extra={"LOGP_PRE_ATLAS": pre, "logp_atlas": post4b},
        stage_over={"max_min": 1.5, "sec_per_pass": 1e-6, "load_s": 0.0},
        env={"FAKE_ATLAS_SLEEP_FROM_FOLD": "1"},
    )
    cfg = ns["RR_STAGES"][0]
    want = expected(pre, post4b, cfg, [0], texts, 1.0, cfg["weight"])
    assert "reached its deadline" in out and np.allclose(ns["logp"], want, atol=1e-5), out
    res["deadline_kill_merges_done_folds"] = {
        "folds_kept": [0],
        "stage_s": round(time.time() - t0, 1),
    }
    return {"status": "OK", **res}


# ---------------------------------------------------------------- mocked exact ensembles


def check_ens6_mocks(nbs: dict, base: dict, tmp: Path) -> dict:
    import torch

    nb = nbs["ens6_14b_gemma4"]
    main_src = find_cell(nb, "lora_logits = {}  # per member")
    late_src = find_cell(nb, "def late_lora_stage(")
    assert kn.ENS6_MAIN_SOUP_NEW in main_src and kn.ENS6_LATE_SOUP_NEW in late_src
    assert kn.ENS6_MAIN_SOUP_OLD in find_cell(base, "lora_logits = {}  # per member")
    d = tmp / "lora14"
    adapters = [str(d)] + [str(d / f"fold{k}") for k in range(5)]
    for a in adapters:
        Path(a).mkdir(parents=True, exist_ok=True)
        Path(a, "meta.json").write_text(
            json.dumps(
                {
                    "labels": LABELS,
                    "cfg": {
                        "keep": 40,
                        "layers": [1],
                        "r": 8,
                        "alpha": 16,
                        "max_len": 64,
                        "eval_bs": 4,
                    },
                }
            )
        )
    n = 6
    test = pd.DataFrame({"id": [f"t{i}" for i in range(n)], "text": [f"x{i}" for i in range(n)]})
    calls = {"pred": 0, "soup": 0, "finish": []}

    def pred(model, tok, texts, bs=16, max_len=64, amp_dtype=None):
        calls["pred"] += 1
        return np.random.default_rng(calls["pred"]).normal(size=(len(texts), 18))

    def soup(*a, **k):
        calls["soup"] += 1
        return object()

    probes = {k: (["p"], np.zeros((1, 18)), np.array(["m00"])) for k in range(5)}

    def mk_ns(t_start, name):
        return {
            "np": np,
            "json": json,
            "re": __import__("re"),
            "time": time,
            "gc": __import__("gc"),
            "glob": glob_mod,
            "os": os,
            "torch": torch,
            "CLASSES": np.asarray(LABELS),
            "test": test,
            "LORA_DIRS": {name: str(d)},
            "LORA_ADAPTERS": {name: adapters},
            "ON_KAGGLE": False,
            "LORA_SOUP": True,
            "LORA_PIPELINE": True,
            "LORA_TEMPS": {name: 1.5},
            "LORA_CENT_WEIGHTS": {},
            "LORA_ENS6": [name],
            "LORA_ENS6_MAX_S": 3600.0,
            "T_START": t_start,
            "find_base": lambda spec: "base",
            "load_tokenizer": lambda b: types.SimpleNamespace(eos_token="e", eos_token_id=0),
            "load_trunk": lambda *a, **k: object(),
            "LoRAClassifier": lambda *a, **k: object(),
            "load_checkpoint": lambda m, a, *x: None,
            "predict_logits": pred,
            "predict_logits_pipelined": pred,
            "merge_souped_checkpoints": soup,
            "unwrap_lora": lambda t: None,
            "replay_probes": lambda p: dict(probes),
            "replay_finish": lambda name, pairs, pr: calls["finish"].append(
                ({p[0] for p in pairs}, set(pr))
            ),
        }

    res = {}
    ns = mk_ns(time.time(), "lora_out_14b_full")
    with contextlib.redirect_stdout(io.StringIO()):
        exec(main_src, ns)  # noqa: S102
    # 6 test passes + 5 probe passes, no soup
    assert calls["pred"] == 11 and calls["soup"] == 0, calls
    assert calls["finish"][-1][0] == calls["finish"][-1][1] == set(range(5))
    res["main_full_ens6"] = {"predict_calls": calls["pred"], "soup_calls": calls["soup"]}
    calls.update(pred=0, soup=0)
    ns = mk_ns(time.time() - 7200.0, "lora_out_14b_full")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(main_src, ns)  # noqa: S102
    assert calls["pred"] == 1 and "budget spent after 1 of 6" in buf.getvalue(), calls
    assert calls["finish"][-1] == (set(), set()), calls["finish"][-1]
    res["main_budget_spent_keeps_full_fit"] = True
    # a member not in LORA_ENS6 is still souped
    calls.update(pred=0, soup=0)
    ns = mk_ns(time.time(), "lora_out_14b_full")
    ns["LORA_ENS6"] = []
    with contextlib.redirect_stdout(io.StringIO()):
        exec(main_src, ns)  # noqa: S102
    assert calls["soup"] == 1 and calls["pred"] == 6, calls
    res["main_not_listed_still_souped"] = True

    # late stage (Gemma-4) with the exact ensemble
    calls.update(pred=0, soup=0)
    name = "lora_out_gemma4_12b_step4"
    ns = mk_ns(time.time(), name)
    lfn = types.SimpleNamespace(
        load_tokenizer=ns["load_tokenizer"],
        load_trunk=ns["load_trunk"],
        LoRAClassifier=ns["LoRAClassifier"],
        load_checkpoint=ns["load_checkpoint"],
        unwrap_lora=ns["unwrap_lora"],
        merge_souped_checkpoints=soup,
        predict_logits=pred,
        predict_logits_pipelined=pred,
    )
    ns.update(
        {
            "LORA_FN": lfn,
            "found": {name: str(d)},
            "DEFAULT_BASE": {},
            "amp": torch.float32,
            "device": torch.device("cpu"),
            "GLM_SAFETY": 1.25,
            "GLM_FIXED_S": 10.0,
            "GLM_PER_PASSAGE_S": 0.01,
            "GLM_COVER": 0.3,
            "DEADLINE_S": 8.5 * 3600,
            "LATE_LORA": {name: {"share": 0.16375, "source": "lora_out_14b_full", "temp": 1.7678}},
            "lora_logits": {"lora_out_14b_full": np.zeros((n, 18))},
            "logp": log_softmax(np.zeros((n, 18))),
            "log_softmax": log_softmax,
            "write_submission": lambda lp: _Sub(lp),
            "submission": _Sub(np.zeros((n, 18))),
            "RERUN": True,
            "replay_save": lambda *a: None,
        }
    )
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(late_src, ns)  # noqa: S102
    assert calls["soup"] == 0 and calls["pred"] == 11, (calls, buf.getvalue()[-600:])
    res["late_gemma4_ens6"] = {"predict_calls": calls["pred"], "soup_calls": calls["soup"]}
    return {"status": "OK", **res}


# ---------------------------------------------------------------- mocked GLM inputs


def check_glm_mocks(nbs: dict, tmp: Path) -> dict:
    nb = nbs["glm_cover_quant"]
    setup = find_cell(nb, "GLM_COVER, GLM_WEIGHT")
    stage = find_cell(nb, "def glm_stage(")
    root = tmp / "kaggle"

    def kpath(s):
        return Path(str(s).replace("/kaggle", str(root)))

    ns = {"os": os, "Path": kpath}
    exec(setup.replace("from pathlib import Path\n", ""), ns)  # noqa: S102
    assert ns["GLM_COVER"] == 0.35 and ns["GLM_SEGMENTS"] == ALT_SEGMENTS
    assert ns["GLM_FIXED_S"] == 1500.0 and abs(ns["GLM_PER_PASSAGE_S"] - 3.9 * 1.25) < 1e-12
    inp = root / "input"
    for ref, files in ALT_SEGMENTS.items():
        for name, size in files:
            p = inp / "datasets" / ref / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x" * size)
    (inp / "notebooks/x/ntl-bin").mkdir(parents=True)
    (inp / "notebooks/x/ntl-bin/ntl-segrun").write_bytes(b"")
    feat_dir = inp / "datasets" / ns["GLM_TRAIN_FEATURES"] / "out"
    feat_dir.mkdir(parents=True)
    for tag in ("flash", "glm53"):
        (feat_dir / f"{tag}_features.csv").write_text("id,a\n1,0.5\n")
    real_glob = glob_mod.glob
    fake_glob = types.SimpleNamespace(
        glob=lambda pat, recursive=False: real_glob(
            pat.replace("/kaggle/input", inp.as_posix()), recursive=recursive
        )
    )
    ns.update({"glob": fake_glob, "pd": pd, "GLM_TAGS": ("flash", "glm53")})
    exec(stage.split("def pb115_inputs(")[0], ns)  # noqa: S102
    flash, glm53, _bin_dir, stored = ns["glm_inputs"]()
    assert len(flash) == 1 and len(glm53) == 2 and set(stored) == {"flash", "glm53"}
    bad = inp / "datasets/someone/glm53-q2k-segs/glm53_q2k-seg01.gguf"
    bad.write_bytes(b"x" * 5)
    try:
        ns["glm_inputs"]()
        raise AssertionError("wrong segment size should fail")
    except AssertionError as e:
        assert "not 13 bytes" in str(e), e
    bad.unlink()
    try:
        ns["glm_inputs"]()
        raise AssertionError("missing segment should fail")
    except AssertionError as e:
        assert "missing: attach" in str(e), e
    return {
        "status": "OK",
        "segments_found": [len(flash), len(glm53)],
        "wrong_size_and_missing_segment_fail": True,
    }


# ---------------------------------------------------------------- push-dir dry run


def dir_hash(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(d.rglob("*")):
        if p.is_file():
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def check_push_dir(tmp: Path) -> dict:
    if not V25_PUSH_DIR.exists():
        return {"status": "SKIPPED", "why": f"no {V25_PUSH_DIR}"}
    before = dir_hash(V25_PUSH_DIR)
    push = Path(shutil.copytree(V25_PUSH_DIR, tmp / "push_v27"))
    seg_p = tmp / "segments_push.json"
    seg_p.write_text(json.dumps(ALT_SEGMENTS))
    build(
        [
            "--preset",
            "v27",
            "--atlas8b-w",
            "0.25",
            "--atlas8b-alpha",
            "40",
            "--atlas8b-mode",
            "replace",
            "--llama3b-w",
            "0.0378",
            "--glm-segments",
            str(seg_p),
            "--push-dir",
            str(push),
        ],
        tmp / "push.ipynb",
    )
    meta = json.loads((push / "kernel-metadata.json").read_text())
    assert dir_hash(V25_PUSH_DIR) == before, "the V25 push dir was modified"
    for s in ("atlas8b", "llama3b"):
        assert kn.RERANKERS[s]["kernel"] in meta["kernel_sources"]
        assert kn.RERANKERS[s]["model"] in meta["model_sources"]
    assert all(r in meta["dataset_sources"] for r in ALT_SEGMENTS)
    assert not set(kn.SEGMENT_DATASETS) & set(meta["dataset_sources"])
    # flags off: the push dir's metadata is unchanged
    push0 = Path(shutil.copytree(V25_PUSH_DIR, tmp / "push_v27_base"))
    build(["--preset", "v27", "--push-dir", str(push0)], tmp / "push0.ipynb")
    meta0 = json.loads((push0 / "kernel-metadata.json").read_text())
    meta25 = json.loads((V25_PUSH_DIR / "kernel-metadata.json").read_text())
    assert meta0 == meta25, "flags-off push-dir metadata differs from V25's"
    return {
        "status": "OK",
        "v25_push_dir_untouched": True,
        "flags_off_metadata_equal": True,
        "kernel_sources_added": [kn.RERANKERS[s]["kernel"] for s in kn.RERANKERS],
        "segment_datasets_replaced": True,
    }


def check_ruff() -> dict:
    files = ["name_that_llm/kaggle_notebook.py", "name_that_llm/modeling/v27_ws12_verify.py"]
    rc = subprocess.run(
        [sys.executable, "-m", "ruff", "check", *files],
        cwd=PROJ_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    rf = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--check", *files],
        cwd=PROJ_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "status": "OK" if rc.returncode == rf.returncode == 0 else "FAIL",
        "ruff_check": (rc.stdout + rc.stderr).strip()[-400:],
        "ruff_format": (rf.stdout + rf.stderr).strip()[-400:],
    }


@app.command()
def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    with tempfile.TemporaryDirectory(prefix="v27_ws12_") as td:
        tmp = Path(td)
        logger.info("(a) flags off vs V25 ...")
        base, out["flags_off"] = check_flags_off(tmp)
        logger.info("(b) flags on: builds and AST ...")
        nbs, out["flags_on"] = check_flags_on(base, tmp)
        logger.info("(c) mocked reranker stage ...")
        out["rerank_mocks"] = check_rerank_mocks(nbs, tmp)
        logger.info("(c) mocked exact ensembles ...")
        out["ens6_mocks"] = check_ens6_mocks(nbs, base, tmp)
        logger.info("(c) mocked GLM inputs ...")
        out["glm_mocks"] = check_glm_mocks(nbs, tmp)
        logger.info("(d) push-dir dry run ...")
        out["push_dir"] = check_push_dir(tmp)
    out["ruff"] = check_ruff()
    out["elapsed_s"] = round(time.time() - t0, 1)
    path = REPORTS_DIR / "v27_ws12_verify.json"
    path.write_text(json.dumps(out, indent=2, default=str) + "\n")
    logger.info(f"wrote {path} in {out['elapsed_s']} s")
    assert out["ruff"]["status"] == "OK", out["ruff"]


if __name__ == "__main__":
    app()
