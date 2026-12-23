"""Cut every late stage of the V27c notebook on the CPU and check that a valid submission survives.

V27b's deadline was tested only on `sleep` commands, and its practice run never reached its limit, so
no real stage cell had ever been cut (references/2026-12-22-v27b-diagnosis.md). This script takes the
cells from the built V27c notebook and runs them in notebook order: the clock, the GLM driver, the
sibling rules, the GPT reader, Kimi, ATLAS and the final output checks. Only these parts are stubs:

- the four GPU workers (v1_stage, clm_member, kimi_worker, duel_worker), which write small valid
  replies, hang (with a child process of their own) or crash;
- the asset checks and the archived ATLAS likelihoods, which are not on this machine;
- the base ensemble, replaced by noisy logits for 600 training passages.

`/kaggle/` is rewritten to a temporary folder. After every cell that can change the submission, the
notebook's own `validate_submission` runs. A last case runs the end of infer.py with a native Q8 worker
that fails. Windows has no process groups, so there `os.killpg` is replaced by `taskkill /T`; the real
call was tested on Kaggle (data/interim/v27b_deadline_test_out/). GPU memory, disk speed and real stage
times are not tested.

    uv run python -m name_that_llm.fork_stage_test             # every case, about 5 min
    uv run python -m name_that_llm.fork_stage_test --case kimi_cut
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import nbformat as nbf
import numpy as np
import pandas as pd
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, PROJ_ROOT, RAW_DATA_DIR

app = typer.Typer()
NOTEBOOK = PROJ_ROOT / "notebooks" / "kaggle_submission_v27c_fork_lv65_q27b22_stagebudget.ipynb"
TOKENIZER = EXTERNAL_DATA_DIR / "tokenizers" / "qwen3" / "tokenizer.json"
STAGES = ["glm", "sibling", "clm", "kimi", "atlas"]
PLENTY = 20_000

# left: seconds before the deadline when a stage starts (the last value stays for later stages).
# hang/crash: what that stage's worker does. minimum: overrides, so that a cut takes seconds.
# expect: status of each stage; "applied" must also change at least one answer.
CASES = {
    "all_run": {"left": {}, "expect": {"glm": 1, "clm": 1, "kimi": 1, "atlas": 1}},
    "glm_refused": {"left": {"glm": 4300}, "expect": {"glm": 0, "clm": 1, "kimi": 1, "atlas": 1}},
    "glm_cut": {
        "left": {"glm": 8, "sibling": 0},
        "hang": "glm",
        "minimum": {"glm": 1},
        "expect": {"glm": 0, "clm": 0, "kimi": 0, "atlas": 0},
    },
    "short_after_glm": {
        "left": {"clm": 1500},
        "expect": {"glm": 1, "clm": 1, "kimi": 0, "atlas": 1},
    },
    "clm_refused": {"left": {"clm": 515}, "expect": {"glm": 1, "clm": 0, "kimi": 0, "atlas": 1}},
    "clm_slow_disk": {
        "left": {"clm": 315},
        "minimum": {"clm": 1},
        "expect": {"glm": 1, "clm": 0, "kimi": 0, "atlas": 1},
    },
    "clm_cut": {
        "left": {"clm": 128},
        "hang": "clm",
        "minimum": {"clm": 1, "clm_workers": 1},
        "expect": {"glm": 1, "clm": 0, "kimi": 0, "atlas": 1},
    },
    "kimi_refused": {
        "left": {"kimi": 3900},
        "expect": {"glm": 1, "clm": 1, "kimi": 0, "atlas": 1},
    },
    "kimi_cut": {
        "left": {"kimi": 430},
        "hang": "kimi",
        "minimum": {"kimi": 1},
        "expect": {"glm": 1, "clm": 1, "kimi": 0, "atlas": 1},
    },
    "atlas_cut": {
        "left": {"atlas": 70},
        "hang": "atlas",
        "expect": {"glm": 1, "clm": 1, "kimi": 1, "atlas": 0},
    },
    "nothing_left": {"left": {"clm": -5}, "expect": {"glm": 1, "clm": 0, "kimi": 0, "atlas": 0}},
    "glm_crash": {
        "left": {},
        "crash": "glm",
        "expect": {"glm": 0, "clm": 1, "kimi": 1, "atlas": 1},
    },
    "clm_crash": {
        "left": {},
        "crash": "clm",
        "expect": {"glm": 1, "clm": 0, "kimi": 1, "atlas": 1},
    },
    "kimi_crash": {
        "left": {},
        "crash": "kimi",
        "expect": {"glm": 1, "clm": 1, "kimi": 0, "atlas": 1},
    },
    "atlas_crash": {
        "left": {},
        "crash": "atlas",
        "expect": {"glm": 1, "clm": 1, "kimi": 1, "atlas": 0},
    },
}

WORKER_HEAD = """import argparse, os, subprocess, sys, time
import numpy as np, pandas as pd
STAGE = "{stage}"
if os.environ.get("NTL_TEST_HANG") == STAGE:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    with open(os.environ["NTL_TEST_PIDS"], "a") as f:
        f.write(f"{{os.getpid()}}\\n{{child.pid}}\\n")
    time.sleep(600)
if os.environ.get("NTL_TEST_CRASH") == STAGE:
    raise SystemExit(3)
p = argparse.ArgumentParser()
for name in {args}:
    p.add_argument("--" + name)
a, _ = p.parse_known_args()
"""

WORKERS = {
    "v1_stage.py": (
        "glm",
        ["final-logits", "post-logits", "out", "report"],
        """import json
z = np.load(a.final_logits)
post, labels = z["logits"].copy(), z["labels"].astype(str)
post[:40, labels.tolist().index("glm-5.3")] += 20
np.savez(a.post_logits, ids=z["ids"], labels=labels, logits=post, sel_mask=np.arange(len(post)) < 40)
pd.DataFrame({"id": z["ids"].astype(str), "model": labels[post.argmax(1)]}).to_parquet(a.out, index=False)
json.dump({"status": "applied"}, open(a.report, "w"))
""",
    ),
    "clm_member.py": (
        "clm",
        ["texts", "out"],
        """d = pd.read_csv(a.texts, dtype={"id": str})
p = np.full((len(d), 4), 0.25)
p[:8] = [0.997, 0.001, 0.001, 0.001]
np.savez(a.out, ids=d.id.to_numpy(dtype=str), p=p, ok=np.ones(len(d), bool))
""",
    ),
    "kimi_worker.py": (
        "kimi",
        ["request", "output"],
        """import kimi_plan
z = np.load(a.request)
labels, s = z["labels"].tolist(), z["scores"]
q, _ = kimi_plan.candidates(s, labels, z["current"], z["locked"], np.full((len(s), 18), np.nan))
probe = np.zeros((len(q), 18))
second = np.argsort(-s[q], axis=1, kind="stable")[:, 1]
probe[np.arange(6), second[:6]] = 40
np.savez(a.output, rows=q, ids=z["ids"][q], labels=z["labels"], probe=probe,
         shift=np.zeros_like(probe), contrast=np.zeros(len(q), bool))
""",
    ),
    "duel_worker.py": (
        "atlas",
        ["request", "output"],
        """d = pd.read_parquet(a.request)
v = np.full((len(d), 2), -2.0)
v[:, 1] -= 1.0
v[:3, 1] += 1.9
np.savez(a.output, ids=d.id.to_numpy(dtype=str), a=d.first_label.to_numpy(dtype=str),
         b=d.second_label.to_numpy(dtype=str), n=d.n_tokens.to_numpy(), values=v)
""",
    ),
}


def alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}"], check=False, capture_output=True, text=True
        )
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def use_taskkill() -> None:
    def killpg(pid, _sig):
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)], check=False, capture_output=True
        )

    os.killpg, signal.SIGKILL = killpg, 9


def load_cells(root: str) -> list[str]:
    nb = nbf.read(NOTEBOOK, as_version=4)
    return [c.source.replace("/kaggle/", root + "/") for c in nb.cells if c.cell_type == "code"]


def find(cells: list[str], anchor: str) -> int:
    hits = [i for i, s in enumerate(cells) if anchor in s]
    if len(hits) != 1:
        raise ValueError(f"{anchor!r} matches {len(hits)} cells")
    return hits[0]


def make_inputs(root: Path, rng) -> pd.DataFrame:
    """Competition files, the GPT reader's head and base model, and the ATLAS folders."""
    data = root / "input" / "competitions" / "name-that-llm"
    for folder in (data, root / "working", root / "temp", root / "tagged", root / "atlas"):
        folder.mkdir(parents=True)
    train = pd.read_csv(RAW_DATA_DIR / "train.csv")
    train.to_csv(data / "train.csv", index=False)
    test = train.sample(600, random_state=5).reset_index(drop=True)
    test["id"] = [f"{x:012x}" for x in rng.choice(2**40, len(test), replace=False)]
    test[["id", "text"]].to_csv(data / "test.csv", index=False)
    (root / "tagged" / "ntl_classlm_head.json").write_text('{"arm": "realc"}')
    (root / "tagged" / "config.json").write_text("{}")
    (root / "tagged" / "model.safetensors").write_bytes(bytes(1 << 20))
    (root / "atlas" / "tokenizer.json").write_bytes(TOKENIZER.read_bytes())
    labels = sorted(train.model.unique())
    (root / "atlas" / "atlas_config.json").write_text(json.dumps({"labels": labels}))
    return test


def run_case(name: str) -> None:
    case = CASES[name]
    if os.name == "nt":
        use_taskkill()
    rng = np.random.default_rng(0)
    root = Path(tempfile.mkdtemp(prefix="ntl_stage_")).resolve()
    test = make_inputs(root, rng)
    cells = load_cells(root.as_posix())
    os.chdir(root / "working")
    sys.path.insert(0, str(root / "working"))
    for source in cells:
        if source.startswith("%%writefile "):
            head, body = source.split("\n", 1)
            Path(head.split()[1]).write_text(body, encoding="utf-8")
    for file, (stage, args, body) in WORKERS.items():
        Path(file).write_text(WORKER_HEAD.format(stage=stage, args=args) + body, encoding="utf-8")
    pids = root / "pids.txt"
    pids.touch()
    os.environ.update(
        NTL_TEST_HANG=case.get("hang", ""),
        NTL_TEST_CRASH=case.get("crash", ""),
        NTL_TEST_PIDS=str(pids),
        PYTHONPATH=str(root / "working"),
    )
    os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)

    ns: dict = {"__name__": "__main__"}

    def execute(anchor):
        exec(compile(cells[find(cells, anchor)], anchor, "exec"), ns)  # noqa: S102

    execute("NOTEBOOK_STARTED = time.monotonic()")
    execute("class StageLedger:")
    labels = ns["VALID_LABELS"]

    # stand-in for the base ensemble: the true class plus noise, so that many margins are small
    truth = np.array([labels.index(m) for m in test.model])
    logits = rng.normal(0, 0.6, (len(test), 18))
    logits[np.arange(len(test)), truth] += 1.5
    logits -= np.log(np.exp(logits).sum(1, keepdims=True))
    final = str(root / "temp" / "final_logits.npz")
    np.savez(final, ids=test.id.to_numpy(dtype=str), labels=np.array(labels), logits=logits)
    base = pd.DataFrame({"id": test.id, "model": np.array(labels)[logits.argmax(1)]})
    base.to_parquet(ns["OUT"], index=False)
    head_sha = hashlib.sha256((root / "tagged" / "ntl_classlm_head.json").read_bytes()).hexdigest()
    v1_out = root / "working" / "v1"
    v1_out.mkdir()
    (root / "temp" / "v1-work").mkdir()
    ns.update(
        sys=sys,
        FINAL_LOGITS=final,
        NB_T0=time.time(),
        base_predictions=base,
        base_class_order=np.array(labels),
        V1_ENABLED=True,
        V1_PACK=False,
        V1_PREFETCH=False,
        V1_SEQ_BATCH=8,
        V1_UBATCH_DIV=1,
        V1_COST={},
        V1_DIR=root / "working",
        V1_OUT=v1_out,
        V1_BIN="none",
        V1_FLASH=root,
        V1_GLM53=root,
        V1_ENV=dict(os.environ),
        PB115_DIR="none",
        TAGGED_HEAD=str(root / "tagged"),
        TAGGED_BASE=str(root / "tagged"),
    )

    import atlas_rules
    import duel_apply
    import kimi_plan
    import ntl_deadline

    def read_train(train_file, _archived, names, _asset_labels):
        frame = pd.read_csv(train_file, dtype={"id": str})
        target = np.array([names.index(m) for m in frame.model])
        scores = -2 + rng.normal(0, 0.05, (len(frame), 18))
        scores[np.arange(len(frame)), target] += 0.05
        return frame, scores, target

    kimi_plan.verify_inputs = lambda _root: None
    kimi_plan.load_reference = lambda _cache, frame: np.full((len(frame), 18), np.nan)
    duel_apply.folders = lambda _root: (root / "atlas", root / "atlas")
    atlas_rules.read_train = read_train
    ntl_deadline.MINIMUM_S.update(case.get("minimum", {}))

    drivers = {
        "glm": "temporary_output = V1_OUT",
        "sibling": 'print("Checking sibling models and typography"',
        "clm": "def _clm_member(",
        "kimi": "from kimi_apply import run as run_kimi",
        "atlas": "from duel_apply import run as compare_final_pairs",
    }
    order = sorted(STAGES, key=lambda s: find(cells, drivers[s]))
    if order != STAGES:
        raise AssertionError(f"stage order in the notebook is {order}")
    i = find(cells, drivers["clm"])
    cells[i] = cells[i].replace(
        "42f0b98462fa97cecfa60871f572b7b47362fa500e5b4a9d96de46565e4ff3f4", head_sha
    )
    cells[i] = cells[i].replace("_ng = _clm_gpus()", "_ng = 2")  # two workers, as on Kaggle
    if case.get("minimum", {}).get("clm") and case.get("hang") != "clm":
        # slow_disk: time runs out while the base model is being read
        cells[i] = cells[i].replace("b = fh.read(64 << 20)", "time.sleep(4); b = fh.read(1 << 18)")

    end = time.time() + PLENTY
    before = base
    changed = {}
    for stage in STAGES:
        if stage in case["left"]:
            end = time.time() + case["left"][stage]
        os.environ["NTL_STAGE_END"] = str(end)
        ns["V1_ENV"] = dict(os.environ)
        started = time.time()
        execute(drivers[stage])
        execute(f'LEDGER.mark("{stage}")')
        after = ns["validate_submission"](ns["OUT"])
        changed[stage] = int((after.model != before.model).sum())
        if case.get("hang") == stage:
            spare = end - time.time() - ntl_deadline.RESERVE_S.get(stage, 0)
            if not -20 < spare < 1.5:
                raise AssertionError(f"{stage} was cut {spare:.1f} s before its own end")
            if time.time() - started > 90:
                raise AssertionError(f"{stage} took {time.time() - started:.0f} s to stop")
        before = after

    got = {
        "glm": ns["report"]["status"] == "applied",
        "clm": ns["_clm_report"]["status"] == "applied",
        "kimi": ns["kimi_report"]["status"] == "applied",
        "atlas": ns["atlas_report"]["status"] == "applied",
    }
    for stage, want in case["expect"].items():
        if got[stage] != bool(want) or (changed[stage] > 0) != bool(want):
            raise AssertionError(
                f"{stage}: applied={got[stage]}, changed={changed[stage]}, expected {bool(want)}"
            )
    if name in ("clm_refused", "nothing_left") and "warm_bytes" in ns["_clm_report"]:
        raise AssertionError("the GPT reader read its base model although it was refused")
    recorded = [int(x) for x in pids.read_text().split()]
    if bool(case.get("hang")) != bool(recorded) or any(alive(p) for p in recorded):
        raise AssertionError(f"workers that hung: {recorded}; still alive after the cut")
    for anchor in ("fingerprint = ", "variant-proof.json", "for _name, _t in LEDGER.marks"):
        i = find(cells, anchor)
        cells[i] = cells[i].replace("from IPython.display import display", "display = print")
        execute(anchor)
    os.chdir(PROJ_ROOT)
    shutil.rmtree(root, ignore_errors=True)
    print(f"CASE_OK {name} changed={changed}")


def run_native_fallback() -> None:
    """The end of infer.py with a native worker that fails: the base blend must survive."""
    root = Path(tempfile.mkdtemp(prefix="ntl_native_")).resolve()
    source = load_cells(root.as_posix())
    infer = source[find(source, "%%writefile infer.py")]
    helpers = infer[infer.index("def decide_scores(P):") : infer.index("P = blend(LP)")]
    tail = infer[infer.index("if a.native_share > 0 and a.native_dir and a.native_base:") :]
    labels = [f"m{i:02d}" for i in range(18)]
    rng = np.random.default_rng(1)

    class Args:
        sinkhorn, sinkhorn_target_mix = 0.3, 0.35
        native_share, native_dir, native_base = 0.4, "x", "x"
        out = str(root / "submission.parquet")
        save_final_logits = str(root / "final.npz")

    def native_stage(_P):
        raise RuntimeError("native worker produced nothing (exit code 1)")

    P = rng.dirichlet(np.full(18, 0.3), 200)
    ns = {
        "np": np,
        "pd": pd,
        "os": os,
        "a": Args,
        "LABELS": labels,
        "y": rng.integers(0, 18, 500),
        "P": P,
    }
    ns["test"] = pd.DataFrame({"id": [f"{i:012x}" for i in range(200)]})
    ns.update(log=print, gpu_mem=lambda: "", native_stage=native_stage)
    exec(helpers, ns)  # noqa: S102
    ns["write"](P, "base blend")
    want = pd.read_parquet(Args.out)
    for damage in (False, True):  # True: the stage wrote one of the two files before failing
        if damage:
            want.assign(model=labels[0]).to_parquet(Args.out, index=False)
        exec(tail, ns)  # noqa: S102
        got = pd.read_parquet(Args.out)
        z = np.load(Args.save_final_logits)
        assert got.equals(want)
        assert z["labels"][z["logits"].argmax(1)].tolist() == got.model.tolist()
    shutil.rmtree(root, ignore_errors=True)
    print("CASE_OK native_fallback")


@app.command()
def main(case: str = typer.Option("", help="One case; empty runs every case.")) -> None:
    if case == "native_fallback":
        return run_native_fallback()
    if case:
        return run_case(case)
    failed = []
    for name in [*CASES, "native_fallback"]:
        started = time.time()
        proc = subprocess.run(
            [sys.executable, "-m", "name_that_llm.fork_stage_test", "--case", name],
            cwd=PROJ_ROOT,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "TQDM_DISABLE": "1"},
        )
        line = [s for s in proc.stdout.splitlines() if s.startswith("CASE_OK")]
        ok = proc.returncode == 0 and bool(line)
        print(f"{'ok  ' if ok else 'FAIL'} {name:16s} {time.time() - started:5.0f} s", *line)
        if not ok:
            failed.append(name)
            print((proc.stdout + proc.stderr)[-2500:])
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")
    print(f"all {len(CASES) + 1} cases passed")


if __name__ == "__main__":
    app()
