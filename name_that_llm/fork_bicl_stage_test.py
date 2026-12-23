"""Cut every late stage of the V28 notebook on the CPU, as ``fork_stage_test.py`` does for V27c.

It reuses those 15 cases on V28's own cells and runs V28's Flash pair review after ATLAS in each one.
Two more cases cover the end of infer.py: a native Q8 worker that fails, and base readers that fail or
run out of time. GPU memory, disk speed, real stage times and the readers themselves are not tested.
Cases run side by side on half of the CPU cores, about 1.5 min in all.

    uv run python -m name_that_llm.fork_bicl_stage_test
    uv run python -m name_that_llm.fork_bicl_stage_test --case kimi_cut
"""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import typer

from name_that_llm import fork_stage_test as base
from name_that_llm.config import PROJ_ROOT

app = typer.Typer()
base.NOTEBOOK = (
    PROJ_ROOT / "notebooks" / "kaggle_submission_v28_fork_bicluster_phi4_q14_q27b.ipynb"
)
FLASH = "print('Gemini Flash changes'"
LABELS = [f"m{i:02d}" for i in range(18)]


def load_with_flash(root: str) -> list[str]:
    """V28's cells, with the Flash review joined to ATLAS's ledger cell so that every case runs it."""
    cells = original_load(root)
    flash = cells[base.find(cells, FLASH)]
    cells[base.find(cells, 'LEDGER.mark("atlas")')] += "\n" + flash + "\nprint('FLASH_RAN')\n"
    # what V28's base cell leaves for the cross-family review: which answers no stage has changed
    glm = base.find(cells, "temporary_output = V1_OUT")
    cells[glm] = (
        "import numpy as np\n_base_ids = base_predictions.model.to_numpy(copy=True)\n"
        "_unchanged = np.ones(len(_base_ids), dtype=bool)\n" + cells[glm]
    )
    return [c for c in cells if c is not flash]


original_load = base.load_cells


def infer_source(root: Path) -> str:
    cells = original_load(root.as_posix())
    return cells[base.find(cells, "%%writefile infer.py")]


def between(text: str, start: str, end: str) -> str:
    return text[text.index(start) : text.index(end)]


def run_infer_end(fail_readers: bool) -> None:
    """V28's member loop, blend, Bi-Cluster mix and native fallback, with stub members."""
    root = Path(tempfile.mkdtemp(prefix="ntl_v28_")).resolve()
    src = infer_source(root)
    rng = np.random.default_rng(1)
    logp = {n: np.log(rng.dirichlet(np.full(18, 0.3), 200)) for n in ("core", "r27", "p", "q")}

    class Args:
        sinkhorn, sinkhorn_target_mix, sk_div, save_lp = 0.3, 0.35, True, ""
        native_share, native_dir, native_base = 0.4, "x", "x"
        bicl_share, bicl_twin = 0.6, 0.15
        out, save_final_logits = str(root / "submission.parquet"), str(root / "final.npz")

    LP, BICL, lines = {"core": logp["core"]}, {}, []

    def r27(_spec):
        if fail_readers:  # the call V28 makes, on a worker that outlives its time
            subprocess.run(
                [sys.executable, "-c", "import time; time.sleep(30)"], check=False, timeout=1
            )
        LP["r27"] = logp["r27"] * 2.2

    def bicl(spec):
        if fail_readers and spec["name"] == "q":
            raise RuntimeError("bicl worker exit 1")
        both = {
            "plain": logp[spec["name"]],
            "cent": np.zeros((200, 18)),
            "multi": np.zeros(200, bool),
        }
        BICL[spec["name"]] = both

    def native_stage(_p):
        raise RuntimeError("native worker produced nothing (exit code 1)")

    class Torch:
        class cuda:
            empty_cache = staticmethod(lambda: None)

    ns = {
        "np": np,
        "pd": pd,
        "os": os,
        "gc": __import__("gc"),
        "time": time,
        "torch": Torch,
        "a": Args,
        "LABELS": LABELS,
    }
    ns.update(L2I={m: i for i, m in enumerate(LABELS)}, LP=LP, BICL=BICL, failed=[])
    ns.update(y=rng.integers(0, 18, 500), gpu_mem=lambda: "", native_stage=native_stage)
    ns.update(log=lambda *x: lines.append(" ".join(map(str, x))))
    ns["test"] = pd.DataFrame({"id": [f"{i:012x}" for i in range(200)]})
    ns["specs"] = [{"name": "r27", "type": "r27", "w": 2.2}]
    ns["specs"] += [{"name": n, "type": "bicl", "w": w} for n, w in (("p", 0.1184), ("q", 0.154))]
    ns["RUNNERS"] = {"r27": r27, "bicl": bicl}
    exec(between(src, "def time_for(", "RUNNERS = {"), ns)  # noqa: S102
    exec(between(src, "for spec in specs:\n    try:", "def native_stage(P):"), ns)  # noqa: S102
    want = pd.read_parquet(Args.out)
    exec(src[src.index("if a.native_share > 0 and a.native_dir and a.native_base:") :], ns)  # noqa: S102
    got, z = pd.read_parquet(Args.out), np.load(Args.save_final_logits)
    assert got.equals(want) and len(got) == 200 and got.model.isin(LABELS).all()
    assert z["labels"][z["logits"].argmax(1)].tolist() == got.model.tolist()
    assert ns["failed"] == (["r27", "q"] if fail_readers else []), ns["failed"]
    mix = [s for s in lines if s.startswith("bicl mix")]
    assert len(mix) == 1 and ("'q'" in mix[0]) != fail_readers, mix
    os.environ["NTL_STAGE_END"] = str(time.time() + 10_000)
    assert 990 < ns["time_for"](9000) <= 1000 and ns["time_for"](11500) == 60
    del os.environ["NTL_STAGE_END"]
    assert ns["time_for"](9000) is None
    assert src.count("timeout=time_for(") == 2
    shutil.rmtree(root, ignore_errors=True)


SPECIAL = {"native_fallback": False, "readers_fail": True}


def run_one(name: str) -> tuple[str, bool, float, str]:
    started = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "name_that_llm.fork_bicl_stage_test", "--case", name],
        cwd=PROJ_ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "TQDM_DISABLE": "1"},
    )
    text = proc.stdout + proc.stderr
    ok = proc.returncode == 0 and "CASE_OK" in proc.stdout
    ok = ok and (name in SPECIAL or "FLASH_RAN" in proc.stdout)
    line = [s for s in proc.stdout.splitlines() if s.startswith("CASE_OK")]
    return name, ok, time.time() - started, line[0] if ok else text[-2500:]


@app.command()
def main(case: str = typer.Option("", help="One case; empty runs every case.")) -> None:
    if case in SPECIAL:
        run_infer_end(SPECIAL[case])
        print(f"CASE_OK {case}")
        return
    if case:
        base.load_cells = load_with_flash
        base.run_case(case)
        return
    names = sorted([*base.CASES, *SPECIAL], key=lambda n: n != "atlas_cut")  # the longest first
    workers = max(2, min(7, (os.cpu_count() or 4) // 2))
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(run_one, names))
    for name, ok, seconds, text in results:
        print(f"{'ok  ' if ok else 'FAIL'} {name:16s} {seconds:5.0f} s  {text}")
    failed = [r[0] for r in results if not r[1]]
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")
    print(f"all {len(names)} cases passed")


if __name__ == "__main__":
    app()
