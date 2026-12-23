"""Test the fresh-passage kernel and its tuner on the CPU.

The kernel cases run the built notebook's own cells in order, on the real fresh passages, with small
stand-ins for what needs a GPU: the prompt embeddings, the 27B reader, DeBERTa, the joint readers, native
Q8's model and the SVM cache. The stand-ins know the labels and answer with a set amount of noise. The
tuner cases use made-up member outputs. GPU memory, run time and the real readers are not tested.

Needs data/external/fresh_panel/{ntl_kgen_all.csv, passages.csv} from the two datasets named in
``fresh_panel.py`` and the calibration files of data/external/native_q8. Cases run side by side.

    uv run python -m name_that_llm.kaggle_fresh_panel
    uv run python -m name_that_llm.fresh_panel_test
    uv run python -m name_that_llm.fresh_panel_test --case kernel
"""

from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import shutil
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
NOTEBOOK = PROJ_ROOT / "notebooks" / "kaggle_v28_fresh_panel.ipynb"
SOURCES = EXTERNAL_DATA_DIR / "fresh_panel"
MADE: list[Path] = []

# Signal of each stand-in, set so that the validation gate passes.
STUB = '''
import json, os, sys, zlib
import numpy as np
import pandas as pd

PANEL = "@ROOT@/working/panel"
TRUTH = pd.read_parquet(PANEL + "/truth.parquet")
SKILL = {"r27": 2.4, "deb": 1.85, "svc4": 2.1, "tfidf": 1.9, "distort": 1.8, "native": 2.4}
SKILL |= {"bicl_phi4": 2.5, "bicl_q14": 2.48, "bicl_phi4_v23": 2.6, "bicl_q14_v23": 2.6}
SKILL |= {"bicl_phi4_rev": 2.5, "bicl_q14_rev": 2.48}


def lsm(z):
    return z - np.logaddexp.reduce(z, -1, keepdims=True)


def answer(name, labels, salt=0):
    """Log-probabilities of one stand-in for every panel row, in the given class order."""
    order = sorted(labels)
    rng = np.random.default_rng([zlib.crc32(name.encode()), salt])
    y = np.array([order.index(m) for m in TRUTH.model])
    shared = np.random.default_rng(1).normal(size=(len(y), 18))  # the members make the same mistakes
    z = 0.85 * shared + 0.53 * rng.normal(size=(len(y), 18)) + SKILL[name] * np.eye(18)[y]
    return lsm(z)[:, [order.index(m) for m in labels]]


def arg(name):
    return sys.argv[sys.argv.index(name) + 1]
'''
WORKERS = {
    "qwen_groups.py": """
from stub import *
rng = np.random.default_rng(3)
codes = pd.factorize(TRUTH.prompt_id)[0]
E = rng.normal(size=(codes.max() + 1, 256))[codes] + 0.2 * rng.normal(size=(len(codes), 256))
np.save(arg("--out"), (E / np.linalg.norm(E, axis=1, keepdims=True)).astype(np.float16))
""",
    "r27_stage.py": """
from stub import *
labels = sorted(set(pd.read_csv("@ROOT@/temp/synth/train.csv").model))[::-1]
np.savez(arg("--out"), ids=TRUTH.id.to_numpy(dtype=str), labels=np.array(labels),
         logits=answer("r27", labels).astype(np.float32), scored=np.ones(len(TRUTH), bool), seconds=1.0)
""",
    "bicl_worker.py": """
from stub import *
spec, q = json.loads(arg("--spec")), pd.read_csv(arg("--query"), dtype={"id": str})
if spec["name"] == os.environ.get("STUB_FAIL"):
    raise SystemExit(1)
rows = np.load(arg("--rows")) if "--rows" in sys.argv else np.arange(len(q))
assert spec.get("reverse", False) == (rows[0] != 0)
g = np.load(arg("--groups"))
z = answer(spec["name"], spec["labels"])[rows]
np.savez(arg("--out"), ids=q.id.to_numpy(dtype=str)[rows], rows=rows, plain=z.astype(np.float32),
         cent=(z * 0.5).astype(np.float32), multi=(np.bincount(g)[g] >= 2)[rows], seconds=1.0)
""",
    "native_q8.py": """
def main():
    from stub import PANEL, TRUTH, answer, arg
    if os.environ.get("STUB_FAIL") == "native":
        raise SystemExit(1)
    labels = sorted(set(pd.read_csv("@ROOT@/temp/synth/train.csv").model))[::-1]
    plain = np.stack([answer("native", labels, k) for k in range(5)])
    finite = np.ones(len(TRUTH), bool)
    finite[:7] = False
    np.savez(arg("--out"), ids=TRUTH.id.to_numpy(dtype=str), labels=np.array(labels), finite=finite,
             folds=np.arange(5), plain=plain, centered=plain, centered_bias=np.zeros((5, 18)))


if __name__ == "__main__":
    main()
""",
    "ntl660_readout.py": """
from stub import answer
def core_votes(_path, texts):
    from infer_labels import LABELS
    return {k: answer(k, LABELS) for k in ("svc4", "tfidf", "distort")}
""",
}


def make_inputs(root: Path) -> None:
    comp = root / "input/competitions/name-that-llm"
    comp.mkdir(parents=True)
    for name in ("train.csv", "test.csv"):
        shutil.copyfile(RAW_DATA_DIR / name, comp / name)
    data = root / "input/datasets"
    for ref, name in (
        ("kirderf/ntl-proxy-gens", "ntl_kgen_all.csv"),
        ("coltondowning/ntl-passages-non-claude-classes", "passages.csv"),
    ):
        (data / ref).mkdir(parents=True)
        shutil.copyfile(SOURCES / name, data / ref / name)
    readers = [
        "ntl-v20-models/cluster_phi4_v23_soup_final",
        "ntl-v20-models/cluster_q14_v23_soup_final",
    ]
    for c in ("cluster_phi4_soup3_v22_v18r12_final", "cluster_q14_soup_v20_v18r_final"):
        readers.append(f"ntl-v24-assets/{c}/{c}")
    for ckpt in readers:
        (data / "stupidxie" / ckpt / "adapter").mkdir(parents=True)
        (data / "stupidxie" / ckpt / "heads.safetensors").touch()
        (data / "stupidxie" / ckpt / "adapter/adapter_model.safetensors").touch()
    phi = root / "input/models/jagatkiran/microsoft-phi-4/transformers/nyxkrage-uploaded/1"
    for base in (phi, root / "input/q14"):
        base.mkdir(parents=True)
        (base / "config.json").write_text("{}")
    shutil.copytree(EXTERNAL_DATA_DIR / "native_q8/calibration", root / "native/calibration")
    (root / "working").mkdir()
    (root / "temp").mkdir()


def run_kernel(fail: str = "") -> Path:
    """Run the notebook with stand-ins; return its output folder."""
    root = Path(tempfile.mkdtemp(prefix="ntl_panel_")).resolve()
    MADE.append(root)
    make_inputs(root)
    nb = nbf.read(NOTEBOOK, as_version=4)
    cells = [
        c.source.replace("/kaggle/", root.as_posix() + "/")
        for c in nb.cells
        if c.cell_type == "code"
    ]
    os.chdir(root / "working")
    sys.path.insert(0, str(root / "working"))
    os.environ.update(STUB_FAIL=fail, PYTHONUTF8="1")

    def put(name, text):
        text = text.replace("@ROOT@", root.as_posix())
        (root / "working" / name).write_text(text, encoding="utf-8", newline="\n")

    put("stub.py", STUB)
    ns = {"__name__": "__main__"}
    for source in cells:
        if source.startswith("%%writefile "):
            head, body = source.split("\n", 1)
            name = head.split()[-1]
            if name == "infer.py":
                labels = body[body.index("LABELS = [") : body.index("L2I = {")]
                put("infer_labels.py", labels)
                old = '"enc": run_enc'
                assert body.count(old) == 1
                body = body.replace(old, '"enc": stub_enc').replace(
                    "RUNNERS = {",
                    "def stub_enc(spec):\n    from stub import answer\n"
                    '    LP["deb"] = answer("deb", LABELS)\n\n\nRUNNERS = {',
                )
            elif name == "native_q8.py":
                body = body[: body.index("def main():")] + WORKERS[name]
            elif name in WORKERS:
                body = WORKERS[name]
            put(name, body)
        elif source.startswith("# File lists and sizes were checked"):
            ns["MOUNTS"] = {"qwen-3/14b-base": root / "input/q14"}  # no 41 inputs here
        elif "SHARDS = {" in source:  # the setup copies: only the names the later cells use
            exec("import os, re, subprocess, sys, shutil, json\nimport numpy as np", ns)  # noqa: S102
            ns.update(R27_ADAPTER="x", R27_REFERENCE="x", R27_SHARDS=["x"], R27_WHEEL_ASSETS="x")
            ns.update(DEB="x", PREFIT="x", NATIVE_BASE="x", NATIVE=str(root / "native"))
            ns["FINAL_LOGITS"] = str(root / "temp/final-logits.npz")
        else:
            exec(compile(source, source.split("\n", 1)[0][:60], "exec"), ns)  # noqa: S102
    os.chdir(PROJ_ROOT)
    return root / "working/panel"


def check_panel(folder: Path) -> None:
    test = pd.read_csv(folder.parents[1] / "temp/synth/test.csv", dtype={"id": str})
    train = pd.read_csv(RAW_DATA_DIR / "train.csv")
    truth = pd.read_parquet(folder / "truth.parquet")
    assert test.columns.tolist() == ["id", "text"] and test.id.is_unique and test.text.is_unique
    assert "text" not in truth and truth.id.tolist() == test.id.tolist()
    assert not set(test.text) & set(train.text) and truth.model.nunique() == 16
    assert (
        not truth.duplicated(["prompt_id", "model"]).any() and truth.group_size.between(1, 4).all()
    )
    # the pipeline's own groups are the panel's groups, so no prompt is joined across draws
    groups = np.load(folder / "base.npz")["groups"]
    want = truth.groupby(["prompt_id", "draw"]).ngroup()
    assert pd.crosstab(groups, want).gt(0).sum(axis=1).max() == 1
    assert len(np.unique(groups)) == want.nunique()
    # both sets keep their own label
    raw = pd.concat(
        [pd.read_csv(SOURCES / n, low_memory=False) for n in ("ntl_kgen_all.csv", "passages.csv")]
    )
    known = dict(
        zip(raw.text.astype(str).str.replace(r"\s*\n\s*", " ", regex=True).str.strip(), raw.model)
    )
    assert [known[t] for t in test.text] == truth.model.tolist()


def run_tuner(folder: Path, out: Path) -> tuple[int, str, dict]:
    out.mkdir(exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "-m", "name_that_llm.modeling.fresh_panel_tune"]
        + ["--folder", str(folder), "--out-dir", str(out), "--tag", "t"],
        cwd=PROJ_ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    path = out / "t.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return proc.returncode, proc.stdout[-600:] + proc.stderr[-2500:], report


def case_kernel() -> str:
    folder = run_kernel()
    check_panel(folder)
    names = {f.name for f in folder.iterdir()}
    want = {"base.npz", "native.npz", "final_logits.npz", "truth.parquet", "stage_times.json"}
    want |= {f"reader_bicl_{b}{s}.npz" for b in ("phi4", "q14") for s in ("", "_v23", "_rev")}
    assert want <= names, want - names
    code, text, report = run_tuner(folder, folder.parent / "report")
    assert code == 0, text
    assert report["parity"]["decisions_that_differ"] == 0 and not report["gate"]["missed"]
    assert "v24+v23+rev" in report["extra"]["readers_allowed"]
    return f"{report['parity']} gate {report['gate']['alone_on_kirderf']}\n{text}"


def case_extra_reader_fails() -> str:
    folder = run_kernel("bicl_phi4_v23")
    assert not (folder / "reader_bicl_phi4_v23.npz").exists()
    from name_that_llm.modeling import fresh_panel_tune as ft

    panel = ft.Panel(folder)
    assert not panel.failed and ft.check_parity(panel) and not ft.check_gate(panel)["missed"]
    assert panel.variants(extra=False) == ["v24"] and panel.variants(extra=True) == [
        "v24",
        "v24+rev",
    ]
    return "the other members are saved and can be tuned"


def case_base_reader_fails() -> str:
    folder = run_kernel("bicl_q14")
    code, text, report = run_tuner(folder, folder.parent / "report")
    assert code != 0 and "base members failed" in text and not report, text
    return "tuner refuses"


def fake_panel(folder: Path, seed: int, skill: float, better: str = "") -> None:
    """A dump in the kernel's format, 3,000 passages; ``better`` names readers that are really better."""
    from name_that_llm.modeling import fresh_panel_tune as ft

    rng = np.random.default_rng(seed)
    n = 3000
    prompt = rng.integers(0, 400, n)
    y = rng.integers(0, 16, n)
    truth = pd.DataFrame({"id": [f"{i:012x}" for i in range(n)], "prompt_id": prompt.astype(str)})
    keys = pd.DataFrame({"p": prompt, "d": rng.integers(0, 6, n)})
    groups = keys.groupby(["p", "d"]).ngroup().to_numpy()
    size = np.bincount(groups)[groups]
    truth = truth.assign(source="kirderf", group_size=np.minimum(size, 4), draw=keys.d)
    labels = np.array([f"m{i:02d}" for i in range(18)])
    truth["model"] = labels[y]

    def member(s):
        return ft.log_softmax(rng.normal(size=(n, 18)) + s * np.eye(18)[y])

    folder.mkdir(parents=True)
    truth.to_parquet(folder / "truth.parquet")
    votes = {"vote" + k: member(skill) for k in ("svc4", "tfidf", "distort", "r27", "deb")}
    common = {"ids": truth.id.to_numpy(dtype=str), "labels": labels}
    counts = np.full(18, 150)
    np.savez(folder / "base.npz", **common, **votes, groups=groups, train_counts=counts,
             failed=np.array([], str), blend=np.zeros((n, 18)))  # fmt: skip
    for name in ("bicl_phi4", "bicl_q14", "bicl_phi4_v23", "bicl_q14_v23"):
        s = skill + 1.0 if better and name.endswith(better) else skill
        z = member(s)
        np.savez(folder / f"reader_{name}.npz", plain=z, cent=z * 0, multi=size > 1)
    lp = np.stack([member(skill) for _ in range(5)])
    np.savez(folder / "native.npz", lp=lp, finite=np.ones(n, bool))
    np.savez(folder / "final_logits.npz", ids=common["ids"], logits=np.zeros((n, 18)))


def study_fake(seed: int, skill: float, better: str = "") -> dict:
    from name_that_llm.modeling import fresh_panel_tune as ft

    root = Path(tempfile.mkdtemp(prefix="ntl_tune_"))
    fake_panel(root / "panel", seed, skill, better)
    panel = ft.Panel(root / "panel")
    tuned = [ft.search(root / "panel", ["v24", "v23"], half) for half in (0, 1, None)]
    result = ft.study(panel, ["v24", "v23"], tuned)
    shutil.rmtree(root, ignore_errors=True)
    return result


def case_null(first: int) -> str:
    """Members that know nothing: tuning must not claim a gain (3 seeds per case)."""
    runs = [study_fake(seed, 0.0) for seed in range(first, first + 3)]
    line = [(r["cross_fitted"]["gain"], r["cross_fitted"]["se"], r["adopt"]) for r in runs]
    assert sum(r["adopt"] for r in runs) == 0, line
    return str(line)


def case_real_gain() -> str:
    r = study_fake(5, 1.2, "_v23")
    assert r["adopt"] and r["tuned_on_all"]["readers"] == "v23", r
    return f"gain {r['cross_fitted']['gain']} {r['tuned_on_all']}"


def case_maths() -> str:
    """The tuner's distinct-author step against the notebook's exact version, and its Sinkhorn."""
    from name_that_llm.modeling import fresh_panel_tune as ft

    nb = nbf.read(NOTEBOOK, as_version=4)
    src = next(c.source for c in nb.cells if c.source.startswith("%%writefile prompt_dp.py"))
    ns: dict = {}
    exec(src.split("\n", 1)[1], ns)  # noqa: S102
    rng = np.random.default_rng(0)
    groups = rng.permutation(np.repeat(np.arange(60), np.tile([1, 2, 3, 4, 5], 12)))
    for strength in (1.0, 3.0, 12.0):  # up to answers that all but rule out every other author
        z = rng.normal(size=(len(groups), 18)) * strength
        z[groups % 3 == 0, 4] += 2 * strength  # groups that claim one author
        logp = ft.log_softmax(z)
        got = ft.distinct_authors(logp, groups)
        for g in range(60):
            rows = np.flatnonzero(groups == g)
            exact = np.exp(logp[rows])
            if 2 <= len(rows) <= 4:
                exact = ns["distinct_marginals"](logp[rows])
            assert np.allclose(np.exp(got[rows]), exact, atol=1e-9), (strength, g)
    P, target = (
        np.exp(ft.log_softmax(rng.normal(size=(500, 18)) * 2)),
        rng.dirichlet(np.full(18, 5)),
    )
    Q = P.copy()
    for _ in range(100):
        Q *= (len(Q) * target[None, :]) / Q.sum(0, keepdims=True)
        Q /= Q.sum(1, keepdims=True)
    slow = 0.7 * np.log(P + 1e-12) + 0.3 * np.log(Q + 1e-12)
    assert np.allclose(ft.sinkhorn_scores(P, target), slow, atol=1e-9)
    return "both agree"


CASES = {
    "kernel": case_kernel,  # the longest first
    "extra_reader_fails": case_extra_reader_fails,
    "base_reader_fails": case_base_reader_fails,
    "null_a": lambda: case_null(10),
    "null_b": lambda: case_null(20),
    "real_gain": case_real_gain,
    "maths": case_maths,
}


def run_one(name: str) -> tuple[str, bool, float, str]:
    started = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "name_that_llm.fresh_panel_test", "--case", name],
        cwd=PROJ_ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    ok = proc.returncode == 0 and "CASE_OK" in proc.stdout
    text = proc.stdout.split("CASE_OK", 1)[1] if ok else (proc.stdout + proc.stderr)[-3000:]
    return name, ok, time.time() - started, text.strip()


@app.command()
def main(case: str = typer.Option("", help="One case; empty runs every case.")) -> None:
    if case:
        text = CASES[case]()
        gc.collect()  # closes the files that the notebook cells left open
        for folder in MADE:
            shutil.rmtree(folder, ignore_errors=True)  # a failed case keeps its files
        print("CASE_OK", text)
        return
    with ThreadPoolExecutor(max(2, min(len(CASES), (os.cpu_count() or 4) // 2))) as pool:
        results = list(pool.map(run_one, CASES))
    for name, ok, seconds, text in results:
        print(f"{'ok  ' if ok else 'FAIL'} {name:20s} {seconds:4.0f} s  {text}")
    if not all(r[1] for r in results):
        raise SystemExit("failed: " + ", ".join(r[0] for r in results if not r[1]))
    print(f"all {len(results)} cases passed")


if __name__ == "__main__":
    app()
