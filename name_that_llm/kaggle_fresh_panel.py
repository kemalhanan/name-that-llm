"""Build the Kaggle notebook that scores fresh labelled passages with every base member of V28.

V28's blend weights were set for a different set of members: native Q8's share of 0.40, for example,
dates from the five L24 readers that V28 no longer has. Tuning them needs passages that no member was
trained on (``fresh_panel.py``). This notebook runs V28's own cells up to the end of the base ensemble
on those passages and saves what each member said, before any weight is applied:

    base.npz           weighted votes of the SVM views, the 27B reader and DeBERTa; prompt groups
    reader_<name>.npz  each joint reader's plain and centred log-probabilities
    native.npz         the five native Q8 folds, raw and calibrated
    final_logits.npz   V28's own base-stage result, to check the tuner against
    truth.parquet      labels, source, draw and group size (no text)

After native Q8 it also runs readers that V28 does not have: the newer v23 versions of both joint readers
(stupidxie/ntl-v20-models, CC0), and V28's two readers with the answers in reverse order. They come last,
so a slow machine loses only them. GLM, Kimi, ATLAS and the other late stages do not run.

The run should take about 8 GPU hours for 7,000 passages: an estimate from V27c's practice run on 4,000
passages, not a measurement. The readers stop before Kaggle's 12 h limit, and the notebook refuses to run
as a submission.

    uv run python -m name_that_llm.kaggle_fresh_panel
    uv run python -m name_that_llm.fresh_panel_test
    uvx --with six kaggle kernels push -p data/interim/kaggle_push_v28_fresh_panel
    uvx --with six kaggle kernels output muhammadkemalhanan/ntl-v28-fresh-panel -p data/interim/v28_fresh_panel_out
    uv run python -m name_that_llm.modeling.fresh_panel_tune
"""

from pathlib import Path

import nbformat as nbf
import typer

from name_that_llm import kaggle_fork_bicl as v28
from name_that_llm import kaggle_fork_public as fork

app = typer.Typer()

TARGET = (
    "kaggle_v28_fresh_panel.ipynb",
    "kaggle_push_v28_fresh_panel",
    "ntl-v28-fresh-panel",
    "ntl v28 fresh panel",
)
DATASETS = [
    "kirderf/ntl-proxy-gens",
    "coltondowning/ntl-passages-non-claude-classes",
    "stupidxie/ntl-v20-models",
]

INTRO = """# V28's base members on fresh passages

**A measurement, not a submission.** It scores labelled passages that are newer than every checkpoint in V28
and saves each member's output, so that the blend can be tuned on the CPU. The scoring cells are V28's.

Passages: [kirderf](https://www.kaggle.com/datasets/kirderf/ntl-proxy-gens) and
[coltondowning](https://www.kaggle.com/datasets/coltondowning/ntl-passages-non-claude-classes), both CC0. The v23 readers
are from [stupidxie's team](https://www.kaggle.com/datasets/stupidxie/ntl-v20-models), CC0.

"""

PANEL_CELL = '''from fresh_panel import build_panel

PANEL_DIR = "/kaggle/working/panel"


def panel_input(ref, name):
    """One file of an attached dataset, in either of Kaggle's two layouts."""
    for root in (Path("/kaggle/input/datasets") / ref, Path("/kaggle/input") / ref.split("/")[1]):
        if (root / name).exists():
            return root / name
    raise FileNotFoundError(f"{ref}: {name}")


def build_practice_test(data_dir, out_dir, rows):
    truth = build_panel(
        data_dir,
        out_dir,
        panel_input("kirderf/ntl-proxy-gens", "ntl_kgen_all.csv"),
        panel_input("coltondowning/ntl-passages-non-claude-classes", "passages.csv"),
        max_rows=rows,
    )
    os.makedirs(PANEL_DIR, exist_ok=True)
    for name in ("truth.parquet", "draw.npy"):
        shutil.copyfile(Path(out_dir) / name, Path(PANEL_DIR) / name)
    return truth
'''

EXTRA_CELL = """# Readers that V28 does not have; they run after native Q8. V28's own temperatures, no blend weight.
PANEL_EXTRA = []
for _s, _c in zip(BICL_SPECS, ("cluster_phi4_v23_soup_final", "cluster_q14_v23_soup_final")):
    _ckpt = str(panel_input("stupidxie/ntl-v20-models", _c))
    assert os.path.isfile(_ckpt + "/heads.safetensors"), _ckpt
    assert os.path.isfile(_ckpt + "/adapter/adapter_model.safetensors"), _ckpt
    PANEL_EXTRA.append(dict(_s, name=_s["name"] + "_v23", ckpt=_ckpt, later_s=600))
PANEL_EXTRA += [dict(_s, name=_s["name"] + "_rev", reverse=True, later_s=600) for _s in BICL_SPECS]
os.environ["NTL_PANEL"] = PANEL_DIR
os.environ["NTL_PANEL_EXTRA"] = json.dumps(PANEL_EXTRA)
print("extra readers:", [s["name"] for s in PANEL_EXTRA])
"""

REPORT_CELL = """# What was saved, and each member alone. Reported by omerfarukmerey on 1,460 fresh passages of kirderf's
# 12 classes: Phi-4 0.745, Qwen3-14B 0.737, the 27B reader 0.716.
shutil.copyfile(FINAL_LOGITS, PANEL_DIR + "/final_logits.npz")
shutil.copyfile("/kaggle/working/stage_times.json", PANEL_DIR + "/stage_times.json")
_t = pd.read_parquet(PANEL_DIR + "/truth.parquet")


def _ba(labels, scores, rows):
    _hit = pd.Series(np.asarray(labels)[scores.argmax(1)] == _t.model.to_numpy())[rows]
    return round(float(_hit.groupby(_t.model[rows]).mean().mean()), 4)


_k = (_t.source == "kirderf").to_numpy()
_b = np.load(PANEL_DIR + "/base.npz")
_scores = {n[4:]: _b[n] for n in _b.files if n.startswith("vote")}
for _f in sorted(Path(PANEL_DIR).glob("reader_*.npz")):
    _scores[_f.stem] = np.load(_f)["plain"]
_scores["V28 base stage"] = np.load(PANEL_DIR + "/final_logits.npz")["logits"]
for _n, _s in _scores.items():
    print(f"{_n:24s} kirderf {_ba(_b['labels'], _s, _k):.4f}   colton {_ba(_b['labels'], _s, ~_k):.4f}")
for _f in sorted(Path(PANEL_DIR).iterdir()):
    print(f"{_f.stat().st_size:12d} {_f.name}")
"""

INFER = "%%writefile infer.py"
EDITS = [
    (
        "class StageLedger:",
        'print("Practice run:", len(EXPECTED_IDS), "passages from train.csv", flush=True)',
        'print("Fresh panel:", len(EXPECTED_IDS), "passages", flush=True)',
    ),
    ("class StageLedger:", "PRACTICE_ROWS = 4000\n", "PRACTICE_ROWS = 7000\n"),
    (
        INFER,
        'log("train", len(train), "test", len(test))\n',
        '''log("train", len(train), "test", len(test))
PANEL = os.environ["NTL_PANEL"]
DRAW = np.load(PANEL + "/draw.npy")
assert DRAW.shape == (len(test),)


def by_draw(cluster):
    """Panel: search prompt groups inside each draw only."""
    out = np.empty(len(test), dtype=np.int64)
    for d in np.unique(DRAW):
        rows = np.flatnonzero(DRAW == d)
        out[rows] = rows[cluster(rows)]
    return out
''',
    ),
    (
        INFER,
        "    Gte = capped_agglo((Xc @ Xc.T).toarray(), 18, a.adapt_thr)\n",
        "    Gte = by_draw(lambda r: capped_agglo((Xc[r] @ Xc[r].T).toarray(), 18, a.adapt_thr))\n",
    ),
    (
        INFER,
        "        G_q = capped_agglo(E_q @ E_q.T, 18, a.group_sim)\n",
        (
            "        G_q = by_draw(lambda r: capped_agglo(E_q[r] @ E_q[r].T, 18, a.group_sim))\n"
            '        np.save(PANEL + "/group_emb.npy", E_q.astype(np.float16))\n'
        ),
    ),
    (
        INFER,
        '        cmd += ["--spec", json.dumps(dict(spec, labels=LABELS))]\n',
        """        cmd += ["--spec", json.dumps(dict(spec, labels=LABELS))]
        if spec.get("reverse"):  # panel: the same groups with their answers in reverse order
            np.save(f"{work}/{spec['name']}_rows.npy", np.arange(len(test))[::-1].copy())
            cmd += ["--rows", f"{work}/{spec['name']}_rows.npy"]
""",
    ),
    (INFER, "timeout=time_for(9000)", 'timeout=time_for(spec.get("later_s", 9000))'),
    (
        INFER,
        'P = bicl_family(bicl_mix(blend(LP)))\nwrite(P, "base blend")\n',
        """def save_reader(name):
    np.savez(f"{PANEL}/reader_{name}.npz", **BICL[name])


P = bicl_family(bicl_mix(blend(LP)))
np.savez(
    PANEL + "/base.npz",
    ids=test.id.to_numpy(dtype=str),
    labels=np.array(LABELS),
    groups=np.asarray(Gte),
    train_counts=np.bincount(y, minlength=18),
    blend=P,
    failed=np.array(failed, dtype=str),
    **{"vote" + k: v for k, v in LP.items()},
)
for _name in BICL:
    save_reader(_name)
write(P, "base blend")
""",
    ),
    (
        INFER,
        '    share = (a.native_share * z["finite"])[:, None]\n',
        """    np.savez(
        PANEL + "/native.npz",
        plain=z["plain"][:, :, order],
        centered=z["centered"][:, :, order],
        centered_bias=z["centered_bias"][:, order],
        finite=z["finite"],
        lp=lp,
    )
    share = (a.native_share * z["finite"])[:, None]
""",
    ),
]
AFTER_NATIVE = """

for spec in json.loads(os.environ["NTL_PANEL_EXTRA"]):  # panel: readers that V28 does not have
    try:
        run_bicl(spec)
        save_reader(spec["name"])
    except Exception as _e:
        log(f"EXTRA READER FAILED {spec['name']}: {_e!r}")
"""


def build() -> nbf.NotebookNode:
    nb = v28.build_notebook(practice=True)
    end = fork.find_cell(nb.cells, 'LEDGER.mark("base")')
    nb.cells = nb.cells[: end + 1]
    clock = nb.cells[fork.find_cell(nb.cells, "class StageLedger:")]
    # the panel takes the place of the 4,000 train passages
    start = clock.source.index("def build_practice_test(")
    stop = clock.source.index("if PRACTICE:\n    PRACTICE_LABELS")
    clock.source = clock.source[:start] + PANEL_CELL + "\n\n" + clock.source[stop:]
    fork.apply_edits(nb.cells, EDITS)
    infer = nb.cells[fork.find_cell(nb.cells, INFER)]
    infer.source = infer.source.rstrip("\n") + "\n" + AFTER_NATIVE
    base = fork.find_cell(nb.cells, "BICL_SPECS\n    OUT = ")
    nb.cells.insert(base, nbf.v4.new_code_cell(EXTRA_CELL))
    module = (Path(__file__).parent / "fresh_panel.py").read_text(encoding="utf-8")
    at = fork.find_cell(nb.cells, "class StageLedger:")
    nb.cells.insert(at, nbf.v4.new_code_cell("%%writefile fresh_panel.py\n" + module))
    nb.cells.append(nbf.v4.new_code_cell(REPORT_CELL))
    nb.cells.insert(0, nbf.v4.new_markdown_cell(INTRO + v28.CREDITS))
    return nb


@app.command()
def main() -> None:
    v28.write_kernel(build(), TARGET, DATASETS, prefix="panel")


if __name__ == "__main__":
    app()
