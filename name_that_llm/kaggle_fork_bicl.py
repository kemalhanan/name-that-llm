"""Build V28: the public 0.766 "Bi-Cluster" pipeline with our stage deadlines, as a private kernel.

V27b forked the public pipeline when it stood at 0.754 and scored 0.749. By 2026-12-22 the same line
had reached 0.766. omerfarukmerey rebuilt the inference for two readers whose weights stupidxie's team
published (Phi-4 and Qwen3-14B, each reading up to four answers to one prompt together, without a
causal mask), put them in place of the five multi-depth LoRA readers, and scored 0.764 at a share of
0.7. lightningv08 and banany338 each lowered the share to 0.6 and report 0.766. On 1,460 passages newer
than every checkpoint, omerfarukmerey measured the lean base with these readers at 0.779 against 0.728
for the old base. The five readers it drops cost 2.9 h of V27c's practice run; the two new ones take
about half an hour (references/2026-12-22-v28-bicluster-fork.md).

This module takes lightningv08's notebook and applies the V27b and V27c changes from
``kaggle_fork_public.py`` (one 8.5 h deadline for the late stages, a minimum time per stage, the GPT
reader before Kimi, the base blend kept when native Q8 fails). It adds two guards of its own:

- Upstream stops the whole notebook, with no submission, if the 27B reader fails. V28 logs it and goes
  on with the other members, as it already did for them.
- The 27B reader lost its time cap upstream. V28 stops a base reader that would leave too little time
  for native Q8 and GLM. At normal speed the limit is hours away.

No weight, temperature or decision rule is changed. ``--practice`` builds the timing kernel on 4,000
passages made from train.csv; its accuracy means nothing, because the readers were trained on them.

    uv run python -m name_that_llm.kaggle_fork_bicl
    uv run python -m name_that_llm.kaggle_fork_bicl --practice
    uv run python -m name_that_llm.fork_bicl_stage_test
    uvx --with six kaggle kernels push -p data/interim/kaggle_push_v28_fork_bicluster
    uvx --with six kaggle kernels push -p data/interim/kaggle_push_v28_practice_timing
"""

import json

import nbformat as nbf
import typer

from name_that_llm import kaggle_fork_public as fork
from name_that_llm.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, PROJ_ROOT

app = typer.Typer()

SLUG = "0-766-bi-cluster-phi-4-qwen3-14b-qwen3-8-27b"
SOURCE_DIR = EXTERNAL_DATA_DIR / "v27_public_nb" / f"lightningv08__{SLUG}"
SOURCE_SHA = "8c51ac148c6a6ae49faa613bb03f0d7980451809a234b07b990962c232db3564"

# practice -> (notebook name, push dir, kernel slug, kernel title)
TARGETS = {
    False: (
        "kaggle_submission_v28_fork_bicluster_phi4_q14_q27b.ipynb",
        "kaggle_push_v28_fork_bicluster",
        "ntl-v28-fork-bicluster",
        "ntl v28 fork bicluster",
    ),
    True: (
        "kaggle_practice_v28_timing.ipynb",
        "kaggle_push_v28_practice_timing",
        "ntl-v28-practice-timing",
        "ntl v28 practice timing",
    ),
}

CREDITS = """# V28: fork of the public 0.766 Bi-Cluster pipeline, plus stage deadlines

This notebook runs other people's public work. Its scoring code is lightningv08's (Vladislav Lavrentev)
[0.766 | Bi-Cluster Phi-4 + Qwen3-14B + Qwen3.8-27B](https://www.kaggle.com/code/lightningv08/0-766-bi-cluster-phi-4-qwen3-14b-qwen3-8-27b),
which adapts omerfarukmerey's (Omer Faruk Merey)
[0.764 Bi-Cluster Readers from Public Weights](https://www.kaggle.com/code/omerfarukmerey/0-764-bi-cluster-readers-from-public-weights).
The Bi-Cluster readers are by stupidxie, yangkuangou, derrickkwan and isahht
([weights, CC0](https://www.kaggle.com/datasets/stupidxie/ntl-v24-assets)). The Flash pair review is by
evereschen, whose fixed weights were fitted on Open Pool pairs (CC BY-SA 4.0). The authors' own notes and
credits are kept unchanged below and at the end. Every input keeps its own licence. Built with Llama.

## Our changes

No weight, temperature or decision rule is changed. We removed the cell outputs, added this cell, and added:

- `ntl_deadline.py` and a clock cell: the GLM, GPT reader, Kimi and ATLAS stages share one deadline, 8.5 h
  after the first cell. Each has a minimum time to start, and a cut stage leaves the last checked
  submission in place. The shared deadline and the practice builder follow aikhmelnytskyy's
  [0.754 notebook](https://www.kaggle.com/code/aikhmelnytskyy/0-754-beauty-r27w22-tiebreak-lora24-cl5-nohouse).
- The class-tagged GPT reader runs before Kimi, and Kimi leaves 7 minutes for ATLAS.
- If the 27B reader or the native Q8 worker fails, the notebook goes on with the other members.
- A base reader is stopped if it would leave too little time for the stages after it.
- A stage ledger that writes `stage_times.json`.
"""

# Seconds before the late-stage deadline by which a base reader must have finished. After the 27B reader
# come DeBERTa, two Bi-Cluster readers (about 1,000 s each), native Q8 (4,300 s in the slowest run seen)
# and GLM (4,400 s minimum); after the Bi-Cluster readers, native Q8 and GLM.
V28_EDITS = [
    (
        "%%writefile infer.py",
        '        if spec["type"]=="r27":\n            raise\n',
        "        # V28: upstream stops here when the 27B reader fails; the other members still vote.\n",
    ),
    (
        "%%writefile infer.py",
        "RUNNERS = {",
        (
            "def time_for(later_s):\n"
            '    """V28: seconds a base reader may take and still leave later_s before the deadline."""\n'
            '    end = float(os.environ.get("NTL_STAGE_END", "inf"))\n'
            '    return None if end == float("inf") else max(60.0, end - time.time() - later_s)\n\n\n'
            "RUNNERS = {"
        ),
    ),
    (
        "%%writefile infer.py",
        '        cmd, env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")\n',
        (
            '        cmd, env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"),\n'
            "        timeout=time_for(9000),  # V28\n"
        ),
    ),
    (
        "%%writefile infer.py",
        (
            "    code = subprocess.run(cmd, env=env).returncode\n"
            '    assert code == 0 and os.path.exists(out), f"r27 worker exit {code}"\n'
        ),
        (
            "    code = subprocess.run(cmd, env=env, timeout=time_for(11500)).returncode  # V28\n"
            '    assert code == 0 and os.path.exists(out), f"r27 worker exit {code}"\n'
        ),
    ),
]
FLASH_CELL = "print('Gemini Flash changes'"


def build_notebook(practice: bool) -> nbf.NotebookNode:
    """lightningv08's notebook with every V27b, V27c and V28 edit; no cell outputs."""
    source = SOURCE_DIR / f"{SLUG}.ipynb"
    digest = fork.sha256(source)
    if digest != SOURCE_SHA:
        raise typer.BadParameter(f"source notebook sha256 {digest} != expected {SOURCE_SHA}")
    nb = nbf.read(source, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    fork.add_deadline(nb, practice)
    fork.add_stage_budget(nb)
    fork.apply_edits(nb.cells, V28_EDITS)
    flash = fork.find_cell(nb.cells, FLASH_CELL)
    nb.cells.insert(flash + 1, nbf.v4.new_code_cell('LEDGER.mark("flash")'))
    nb.metadata.pop("widgets", None)
    return nb


def write_kernel(nb, target: tuple[str, str, str, str], extra_datasets=(), prefix="v28") -> None:
    """Write the notebook, its push directory and a private, offline, T4 kernel-metadata.json."""
    name, push, slug, title = target
    path, push_dir = PROJ_ROOT / "notebooks" / name, INTERIM_DATA_DIR / push
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"{prefix}-{i:03d}"  # fixed ids, so that a rebuild gives the same file
    push_dir.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    nbf.write(nb, push_dir / path.name)
    src = json.loads((SOURCE_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    keep = ("dataset_sources", "model_sources", "kernel_sources", "competition_sources")
    meta = {
        "id": f"{fork.OWNER}/{slug}",
        "title": title,
        "code_file": path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": [],
        "docker_image": src["docker_image"],
        "machine_shape": src.get("machine_shape", "NvidiaTeslaT4"),
        **{key: src[key] for key in keep},
    }
    meta["dataset_sources"] = [*meta["dataset_sources"], *extra_datasets]
    (push_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {path} and {push_dir} ({len(nb.cells)} cells)")


@app.command()
def main(
    practice: bool = typer.Option(False, help="The timing kernel on train passages."),
) -> None:
    nb = build_notebook(practice)
    warning = "**PRACTICE TIMING RUN: never submit this notebook.**\n\n" if practice else ""
    nb.cells.insert(0, nbf.v4.new_markdown_cell(warning + CREDITS))
    write_kernel(nb, TARGETS[practice])


if __name__ == "__main__":
    app()
