"""Build the Kaggle notebook that trains the 5-fold ModernBERT-large two-stage classifier.

Copies ``name_that_llm/modernbert.py`` and ``name_that_llm/modernbert_ddp.py`` verbatim into the
notebook so it runs completely offline on Kaggle GPU T4 x2:

    uv run python -m name_that_llm.kaggle_modernbert_train --mode full
    uv run python -m name_that_llm.kaggle_modernbert_train --task step4 --push-dir <dir>

Inputs required on Kaggle (GPU T4 x2, internet off):
  * competition data (``name-that-llm``)
  * ``crtproduction/name-that-llm-open-pool`` (Open Pool v17)
  * ``markbarney/ntl-matched-passages-five-models-1k`` (Mark Barney 1k clean 5-model passages)
  * ``answer-ai/modernbert/Transformers/large/2`` (ModernBERT-large base model)

The ``step4`` task (step 4 of references/2026-12-02-top10-zero-budget-plan.md, sections 25 and 29)
trains stage 1 on a pool drawn beforehand instead of the two pool datasets:
``pool_capped_match_weight.parquet`` from the private dataset ``STEP4_MW_DATASET``, built by
``step4_pool.py --draw match_weight``. Everything else is v17's recipe.
"""

import inspect
import json
from pathlib import Path

import nbformat as nbf
import typer

from name_that_llm import modernbert, modernbert_ddp
from name_that_llm.config import PROJ_ROOT
from name_that_llm.kaggle_lora_train import DDP_LAUNCH_CODE

app = typer.Typer()

NOTEBOOK_PATH = PROJ_ROOT / "notebooks" / "kaggle_modernbert_train_5fold.ipynb"
MODEL_SLUG = "answer-ai/modernbert/Transformers/large/2"
OPEN_POOL_SLUG = "crtproduction/name-that-llm-open-pool"
MARKBARNEY_SLUG = "markbarney/ntl-matched-passages-five-models-1k"
# step 4's ModernBERT pool (step4_pool.py --draw match_weight); the 14B's uniform one is
# kaggle_lora_train.STEP4_DATASET
STEP4_MW_DATASET = "muhammadkemalhanan/ntl-step4-pool-mw"
PATH_OPT = typer.Option(None, help="Notebook path (default: the task's, else the 5-fold one).")
PUSH_DIR_OPT = typer.Option(
    None, help="Optional directory to write notebook + kernel-metadata.json for Kaggle push."
)


SPECIALISTS = {
    "all18": {
        "labels": None,
        "out_name": "modernbert_out",
        "title": "Name That LLM ModernBERT-large 5-Fold v17",
        "kernel_id": "muhammadkemalhanan/name-that-llm-modernbert-large-5-fold-v17",
        "mb_repeat": 2,
        "s1_epochs": 2,
        "s2_epochs": 3,
        "s2_bs": 32,
    },
    "gemini-flash": {
        "labels": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
        "out_name": "modernbert_gemini_flash_out",
        "title": "Name That LLM Gemini-Flash 3-Way Specialist 5-Fold",
        "kernel_id": "muhammadkemalhanan/name-that-llm-gemini-flash-3-way-specialist-5-fold",
        "mb_repeat": 3,
        "s1_epochs": 3,
        "s2_epochs": 4,
        "s2_bs": 16,
    },
    "step4": {
        "labels": None,
        "out_name": "modernbert_step4_out",
        "title": "NTL ModernBERT-large step4",
        "kernel_id": "muhammadkemalhanan/ntl-modernbert-large-step4",
        "mb_repeat": 0,
        "s1_epochs": 2,
        "s2_epochs": 3,
        "s2_bs": 32,
        "pool_sample": "pool_capped_match_weight.parquet",
        "pool_dataset": STEP4_MW_DATASET,
        "notebook": PROJ_ROOT / "notebooks" / "kaggle_modernbert_train_step4.ipynb",
    },
}


def build_notebook(
    mode: str = "full",
    n_per_label: int = 14000,
    s1_epochs: int = 2,
    s2_epochs: int = 3,
    subset_labels: list[str] | None = None,
    out_name: str = "modernbert_out",
    mb_repeat: int = 2,
    s2_bs: int = 32,
    pool_sample: str | None = None,
    pool_dataset: str | None = None,
) -> nbf.NotebookNode:
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    launch = DDP_LAUNCH_CODE.replace("lora_ddp.py", "modernbert_ddp.py").replace(
        "if 'UNEXPECTED' not in line:  # skip the per-layer load report of the cut-down model\n            ",
        "",
    )
    if pool_sample:
        stage1 = (
            f"* **Stage 1:** {s1_epochs} epochs on `{pool_sample}` from `{pool_dataset}` (built by "
            "`name_that_llm/step4_pool.py --draw match_weight`: 206,188 passages, at most 13,000 "
            "per label, Open Pool rows drawn by `match_weight`, after-ruling rows dropped).\n"
        )
        find_pool = (
            f"    samples = sorted(glob.glob('/kaggle/input/**/{pool_sample}', recursive=True))\n"
            f"    assert len(samples) == 1, f'attach {pool_dataset}; found {{samples}}'\n"
            "    POOL_SAMPLE_PATH, POOL_PATH, MARKBARNEY_PATH = samples[0], '', ''\n"
        )
        local_pool = (
            f"    POOL_SAMPLE_PATH = '../data/interim/step4/{pool_sample}'\n"
            "    POOL_PATH, MARKBARNEY_PATH = '', ''\n"
        )
    else:
        stage1 = (
            f"* **Stage 1:** {s1_epochs} epochs on Open Pool v17 (up to {n_per_label:,}/class, "
            "excluding near-train prompts & contaminated gemini-3.7) + Mark Barney 1k (2x weight).\n"
        )
        find_pool = (
            "    pools = sorted(glob.glob('/kaggle/input/**/ntl_open_pool.parquet', recursive=True))\n"
            "    assert pools, f'attach crtproduction/name-that-llm-open-pool; found {attached}'\n"
            "    POOL_PATH = pools[0]\n"
            "    mbs = sorted(glob.glob('/kaggle/input/**/passages.csv', recursive=True))\n"
            "    MARKBARNEY_PATH = mbs[0] if mbs else ''\n"
            "    POOL_SAMPLE_PATH = ''\n"
        )
        local_pool = (
            "    POOL_PATH = '../data/external/open_pool/ntl_open_pool.parquet'\n"
            "    MARKBARNEY_PATH = '../data/external/markbarney_1k/passages.csv'\n"
            "    POOL_SAMPLE_PATH = ''\n"
        )
    cells = [
        md(
            "# Name That LLM: 5-fold ModernBERT-large two-stage classifier (2x T4 DDP)\n\n"
            "Generated by `name_that_llm/kaggle_modernbert_train.py`; do not edit by hand.\n\n"
            "* **Backbone:** `answer-ai/modernbert/Transformers/large/2` (395M params, 28 layers, "
            "bidirectional rotary encoder, multi-depth LayerNorm mean pooling at layers 7/14/21/28).\n"
            + stage1
            + f"* **Stage 2:** {s2_epochs} epochs per fold on `train.csv` (`GroupKFold(5)` by "
            f"`prompt_id`). Outputs `{out_name}/oof_logits.parquet`, `fold0..4/`, `stage1/`, "
            "and `meta.json`.\n"
        ),
        code(
            "import glob\nimport json\nimport os\nimport time\n\nimport torch\n\n"
            f"MODE = {mode!r}  # 'timing' or 'full'\n"
            "T0 = time.time()\n"
            "ON_KAGGLE = os.path.exists('/kaggle/input')\n"
            "if ON_KAGGLE:\n"
            "    attached = sorted(glob.glob('/kaggle/input/*/*', recursive=False))\n"
            "    print('attached inputs:', attached)\n"
            "    comps = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True)\n"
            "             if os.path.exists(os.path.join(os.path.dirname(p), 'test.csv'))]\n"
            "    assert comps, f'attach name-that-llm competition data; found {attached}'\n"
            "    TRAIN_PATH = f'{comps[0]}/train.csv'\n" + find_pool + "    bases = [\n"
            "        os.path.dirname(p) for p in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True))\n"
            "        if json.load(open(p)).get('model_type') == 'modernbert'\n"
            "        and json.load(open(p)).get('num_hidden_layers') == 28\n"
            "    ]\n"
            "    assert bases, f'attach answer-ai/modernbert/Transformers/large/2; found {attached}'\n"
            "    BASE = bases[0]\n"
            f"    OUT = '/kaggle/working/{out_name}'\n"
            "else:\n"
            "    TRAIN_PATH = '../data/raw/train.csv'\n"
            + local_pool
            + "    BASE = os.environ.get('NTL_MBERT_BASE', '../data/interim/tiny_modernbert')\n"
            f"    OUT = '../data/interim/{out_name}_smoke'\n\n"
            "CFG = {\n"
            "    'mode': MODE,\n"
            "    'train_path': TRAIN_PATH,\n"
            "    'pool_path': POOL_PATH,\n"
            "    'pool_sample_path': POOL_SAMPLE_PATH,\n"
            "    'markbarney_path': MARKBARNEY_PATH,\n"
            f"    'markbarney_repeat': {mb_repeat},\n"
            f"    'subset_labels': {subset_labels!r},\n"
            "    'base': BASE,\n"
            "    'out': OUT,\n"
            f"    'n_per_label': {n_per_label},\n"
            "    'pool_seed': 17,\n"
            "    'seed': 42,\n"
            "    'max_len': 512,\n"
            "    'depths': [7, 14, 21, 28],\n"
            "    'drop': 0.1,\n"
            "    'grad_ckpt': True,\n"
            f"    's1_epochs': {s1_epochs},\n"
            "    's1_bs': 64,\n"
            "    's1_lr': 5e-5,\n"
            "    's1_head_lr': 3e-4,\n"
            f"    's2_epochs': {s2_epochs},\n"
            f"    's2_bs': {s2_bs},\n"
            "    's2_lr': 2e-5,\n"
            "    's2_head_lr': 2e-4,\n"
            f"    'micro_bs': {min(16, s2_bs // 2)},\n"
            "    'eval_bs': 32,\n"
            "    'wd': 0.01,\n"
            "    'label_smoothing': 0.05,\n"
            "    'timing_steps': 60,\n"
            "}\n"
            "open('cfg.json', 'w').write(json.dumps(CFG, indent=2))\n"
            "print('BASE:', BASE, '| GPUs:', torch.cuda.device_count(), '| MARKBARNEY:', bool(MARKBARNEY_PATH),\n"
            "      '| POOL_SAMPLE:', POOL_SAMPLE_PATH)\n"
        ),
        md("## Model module (`modernbert.py`)"),
        code("%%writefile modernbert.py\n" + inspect.getsource(modernbert)),
        md("## 5-fold DDP training script (`modernbert_ddp.py`)"),
        code("%%writefile modernbert_ddp.py\n" + inspect.getsource(modernbert_ddp)),
        md("## Launch 2-GPU DDP training"),
        code(launch),
        md("## Verify outputs"),
        code(
            "import pandas as pd\n"
            "if MODE == 'full':\n"
            "    meta = json.load(open(f'{OUT}/meta.json'))\n"
            "    oof = pd.read_parquet(f'{OUT}/oof_logits.parquet')\n"
            "    print('OOF shape:', oof.shape, '| OOF BA:', round(meta['oof_balanced_accuracy'], 4), "
            "'| OOF NLL:', round(meta['oof_nll'], 4))\n"
            "    print('Fold BAs:', [round(x, 4) for x in meta['fold_balanced_accuracies']])\n"
            "    print(f'Total elapsed: {(time.time() - T0) / 60:.1f} min')\n"
        ),
    ]
    return nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
    )


@app.command()
def main(
    path: Path = PATH_OPT,
    task: str = typer.Option("all18", help=f"Task preset: {', '.join(SPECIALISTS)}."),
    mode: str = typer.Option("full", help="'timing' or 'full'."),
    n_per_label: int = typer.Option(14000, help="Max Open Pool rows per class for Stage 1."),
    s1_epochs: int = typer.Option(0, help="Stage 1 epochs (0 = task default)."),
    s2_epochs: int = typer.Option(0, help="Stage 2 epochs per fold (0 = task default)."),
    push_dir: Path = PUSH_DIR_OPT,
    kernel_id: str = typer.Option("", help="Kaggle kernel slug when --push-dir is set."),
):
    assert task in SPECIALISTS, f"unknown task {task}; choose from {list(SPECIALISTS)}"
    spec = SPECIALISTS[task]
    s1 = s1_epochs or spec["s1_epochs"]
    s2 = s2_epochs or spec["s2_epochs"]
    kid = kernel_id or spec["kernel_id"]
    path = path or spec.get("notebook", NOTEBOOK_PATH)
    nb = build_notebook(
        mode=mode,
        n_per_label=n_per_label,
        s1_epochs=s1,
        s2_epochs=s2,
        subset_labels=spec["labels"],
        out_name=spec["out_name"],
        mb_repeat=spec["mb_repeat"],
        s2_bs=spec["s2_bs"],
        pool_sample=spec.get("pool_sample"),
        pool_dataset=spec.get("pool_dataset"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    print(
        f"wrote {path} (task={task}, mode={mode}, n_per_label={n_per_label}, s1={s1}ep, s2={s2}ep)"
    )
    if push_dir is not None:
        push_dir.mkdir(parents=True, exist_ok=True)
        code_file = path.name
        nbf.write(nb, push_dir / code_file)
        meta = {
            "id": kid,
            "title": spec["title"],
            "code_file": code_file,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": False,
            "keywords": [],
            "dataset_sources": (
                [spec["pool_dataset"]]
                if spec.get("pool_sample")
                else [OPEN_POOL_SLUG, MARKBARNEY_SLUG]
            ),
            "competition_sources": ["name-that-llm"],
            "kernel_sources": [],
            "model_sources": [MODEL_SLUG],
            "machine_shape": "NvidiaTeslaT4",
        }
        (push_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        print(f"wrote {push_dir / code_file} and {push_dir / 'kernel-metadata.json'}")


if __name__ == "__main__":
    app()
