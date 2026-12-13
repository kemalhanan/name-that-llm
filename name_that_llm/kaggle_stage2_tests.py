"""Build the Kaggle notebook for step 2 of references/2026-12-02-top10-zero-budget-plan.md.

It runs the second training stage alone, several times, from first-stage weights saved by an earlier
training kernel, and writes one ``oof_logits.parquet`` per run. The Open Pool is not needed. A run
that fails is reported and the others still go on. Compare the results locally with
``name_that_llm.modeling.stage2_tests``.

    uv run python -m name_that_llm.kaggle_stage2_tests                     # runs a c d e b, on the 4B
    uv run python -m name_that_llm.kaggle_stage2_tests --runs c --seed 200  # second seed of one run
    uv run python -m name_that_llm.kaggle_stage2_tests --variant 14b-full --runs c
    uv run python -m name_that_llm.kaggle_stage2_tests --runs h            # fair 2b, on the 4B
    uv run python -m name_that_llm.kaggle_stage2_tests --variant 14b-step4 --runs h

``--push-dir <dir>`` also writes ``kernel-metadata.json`` there, for ``kaggle kernels push -p <dir>``.
Run off Kaggle, the notebook does a CPU smoke test of every run on a tiny random model.

Runs (letters as in the plan):
- a: plain repeat; also saves the frozen stage-1 features for side test 2g.
- b: prompt-centred loss. One prompt (18 passages) per step for 4 epochs: 480 steps against the
  others' 540, each passage seen twice as often, so about 1.8 h instead of 0.9 h.
- c: pull-back to the stage-1 weights.
- d: frozen stage-1 LoRA plus a fresh one.
- e: extra lab head.
- h: the fair rerun of b with CHEN Han's settings (sections 18 and 25 of the plan).
  - Loss and steps: the centred loss at weight 0.5, 4 prompts per step, 2 epochs, so 60 steps per
    fold, 6 of them warm-up.
  - Regularisation: label smoothing 0.05, dropout 0.1 before both heads.
  - Its trained centred head is saved and scored.
  - On the split 14B, each prompt runs in micro-batches of 6 passages with the exact gradient
    (``lora_ddp.prompt_backward``), since the whole prompt at once may not fit.
"""

import inspect
import json
from pathlib import Path

import nbformat as nbf
import typer

from name_that_llm import lora, lora_ddp
from name_that_llm.config import PROJ_ROOT
from name_that_llm.kaggle_lora_train import DDP_LAUNCH_CODE, VARIANTS

app = typer.Typer()

PUSH_DIR_OPT = typer.Option(None, help="Write the notebook and its metadata here.")

STAGE1_KERNELS = {
    "4b-full": "muhammadkemalhanan/name-that-llm-lora-4b-2-gpu-5-fold-training",
    "14b-full": "muhammadkemalhanan/name-that-llm-lora-qwen3-14b-2-gpu-split-5-fold",
    "14b-step4": "muhammadkemalhanan/ntl-lora-14b-step4",
}
# Kaggle metadata's accelerator and base-model names
BASE_MODELS = {
    "4b-full": "qwen-lm/qwen-3/Transformers/4b-base/1",
    "14b-full": "qwen-lm/qwen-3/Transformers/14b-base/1",
    "14b-step4": "qwen-lm/qwen-3/Transformers/14b-base/1",
}
# letter: (title, cfg "s2" switches, stage-2 changes, other cfg changes)
RUNS = {
    "a": ("2a plain repeat", {"save_features": True}, {}, {}),
    "b": ("2b prompt-centred loss", {"centred_weight": 0.5}, {"epochs": 4}, {}),
    "c": ("2c pull-back", {"pull_back": 0.002}, {}, {}),
    "d": ("2d fresh add-on", {"fresh_rank": 16}, {"lr_lora": 1e-4}, {}),
    "e": ("2e lab head", {"lab_weight": 0.3}, {}, {}),
    "h": (
        "2h centred loss, CHEN Han's settings (fair 2b)",
        {"centred_weight": 0.5, "prompts_per_step": 4, "head_dropout": 0.1},
        {},
        {"label_smoothing": 0.05},
    ),
}
SPLIT_PROMPT_MICRO_BS = 6  # a prompt's passages per micro-batch on a split trunk (18 = 3 x 6)

SETUP_CODE = """\
import glob
import json
import os
import shutil
import time

import torch

T0 = time.time()
ON_KAGGLE = os.path.exists('/kaggle/input')
BASE_SPEC = __BASE__
S1_FOLDER = __S1_FOLDER__  # output folder of the kernel that trained stage 1
MAX_HOURS = 10.5  # do not start another run after this


def find_base(spec):
    for cfg in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):
        try:
            c = json.load(open(cfg))
        except Exception:
            continue
        if all(c.get(k) == v for k, v in spec.items()):
            return os.path.dirname(cfg)
    raise FileNotFoundError(f'attach the base model {spec}')


if ON_KAGGLE:
    assert torch.cuda.device_count() >= 2, 'pick the GPU T4 x2 accelerator'
    comps = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True)
             if os.path.exists(os.path.join(os.path.dirname(p), 'test.csv'))]
    s1 = glob.glob(f'/kaggle/input/**/{S1_FOLDER}/stage1/meta.json', recursive=True)
    assert len(comps) >= 1 and len(s1) == 1, (comps, s1, glob.glob('/kaggle/input/*/*'))
    COMP, BASE, S1_DIR, OUT = comps[0], find_base(BASE_SPEC), os.path.dirname(s1[0]), '/kaggle/working'
else:
    COMP, BASE = '../data/raw', os.environ.get('NTL_SMOKE_MODEL', '../data/interim/tiny_qwen3')
    S1_DIR, OUT = '../data/interim/stage2_smoke/s1', '../data/interim/stage2_smoke'
SMOKE = not ON_KAGGLE
CFG = dict(
    keep=24, layers=[2, 4, 6, 8, 12, 16, 20, 24], r=16, alpha=32, dropout=0.05, max_len=384, bs=8,
    stage1={}, n_per_label=0, pool_seed=0, folds=5, timing_steps=0, mode='full', smoke=SMOKE,
    base=BASE_SPEC, comp=COMP, pool='', base_dir=BASE, stage1_dir=S1_DIR, eval_bs=16,
    split=__SPLIT__,
)
STAGE2 = __STAGE2__
RUNS = __RUNS__  # (folder, title, s2 switches, stage-2 changes, other cfg changes, seed)
if SMOKE:
    CFG.update(keep=2, layers=[1, 2], max_len=64, bs=4, eval_bs=8)
print('base', BASE, '| stage 1', S1_DIR, '| runs', [r[0] for r in RUNS])
"""

SMOKE_STAGE1_CODE = """\
# off Kaggle: a tiny random stage-1 checkpoint to start from
if SMOKE:
    import lora as L

    lab = sorted(__import__('pandas').read_csv(f'{COMP}/train.csv').model.unique())
    trunk = L.load_trunk(BASE, CFG['keep'], torch.float32, 'cpu')
    m = L.LoRAClassifier(trunk, CFG['layers'], 18, CFG['r'], CFG['alpha'], CFG['dropout'])
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith('lora_B'):
                p.normal_(0, 1e-3)
    L.save_checkpoint(m, S1_DIR, {'labels': lab, 'cfg': CFG, 'stage1': {'steps': 0}})
    del m, trunk
"""

LOOP_CODE = """\
failed = []
for i, (folder, title, s2, changes, other, seed) in enumerate(RUNS):
    if (time.time() - T0) / 3600 > MAX_HOURS:
        print(f'=== {title}: not started, session time used up ===')
        failed.append(folder)
        continue
    print(f'\\n=== {title} (seed {seed}) after {(time.time() - T0) / 60:.0f} min ===', flush=True)
    cfg = dict(CFG, seed=seed, out=f'{OUT}/{folder}', s2=dict(s2, skip_full=True),
               stage2=dict(STAGE2, **changes), **other)
    if SMOKE:
        cfg['stage2'] = dict(cfg['stage2'], epochs=1)
    with open('cfg.json', 'w') as f:
        json.dump(cfg, f, indent=1)
    PORT = 29517 + i
    try:
        launch()
        assert os.path.exists(f'{OUT}/{folder}/oof_logits.parquet')
    except Exception as e:  # keep the other runs going
        print(f'*** {title} FAILED: {e!r}', flush=True)
        failed.append(folder)
for f in ['lora.py', 'lora_ddp.py', 'cfg.json'] + glob.glob('rank*.log'):
    if os.path.exists(f):
        os.remove(f)
for folder, title, *_ in RUNS:
    p = f'{OUT}/{folder}/meta.json'
    if os.path.exists(p):
        m = json.load(open(p))
        cent = m.get('oof_centered_balanced_accuracy')
        print(f"{title}: out-of-fold {m['oof_balanced_accuracy']:.4f}"
              + (f', centred head {cent:.4f}' if cent is not None else ''))
print('FAILED OR SKIPPED:', failed or 'none', f'| {(time.time() - T0) / 3600:.2f} h')
"""


def build(variant: str, runs: list[str], seed: int) -> nbf.NotebookNode:
    v = VARIANTS[variant]
    split = bool(v.get("split"))
    stage2 = v.get("stage2", {"epochs": 2, "lr_lora": 5e-5, "lr_head": 5e-4})
    plan = []
    for r in runs:
        title, s2, changes, other = RUNS[r]
        if split and s2.get("centred_weight"):
            other = dict(other, micro_bs=SPLIT_PROMPT_MICRO_BS)
        plan.append((f"s2_{variant}_{r}_seed{seed}", title, s2, changes, other, seed))
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    setup = (
        SETUP_CODE.replace("__BASE__", repr(v["base"]))
        .replace("__S1_FOLDER__", repr(v["out"]))
        .replace("__SPLIT__", repr(split))
        .replace("__STAGE2__", repr(stage2))
        .replace("__RUNS__", repr(plan))
    )
    launch = DDP_LAUNCH_CODE.replace("MASTER_PORT='29517'", "MASTER_PORT=str(PORT)")
    if split:
        launch = launch.replace(
            "n_proc = torch.cuda.device_count() or 2  # 2 CPU processes for the local smoke test",
            "n_proc = 1 if ON_KAGGLE else 2  # one process holds both GPUs",
        )
    assert "PORT=str(PORT)" in launch
    # imports out of the function body; the rest becomes a function run once per configuration
    body = [ln for ln in launch.splitlines() if not ln.startswith("import ")]
    launch_fn = (
        "import subprocess\nimport sys\nimport threading\n\n\n"
        "def launch():\n" + "\n".join("    " + ln if ln else "" for ln in body) + "\n"
    )
    cells = [
        md(
            f"# Name That LLM: second-stage tests on {v['name']}\n\n"
            "Generated by `name_that_llm/kaggle_stage2_tests.py`; do not edit by hand.\n\n"
            "Needs **GPU T4 x2**, internet off, and three inputs: the competition data, "
            f"`{BASE_MODELS[variant]}` and the output of `{STAGE1_KERNELS[variant]}`.\n\n"
            + "\n".join(f"* {p[1]} (seed {p[5]})" for p in plan)
        ),
        code(setup),
        code("%%writefile lora.py\n" + inspect.getsource(lora)),
        code("%%writefile lora_ddp.py\n" + inspect.getsource(lora_ddp)),
        code(SMOKE_STAGE1_CODE),
        code(launch_fn),
        code(LOOP_CODE),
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
    variant: str = typer.Option("4b-full", help=f"One of {', '.join(STAGE1_KERNELS)}."),
    runs: str = typer.Option("acdeb", help="Letters of the runs, in order."),
    seed: int = 100,
    push_dir: Path | None = PUSH_DIR_OPT,
):
    if variant not in STAGE1_KERNELS or not runs or set(runs) - set(RUNS):
        raise typer.BadParameter(f"variant in {list(STAGE1_KERNELS)}, runs from {''.join(RUNS)}")
    tag = f"kaggle_stage2_{variant.replace('-', '_')}_{runs}_seed{seed}"
    path = PROJ_ROOT / "notebooks" / f"{tag}.ipynb"
    nb = build(variant, list(runs), seed)
    nbf.write(nb, path)
    print(f"wrote {path}")
    if push_dir:
        push_dir.mkdir(parents=True, exist_ok=True)
        nbf.write(nb, push_dir / f"{tag}.ipynb")
        slug = f"ntl-stage2-{variant}-{runs}-seed{seed}"
        meta = {
            "id": f"muhammadkemalhanan/{slug}",
            "title": slug.replace("-", " "),
            "code_file": f"{tag}.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": False,
            "machine_shape": "NvidiaTeslaT4",
            "competition_sources": ["name-that-llm"],
            "kernel_sources": [STAGE1_KERNELS[variant]],
            "model_sources": [BASE_MODELS[variant]],
        }
        (push_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"wrote {push_dir}")


if __name__ == "__main__":
    app()
