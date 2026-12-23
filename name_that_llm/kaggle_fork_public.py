"""Build V27, V27b and V27c: the public 0.754 Name That LLM pipeline, forked as a private kernel.

The four public notebooks that claim 0.752-0.754 run one shared pipeline: lightningv08's V65 base
(Apache-2.0) plus paysis's public Qwen3.8-27B NF4 reader. kozykappa's version sets the 27B weight to
2.20 and scores 0.754 public (references/2026-12-19-v27-ws13-public-pipeline.md). ws02's transfer
model puts V25 (0.712) about +0.045 plain OOF short of that level, more than any of our own V27
candidates offers, so V27 starts from this fork ("route B0").

``--variant v27`` copies kozykappa's notebook (pulled with ``kaggle kernels pull``) unchanged: it
drops the cell outputs, puts a credits cell first, and writes a private ``kernel-metadata.json``
with the same inputs, Docker image and accelerator, without internet. Submitted 2026-12-20
(ref 60162586), its hidden rerun went past the 9 h limit and got no score: kozykappa's code has no
deadline on the GLM, Kimi, class-tagged GPT and ATLAS stages that run after the base ensemble.

``--variant v27b`` adds one shared deadline for those four stages, after aikhmelnytskyy's
"one shared stage deadline" (0.754 public). A written module, ``ntl_deadline.py``, starts each
stage's workers in their own process group and kills the group when the clock runs out, 8.5 h
after the first cell (9 h budget, 30 min reserve for Kaggle's start-up and the output checks). A
stage that is cut leaves the last validated ``submission.parquet`` in place, which these stages
already do on any error. The base ensemble keeps no deadline beyond the 27B reader's 1.15 h cap.
A stage ledger writes ``stage_times.json``. No scoring code changes.

``--practice`` builds the same notebook as a separate private kernel that runs on a 4,000-passage
test made from train.csv (aikhmelnytskyy's practice builder) with an 11.5 h budget, so every stage
runs to the end and its time is recorded. Its predictions come from readers trained on these
passages, so only its times mean anything. It refuses to run as a competition rerun.

``--variant v27c`` is V27b with four reliability changes from
references/2026-12-22-v27b-diagnosis.md. The readers, weights and decision rules are the same:

- The class-tagged GPT reader runs before Kimi. It needs about 7.5 min and Kimi over an hour, so in
  V27b a slow run spent the GPT reader's time on a Kimi pass that was then thrown away. This order
  can change a few answers, because each of the two stages picks its passages from the current ones.
- Each stage has a real minimum time, and Kimi must stop 7 min early to leave ATLAS its time. ATLAS
  uses the GPT reader's 8 GB base model, which Kimi's reads can push out of the page cache, so the
  7 min cover reading it again (202 s in practice) plus ATLAS itself (66 s).
- The GPT reader checks the clock before and while it reads those 8 GB.
- If CHEN Han's native Q8 worker fails, the notebook keeps the base blend it has already written.
  V27b deleted that file and stopped, which would have meant no score.

``fork_stage_test.py`` runs V27c's late-stage cells on the CPU with stub workers and cuts each stage.

The source notebook's sha256 is checked so that a changed upstream copy is not pushed by mistake.

    uv run python -m name_that_llm.kaggle_fork_public --variant v27b
    uv run python -m name_that_llm.kaggle_fork_public --variant v27b --practice
    uv run python -m name_that_llm.kaggle_fork_public --variant v27c
    uv run python -m name_that_llm.kaggle_fork_public --variant v27c --practice
    uv run python -m name_that_llm.fork_stage_test
    uvx --with six kaggle kernels push -p data/interim/kaggle_push_v27b_fork_lv65_q27b22_deadline
    uvx --with six kaggle kernels push -p data/interim/kaggle_push_v27b_practice_timing
    uvx --with six kaggle kernels push -p data/interim/kaggle_push_v27c_fork_lv65_q27b22_stagebudget
    uvx --with six kaggle kernels push -p data/interim/kaggle_push_v27c_practice_timing
"""

import hashlib
import json
from pathlib import Path

import nbformat as nbf
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, PROJ_ROOT

app = typer.Typer()

SOURCE_DIR = (
    EXTERNAL_DATA_DIR / "v27_public_nb" / "kozykappa__lb-0-754-ntl-qwen3-8-27b-nf4-weight-2-20"
)
SOURCE_NB = SOURCE_DIR / "lb-0-754-ntl-qwen3-8-27b-nf4-weight-2-20.ipynb"
SOURCE_META = SOURCE_DIR / "kernel-metadata.json"
SOURCE_SHA = "c55370e2e394070f0e9e1697a075ef8ee3c7c31b0531ed5d5cb47abf1adbce3d"
OWNER = "muhammadkemalhanan"

# target -> (notebook name, push dir, kernel slug, kernel title)
TARGETS = {
    "v27": (
        "kaggle_submission_v27_fork_lv65_q27b22.ipynb",
        "kaggle_push_v27_fork_lv65_q27b22",
        "ntl-v27-fork-lv65-q27b22",
        "ntl v27 fork lv65 q27b22",
    ),
    "v27b": (
        "kaggle_submission_v27b_fork_lv65_q27b22_deadline.ipynb",
        "kaggle_push_v27b_fork_lv65_q27b22_deadline",
        "ntl-v27b-fork-lv65-q27b22-deadline",
        "ntl v27b fork lv65 q27b22 deadline",
    ),
    "v27b_practice": (
        "kaggle_practice_v27b_timing.ipynb",
        "kaggle_push_v27b_practice_timing",
        "ntl-v27b-practice-timing",
        "ntl v27b practice timing",
    ),
    "v27c": (
        "kaggle_submission_v27c_fork_lv65_q27b22_stagebudget.ipynb",
        "kaggle_push_v27c_fork_lv65_q27b22_stagebudget",
        "ntl-v27c-fork-lv65-q27b22-stagebudget",
        "ntl v27c fork lv65 q27b22 stagebudget",
    ),
    "v27c_practice": (
        "kaggle_practice_v27c_timing.ipynb",
        "kaggle_push_v27c_practice_timing",
        "ntl-v27c-practice-timing",
        "ntl v27c practice timing",
    ),
}

CREDITS = """# V27 B0: fork of the public 0.754 pipeline (unchanged code)

This notebook runs other people's public work. Its code is kozykappa's
[LB 0.754] NTL | Qwen3.8-27B NF4 Weight 2.20 (`kozykappa/lb-0-754-ntl-qwen3-8-27b-nf4-weight-2-20`),
which sets the 27B reader's weight to 2.20 in paysis's version of lightningv08's V65 pipeline
(Apache-2.0). Only the cell outputs were removed and this cell was added.

Credits (Kaggle handles): lightningv08 (Vladislav Lavrentev), paysis, kozykappa (Kydyrbek
Kozykorpesh), sanpier (Saner Turhaner), ozertuu (Ertugrul Ozer), aikhmelnytskyy, prvsiyan, nischaydnk,
tbn12321, takasuh168, kirilltym (Kirill Tymchishin), banany338, dennis6886, kalidenaiarys (Kaliden
Aiarys), harshitakumari256 (Harshita Kumari), siddhantrajhans (Siddhant Rajhans), marumarukun,
andy2709, rameshln, jinghengwu, estopadilla (Jose Padilla), lumibee, ranjeet258, zayd88903,
mathleteutd, goodpjw, teddybrown414, concyclics (CHEN Han), dhruvtibarewal, kaushikkaushik,
nuridudak, nishantdahal, vnton37nguyn, lucasboesen, crtproduction, alexchilton, romanrozen, areebbb.

Licences: Apache-2.0 for the V65 code; CC BY-SA 4.0 for the ATLAS-derived parts; the Kimi K3,
GLM-5.3, Llama 3.1 and Qwen model licences apply to their weights.
"""

V27B_CREDITS = """
## V27b changes (ours)

The scoring code is unchanged. V27 (the same fork without these changes) went past Kaggle's 9 h
limit in its hidden rerun. V27b adds:

- `ntl_deadline.py` and a clock cell: one deadline, 8.5 h after the first cell, for the GLM,
  Kimi, class-tagged GPT and ATLAS stages. Their workers run in their own process group and are
  killed at the deadline; the last validated submission file stays. The idea and the practice
  builder follow aikhmelnytskyy's
  [0.754 beauty r27w22 tiebreak](https://www.kaggle.com/code/aikhmelnytskyy/0-754-beauty-r27w22-tiebreak-lora24-cl5-nohouse).
- A stage ledger that writes `stage_times.json`.
"""

V27C_CREDITS = """
## V27c changes (ours)

V27c is V27b with the same readers, weights and decision rules, and these reliability changes:

- The class-tagged GPT reader runs before Kimi, so a cut Kimi pass no longer costs it its time.
- `ntl_deadline.py` holds a minimum time for each stage, and Kimi leaves 7 minutes for ATLAS.
- The GPT reader checks the clock before and while it reads its 8 GB base model.
- If the native Q8 worker fails, the base blend already on disk is kept instead of deleted.
"""

DEADLINE_MODULE = r'''%%writefile ntl_deadline.py
"""V27b: one deadline for the optional late stages (GLM, Kimi, class-tagged GPT, ATLAS).

After aikhmelnytskyy's "one shared stage deadline". Each worker starts in its own process group
(start_new_session), so a cut stage leaves no worker holding a GPU. NTL_STAGE_END is set by the
notebook's clock cell.
"""

import os
import signal
import subprocess
import time


def left():
    """Seconds before the stage deadline."""
    return float(os.environ["NTL_STAGE_END"]) - time.time()


def _kill(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
    proc.wait()


def popen(cmd, minimum_s=60, **kw):
    """Start a worker in its own process group, or refuse when the deadline is too close."""
    if left() < minimum_s:
        raise TimeoutError("not enough time left before the stage deadline")
    return subprocess.Popen(cmd, start_new_session=True, **kw)


def wait(proc):
    """Wait for a worker until the deadline; kill its process group and raise past it."""
    try:
        return proc.wait(timeout=max(1.0, left()))
    except subprocess.TimeoutExpired:
        _kill(proc)
        print(f"stage deadline: killed worker {proc.pid}", flush=True)
        raise TimeoutError("stage deadline reached") from None


def stop(proc):
    """Kill a worker that is still running (cleanup after another worker failed)."""
    _kill(proc)
    return proc.returncode


def run(cmd, check=True, minimum_s=60, **kw):
    """subprocess.run with the stage deadline as its timeout."""
    code = wait(popen(cmd, minimum_s, **kw))
    if check and code:
        raise subprocess.CalledProcessError(code, cmd)
    return subprocess.CompletedProcess(cmd, code)
'''

CLOCK_CELL = r'''# V27b (ours): the run clock, the practice switch and the stage ledger.
import json
import shutil

import numpy as np

import ntl_deadline

PRACTICE = __PRACTICE__  # True only in the separate practice kernel (4,000 passages from train.csv)
PRACTICE_ROWS = 4000
RUN_BUDGET_H = 11.5 if PRACTICE else 9.0  # practice: let every stage finish and time it
STAGE_RESERVE_MIN = 30  # Kaggle start-up before the first cell, and the output checks at the end
if PRACTICE and os.environ.get("KAGGLE_IS_COMPETITION_RERUN") is not None:
    raise RuntimeError("the practice notebook must never run as a competition submission")
os.environ["NTL_STAGE_END"] = str(
    time.time()
    - (time.monotonic() - NOTEBOOK_STARTED)
    + RUN_BUDGET_H * 3600
    - STAGE_RESERVE_MIN * 60
)
print(f"late stages must end {ntl_deadline.left() / 3600:.2f} h from now", flush=True)


def build_practice_test(data_dir, out_dir, rows=4000, seed=20261217):
    """aikhmelnytskyy's practice set: every training passage once, plus rows - 2,699 copies with
    one sentence dropped. Writes out_dir/{train,test}.csv; returns the labels (id, model, prompt_id)."""
    import re

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(Path(data_dir) / "train.csv")
    shutil.copyfile(Path(data_dir) / "train.csv", out_dir / "train.csv")
    rng = np.random.default_rng(seed)
    extra = tr.sample(rows - len(tr), replace=False, random_state=7).copy()

    def drop_one_sentence(text):
        parts = re.split(r"(?<=[.!?])\s+", str(text))
        if len(parts) >= 3:
            k = int(rng.integers(len(parts)))
            return " ".join(parts[:k] + parts[k + 1 :])
        words = str(text).split()
        return " ".join(words[: max(10, int(len(words) * 0.85))])

    extra["text"] = extra.text.map(drop_one_sentence)
    test = pd.concat([tr, extra], ignore_index=True).sample(frac=1.0, random_state=11)
    test = test.reset_index(drop=True)
    test["id"] = ["%012x" % int(x) for x in rng.choice(2**47, len(test), replace=False)]
    test[["id", "text"]].to_csv(out_dir / "test.csv", index=False)
    return test[["id", "model", "prompt_id"]]


if PRACTICE:
    PRACTICE_LABELS = build_practice_test(DATA, "/kaggle/temp/synth", PRACTICE_ROWS)
    DATA = "/kaggle/temp/synth"
    TEST_CSV = Path(DATA) / "test.csv"
    V1_TEST_CSV = str(TEST_CSV)
    FAST_COMMIT = is_public_preview(TEST_CSV)
    EXPECTED_IDS = pd.read_csv(TEST_CSV, usecols=["id"], dtype={"id": str}).id.tolist()
    print("Practice run:", len(EXPECTED_IDS), "passages from train.csv", flush=True)


class StageLedger:
    """Hours since the first cell at each stage boundary; practice runs also keep the file."""

    def __init__(self, started, snap_dir="/kaggle/working/snap"):
        self.started, self.marks, self.snap_dir = started, {}, Path(snap_dir)

    def mark(self, name):
        self.marks[name] = round(time.monotonic() - self.started, 1)
        if PRACTICE and Path(OUT).exists():
            self.snap_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(OUT, self.snap_dir / (name + ".parquet"))
        Path("/kaggle/working/stage_times.json").write_text(json.dumps(self.marks, indent=1))
        print(f"[ledger] {name} at {self.marks[name] / 3600:.2f} h", flush=True)


LEDGER = StageLedger(NOTEBOOK_STARTED)
LEDGER.mark("setup")
'''

LEDGER_REPORT = """# V27b (ours): hours at each stage boundary; on a practice run, balanced accuracy after each.
_rows = []
for _name, _t in LEDGER.marks.items():
    _row = {"stage": _name, "hours": round(_t / 3600, 2)}
    _snap = LEDGER.snap_dir / (_name + ".parquet")
    if PRACTICE and _snap.exists():
        from sklearn.metrics import balanced_accuracy_score

        _p = pd.read_parquet(_snap).merge(PRACTICE_LABELS, on="id", suffixes=("_pred", ""))
        _row["balanced_accuracy"] = round(balanced_accuracy_score(_p.model, _p.model_pred), 4)
    _rows.append(_row)
print(pd.DataFrame(_rows).to_string(index=False))
"""

# (anchor that finds the one cell, old text, new text); each old text must occur once in its cell
V27B_EDITS = [
    (
        "subprocess.run(_cmd,env=V1_ENV,check=True)",
        "subprocess.run(_cmd,env=V1_ENV,check=True)",
        "ntl_deadline.run(_cmd, env=V1_ENV, check=True)  # V27b: stage deadline",
    ),
    (
        "%%writefile kimi_apply.py",
        "import subprocess\n",
        "import subprocess\nimport ntl_deadline\n",
    ),
    (
        "%%writefile kimi_apply.py",
        "            subprocess.run(\n                cmd,\n                check=True,\n",
        (
            "            ntl_deadline.run(  # V27b: stage deadline\n"
            "                cmd,\n                check=True,\n"
        ),
    ),
    (
        "def _clm_member(",
        "                        subprocess.Popen(\n                            _clm_cmd(",
        (
            "                        ntl_deadline.popen(  # V27b: stage deadline\n"
            "                            _clm_cmd("
        ),
    ),
    (
        "def _clm_member(",
        "            for _p, _lg in _procs:\n                _p.wait()\n",
        "            for _p, _lg in _procs:\n                ntl_deadline.wait(_p)  # V27b\n",
    ),
    (
        "def _clm_member(",
        "                    if _p.poll() is None:\n                        _p.wait()\n",
        (
            "                    if _p.poll() is None:\n"
            "                        ntl_deadline.stop(_p)  # V27b: do not wait on a late worker\n"
        ),
    ),
    (
        "%%writefile duel_apply.py",
        "import subprocess\n",
        "import subprocess\nimport ntl_deadline\n",
    ),
    (
        "%%writefile duel_apply.py",
        "                process = subprocess.Popen(\n                    cmd,\n",
        (
            "                process = ntl_deadline.popen(  # V27b: stage deadline\n"
            "                    cmd,\n"
        ),
    ),
    (
        "%%writefile duel_apply.py",
        "                if process.wait() != 0:\n",
        "                if ntl_deadline.wait(process) != 0:  # V27b\n",
    ),
    (
        "%%writefile duel_apply.py",
        "            for process, _, _ in workers:\n                process.wait()\n",
        (
            "            for process, _, _ in workers:\n"
            "                ntl_deadline.stop(process)  # V27b: do not wait on a late worker\n"
        ),
    ),
]

# V27c, applied after V27B_EDITS and the inserted cells; same (anchor, old, new) form
V27C_EDITS = [
    (
        "%%writefile ntl_deadline.py",
        '''def left():
    """Seconds before the stage deadline."""
    return float(os.environ["NTL_STAGE_END"]) - time.time()
''',
        '''# V27c: seconds a stage must have before it starts, and seconds it must leave for the stages after
# it. From two practice runs on 4,000 passages: GLM 4,392 and 4,961 s, GPT reader 450 s (202 s of it
# reading its base model), Kimi 3,744 and 3,934 s with a short queue, ATLAS 66 s with that model still
# in the page cache. GLM reserves nothing: it is worth far more than the stages after it.
MINIMUM_S = {"glm": 4400, "clm": 400, "clm_workers": 200, "kimi": 3500}
RESERVE_S = {"clm": 120, "clm_workers": 120, "kimi": 420}


def left(stage=None):
    """Seconds before the deadline, less what this stage must leave for later ones."""
    return float(os.environ["NTL_STAGE_END"]) - time.time() - RESERVE_S.get(stage, 0)


def check(stage, minimum_s=60):
    """Refuse a stage that has less than its minimum time."""
    need, have = MINIMUM_S.get(stage, minimum_s), left(stage)
    if have < need:
        raise TimeoutError(f"{stage or 'stage'} needs {need} s before the deadline, has {have:.0f}")
''',
    ),
    (
        "%%writefile ntl_deadline.py",
        '''    proc.wait()


def popen(cmd, minimum_s=60, **kw):
    """Start a worker in its own process group, or refuse when the deadline is too close."""
    if left() < minimum_s:
        raise TimeoutError("not enough time left before the stage deadline")
''',
        '''    proc.wait()


def popen(cmd, minimum_s=60, stage=None, **kw):
    """Start a worker in its own process group, or refuse when the deadline is too close."""
    check(stage, minimum_s)
''',
    ),
    ("%%writefile ntl_deadline.py", "def wait(proc):\n", "def wait(proc, stage=None):\n"),
    ("%%writefile ntl_deadline.py", "max(1.0, left())", "max(1.0, left(stage))"),
    (
        "%%writefile ntl_deadline.py",
        "def run(cmd, check=True, minimum_s=60, **kw):\n",
        "def run(cmd, check=True, minimum_s=60, stage=None, **kw):\n",
    ),
    (
        "%%writefile ntl_deadline.py",
        "wait(popen(cmd, minimum_s, **kw))",
        "wait(popen(cmd, minimum_s, stage, **kw), stage)",
    ),
    (
        "ntl_deadline.run(_cmd, env=V1_ENV, check=True)",
        "ntl_deadline.run(_cmd, env=V1_ENV, check=True)  # V27b: stage deadline",
        'ntl_deadline.run(_cmd, env=V1_ENV, check=True, stage="glm")  # V27b, V27c',
    ),
    (
        "%%writefile kimi_apply.py",
        "                check=True,\n",
        '                check=True,\n                stage="kimi",  # V27c: leave ATLAS its time\n',
    ),
    (
        "def _clm_member(",
        '            _clm_rep["warm_bytes"]',
        (
            '            ntl_deadline.check("clm")  # V27c: before reading 8 GB\n'
            '            _clm_rep["warm_bytes"]'
        ),
    ),
    (
        "def _clm_member(",
        "                    n += len(b)\n",
        (
            "                    n += len(b)\n"
            '                    ntl_deadline.check("clm_workers")  # V27c: slow disk\n'
        ),
    ),
    (
        "def _clm_member(",
        "                            env=_clm_env(_k),\n",
        (
            "                            env=_clm_env(_k),\n"
            '                            stage="clm_workers",  # V27c\n'
        ),
    ),
    (
        "def _clm_member(",
        "ntl_deadline.wait(_p)  # V27b",
        'ntl_deadline.wait(_p, "clm_workers")  # V27b, V27c',
    ),
    (
        "%%writefile infer.py",
        """        log("NATIVE SKIPPED:", repr(_e))  # no silent blend-only fallback: remove the submission
        if os.path.exists(a.out):
            os.remove(a.out)  # so the notebook's submission check fails visibly
        raise
""",
        """        # V27c: a score without this member beats no score. Write the base blend and its logits
        # again, so the two files agree wherever the native stage stopped.
        log("NATIVE SKIPPED, KEEPING THE BASE BLEND:", repr(_e))
        write(P, "base blend without native q8")
""",
    ),
]

# a ledger mark goes after the cell whose source contains the anchor
LEDGER_MARKS = [
    ('print("Base assignments checked"', "base"),
    ("subprocess.run(_cmd,env=V1_ENV,check=True)", "glm"),
    ('print("Checking sibling models and typography"', "sibling"),
    ("from kimi_apply import run as run_kimi", "kimi"),
    ("_clm_report = _clm_member(", "clm"),
    ("from duel_apply import run as compare_final_pairs", "atlas"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_cell(cells, anchor: str) -> int:
    hits = [i for i, c in enumerate(cells) if c.cell_type == "code" and anchor in c.source]
    if len(hits) != 1:
        raise ValueError(f"anchor {anchor!r} matches {len(hits)} cells")
    return hits[0]


def apply_edits(cells, edits) -> None:
    for anchor, old, new in edits:
        cell = cells[find_cell(cells, anchor)]
        if cell.source.count(old) != 1:
            raise ValueError(f"edit {old!r} occurs {cell.source.count(old)} times")
        cell.source = cell.source.replace(old, new)


def add_deadline(nb, practice: bool) -> None:
    """V27b: move the late stages onto ntl_deadline and insert the clock and ledger cells."""
    cells = nb.cells
    marks = [(find_cell(cells, anchor), name) for anchor, name in LEDGER_MARKS]
    apply_edits(cells, V27B_EDITS)
    for idx, name in sorted(marks, reverse=True):
        cells.insert(idx + 1, nbf.v4.new_code_cell(f'LEDGER.mark("{name}")'))
    cells.insert(find_cell(cells, "variant-proof.json") + 1, nbf.v4.new_code_cell(LEDGER_REPORT))
    setup = find_cell(cells, "NOTEBOOK_STARTED = time.monotonic()")
    clock = CLOCK_CELL.replace("__PRACTICE__", str(practice))
    cells.insert(setup + 1, nbf.v4.new_code_cell(clock))
    cells.insert(setup + 1, nbf.v4.new_code_cell(DEADLINE_MODULE))


def add_stage_budget(nb) -> None:
    """V27c: per-stage times, the native Q8 fallback, and the GPT reader's cells before Kimi's."""
    cells = nb.cells
    apply_edits(cells, V27C_EDITS)
    first = find_cell(cells, "%%writefile clm_member.py")
    last = find_cell(cells, 'LEDGER.mark("clm")')
    if last - first != 2:
        raise ValueError("the GPT reader's module, driver and ledger mark are not adjacent")
    block = cells[first : last + 1]
    del cells[first : last + 1]
    kimi = find_cell(cells, "%%writefile kimi_reader.py")
    if kimi > first:
        raise ValueError("the GPT reader already runs before Kimi")
    cells[kimi:kimi] = block


@app.command()
def main(
    variant: str = typer.Option(
        "v27", help="v27 (unchanged fork), v27b (stage deadline) or v27c (stage budget)."
    ),
    practice: bool = typer.Option(False, help="v27b, v27c: the timing kernel on train passages."),
    expect_sha: str = typer.Option(SOURCE_SHA, help="Fail unless the source has this sha256."),
) -> None:
    if variant not in ("v27", "v27b", "v27c") or (practice and variant == "v27"):
        raise typer.BadParameter("use --variant v27, v27b or v27c; --practice needs v27b or v27c")
    name, push, slug, title = TARGETS[f"{variant}_practice" if practice else variant]
    path, push_dir = PROJ_ROOT / "notebooks" / name, INTERIM_DATA_DIR / push
    digest = sha256(SOURCE_NB)
    if expect_sha and digest != expect_sha:
        raise typer.BadParameter(f"source notebook sha256 {digest} != expected {expect_sha}")
    nb = nbf.read(SOURCE_NB, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    credits = CREDITS
    if variant != "v27":
        add_deadline(nb, practice)
        label = "a stage deadline (V27b)" if variant == "v27b" else "stage budgets (V27c)"
        credits = credits.replace("(unchanged code)", f"plus {label}")
        credits = credits.replace(
            "Only the cell outputs were removed and this cell was added.",
            f"The cell outputs were removed; the {variant.replace('v', 'V')} changes are listed below.",
        )
        credits += V27B_CREDITS
        if variant == "v27c":
            add_stage_budget(nb)
            credits += V27C_CREDITS
        if practice:
            credits = "**PRACTICE TIMING RUN: never submit this notebook.**\n\n" + credits
    nb.cells.insert(0, nbf.v4.new_markdown_cell(credits))
    nb.metadata.pop("widgets", None)

    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    push_dir.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, push_dir / path.name)

    src = json.loads(SOURCE_META.read_text(encoding="utf-8"))
    meta = {
        "id": f"{OWNER}/{slug}",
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
        "dataset_sources": src["dataset_sources"],
        "model_sources": src["model_sources"],
        "kernel_sources": src["kernel_sources"],
        "competition_sources": src["competition_sources"],
    }
    (push_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"source sha256 {digest}")
    print(f"wrote {path} and {push_dir} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    app()
