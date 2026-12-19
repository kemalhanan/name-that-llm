"""Build the Kaggle 2x T4 pilot notebook for IPAD copy-free structural GLM conditioning.

Tests whether conditioning GLM-5.3 / GLM-5.3-Flash on deterministic copy-free structural
archetypes + exact word count (``ipad_user_prompt``) improves ``<100w`` ``GLM vs Claude``
discrimination over the flat prvsiyan user-turn prompt on 400 stratified ``train.csv`` passages.

Never modifies ``name_that_llm/glm_ll/*``; reuses ``segio``, ``features``, and ``token_features``
verbatim and runs the same single-sweep piecewise tokenization + 512-token ``ntl-segrun`` pipeline.

    uv run python -m name_that_llm.kaggle_glm_ipad_pilot --push-dir data/interim/kaggle_push_glm_ipad_pilot
"""

import json
from pathlib import Path
import re

import nbformat as nbf
import numpy as np
import pandas as pd
import typer

from name_that_llm.config import INTERIM_DATA_DIR, PROJ_ROOT
from name_that_llm.kaggle_glm_features import (
    BINARY_NOTEBOOK,
    MAX_TEXT_TOKENS,
    PREFIX_USER_TURN,
    SEGMENT_DATASETS,
    SEGMENTS,
    pipeline_source,
)

app = typer.Typer()

NOTEBOOK_PATH = PROJ_ROOT / "notebooks" / "kaggle_glm_ipad_pilot.ipynb"
DEFAULT_SLUG = "ntl-glm-ipad-pilot"
PB115_DATASET = "lumibee/ntl-prefixb-full-115"

ARCHETYPE_TEMPLATES = {
    "code_or_math": (
        "Write a concise technical or quantitative explanation of about {n_words} words, "
        "with no title."
    ),
    "structured_list": (
        "Write an organized explanation with inline points or examples in about {n_words} words, "
        "with no title or line breaks."
    ),
    "dialogue_or_quote": (
        "Write a brief passage including quoted speech or dialogue in about {n_words} words."
    ),
    "question_or_advice": (
        "Write a helpful direct response addressing the reader in about {n_words} words, "
        "with no title."
    ),
    "narrative_prose": (
        "Write a brief past-tense narrative scene of about {n_words} words, with no title."
    ),
    "analytic_prose": (
        "Write a concise analytical paragraph weighing reasons or contrasts in about {n_words} "
        "words, with no title."
    ),
    "brief_summary": (
        "Write a tight factual summary of about {n_words} words, with no title or headings."
    ),
    "single_para": (
        "Write a single paragraph of about {n_words} words, with no title or headings."
    ),
}


def ipad_user_prompt(text: str) -> tuple[str, str]:
    """Return deterministic ``(archetype, user_prompt)`` using structure regexes only."""
    t = str(text or "")
    n_words = max(1, len(t.split()))

    has_code_or_math = bool(
        re.search(
            r"(```|`[^`\n]+`|[{}=]{2,}|\b(def|class|import|return)\s+\w+|\\frac|\$?\d+(?:\.\d+)?%)",
            t,
        )
    )
    n_quotes = len(re.findall(r'("[^"\n]{3,}"|\u201c[^\u201d\n]{3,}\u201d)', t))
    has_struct_enum = (
        bool(
            re.search(r"\b(firstly|secondly|thirdly|for instance|for example)\b", t, re.IGNORECASE)
        )
        or (":" in t and t.count(",") >= 3)
        or t.count(";") >= 2
    )
    has_q_or_adv = "?" in t or bool(
        re.search(
            r"\b(you can|you should|you need to|your|make sure|consider|avoid)\b",
            t,
            re.IGNORECASE,
        )
    )
    has_narr = len(
        re.findall(
            r"\b(was|were|had|walked|looked|felt|said|asked|thought|knew|saw|went|stood|sat|remembered|smiled|turned)\b",
            t,
        )
    ) >= 2 or bool(re.search(r"\b(I'd|I've|he'd|she'd|wasn't|couldn't|didn't)\b", t))
    has_analytic = (
        bool(
            re.search(
                r"\b(however|although|therefore|meanwhile|moreover|furthermore|in contrast|rather than|overall|ultimately|whereas|despite)\b",
                t,
                re.IGNORECASE,
            )
        )
        or len(re.findall(r"[.!?]+", t)) >= 5
    )

    if has_code_or_math:
        arch = "code_or_math"
    elif n_quotes >= 1:
        arch = "dialogue_or_quote"
    elif has_q_or_adv:
        arch = "question_or_advice"
    elif has_narr:
        arch = "narrative_prose"
    elif has_struct_enum:
        arch = "structured_list"
    elif has_analytic:
        arch = "analytic_prose"
    elif n_words < 70:
        arch = "brief_summary"
    else:
        arch = "single_para"
    return arch, ARCHETYPE_TEMPLATES[arch].format(n_words=n_words)


def select_pilot_rows(train_df: pd.DataFrame, target_n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Stratified 400-row pilot focusing on ``<100w`` GLM vs Claude plus controls."""
    rng = np.random.default_rng(seed)
    df = train_df.copy()
    df["id"] = df["id"].astype(str)
    df["n_words"] = df["text"].fillna("").astype(str).map(lambda s: len(s.split()))
    short = df["n_words"] < 100
    is_glm = df["model"].isin(["glm-5.3", "glm-5.3-flash"])
    is_claude = df["model"].str.startswith("claude-")

    chosen: list[int] = []

    def _take(mask, k: int | None):
        avail = np.array([i for i in np.flatnonzero(mask) if i not in chosen_set], dtype=int)
        if k is None or k >= len(avail):
            pick = avail
        else:
            pick = np.sort(rng.choice(avail, size=k, replace=False))
        chosen.extend(pick.tolist())
        chosen_set.update(pick.tolist())

    chosen_set: set[int] = set()
    # 1) All <100w GLM passages (the core failure cluster)
    _take(short & is_glm, None)
    # 2) Balanced <100w Claude passages (up to 150 total, weighted across models)
    claude_models = sorted(df.loc[is_claude, "model"].unique())
    per_c = max(1, 150 // max(1, len(claude_models)))
    for m in claude_models:
        _take(short & (df["model"] == m), per_c)
    _take(
        short & is_claude,
        max(0, 150 - sum(bool(short.iloc[i] and is_claude.iloc[i]) for i in chosen)),
    )
    # 3) <100w non-GLM / non-Claude passages (to match calibration / 18-class context)
    other_models = sorted(df.loc[~is_glm & ~is_claude, "model"].unique())
    n_other_short = min(80, max(0, target_n - len(chosen) - 60))
    per_o = max(1, n_other_short // max(1, len(other_models)))
    for m in other_models:
        _take(short & (df["model"] == m), per_o)
    # 4) >=100w controls (GLM, Claude, others) up to target_n
    rem = max(0, target_n - len(chosen))
    _take(~short & is_glm, min(20, rem))
    rem = max(0, target_n - len(chosen))
    _take(~short & is_claude, min(20, rem))
    rem = max(0, target_n - len(chosen))
    _take(~short & ~is_glm & ~is_claude, rem)
    if len(chosen) < target_n:
        _take(np.ones(len(df), dtype=bool), target_n - len(chosen))

    sub = df.iloc[sorted(chosen[:target_n])].copy().reset_index(drop=True)
    arches, prompts = zip(*(ipad_user_prompt(t) for t in sub["text"]))
    sub["archetype"] = list(arches)
    sub["user_prompt"] = list(prompts)
    return sub


IPAD_RUNNER_SOURCE = '''
"""Single-sweep ntl-segrun runner supporting per-row arbitrary ``user_prompt`` conditioning."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features
import segio


def run_cmd(cmd, log_path):
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    out_lines = list(p.stdout)
    p.wait()
    out = ''.join(out_lines)
    with open(log_path, 'a') as lf:
        lf.write('$ ' + ' '.join(cmd) + '\\n' + out)
    if p.returncode != 0:
        print('\\n'.join(out.splitlines()[-40:]), flush=True)
        raise RuntimeError(f'command failed ({p.returncode})')
    return time.time() - t0


def tokenize_with_prompts(segrun, tok_model, texts, user_prompts, prefix_tpl, max_tokens, tx, tk, log_path):
    head = prefix_tpl.split('{user}')[0]
    run_cmd([segrun, 'tokenize', '--model', tok_model, '--texts', tx, '--out', tk,
             '--prefix', prefix_tpl.replace('{user}', ''), '--max-text-tokens', str(max_tokens)], log_path)
    full = segio.read_tokens(tk)
    ux, uk = tk + '.user_texts.bin', tk + '.user_tok.bin'
    segio.write_texts(ux, user_prompts)
    run_cmd([segrun, 'tokenize', '--model', tok_model, '--texts', ux, '--out', uk,
             '--prefix', head, '--max-text-tokens', '100000'], log_path)
    user = segio.read_tokens(uk)
    n_h = user[0][1]
    seqs = []
    try:
        for (f_ids, f_pre), (u_ids, u_pre) in zip(full, user):
            assert u_pre == n_h and f_pre >= n_h and list(f_ids[:n_h]) == list(u_ids[:n_h]), 'prefix head differs'
            seqs.append((np.concatenate([u_ids, f_ids[n_h:]]).astype('<i4'), len(u_ids) + f_pre - n_h))
        for i in range(min(3, len(texts))):
            ox, ok = tk + f'.chk{i}.bin', tk + f'.chk{i}_tok.bin'
            segio.write_texts(ox, [texts[i]])
            run_cmd([segrun, 'tokenize', '--model', tok_model, '--texts', ox, '--out', ok,
                     '--prefix', prefix_tpl.replace('{user}', user_prompts[i]),
                     '--max-text-tokens', str(max_tokens)], log_path)
            ids, pre = segio.read_tokens(ok)[0]
            assert pre == seqs[i][1] and list(ids) == list(seqs[i][0]), f'piecewise check failed on {i}'
        print(f'piecewise user_prompt tokenization verified (n_h={n_h})', flush=True)
        return seqs
    except AssertionError as e:
        print(f'piecewise rejected ({e}); grouping by user_prompt', flush=True)
    groups = {}
    for i, u in enumerate(user_prompts):
        groups.setdefault(u, []).append(i)
    seqs = [None] * len(texts)
    for j, (u, idx) in enumerate(groups.items()):
        gx, gk = tk + f'.g{j}.bin', tk + f'.g{j}_tok.bin'
        segio.write_texts(gx, [texts[i] for i in idx])
        run_cmd([segrun, 'tokenize', '--model', tok_model, '--texts', gx, '--out', gk,
                 '--prefix', prefix_tpl.replace('{user}', u), '--max-text-tokens', str(max_tokens)], log_path)
        for i, sq in zip(idx, segio.read_tokens(gk)):
            seqs[i] = sq
        os.remove(gx)
        os.remove(gk)
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bin', required=True)
    ap.add_argument('--segs', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--max-text-tokens', type=int, default=512)
    ap.add_argument('--seq-batch', type=int, default=8)
    ap.add_argument('--threads', type=int, default=min(4, os.cpu_count() or 4))
    a = ap.parse_args()

    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    log_path = os.path.join(a.out, f'{a.tag}_run.log')
    segrun = os.path.join(a.bin, 'ntl-segrun')
    segs = json.loads(a.segs)
    n_seg = len(segs)

    df = pd.read_csv(a.csv, dtype={'id': str, 'text': str, 'user_prompt': str}, keep_default_na=False)
    texts = df['text'].tolist()
    user_prompts = df['user_prompt'].tolist()
    tx = os.path.join(a.work, f'{a.tag}_texts.bin')
    tk = os.path.join(a.work, f'{a.tag}_tok.bin')
    segio.write_texts(tx, texts)
    seqs = tokenize_with_prompts(segrun, segs[0], texts, user_prompts, a.prefix, a.max_text_tokens, tx, tk, log_path)

    multi_gpu = False
    try:
        multi_gpu = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.count('GPU ') > 1
    except FileNotFoundError:
        pass

    ctk = os.path.join(a.work, f'{a.tag}_tok_c0.bin')
    segio.write_tokens(ctk, seqs)
    st = os.path.join(a.work, f'{a.tag}_state.bin')
    sc = os.path.join(a.work, f'{a.tag}_scores_c0.bin')
    seg_t = []
    for k, p in enumerate(segs):
        cmd = [segrun, 'run', '--model', p, '--tokens', ctk, '--threads', str(a.threads),
               '--seq-batch', str(a.seq_batch), '--state-dtype', 'f32']
        if multi_gpu:
            cmd.append('--split-mid')
        if k > 0:
            cmd += ['--state-in', st]
        cmd += ['--out', sc if k == n_seg - 1 else st]
        dt = run_cmd(cmd, log_path)
        seg_t.append(dt)
        print(f'[{a.tag}] seg {k + 1}/{n_seg}: {dt:.1f}s (cum {time.time() - t0:.1f}s)', flush=True)

    scores = segio.read_scores(sc)
    off = np.zeros(len(scores) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(s) for s in scores])
    np.savez_compressed(
        os.path.join(a.out, f'{a.tag}_scores.npz'),
        ids=df['id'].astype(str).to_numpy(),
        scores=np.concatenate(scores).astype(np.float32),
        offsets=off,
        n_prefix=np.array([sq[1] for sq in seqs]),
        tokens=np.concatenate([sq[0][sq[1]:] for sq in seqs]).astype(np.int32),
    )
    feats = features.text_features(scores, texts)
    feats.insert(0, 'id', df['id'].astype(str).to_numpy())
    feats.to_csv(os.path.join(a.out, f'{a.tag}_features.csv'), index=False)
    for f in (ctk, sc, st):
        if os.path.exists(f):
            os.remove(f)
    timing = {'tag': a.tag, 'n_done': len(scores), 'total_s': round(time.time() - t0, 2), 'seg_s': [round(x, 2) for x in seg_t]}
    with open(os.path.join(a.out, f'{a.tag}_timing.json'), 'w') as f:
        json.dump(timing, f, indent=1)
    print(f'[{a.tag}] finished {len(scores)} texts in {timing["total_s"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
'''


def _func_source(fn) -> str:
    import inspect

    return inspect.getsource(fn)


def build(target_n: int = 400, seed: int = 0) -> nbf.NotebookNode:
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md(
            "# Name That LLM: IPAD Structural Conditioning Pilot (`<100w` GLM vs Claude)\n\n"
            f"Scores {target_n} stratified `train.csv` passages using deterministic copy-free "
            "structural archetypes (`ipad_user_prompt`) at 512 tokens under GLM-5.3 and "
            "GLM-5.3-Flash. Reuses third-party `ntl-segrun` pipeline (`segio`, `features`, "
            "`token_features`) unchanged."
        ),
        code(
            f"TARGET_N = {target_n}\n"
            f"PILOT_SEED = {seed}\n"
            f"MAX_TEXT_TOKENS = {MAX_TEXT_TOKENS}\n"
            "SCORE_TOKENS = 512\n"
            f"PREFIX = {PREFIX_USER_TURN!r}\n"
            f"SEGMENTS = {json.dumps(SEGMENTS)}\n"
            f"ARCHETYPE_TEMPLATES = {json.dumps(ARCHETYPE_TEMPLATES, indent=1)}\n"
        ),
        code(
            "import glob\nimport importlib.util\nimport json\nimport os\nimport re\n"
            "import shutil\nimport subprocess\nimport sys\nimport time\nfrom pathlib import Path\n\n"
            "import numpy as np\nimport pandas as pd\n\n"
            "WORK = Path('/kaggle/temp/glm_ll')\n"
            "BIN = Path('/kaggle/temp/glm_ll_bin')\n"
            "OUT = Path('/kaggle/working/glm_ll_ipad')\n"
            "for d in (WORK, BIN, OUT):\n    d.mkdir(parents=True, exist_ok=True)\n\n"
            + _func_source(ipad_user_prompt)
            + "\n\n"
            + _func_source(select_pilot_rows)
        ),
    ]
    for name in ("segio", "features", "token_features"):
        cells.append(code(f"%%writefile /kaggle/temp/glm_ll/{name}.py\n" + pipeline_source(name)))
    cells.append(
        code(
            "%%writefile /kaggle/temp/glm_ll/ipad_runner.py\n" + IPAD_RUNNER_SOURCE.strip() + "\n"
        )
    )
    cells.append(
        code(
            "train_csvs = sorted(glob.glob('/kaggle/input/**/name-that-llm/train.csv', recursive=True))\n"
            "assert train_csvs, 'Attach name-that-llm competition data'\n"
            "train_df = pd.read_csv(train_csvs[0], dtype={'id': str, 'text': str}, keep_default_na=False)\n"
            "pilot = select_pilot_rows(train_df, target_n=TARGET_N, seed=PILOT_SEED)\n"
            "pilot_csv = WORK / 'pilot_texts.csv'\n"
            "pilot[['id', 'text', 'user_prompt']].to_csv(pilot_csv, index=False)\n"
            "pilot[['id', 'model', 'prompt_id', 'n_words', 'archetype']].to_csv(OUT / 'pilot_meta.csv', index=False)\n"
            "print('pilot rows:', len(pilot), '| <100w:', int((pilot.n_words < 100).sum()))\n"
            "print(pilot['archetype'].value_counts().to_string())\n"
            "print(pilot.groupby(pilot.model.isin(['glm-5.3', 'glm-5.3-flash'])).n_words.describe().round(1))\n\n"
            "flash_segs, glm53_segs = [], []\n"
            "for ref, files in SEGMENTS.items():\n"
            "    for name, size in files:\n"
            "        hits = sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True))\n"
            "        assert hits and os.path.getsize(hits[0]) == size, f'Missing/size mismatch {name} ({ref})'\n"
            "        (flash_segs if name.startswith('flash_') else glm53_segs).append(hits[0])\n"
            "bins = sorted(glob.glob('/kaggle/input/**/ntl-bin/ntl-segrun', recursive=True))\n"
            "assert bins, 'Attach estopadilla/ntl-glm-likelihood-train'\n"
            "bin_dir = Path(bins[0]).parent\n"
            "shutil.copyfile(bin_dir / 'ntl-segrun', BIN / 'ntl-segrun')\n"
            "(BIN / 'ntl-segrun').chmod(0o755)\n"
            "env = dict(os.environ, LD_LIBRARY_PATH=f\"{bin_dir / 'lib'}:{os.environ.get('LD_LIBRARY_PATH', '')}\")\n\n"
            "t_start = time.time()\n"
            "for tag, segs in (('flash', sorted(flash_segs)), ('glm53', sorted(glm53_segs))):\n"
            "    cmd = [sys.executable, str(WORK / 'ipad_runner.py'), '--bin', str(BIN), '--segs', json.dumps(segs),\n"
            "           '--csv', str(pilot_csv), '--out', str(OUT), '--tag', tag, '--work', str(WORK / 'state'),\n"
            "           '--seq-batch', '8', '--max-text-tokens', str(SCORE_TOKENS), '--prefix', PREFIX]\n"
            "    subprocess.run(cmd, env=env, check=True)\n\n"
            "# Re-aggregate summary features cut at MAX_TEXT_TOKENS=160 like production run_glm\n"
            "spec = importlib.util.spec_from_file_location('glm_ll_features', WORK / 'features.py')\n"
            "glm_features = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(glm_features)\n"
            "text_of = pilot.set_index('id').text\n"
            "for tag in ('flash', 'glm53'):\n"
            "    with np.load(OUT / f'{tag}_scores.npz', allow_pickle=True) as z:\n"
            "        ids, off, sc = z['ids'].astype(str), z['offsets'], z['scores']\n"
            "    rows = [glm_features.one(sc[off[i]:off[i + 1]][:MAX_TEXT_TOKENS], len(text_of[t])) for i, t in enumerate(ids)]\n"
            "    pd.DataFrame(rows, index=pd.Index(ids, name='id')).to_csv(OUT / f'{tag}_features.csv')\n\n"
            "sys.path.insert(0, str(WORK))\n"
            "import token_features\n"
            "paired = token_features.extract_paired_score_features(OUT / 'flash_scores.npz', OUT / 'glm53_scores.npz')\n"
            "paired.to_parquet(OUT / 'paired_token_features.parquet')\n"
            "for fn in ('flash_scores.npz', 'glm53_scores.npz'):\n"
            "    p = OUT / fn\n"
            "    if p.exists():\n"
            "        p.unlink()\n"
            "summary = {\n"
            "    'n_pilot': int(len(pilot)),\n"
            "    'n_paired_cols': int(paired.shape[1]),\n"
            "    'total_s': round(time.time() - t_start, 2),\n"
            "    'archetypes': {str(k): int(v) for k, v in pilot['archetype'].value_counts().items()},\n"
            "}\n"
            "(OUT / 'pilot_summary.json').write_text(json.dumps(summary, indent=1))\n"
            "print('IPAD pilot complete:', summary)\n"
        )
    )
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return nb


PATH_OPT = typer.Option(NOTEBOOK_PATH, help="Output notebook path.")
PUSH_DIR_OPT = typer.Option(
    INTERIM_DATA_DIR / "kaggle_push_glm_ipad_pilot",
    help="Stage notebook and kernel-metadata.json here (pass empty to skip).",
)


@app.command()
def main(
    target_n: int = typer.Option(400, help="Stratified train.csv pilot sample size."),
    seed: int = typer.Option(0, help="Sampling seed."),
    path: Path = PATH_OPT,
    push_dir: Path | None = PUSH_DIR_OPT,
    user: str = typer.Option("muhammadkemalhanan", help="Kaggle username."),
    slug: str = typer.Option(DEFAULT_SLUG, help="Kaggle kernel slug."),
):
    nb = build(target_n=target_n, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    typer.echo(f"wrote {path} (target_n={target_n})")
    if push_dir is not None and str(push_dir):
        push_dir.mkdir(parents=True, exist_ok=True)
        nbf.write(nb, push_dir / path.name)
        meta = {
            "id": f"{user}/{slug}",
            "title": slug.replace("-", " "),
            "code_file": path.name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": False,
            "keywords": ["gpu"],
            "dataset_sources": [*SEGMENT_DATASETS, PB115_DATASET],
            "kernel_sources": [BINARY_NOTEBOOK],
            "competition_sources": ["name-that-llm"],
            "model_sources": [],
            "docker_image": "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01",
            "machine_shape": "NvidiaTeslaT4",
        }
        (push_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        typer.echo(f"wrote {push_dir / 'kernel-metadata.json'}")


if __name__ == "__main__":
    app()
