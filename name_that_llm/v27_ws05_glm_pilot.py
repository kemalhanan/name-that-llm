"""Build the V27 ws05 Kaggle 2x T4 pilot: does a higher-precision GLM-5.3 quant, or a second
prompt prefix, separate short Claude and GLM passages better, and what does it cost per passage?

Track 2 of ``references/2026-12-14-major-error-clusters-plan.md``. V25's GLM member scores the 30%
of test passages the blend finds most GLM-like with GLM-5.3 and GLM-5.3-Flash in IQ3_XXS
(``kaggle_glm_features.SEGMENTS``), user-turn prefix, 512 tokens: 5.94 s a passage, a 2.9 h
reserve. Most of the 122 Claude <-> GLM errors are under 100 words. This notebook scores 400
``train.csv`` passages, enriched in <100-word glm-5.3, glm-5.3-flash and claude-fable-5, under
three arms in one session (same passages, same batches, so batch drift is shared):

  * ``iq3_user``: V25's setup (Flash and GLM-5.3 IQ3_XXS, user-turn prefix, 512 tokens);
  * ``iq4_user``: GLM-5.3 in unsloth's UD-IQ4_XS (39 two-layer ntl-segrun segments in
    ``tbn12321/glm53-iq4xs-segs-{a,b}-mirror2``, 358 GB), Flash kept at IQ3_XXS (no Flash IQ4_XS
    segments exist on Kaggle);
  * ``iq3_max``: both models again under the second ('max', no user turn) prefix at 160 tokens,
    the prefix whose train features already exist for all 2,699 passages.

It writes each arm's 54 summary features and PB-115's 61 token-aligned features, the run logs, a
``timing_summary.json`` (load / compute / overhead per arm, s per passage, and the cover each
config could afford inside V25's reserve) and ``pilot_separation.json`` (within-pilot GroupKFold(5)
3-way head: AUC of ``d3`` = glm-5.3 minus non-GLM log-likelihood ratio, claude-fable-5 vs glm-5.3,
<100 words, with a paired prompt-bootstrap interval against ``iq3_user``).

It reuses existing code unchanged and modifies no other file: José Padilla's ``run_pipeline.py``,
``features.py`` and ``segio.py`` and lumibee's ``token_features.py`` (``glm_ll/``, third-party,
written into the notebook verbatim), the ``ntl-segrun`` binary from
``estopadilla/ntl-glm-likelihood-train``, ``glm_member.py`` for the head, and
``kaggle_glm_features.SEGMENTS`` for the IQ3_XXS segments.

    uv run python -m name_that_llm.v27_ws05_glm_pilot
    uvx --with six kaggle kernels push -p data/interim/v27_ws05_glm_pilot_push
"""

import inspect
import json
from pathlib import Path

import nbformat as nbf
import numpy as np
import pandas as pd
import typer

from name_that_llm import glm_member
from name_that_llm.config import INTERIM_DATA_DIR, RAW_DATA_DIR
from name_that_llm.kaggle_glm_features import (
    BINARY_NOTEBOOK,
    MAX_TEXT_TOKENS,
    PREFIX,
    PREFIX_USER_TURN,
    SEGMENT_DATASETS,
    SEGMENTS,
    pipeline_source,
)

app = typer.Typer()
PUSH_DIR_OPT = typer.Option(
    None, help="Notebook and kernel-metadata.json go here (default: PUSH_DIR)."
)

PUSH_DIR = INTERIM_DATA_DIR / "v27_ws05_glm_pilot_push"
NOTEBOOK_NAME = "ntl_v27_ws05_glm_pilot.ipynb"
SLUG = "ntl-v27-ws05-glm-pilot"
DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
)
# unsloth GLM-5.3 UD-IQ4_XS in ntl-segrun segments (tbn12321's byte mirror of ymgpalaqs's upload);
# file sizes as listed by the Kaggle API on 2026-12-19
IQ4_SIZES = {0: 1873641600, 1: 5147854240, 2: 9433123616, 3: 9433123616, 4: 10590751520}
IQ4_SIZES.update({i: 9433123648 for i in range(5, 37)})
IQ4_SIZES.update({37: 10364259136, 38: 12076014496})
IQ4_SEGMENTS = {
    "tbn12321/glm53-iq4xs-segs-a-mirror2": [
        [f"glm53_iq4xs2-seg{i:02d}-of-39-L{2 * i}-{2 * i + 2}.gguf", IQ4_SIZES[i]]
        for i in range(20)
    ],
    "tbn12321/glm53-iq4xs-segs-b-mirror2": [
        [f"glm53_iq4xs2-seg{i:02d}-of-39-L{2 * i}-{2 * i + 2}.gguf", IQ4_SIZES[i]]
        for i in range(20, 39)
    ],
}
SCORE_TOKENS = 512  # V25's PB-115 setting
# (arm, model tag, segment set, prefix, tokens), in run order: the most important first
ARMS = [
    ("iq3_user", "flash", "flash_iq3", "user", SCORE_TOKENS),
    ("iq3_user", "glm53", "glm53_iq3", "user", SCORE_TOKENS),
    ("iq4_user", "glm53", "glm53_iq4", "user", SCORE_TOKENS),
    ("iq3_max", "flash", "flash_iq3", "max", MAX_TEXT_TOKENS),
    ("iq3_max", "glm53", "glm53_iq3", "max", MAX_TEXT_TOKENS),
]
SHORT = 100


def select_rows(train: pd.DataFrame, n: int = 400, seed: int = 0) -> pd.DataFrame:
    """400 passages: every <100w glm-5.3, glm-5.3-flash and claude-fable-5, 20 <100w of each other
    Claude, long controls (20 glm-5.3, 10 Flash, 20 Fable, 10 other Claude), then <100w passages
    of the other 13 models in turn, so the 3-way head sees every family."""
    rng = np.random.default_rng(seed)
    df = train.reset_index(drop=True).copy()
    df["n_words"] = df["text"].fillna("").astype(str).str.split().str.len()
    short = df["n_words"] < SHORT
    claude_other = sorted(
        m for m in df["model"].unique() if m.startswith("claude-") and m != "claude-fable-5"
    )
    chosen: list[int] = []

    def take(mask, k=None):
        avail = np.array([i for i in np.flatnonzero(mask) if i not in set(chosen)], dtype=int)
        pick = avail if k is None or k >= len(avail) else rng.choice(avail, k, replace=False)
        chosen.extend(sorted(int(i) for i in pick))

    for m in ("glm-5.3", "glm-5.3-flash", "claude-fable-5"):
        take(short & (df["model"] == m))
    for m in claude_other:
        take(short & (df["model"] == m), 20)
    take(~short & (df["model"] == "glm-5.3"), 20)
    take(~short & (df["model"] == "glm-5.3-flash"), 10)
    take(~short & (df["model"] == "claude-fable-5"), 20)
    take(~short & df["model"].isin(claude_other), 10)
    others = sorted(m for m in df["model"].unique() if not m.startswith(("claude-", "glm-")))
    while len(chosen) < n:
        before = len(chosen)
        for m in others:
            if len(chosen) < n:
                take(short & (df["model"] == m), 1)
        if len(chosen) == before:
            take(np.ones(len(df), bool), n - len(chosen))
    return df.iloc[sorted(chosen[:n])].reset_index(drop=True)


SETUP_CODE = """
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
WORK = Path('/kaggle/temp/glm_ll')
BIN = Path('/kaggle/temp/glm_ll_bin')
OUT = Path('/kaggle/working/ws05')
for d in (WORK, BIN, OUT):
    d.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(sorted(glob.glob('/kaggle/input/**/name-that-llm/train.csv', recursive=True))[0],
                    dtype={'id': str, 'text': str}, keep_default_na=False)
pilot = train.set_index('id').loc[PILOT_IDS].reset_index()
pilot['n_words'] = pilot.text.str.split().str.len()
pilot[['id', 'text']].to_csv(WORK / 'texts.csv', index=False)
pilot[['id', 'model', 'prompt_id', 'n_words']].to_csv(OUT / 'pilot_meta.csv', index=False)
print(len(pilot), 'pilot passages;', int((pilot.n_words < 100).sum()), 'under 100 words')
print(pilot.groupby([pilot.model, pilot.n_words < 100]).size().unstack(fill_value=0).to_string())


def find_segments(spec, pattern):
    out = []
    for ref, files in spec.items():
        for name, size in files:
            hits = sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True))
            assert hits, f'{name} missing: attach {ref}'
            got = os.path.getsize(hits[0])
            if got != size:
                print(f'WARNING {hits[0]}: {got} bytes, listed {size}', flush=True)
            out.append(hits[0])
    out = sorted(out)
    assert all(re.search(pattern, os.path.basename(p)) for p in out), pattern
    return out


IQ3_FLASH = [p for p in find_segments(IQ3_SEGMENTS, r'(flash|glm53)_iq3xxs-seg') if 'flash_' in os.path.basename(p)]
IQ3_GLM53 = [p for p in find_segments(IQ3_SEGMENTS, r'(flash|glm53)_iq3xxs-seg') if 'glm53_' in os.path.basename(p)]
IQ4_GLM53 = find_segments(IQ4_SEGMENTS, r'glm53_iq4xs2-seg')
assert (len(IQ3_FLASH), len(IQ3_GLM53), len(IQ4_GLM53)) == (6, 19, 39)
SEGS = {'flash_iq3': IQ3_FLASH, 'glm53_iq3': IQ3_GLM53, 'glm53_iq4': IQ4_GLM53}
for k, v in SEGS.items():
    print(k, len(v), f'{sum(os.path.getsize(p) for p in v) / 1e9:.0f} GB')

bins = sorted(glob.glob('/kaggle/input/**/ntl-bin/ntl-segrun', recursive=True))
assert bins, 'attach the output of estopadilla/ntl-glm-likelihood-train (ntl-bin/)'
bin_dir = Path(bins[0]).parent
shutil.copyfile(bin_dir / 'ntl-segrun', BIN / 'ntl-segrun')
(BIN / 'ntl-segrun').chmod(0o755)
ENV = dict(os.environ, LD_LIBRARY_PATH=f"{bin_dir / 'lib'}:{os.environ.get('LD_LIBRARY_PATH', '')}")
print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout)
"""

RUN_CODE = """
def run_arm(arm, tag, seg_key, prefix_key, tokens):
    out = OUT / arm
    out.mkdir(exist_ok=True)
    cmd = [sys.executable, str(WORK / 'run_pipeline.py'), '--bin', str(BIN), '--segs', json.dumps(SEGS[seg_key]),
           '--csv', str(WORK / 'texts.csv'), '--out', str(out), '--tag', tag, '--work', str(WORK / 'state'),
           '--seq-batch', '8', '--state-dtype', 'f32', '--max-text-tokens', str(tokens),
           '--prefix', PREFIXES[prefix_key]]
    t = time.time()
    p = subprocess.Popen(cmd, env=ENV, start_new_session=True)
    try:
        code = p.wait(timeout=max(60.0, SESSION_LIMIT_S - (time.time() - T0)))
    except BaseException:
        os.killpg(p.pid, 9)
        p.wait()
        raise
    assert code == 0, f'{arm}/{tag}: run_pipeline failed ({code}), see {out}/{tag}_run.log'
    wall = time.time() - t
    log = (out / f'{tag}_run.log').read_text(errors='replace')
    done = [(float(a), float(b)) for a, b in re.findall(r'done\\. load ([0-9.]+) s, compute ([0-9.]+) s', log)]
    tj = json.loads((out / f'{tag}_timing.json').read_text())
    rec = {'arm': arm, 'tag': tag, 'segments': seg_key, 'prefix': prefix_key, 'tokens': tokens,
           'n_texts': tj['n_done'], 'n_rows': tj['n_rows'], 'n_seg': len(done), 'wall_s': round(wall, 1),
           'load_s': round(sum(a for a, _ in done), 1), 'compute_s': round(sum(b for _, b in done), 1),
           'load_s_median_seg': round(float(np.median([a for a, _ in done])), 1),
           'compute_s_per_passage': round(sum(b for _, b in done) / tj['n_done'], 4)}
    rec['overhead_s'] = round(wall - rec['load_s'] - rec['compute_s'], 1)
    print(json.dumps(rec), flush=True)
    return rec


TIMING = []
for arm, tag, seg_key, prefix_key, tokens in ARMS:
    left = SESSION_LIMIT_S - (time.time() - T0)
    need = 1.3 * max([r['wall_s'] for r in TIMING if r['tag'] == tag] + [3600.0 if tag == 'glm53' else 1800.0])
    if seg_key == 'glm53_iq4':
        need *= 1.6
    if need > left:
        print(f'{arm}/{tag}: skipped, needs about {need / 3600:.1f} h and {left / 3600:.1f} h are left', flush=True)
        continue
    TIMING.append(run_arm(arm, tag, seg_key, prefix_key, tokens))
    (OUT / 'timing_runs.json').write_text(json.dumps(TIMING, indent=1))
"""

FEATURES_CODE = """
# summary features cut at 160 tokens (as V25's run_glm does for PB-115) and PB-115's 61 token features
spec = importlib.util.spec_from_file_location('glm_ll_features', WORK / 'features.py')
glm_features = importlib.util.module_from_spec(spec)
spec.loader.exec_module(glm_features)
sys.path.insert(0, str(WORK))
import token_features

n_chars = pilot.set_index('id').text.str.len()


def summary_160(npz):
    with np.load(npz, allow_pickle=True) as z:
        ids, off, sc = z['ids'].astype(str), z['offsets'], z['scores']
    rows = [glm_features.one(sc[off[i]:off[i + 1]][:MAX_TEXT_TOKENS], int(n_chars[t])) for i, t in enumerate(ids)]
    return pd.DataFrame(rows, index=pd.Index(ids, name='id'))


FEATS = {}
for arm, flash_dir in (('iq3_user', 'iq3_user'), ('iq4_user', 'iq3_user'), ('iq3_max', 'iq3_max')):
    f_npz, g_npz = OUT / flash_dir / 'flash_scores.npz', OUT / arm / 'glm53_scores.npz'
    if not (f_npz.exists() and g_npz.exists()):
        print(f'{arm}: not scored', flush=True)
        continue
    fl, g53 = summary_160(f_npz), summary_160(g_npz)
    x = likelihood_frame(fl, g53, pilot.id)
    if arm != 'iq3_max':
        paired = token_features.extract_paired_score_features(f_npz, g_npz)
        paired.index = paired.index.astype(str)
        x = pd.concat([x, paired.reindex(pilot.id.astype(str))], axis=1)
    x.to_csv(OUT / f'{arm}_member_inputs.csv')
    FEATS[arm] = x
    print(arm, x.shape, 'finite rows', int(np.isfinite(x.to_numpy(dtype=float)).all(1).sum()), flush=True)
"""

ANALYSIS_CODE = """
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

y = pilot.model.to_numpy()
classes = sorted(set(y))
g0 = classes.index('glm-5.3')
non = classes.index('claude-fable-5')
short = pilot.n_words.to_numpy() < 100
fold = np.zeros(len(pilot), int)
for f, (_, va) in enumerate(GroupKFold(5).split(pilot, groups=pilot.prompt_id)):
    fold[va] = f


def oof_d3(x):
    x = np.nan_to_num(np.asarray(x, dtype=float))
    d3 = np.zeros(len(x))
    for f in range(5):
        tr, va = fold != f, fold == f
        head = fit_glm_head(x[tr], y[tr], classes, mode='3way_rbf_svc', C=1.0)
        raw = glm_log_delta(head, x[va], weight=1.0)
        d3[va] = raw[:, g0] - raw[:, non]
    return d3


def auc(score, rows):
    pos, neg = rows & (y == 'glm-5.3'), rows & (y == 'claude-fable-5')
    if pos.sum() < 3 or neg.sum() < 3:
        return float('nan')
    return float(roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[score[pos], score[neg]]))


prompts = pilot.prompt_id.to_numpy()
uniq = np.unique(prompts)
rng = np.random.default_rng(0)
BOOT = [np.isin(prompts, rng.choice(uniq, len(uniq), replace=True)) for _ in range(1000)]
SEP = {'n_lt100_glm53': int((short & (y == 'glm-5.3')).sum()),
       'n_lt100_fable': int((short & (y == 'claude-fable-5')).sum()), 'arms': {}}
D3 = {}
for arm, x in FEATS.items():
    cols54 = [c for c in x.columns if c.split(':')[0] in ('flash', 'glm53', 'd')][:54]
    sets = {'54': x[cols54]}
    if x.shape[1] > 54:
        sets['115'] = x
    for nm, xs in sets.items():
        D3[(arm, nm)] = oof_d3(xs)
    # raw AUC of each column (glm-5.3 = positive class); the distance from 0.5 is the separation
    feat = {c: round(auc(x[c].to_numpy(dtype=float), short), 4)
            for c in ('glm53:lp_mean', 'glm53:lp_q50', 'glm53:fdg', 'd:lp_mean', 'd:fdg') if c in x}
    SEP['arms'][arm] = {'feature_auc_lt100': feat,
                        **{f'd3_auc_{nm}_lt100': round(auc(D3[(arm, nm)], short), 4) for nm in sets},
                        **{f'd3_auc_{nm}_ge100': round(auc(D3[(arm, nm)], ~short), 4) for nm in sets}}
# dual prefix: 115 user-turn columns + the 54 'max'-prefix columns, one head
if 'iq3_user' in FEATS and 'iq3_max' in FEATS:
    xd = pd.concat([FEATS['iq3_user'], FEATS['iq3_max'].add_prefix('mx_')], axis=1)
    D3[('dual', '169')] = oof_d3(xd)
    SEP['arms']['dual_iq3_user_plus_max'] = {'d3_auc_169_lt100': round(auc(D3[('dual', '169')], short), 4)}
ref = D3.get(('iq3_user', '115'))
for key, d3 in D3.items():
    if ref is None or key == ('iq3_user', '115'):
        continue
    diffs = [auc(d3, short & b) - auc(ref, short & b) for b in BOOT]
    diffs = np.array([d for d in diffs if np.isfinite(d)])
    SEP['arms'].setdefault(key[0] if key[0] != 'dual' else 'dual_iq3_user_plus_max', {})[
        f'd3_auc_{key[1]}_lt100_minus_iq3_user_115'] = {
        'delta': round(auc(d3, short) - auc(ref, short), 4),
        'ci95': [round(float(np.quantile(diffs, q)), 4) for q in (0.025, 0.975)]}
(OUT / 'pilot_separation.json').write_text(json.dumps(SEP, indent=1))
print(json.dumps(SEP, indent=1))
"""

FORECAST_CODE = """
# cost per config from this session's runs, scaled to V25's production model (5.94 s a passage,
# 1,330 s fixed, x1.25 safety, 30% of 4,000 test passages = a 2.9 h reserve)
by = {(r['arm'], r['tag']): r for r in TIMING}
CONFIGS = {'v25_iq3_user': [('iq3_user', 'flash'), ('iq3_user', 'glm53')],
           'iq4_user': [('iq3_user', 'flash'), ('iq4_user', 'glm53')],
           'dual_prefix_same_pass': [('iq3_user', 'flash'), ('iq3_user', 'glm53'), ('iq3_max', 'flash'), ('iq3_max', 'glm53')]}
PER, FIXED, SAFETY, N_TEST = 4.75 * 1.25, 1330.0, 1.25, 4000
RESERVE = SAFETY * (FIXED + PER * round(0.30 * N_TEST))
summary = {'runs': TIMING, 'reserve_s': RESERVE, 'configs': {}}
base = None
for name, parts in CONFIGS.items():
    if not all(p in by for p in parts):
        continue
    compute = sum(by[p]['compute_s'] for p in parts)
    # the second prefix would ride in the same pass: its load and launches are not paid again
    fixed = sum(by[p]['load_s'] + by[p]['overhead_s'] for p in parts if p[0] != 'iq3_max')
    rec = {'compute_s_per_passage': round(compute / len(pilot), 3), 'fixed_s': round(fixed, 1)}
    if name == 'v25_iq3_user':
        base = rec
    if base is not None:
        mult = rec['compute_s_per_passage'] / base['compute_s_per_passage']
        dfix = rec['fixed_s'] - base['fixed_s']
        n = (RESERVE / SAFETY - (FIXED + dfix)) / (PER * mult)
        rec.update({'compute_multiplier_vs_v25': round(mult, 3), 'extra_fixed_s': round(dfix, 1),
                    'test_s_per_passage': round(PER * mult, 2),
                    'cover_in_v25_reserve': round(max(0.0, n) / N_TEST, 4),
                    'reserve_h_at_cover_0.30': round(SAFETY * (FIXED + dfix + PER * mult * 1200) / 3600, 2)})
    summary['configs'][name] = rec
(OUT / 'timing_summary.json').write_text(json.dumps(summary, indent=1))
print(json.dumps(summary['configs'], indent=1))
print(f'total {time.time() - T0:.0f} s')
"""


def build(ids: list[str]) -> nbf.NotebookNode:
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md(
            "# Name That LLM V27 ws05: GLM-5.3 IQ4_XS and dual-prefix pilot on 2x T4\n\n"
            f"Scores {len(ids)} `train.csv` passages (enriched in <100-word glm-5.3, glm-5.3-flash "
            "and claude-fable-5) under three arms: V25's IQ3_XXS user-turn setup, GLM-5.3 in "
            "UD-IQ4_XS, and the second ('max') prefix. Reports the separation of short Fable and "
            "GLM-5.3 passages and the seconds per passage of each. GPU T4 x2, no internet.\n\n"
            "Credits: the scoring pipeline (`ntl-segrun`, `run_pipeline.py`, `features.py`, "
            "`segio.py`) is José Padilla's (estopadilla), copied unchanged; `token_features.py` is "
            "lumibee's, unchanged. IQ3_XXS segments: jamesliebel's and tbn12321's mirrors of "
            "jinghengwu's quantization; UD-IQ4_XS segments: tbn12321's mirror of ymgpalaqs's "
            "ntl-segrun slicing of unsloth's GLM-5.3 UD-IQ4_XS. Weights are Z.ai's."
        ),
        code(
            f"PILOT_IDS = {json.dumps(ids)}\n"
            f"IQ3_SEGMENTS = {json.dumps(SEGMENTS)}\n"
            f"IQ4_SEGMENTS = {json.dumps(IQ4_SEGMENTS)}\n"
            f"PREFIXES = {json.dumps({'user': PREFIX_USER_TURN, 'max': PREFIX})}\n"
            f"ARMS = {json.dumps(ARMS)}\n"
            f"MAX_TEXT_TOKENS = {MAX_TEXT_TOKENS}\n"
            "SESSION_LIMIT_S = 11.3 * 3600  # Kaggle GPU sessions end at 12 h\n" + SETUP_CODE
        ),
    ]
    for name in ("segio", "features", "run_pipeline", "token_features"):
        cells.append(code(f"%%writefile /kaggle/temp/glm_ll/{name}.py\n" + pipeline_source(name)))
    cells.append(code("# glm_member.py, unchanged\n" + inspect.getsource(glm_member)))
    cells += [code(RUN_CODE.strip() + "\n"), code(FEATURES_CODE.strip() + "\n")]
    cells += [code(ANALYSIS_CODE.strip() + "\n"), code(FORECAST_CODE.strip() + "\n")]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return nb


@app.command()
def main(
    push_dir: Path = PUSH_DIR_OPT,
    user: str = typer.Option("muhammadkemalhanan", help="Kaggle user name."),
    seed: int = typer.Option(0, help="Row-selection seed."),
):
    train = pd.read_csv(
        RAW_DATA_DIR / "train.csv", dtype={"id": str, "text": str}, keep_default_na=False
    )
    rows = select_rows(train, 400, seed)
    short = rows["n_words"] < SHORT
    typer.echo(rows.groupby(["model", short]).size().unstack(fill_value=0).to_string())
    nb = build(rows["id"].astype(str).tolist())
    push_dir = push_dir or PUSH_DIR
    push_dir.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, push_dir / NOTEBOOK_NAME)
    meta = {
        "id": f"{user}/{SLUG}",
        "title": SLUG.replace("-", " "),
        "code_file": NOTEBOOK_NAME,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": [*SEGMENT_DATASETS, *IQ4_SEGMENTS],
        "kernel_sources": [BINARY_NOTEBOOK],
        "competition_sources": ["name-that-llm"],
        "model_sources": [],
        "docker_image": DOCKER_IMAGE,
        "machine_shape": "NvidiaTeslaT4",
    }
    (push_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    typer.echo(f"wrote {push_dir / NOTEBOOK_NAME} and kernel-metadata.json ({len(rows)} passages)")


if __name__ == "__main__":
    app()
