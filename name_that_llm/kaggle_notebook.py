"""Build the self-contained Kaggle submission notebook from this package's code.

Kaggle code competitions run a notebook offline, so the notebook cannot import this package. Instead,
this script copies the feature code (``features.py``) and the balancing functions
(``postprocess.py``) into the notebook verbatim, so the notebook and the local pipeline stay in sync.
Rebuild it after changing either file.

    uv run python -m name_that_llm.kaggle_notebook

The notebook retrains the pool model inside Kaggle (~15 min on CPU) from two inputs:
  * the competition data (/kaggle/input/competitions/name-that-llm/)
  * the public Open Pool dataset (crtproduction/name-that-llm-open-pool), attached as an input
Run outside Kaggle, it reads the same files from this project's data/ folders instead.

``--glm-cover`` adds the GLM-5.3 likelihood member (``glm_member.py``, measured by
``modeling/glm_blend.py``): after the blend, the notebook scores the test passages the blend most
suspects of being GLM under the real GLM-5.3 and GLM-5.3-Flash, as many as the cover and the time
left allow. It writes the blend without the member first, so a failed or late GLM stage in the
hidden-test rerun still leaves a submission. ``--glm-prefix`` picks the prompt prefix the GLM models
read before each passage; the train features must have been computed with the same one.
In interactive runs, the notebook also
rescores a few train passages with each fold's LoRA and ModernBERT model and compares them with the
stored out-of-fold logits (``--replay-rows``, 0 to skip); ``--svm-check`` refits the SVM without
fold 0 (reference: ``name_that_llm.modeling.replay_reference``). A missing ``oof_logits.parquet`` or
a clear mismatch stops the run. The hidden-test rerun skips all of it. ``--push-dir`` holds a pulled copy of the Kaggle
notebook (``kaggle kernels pull <id> -p <dir> -m``); the build replaces its notebook and adds the
GLM inputs to its ``kernel-metadata.json``.

``--late-lora`` scores a LoRA member after CHEN Han's experts and before the GLM stage, adapter by
adapter while the GLM reserve allows, and moves a share of an earlier member's weight to it; with
no time or an error in the rerun the blend keeps its earlier weights. ``--drop-after-ruling`` keeps the post-ruling proxy texts (SPECS.md 2.3) out of the SVM's Open
Pool sample. ``--lora-soup`` folds a member's adapters into the trunk before scoring once
(``lora.merge_souped_checkpoints``), and ``--lora-pipeline`` enables 2-GPU ping-pong pipelining
(``lora.predict_logits_pipelined``) on split trunks. V22 is V18 with half of the 14B's weight
moved to Gemma 4 12B (plan sections 39 to 42):

    uv run python -m name_that_llm.kaggle_notebook \\
      --path notebooks/kaggle_submission_v22_cal_14b_gemma4late_mbert18_q8_wemm4_tfidfgroup_pb115hybrid.ipynb \\
      --lora lora_out_14b_full=0.3275 --lora-temp lora_out_14b_full=1.6615 \\
      --late-lora lora_out_gemma4_12b_step4=0.16375:lora_out_14b_full \\
      --lora-temp lora_out_gemma4_12b_step4=1.7678 --drop-after-ruling \\
      --t-svm 3.5298 --w-svm 0.1176 --modernbert-w 0.14 --modernbert-temp 1.0797 \\
      --groups --no-group-embed --centre-f 0.0 --no-assign \\
      --native-w 0.4203 --native-temp 1.0259 --wemm-w 0.2254 --wemm-temp 1.0411 \\
      --glm-cover 0.3 --glm-weight 1.25 --glm-c 1.0 --glm-c18 0.02 --glm-mode hybrid_rbf_svc \\
      --glm-w18 0.35 --glm-prefix user-turn --glm-features pb115 --balance 0.0 --svm-check \\
      --push-dir data/interim/kaggle_push_v22_gemma4

V27 branches from V25 (0.712 public), not V26 (0.704). ``--preset v27`` fills every option not
given on the command line with V25's exact values, A3b and A3a off; with no other V27 option the
notebook equals V25's cell for cell (``modeling/v27_ws12_verify.py``). The V27 options, each a
no-op when off (all of them off by default):

  * ``--atlas8b-w W --atlas8b-alpha A --atlas8b-mode replace|average|second [--atlas8b-mix M]``:
    5-fold ATLAS-8B (Qwen3-8B-Base GenCE, split over both T4s); ``replace`` drops ATLAS-4B,
    ``average`` gives ATLAS-4B ``1 - M`` of its delta and ATLAS-8B ``M * W``.
  * ``--llama3b-w W [--llama3b-alpha 24.4592]``: Llama-3.2-3B SimPO ATLAS as a second reranker.
    Both rerankers take ``-cover``/``-topk`` (0: ATLAS-4B's), ``-variant``, ``-folds``,
    ``-max-min`` (stage budget; each also stops at the GLM reserve) and ``-sec-per-pass``.
  * ``--blend-params FILE``: option values from a JSON (schema ``ntl-v27-blend-params/1``, see
    ``load_blend_params``; ws06 writes ``reports/v27_ws06_params.json``).
  * ``--glm-cover`` (V25: 0.3), ``--glm-segments FILE`` (alternative GGUF quantization),
    ``--glm-fixed-s``, ``--glm-per-passage-s`` (time-guard costs), ``--glm-check-tol``.
  * ``--lora-ens6 MEMBER [--lora-ens6-max-h 2.0]``: the exact mean of a member's 6 adapters
    instead of the soup (14B and/or Gemma-4).

    uv run python -m name_that_llm.kaggle_notebook --preset v27 \\
      --path notebooks/kaggle_submission_v27_<members_and_steps>.ipynb \\
      --blend-params reports/v27_ws06_params.json --llama3b-w 0.0378 \\
      --push-dir data/interim/kaggle_push_v27
"""

import inspect
import json
from pathlib import Path

import nbformat as nbf
import typer

from name_that_llm import (
    atlas,
    docsvc_member,
    features,
    glm_member,
    lora,
    modernbert,
    native_member,
    native_q8,
    native_wemm4,
    qwen_groups,
)
from name_that_llm.config import PROJ_ROOT, REPORTS_DIR
from name_that_llm.kaggle_glm_features import (
    BINARY_NOTEBOOK,
    MAX_TEXT_TOKENS,
    PREFIX,
    PREFIX_USER_TURN,
    SEGMENT_DATASETS,
    SEGMENTS,
    pipeline_source,
)
from name_that_llm.modeling import postprocess

app = typer.Typer()

NOTEBOOK_PATH = PROJ_ROOT / "notebooks" / "kaggle_submission.ipynb"


def module_body(module) -> str:
    """A module's source without its leading docstring."""
    src = inspect.getsource(module)
    if src.lstrip().startswith('"""'):
        end = src.index('"""', src.index('"""') + 3) + 3
        src = src[end:]
    return src.strip() + "\n"


# Open Pool draw shared by both notebooks: same as name_that_llm/dataset.py
POOL_READ_CODE = "pool = pd.read_parquet(POOL, columns=['text', 'model', 'match_weight'])\n\n"
POOL_DRAW_CODE = (
    "# same draw as name_that_llm/dataset.py: weighted sampling without replacement\n"
    "# (Efraimidis-Spirakis) by match_weight, the same number of passages per label\n"
    "parts = []\n"
    "for label, d in pool.groupby('model'):\n"
    "    rng = np.random.default_rng([POOL_SEED, len(parts)])\n"
    "    keys = rng.random(len(d)) ** (1.0 / d.match_weight.clip(lower=1e-6).to_numpy())\n"
    "    parts.append(d.iloc[np.argsort(-keys)[:min(N_PER_LABEL, len(d))]])\n"
    "pool_sample = pd.concat(parts, ignore_index=True)\n"
    "del pool\n"
)
POOL_READ_CLEAN_CODE = (
    "import hashlib\n"
    "_POOL_OPT_COLS = ['id', 'max_cos_train', 'flag_kb_proxy_after_ruling', "
    "'flag_near_train_prompt', 'flag_train_prompt_regen']\n"
    "_schema = set(pq.ParquetFile(POOL).schema_arrow.names)\n"
    "_want = ['text', 'model', 'match_weight'] + [c for c in _POOL_OPT_COLS if c in _schema]\n"
    "pool = pd.read_parquet(POOL, columns=_want)\n"
    "_n_raw = len(pool)\n"
    "_keep = np.ones(_n_raw, dtype=bool)\n"
    "if 'flag_kb_proxy_after_ruling' in pool:\n"
    "    _after = set(pool.text[pool['flag_kb_proxy_after_ruling'].fillna(False).astype(bool).to_numpy()])\n"
    "    _keep &= ~pool.text.isin(_after).to_numpy()\n"
    "    del _after\n"
    "for _fc in ('flag_near_train_prompt', 'flag_train_prompt_regen'):\n"
    "    if _fc in pool:\n"
    "        _keep &= ~pool[_fc].fillna(False).astype(bool).to_numpy()\n"
    "if 'max_cos_train' in pool:\n"
    "    _keep &= pool['max_cos_train'].fillna(0.0).to_numpy(np.float64) > 0.0\n"
    "print(f'Open Pool (--pool-clean): keeping {int(_keep.sum())} of {_n_raw} rows '\n"
    "      f'({int(_n_raw - _keep.sum())} dropped)')\n"
    "_keep_cols = ['text', 'model', 'match_weight'] + (['id'] if 'id' in pool else [])\n"
    "pool = pool.loc[_keep, _keep_cols]\n"
    "del _keep\n\n"
)
POOL_HASH_DRAW_CODE = (
    "# Hash-keyed Efraimidis-Spirakis by match_weight: invariant to unrelated adds/drops\n"
    "parts = []\n"
    "for label, d in pool.groupby('model', sort=True):\n"
    "    _keys = (d['id'].astype(str) if 'id' in d else d['text'].fillna('').astype(str)).to_numpy()\n"
    "    _mw = d.match_weight.clip(lower=1e-6).to_numpy(np.float64)\n"
    "    _u = np.fromiter((\n"
    "        (int.from_bytes(hashlib.blake2b(f'{POOL_SEED}:{label}:{_k}'.encode('utf-8', 'surrogatepass'), "
    "digest_size=8).digest(), 'little') + 0.5) / 18446744073709551616.0\n"
    "        for _k in _keys), dtype=np.float64, count=len(_keys))\n"
    "    parts.append(d.iloc[np.argsort(-(_u ** (1.0 / _mw)), kind='stable')[:min(N_PER_LABEL, len(d))]])\n"
    "pool_sample = pd.concat(parts, ignore_index=True)\n"
    "del pool\n"
)
POOL_SAMPLE_CODE = POOL_READ_CODE + POOL_DRAW_CODE
# The submission's SVM draws without any text that a row made through Kaggle's Benchmarks proxy
# after staff's ruling of 28 and 29 October holds, as every pool since step 3 does (SPECS.md 2.3).
# Measured on the 348,023-row Open Pool of 9 December: 22,941 flagged rows, and 2,156 of the
# SVM's 36,000 passages without the filter. Pools without the flag column (the local v12) keep
# every row.
POOL_READ_AFTER_RULING_CODE = (
    "FLAG = 'flag_kb_proxy_after_ruling'\n"
    "has_flag = FLAG in pq.ParquetFile(POOL).schema_arrow.names\n"
    "pool = pd.read_parquet(POOL, columns=['text', 'model', 'match_weight'] + ([FLAG] if has_flag else []))\n"
    "if has_flag:\n"
    "    # every row holding a text made through the proxy after staff's ruling goes (SPECS.md 2.3)\n"
    "    after_ruling = set(pool.text[pool[FLAG].fillna(False).astype(bool).to_numpy()])\n"
    "    keep = ~pool.text.isin(after_ruling).to_numpy()\n"
    "    print(f'Open Pool: {(~keep).sum()} of {len(pool)} rows hold one of {len(after_ruling)} '\n"
    "          'texts made through the proxy after the ruling, dropped')\n"
    "    pool = pool.loc[keep, ['text', 'model', 'match_weight']]\n"
    "    del after_ruling, keep\n\n"
)


LORA_SETUP_CODE = (
    "\n# LoRA members: each training notebook's output folder (lora_out*) + its base model.\n"
    "# Checkpoints saved before meta.json recorded the base model are Qwen3-4B-Base.\n"
    "DEFAULT_BASE = {'model_type': 'qwen3', 'hidden_size': 2560, 'num_hidden_layers': 36}\n\n\n"
    "def find_base(spec):\n"
    "    for cfg in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):\n"
    "        # Qwen3-Embedding-8B (the native expert's trunk) has the same shape as Qwen3-8B-Base\n"
    "        if 'embedding' in cfg.lower():\n"
    "            continue\n"
    "        try:\n"
    "            c = json.load(open(cfg))\n"
    "        except Exception:\n"
    "            continue\n"
    "        if all(c.get(k) == v for k, v in spec.items()):\n"
    "            return os.path.dirname(cfg)\n"
    "    raise FileNotFoundError(f'attach the base model {spec}')\n\n\n"
    "if ON_KAGGLE:\n"
    "    # a member uploaded as a dataset sits in a folder named after the dataset, with dashes\n"
    "    found = {os.path.basename(os.path.dirname(p)).replace('-', '_'): os.path.dirname(p)\n"
    "             for p in glob.glob('/kaggle/input/**/lora_classifier.safetensors', "
    "recursive=True)}\n"
    "else:  # NTL_LORA_DIRS='name=path,...'; one base model (NTL_LORA_BASE) for all of them\n"
    "    found = dict(kv.split('=', 1) for kv in os.environ.get(\n"
    "        'NTL_LORA_DIRS', 'lora_out=../data/interim/lora4b').split(','))\n"
    "missing = sorted(set(LORA_WEIGHTS) - set(found))\n"
    "assert not missing, f'Attach the LoRA training notebook outputs {missing}; found {found}'\n"
    "LORA_DIRS = {name: found[name] for name in LORA_WEIGHTS}\n"
    "# a 5-fold member keeps its fold adapters in fold0..fold4 next to its full fit; average them\n"
    "LORA_ADAPTERS = {name: [d] + sorted(glob.glob(os.path.join(d, 'fold[0-9]')))\n"
    "                 for name, d in LORA_DIRS.items()}\n"
    "for name, d in LORA_DIRS.items():\n"
    "    print(f'LoRA member {name} (weight {LORA_WEIGHTS[name]}): {d}, '\n"
    "          f'{len(LORA_ADAPTERS[name])} adapter(s)')\n"
)

# Replay check of the LoRA and ModernBERT members (interactive runs only, skipped in the hidden-test
# rerun): for each fold, score a few train.csv passages that fold held out with that fold's model
# and compare with the out-of-fold logits its training run saved (oof_logits.parquet). It shows
# whether test-time inference (fp16, two T4s) matches the numbers the blend was tuned on.
# Limits: adding random error to the stored logits (2026-12-02) gave, at a mean gap of 0.05, 98% same
# top label and a probability difference of 0.011-0.013; at 0.25, 92% and 0.055-0.063; at 0.5, 85%,
# 0.11-0.13 and 0.016-0.018 lower accuracy. Outside the first limits prints MISMATCH, outside the
# *_FAIL limits stops the run.
REPLAY_CODE = """
REPLAY = not os.environ.get('KAGGLE_IS_COMPETITION_RERUN')
REPLAY_PER_FOLD = __PER_FOLD__
REPLAY_TOP_MIN, REPLAY_GAP_MAX, REPLAY_PROB_MAX = 0.95, 0.10, 0.02
REPLAY_TOP_FAIL, REPLAY_PROB_FAIL = 0.90, 0.08
REPLAY_REPORT = {}


def replay_save(name, r):
    REPLAY_REPORT[name] = r
    print(f"REPLAY {r['status']} {name}: {r}", flush=True)
    if ON_KAGGLE:
        with open('/kaggle/working/replay_report.json', 'w') as f:
            json.dump(REPLAY_REPORT, f, indent=1)


def replay_probes(oof_path):
    # {fold: (texts, stored logits in CLASSES order, labels)}, evenly spaced by passage length
    if not REPLAY or REPLAY_PER_FOLD <= 0:
        return {}
    assert os.path.exists(oof_path), (
        f'REPLAY: no {oof_path}; attach an output that has it, or build with --replay-rows 0')
    oof = pd.read_parquet(oof_path)
    by_id = train.set_index(train.id.astype(str))
    ids = oof.id.astype(str)
    oof['text'] = by_id.text.reindex(ids).to_numpy()
    assert oof.text.notna().all(), 'out-of-fold ids missing from train.csv'
    assert (by_id.model.reindex(ids).to_numpy() == oof.model.to_numpy()).all()
    probes = {}
    for k, d in oof.groupby('fold'):
        d = d.iloc[np.argsort(d.text.str.len().to_numpy(), kind='stable')]
        d = d.iloc[np.unique(np.linspace(0, len(d) - 1, REPLAY_PER_FOLD).round().astype(int))]
        probes[int(k)] = (d.text.tolist(), d[list(CLASSES)].to_numpy(np.float64), d.model.to_numpy())
    return probes


def replay_finish(name, pairs, probes):
    # pairs: [(fold, recomputed logits, stored logits, labels)]
    if not REPLAY or REPLAY_PER_FOLD <= 0:
        return
    if not probes:
        replay_save(name, {'status': 'SKIPPED', 'why': 'no fold models, only a full fit'})
        return
    assert {p[0] for p in pairs} == set(probes), (
        f'{name}: checked folds {sorted(p[0] for p in pairs)}, stored folds {sorted(probes)}')
    assert all(np.isfinite(p[1]).all() for p in pairs), f'{name}: non-finite replay logits'

    def probs(z):
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    got = np.concatenate([p[1] for p in pairs]).astype(np.float64)
    want = np.concatenate([p[2] for p in pairs])
    lab = np.concatenate([p[3] for p in pairs])
    # an offset shared by a row's 18 logits changes no prediction: compare row-centred logits
    gap = np.abs((got - got.mean(1, keepdims=True)) - (want - want.mean(1, keepdims=True)))
    same = float((got.argmax(1) == want.argmax(1)).mean())
    names = np.asarray(CLASSES)
    gap_mean = float(gap.mean())
    prob = float(np.abs(probs(got) - probs(want)).sum(1).mean() / 2)
    ok = same >= REPLAY_TOP_MIN and gap_mean <= REPLAY_GAP_MAX and prob <= REPLAY_PROB_MAX
    stop = same < REPLAY_TOP_FAIL or prob > REPLAY_PROB_FAIL
    r = {'status': 'OK' if ok else 'FAILED' if stop else 'MISMATCH', 'rows': int(len(want)),
         'same_top': round(same, 4), 'mean_gap': round(gap_mean, 4),
         'max_gap': round(float(gap.max()), 4), 'mean_prob_diff': round(prob, 4),
         'acc_replay': round(float((names[got.argmax(1)] == lab).mean()), 4),
         'acc_stored': round(float((names[want.argmax(1)] == lab).mean()), 4),
         'same_top_by_fold': {int(k): round(float((g.argmax(1) == t.argmax(1)).mean()), 4)
                              for k, g, t, _ in pairs}}
    replay_save(name, r)
    assert not stop, f'{name}: test-time logits do not match the stored ones: {r}'
"""

# Optional (--svm-check, interactive runs only): there are no saved fold SVMs, so refit the SVM
# without fold 0. Kaggle serves the newest Open Pool (v18 on 2026-12-02; the local copy is v12), so
# the first refit uses train.csv alone (13 s locally) and works with any pool. The second one (about
# 14 min) adds the pool sample and runs only when that sample is the local one; its reference is
# reports/tier1_style_svm.json, fold_ba[0].
SVM_FOLD0_BA = 0.45741
SVM_REFERENCE = REPORTS_DIR / "replay_svm_fold0.json"
SVM_CHECK_CODE = """
if REPLAY:
    import hashlib

    from sklearn.model_selection import GroupKFold

    def sha_of(values):
        return hashlib.sha256(chr(10).join(map(str, values)).encode('utf-8', 'surrogatepass')).hexdigest()

    assert sha_of(train.id) == SVM_REF['train_ids_sha256'], 'train.csv differs from the local one'
    _tr, _va = next(GroupKFold(n_splits=5).split(train.text, train.model, train.prompt_id))
    _yv = train.model.to_numpy()[_va]

    def svm_fold0(x, y_, w_):
        m = Pipeline([('features', build_features(STYLE_WEIGHT)),
                      ('clf', LinearSVC(C=C, class_weight='balanced', max_iter=5000))])
        p = m.fit(x, y_, clf__sample_weight=w_).predict(train.text.iloc[_va])
        return p, float(np.mean([np.mean(p[_yv == c] == c) for c in np.unique(_yv)]))

    t0 = time.time()
    _p, _ba = svm_fold0(train.text.iloc[_tr], train.model.to_numpy()[_tr], np.ones(len(_tr)))
    _want = np.asarray(SVM_REF['labels'])[SVM_REF['train_only_pred']]
    _same = float((_p == _want).mean())
    _stop = _same < REPLAY_TOP_FAIL
    _ok = _same >= REPLAY_TOP_MIN and abs(_ba - SVM_REF['train_only_ba']) <= 0.01
    replay_save('svm fold 0, train.csv only', {
        'status': 'FAILED' if _stop else 'OK' if _ok else 'MISMATCH', 'same_top': round(_same, 4),
        'ba': round(_ba, 4), 'ba_local': SVM_REF['train_only_ba'], 'seconds': round(time.time() - t0)})
    assert not _stop, 'the SVM without the pool does not match the local one'

    t0 = time.time()
    _p, _ba = svm_fold0(
        pd.concat([train.text.iloc[_tr], pool_sample.text], ignore_index=True),
        np.concatenate([train.model.to_numpy()[_tr], pool_sample.model.to_numpy()]),
        np.concatenate([np.ones(len(_tr)), np.full(len(pool_sample), POOL_WEIGHT)]))
    _is_local = sha_of(pool_sample.model + chr(9) + pool_sample.text) == SVM_REF['pool_sample_sha256']
    _cnt = pd.Series(_p).value_counts(normalize=True)
    _recalls = [float(np.mean(_p[_yv == c] == c)) for c in np.unique(_yv)]
    _min_rec = float(min(_recalls))
    _max_share = float(_cnt.max())
    if _is_local:
        _status = 'OK' if abs(_ba - SVM_FOLD0_BA) <= 0.01 else 'MISMATCH'
    else:
        _status = 'OK' if _ba >= 0.44 else 'FAILED'
    replay_save('svm fold 0, with the pool', {
        'status': _status, 'ba': round(_ba, 4),
        'ba_local': SVM_FOLD0_BA, 'is_local_pool': bool(_is_local),
        'pool_rows_here': POOL_ROWS, 'min_class_recall': round(_min_rec, 4),
        'max_pred_share': round(_max_share, 4), 'seconds': round(time.time() - t0)})
    assert _status != 'FAILED', f'SVM fold 0 with pool collapsed: ba={_ba:.4f}'
"""

# ---------------------------------------------------------------- GLM-5.3 likelihood member

# train.csv's likelihood features for each prompt prefix: (prefix, kind of input, slug under the
# notebook owner's account)
#  * max: our notebook's output (kaggle_glm_features.py, full mode)
#  * user-turn: José Padilla's estopadilla/ntl-glm-prefix-ab outputs (versions 1 and 2, 800 + 1,899
#    passages), in one private dataset
GLM_FEATURE_SETS = {
    "max": (PREFIX, "kernel_sources", "ntl-glm-likelihood-train-features"),
    "user-turn": (PREFIX_USER_TURN, "dataset_sources", "ntl-glm-userturn-train-features"),
}
# cost of scoring on 2x T4, both models: fitted on the train runs of 40 passages (1,512 s) and of
# 2,699 passages (14,144 s); the fixed part is mostly loading the 25 segments
GLM_FIXED_S, GLM_PER_PASSAGE_S = 1330, 4.75
# lumibee's PB-115 train features (user-turn prefix): the 54 summary features of both models, cut at
# 160 tokens, and 61 token-aligned ones on whole passages (spec.json lists them), for all 2,699
# train.csv passages. Measured on his files: below the cut the token features equal the summary ones
# exactly; above it (38% of passages) they differ (median 0.06-0.09 in the half-passage log-prob gaps).
PB115_DATASET = "lumibee/ntl-prefixb-full-115"

GLM_SETUP_CODE = """
import importlib.util
import shutil
import signal
import subprocess
import sys
from pathlib import Path

GLM_COVER, GLM_WEIGHT, GLM_C, GLM_C18 = {cover}, {weight}, {C}, {C18}
GLM_MODE, GLM_W18, GLM_LLR_CAP = {mode!r}, {w18}, {llr_cap!r}
GLM_PREFIX = {prefix!r}
GLM_MAX_TEXT_TOKENS = {max_tokens}
GLM_SEGMENTS = {segments}
GLM_TRAIN_FEATURES = {train_features!r}
GLM_FEATURES = {features!r}  # 'stored': 54 features; 'pb115': lumibee's 54 + 61 token-aligned
# PB-115's 61 token features were computed on whole passages; 100% of train.csv is <=274 words
# (<=384 tokens), so 512 covers whole passages without wasting KV cache on extreme outliers
GLM_SCORE_TOKENS = 512 if GLM_FEATURES == 'pb115' else GLM_MAX_TEXT_TOKENS
GLM_FIXED_S, GLM_PER_PASSAGE_S, GLM_SAFETY = {fixed}, {per_passage}, 1.25
if GLM_SCORE_TOKENS > GLM_MAX_TEXT_TOKENS:
    GLM_PER_PASSAGE_S *= 1.25  # about 22% more tokens a passage (121 mean at the cut, 148 whole)
DEADLINE_S = 8.5 * 3600  # after T_START: Kaggle stops a submission at 9 h
GLM_CHECK_ROWS = 8  # interactive runs: train passages scored again, against their stored features
RERUN = bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN'))
GLM_WORK = Path('/kaggle/temp/glm_ll')  # pipeline code, passage list, state between segments
GLM_BIN = Path('/kaggle/temp/glm_ll_bin')
GLM_OUT = Path('/kaggle/working/glm_ll')  # features and run logs of the passages scored
for d in (GLM_WORK, GLM_BIN, GLM_OUT):
    d.mkdir(parents=True, exist_ok=True)
"""

GLM_STAGE_CODE = """
def glm_inputs():
    # segments (exact sizes), the ntl-segrun binary, and train.csv's stored features
    flash, glm53 = [], []
    for ref, files in GLM_SEGMENTS.items():
        for name, size in files:
            hits = sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True))
            assert hits, f'{name} missing: attach {ref}'
            assert os.path.getsize(hits[0]) == size, f'{hits[0]}: not {size} bytes'
            (flash if name.startswith('flash_') else glm53).append(hits[0])
    bins = sorted(glob.glob('/kaggle/input/**/ntl-bin/ntl-segrun', recursive=True))
    assert bins, 'attach the output of estopadilla/ntl-glm-likelihood-train (ntl-bin/)'
    stored = {}
    for tag in GLM_TAGS:
        hits = sorted(glob.glob(f'/kaggle/input/**/{GLM_TRAIN_FEATURES}/**/{tag}_features.csv',
                                recursive=True))
        assert hits, f'attach the output of {GLM_TRAIN_FEATURES} ({tag}_features.csv)'
        stored[tag] = pd.read_csv(hits[0], dtype={'id': str}).set_index('id')
    return sorted(flash), sorted(glm53), Path(bins[0]).parent, stored


def pb115_inputs():
    # lumibee's train features: both models' summaries and the token-aligned ones, with their spec
    hits = [h for h in sorted(glob.glob('/kaggle/input/**/paired_token_features.parquet', recursive=True))
            if os.path.exists(os.path.join(os.path.dirname(h), 'spec.json'))]
    assert hits, 'attach lumibee/ntl-prefixb-full-115'
    d = Path(hits[0]).parent
    spec = json.load(open(d / 'spec.json'))
    assert spec['format'] == 'ntl-prefixb-115-v1', spec['format']
    feats = {tag: pd.read_csv(d / f'{tag}_features.csv', dtype={'id': str}).set_index('id') for tag in GLM_TAGS}
    paired = pd.read_parquet(d / 'paired_token_features.parquet')
    if 'id' in paired.columns:
        paired = paired.set_index('id')
    paired.index = paired.index.astype(str)
    return feats, paired, list(spec['features_61'])


def member_inputs(feats, paired, cols, ids):
    # the member's inputs in ids order: 54 likelihood features, then (PB-115) the 61 token-aligned ones
    x = likelihood_frame(feats['flash'], feats['glm53'], ids)
    if GLM_FEATURES == 'pb115':
        x = pd.concat([x, paired.reindex([str(i) for i in ids])[cols]], axis=1)
    return x


def run_glm(csv, flash_segs, glm53_segs, bin_dir):
    # both models over the passages in csv; each run stops at the deadline
    shutil.copyfile(bin_dir / 'ntl-segrun', GLM_BIN / 'ntl-segrun')
    (GLM_BIN / 'ntl-segrun').chmod(0o755)
    # the binary was built against CUDA 13; its runtime ships next to it
    env = dict(os.environ, LD_LIBRARY_PATH=f"{bin_dir / 'lib'}:{os.environ.get('LD_LIBRARY_PATH', '')}")
    for tag, segs in (('flash', flash_segs), ('glm53', glm53_segs)):
        cmd = [sys.executable, str(GLM_WORK / 'run_pipeline.py'), '--bin', str(GLM_BIN),
               '--segs', json.dumps(segs), '--csv', str(csv), '--out', str(GLM_OUT), '--tag', tag,
               '--work', str(GLM_WORK / 'state'), '--seq-batch', '8', '--state-dtype', 'f32',
               '--max-text-tokens', str(GLM_SCORE_TOKENS), '--prefix', GLM_PREFIX]
        t = time.time()
        # its own process group, so a timeout also stops ntl-segrun under it
        p = subprocess.Popen(cmd, env=env, start_new_session=True)
        try:
            code = p.wait(timeout=max(60.0, DEADLINE_S - (time.time() - T_START)))
        except BaseException:
            os.killpg(p.pid, 9)
            p.wait()
            raise
        assert code == 0, f'{tag}: run_pipeline failed ({code}), see {GLM_OUT}/{tag}_run.log'
        print(f'{tag}: {time.time() - t:.0f} s', flush=True)
    if GLM_SCORE_TOKENS == GLM_MAX_TEXT_TOKENS:
        return {tag: pd.read_csv(GLM_OUT / f'{tag}_features.csv', dtype={'id': str}).set_index('id')
                for tag in GLM_TAGS}
    # scored at full length (PB-115's token features); the summary features are cut at
    # GLM_MAX_TEXT_TOKENS like the train ones, with the pipeline's own function (n_chars: the whole text)
    spec = importlib.util.spec_from_file_location('glm_ll_features', GLM_WORK / 'features.py')
    glm_features = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(glm_features)
    text_of = pd.read_csv(csv, dtype={'id': str, 'text': str}, keep_default_na=False).set_index('id').text
    out = {}
    for tag in GLM_TAGS:
        with np.load(GLM_OUT / f'{tag}_scores.npz', allow_pickle=True) as z:
            ids, off, sc = z['ids'].astype(str), z['offsets'], z['scores']
        rows = []
        for i, t in enumerate(ids):
            sl = sc[off[i]:off[i + 1]][:GLM_MAX_TEXT_TOKENS]
            if len(sl) == 0 or not np.isfinite(sl).all():
                rows.append({})
            else:
                rows.append(glm_features.one(sl, len(text_of[t])))
        out[tag] = pd.DataFrame(rows, index=pd.Index(ids, name='id'))
        lens = off[1:] - off[:-1] if len(off) > 1 else np.array([0])
        print(f'{tag}: {(lens > GLM_MAX_TEXT_TOKENS).sum()} of {len(ids)} passages longer than '
              f'{GLM_MAX_TEXT_TOKENS} tokens (longest {int(lens.max())})', flush=True)
    return out


def glm_stage(logp):
    # logp plus the member's log-probabilities on the passages scored (None: no time to score any)
    t0 = time.time()
    flash_segs, glm53_segs, bin_dir, stored = glm_inputs()
    if GLM_FEATURES == 'pb115':
        fit_feats, fit_paired, pb_cols = pb115_inputs()
    else:
        fit_feats, fit_paired, pb_cols = stored, None, None
    xtr_df = member_inputs(fit_feats, fit_paired, pb_cols, train.id)
    xtr = xtr_df.to_numpy()
    ok = np.isfinite(xtr).all(axis=1)
    assert ok.mean() > 0.99, f'{(~ok).sum()} train passages have no stored likelihood features'
    member = fit_glm_head(
        xtr[ok], train.model.to_numpy()[ok], CLASSES, mode=GLM_MODE, C=GLM_C, C18=GLM_C18,
        col_names=list(xtr_df.columns),
    )
    print(f'GLM member ({GLM_FEATURES}, {GLM_MODE}): {xtr.shape[1]} features, fitted on {ok.sum()} train passages',
          flush=True)

    # the passages the blend most suspects of being GLM, as many as the cover and the time allow
    left = DEADLINE_S - (time.time() - T_START)
    n_cover = max(1, round(GLM_COVER * len(test)))
    n_time = int((left / GLM_SAFETY - GLM_FIXED_S) / GLM_PER_PASSAGE_S)
    n = min(n_cover, n_time)
    print(f'GLM stage: {left / 3600:.2f} h left; scoring {max(n, 0)} of {len(test)} test passages '
          f'(cover allows {n_cover}, time {n_time})', flush=True)
    if n < 1:
        return None
    sel = np.argsort(-glm_mass(logp, CLASSES), kind='stable')[:n]
    # ids by position, so that no id is read back as a number
    texts = pd.DataFrame({'id': [f'test:{i}' for i in range(n)],
                          'text': test.text.fillna('').astype(str).to_numpy()[sel]})
    k = 0 if RERUN else GLM_CHECK_ROWS
    check = pd.DataFrame({'id': [f'train:{i}' for i in range(k)],
                          'text': train.text.fillna('').astype(str).to_numpy()[:k]})
    csv = GLM_WORK / 'texts.csv'
    pd.concat([texts, check], ignore_index=True).to_csv(csv, index=False)
    if 'torch' in globals() and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
    print(subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv'],
                         capture_output=True, text=True).stdout, flush=True)
    scored = run_glm(csv, flash_segs, glm53_segs, bin_dir)

    if len(check):
        # the same passages as in train.csv's run: same features, same member prediction
        a = likelihood_frame(scored['flash'], scored['glm53'], check.id)
        b = likelihood_frame(stored['flash'], stored['glm53'], train.id.iloc[:len(check)])
        gap = (a.to_numpy() - b.to_numpy())
        # the pb115 member takes 115 columns, so its agreement is printed by the PB-115 check below
        same = ('' if GLM_FEATURES == 'pb115' else '; same member prediction for '
                f'{(glm_head_predict(member, a.to_numpy()) == glm_head_predict(member, b.to_numpy())).sum()} of {len(check)}')
        print('check passages, largest gap to the stored features:',
              {c: float(np.abs(gap[:, j]).max()) for j, c in enumerate(a.columns) if c.endswith('lp_mean')},
              f'all columns {np.nanmax(np.abs(gap)):.4f}{same}', flush=True)
        assert np.isfinite(gap).all() and np.abs(gap[:, list(a.columns).index('flash:lp_mean')]).max() < 0.05

    paired = None
    if GLM_FEATURES == 'pb115':
        sys.path.insert(0, str(GLM_WORK))  # token_features.py is written there with the pipeline
        import token_features
        f_npz, g_npz = GLM_OUT / 'flash_scores.npz', GLM_OUT / 'glm53_scores.npz'
        bad_ids = set()
        for npz_p in (f_npz, g_npz):
            with np.load(npz_p, allow_pickle=True) as _z:
                _ids, _off, _sc = _z['ids'].astype(str), _z['offsets'], _z['scores']
                for _i, _tid in enumerate(_ids):
                    _sl = _sc[_off[_i]:_off[_i + 1]]
                    if len(_sl) == 0 or not np.isfinite(_sl).all():
                        bad_ids.add(_tid)
        if not bad_ids:
            paired = token_features.extract_paired_score_features(f_npz, g_npz)
        else:
            print(f'PB-115 warning: masking {len(bad_ids)} empty/non-finite passages before token_features', flush=True)
            def _clean_npz(src_p, dst_p):
                with np.load(src_p, allow_pickle=True) as _z:
                    _ids, _off, _sc = _z['ids'].astype(str), _z['offsets'], _z['scores']
                    _keep_idx = [_i for _i, _tid in enumerate(_ids) if _tid not in bad_ids]
                    if not _keep_idx:
                        return False
                    _chunks = [_sc[_off[_i]:_off[_i + 1]] for _i in _keep_idx]
                    _noff = np.zeros(len(_chunks) + 1, dtype=np.int64)
                    _noff[1:] = np.cumsum([len(_c) for _c in _chunks])
                    np.savez(dst_p, ids=_ids[_keep_idx], scores=np.concatenate(_chunks), offsets=_noff)
                    return True
            cf, cg = GLM_WORK / 'clean_flash.npz', GLM_WORK / 'clean_glm53.npz'
            if _clean_npz(f_npz, cf) and _clean_npz(g_npz, cg):
                paired = token_features.extract_paired_score_features(cf, cg)
            else:
                paired = pd.DataFrame(index=pd.Index([], name='id'), columns=pb_cols)
        if len(check):
            # the check passages against lumibee's stored PB-115 features (his own run: GLM-5.3 drifts more)
            a = member_inputs(scored, paired, pb_cols, check.id)
            b = member_inputs(fit_feats, fit_paired, pb_cols, train.id.iloc[:len(check)])
            gap = np.abs(a.to_numpy() - b.to_numpy())
            flash_cols = [j for j, c in enumerate(a.columns) if c.startswith('flash:')]
            print(f'PB-115 check passages: largest gap, Flash columns {np.nanmax(gap[:, flash_cols]):.4f}, all '
                  f'{np.nanmax(gap):.4f}; same member prediction for '
                  f'{(glm_head_predict(member, a.to_numpy()) == glm_head_predict(member, b.to_numpy())).sum()} of {len(check)}', flush=True)
            assert np.isfinite(a.to_numpy()).all()

    x_df = member_inputs(scored, paired, pb_cols, texts.id)
    assert list(x_df.columns) == list(xtr_df.columns), 'GLM column alignment mismatch'
    x = x_df.to_numpy()
    ok = np.isfinite(x).all(axis=1)
    if not ok.any():
        print('GLM stage: 0 finite passages scored; leaving base blend unchanged', flush=True)
        return None
    out = logp.copy()
    out[sel[ok]] = log_softmax(
        out[sel[ok]] + glm_log_delta(member, x[ok], GLM_WEIGHT, GLM_W18, llr_cap=GLM_LLR_CAP)
    )
    print(f'GLM stage: {ok.sum()} of {n} passages scored in {time.time() - t0:.0f} s', flush=True)
    return out


logp_glm = None
try:
    logp_glm = glm_stage(logp)
except Exception as e:
    if not RERUN:
        raise
    print(f'GLM stage failed; the submission stays the blend without it: {e!r}', flush=True)
if logp_glm is not None:
    before = submission.model.to_numpy()
    submission = write_submission(logp_glm)
    print(f'the GLM member changed {(submission.model.to_numpy() != before).sum()} predictions')
    print(submission.model.value_counts().to_string())
"""

GLM_BLEND_CODE = """
def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


logp = W_SVM * log_softmax(svm_scores * T_SVM)
if DOCSVC_WEIGHT > 0 and docsvc_logp is not None:
    logp = logp + DOCSVC_WEIGHT * docsvc_logp
for name, w_lora in LORA_WEIGHTS.items():
    if w_lora > 0:
        logp = logp + w_lora * log_softmax(lora_logits[name])
for name, w_cent in LORA_CENT_WEIGHTS.items():
    if w_cent > 0 and name in lora_cent_raws:
        t_cent = LORA_CENT_TEMPS.get(name, 1.0)
        _, _inv, _cnt = np.unique(GROUPS, return_inverse=True, return_counts=True)
        _elig = (_cnt[_inv] >= 2) & (_cnt[_inv] <= 18)
        if _elig.any():
            _c_logps = []
            for _c_raw, _c_bias in lora_cent_raws[name]:
                _means = np.zeros((len(_cnt), _c_raw.shape[1]), dtype=np.float32)
                np.add.at(_means, _inv, _c_raw)
                _means /= _cnt[:, None]
                _c_logps.append(
                    log_softmax((_c_raw[_elig] - _means[_inv[_elig]] + _c_bias) / t_cent)
                )
            logp[_elig] = logp[_elig] + w_cent * log_softmax(np.mean(_c_logps, axis=0))
            print(
                f'LoRA centered head {{name}} (w={{w_cent}}, T={{t_cent}}): '
                f'applied to {{_elig.sum()}}/{{len(GROUPS)}} rows',
                flush=True,
            )
if MBERT_WEIGHT > 0:
    logp = logp + MBERT_WEIGHT * mbert_logp
logp = log_softmax(logp)
{centre}

def write_submission(logp):
    q = sinkhorn(softmax(logp, 1.0), BALANCE_STRENGTH)
    pred = CLASSES[{decide}]
    submission = pd.DataFrame({{'id': test.id, 'model': pred}})
    assert submission.id.is_unique and len(submission) == len(test)
    assert submission.model.notna().all() and submission.model.isin(LABELS).all()
    submission.to_parquet(OUT, index=False)
    return submission


# the blend without the GLM member, written first: it stays the submission if the GLM stage fails
submission = write_submission(logp)
print(submission.model.value_counts().to_string())
"""


def blend_code(groups: dict | None) -> str:
    """The blend cell; with ``groups``, its log-probabilities are centred within the test prompt
    groups and the decision gives the passages of a group different models."""
    if not groups:
        return GLM_BLEND_CODE.format(centre="", decide="q.argmax(axis=1)")
    return GLM_BLEND_CODE.format(
        centre="logp = centre(logp, GROUPS, GROUP_CENTRE)\n",
        decide="assign(np.log(np.maximum(q, 1e-300)), GROUPS) if GROUP_ASSIGN else q.argmax(axis=1)",
    )


# ------------------------------------------------- prompt groups and the native Qwen3-Embedding expert

NATIVE_ASSETS = "lightningv08/ntl-olmo2-native24-final-inference-assets"
NATIVE_MODEL = "qwen-lm/qwen-3-embedding/Transformers/8b/1"
MODERNBERT_MODEL = "answer-ai/modernbert/Transformers/large/2"
MODERNBERT_KERNEL = "muhammadkemalhanan/name-that-llm-modernbert-large-5-fold-v17"
LLAMA32_MODEL = "alexchilton/llama-3-1-8b-base/Transformers/default/1"
LLAMA32_KERNEL = "muhammadkemalhanan/name-that-llm-lora-llama-3-1-8b-full32-5-fold-s3"

DOCSVC_STAGE_CODE = """
docsvc_logp = None
if DOCSVC_WEIGHT > 0:
    try:
        t0 = time.time()
        d_hits = sorted(glob.glob('/kaggle/input/**/document-svc-07nov/readout.npz', recursive=True))
        assert d_hits, 'attach lightningv08/ntl-olmo2-native24-final-inference-assets (document-svc-07nov)'
        d_root = os.path.dirname(d_hits[0])
        d_scores = score_docsvc(d_root, test.text.fillna('').tolist(), CLASSES)
        assert np.isfinite(d_scores).all(), 'non-finite DocSVC scores'
        z = d_scores * DOCSVC_ALPHA
        z = z - z.max(axis=1, keepdims=True)
        docsvc_logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        if not os.environ.get('KAGGLE_IS_COMPETITION_RERUN'):
            p_scores = score_docsvc(d_root, train.text.iloc[:48].fillna('').tolist(), CLASSES)
            p_acc = float(np.mean(CLASSES[p_scores.argmax(1)] == train.model.iloc[:48].to_numpy()))
            print(f'DocSVC-07nov probe (48 train rows): in-sample acc={p_acc:.3f}', flush=True)
        print(f'DocSVC-07nov: scored {len(test)} rows in {time.time() - t0:.1f} s (w={DOCSVC_WEIGHT})', flush=True)
    except Exception as _e:
        print(f'DocSVC-07nov skipped: {_e!r}', flush=True)
        docsvc_logp = None
"""

MODERNBERT_STAGE_CODE = """
if MBERT_WEIGHT > 0:
    t0 = time.time()
    if ON_KAGGLE:
        m_hits = sorted(glob.glob(f'/kaggle/input/**/{MBERT_DIR}/fold0/model.safetensors', recursive=True))
        assert m_hits, f'attach {MODERNBERT_KERNEL} ({MBERT_DIR}/fold0/model.safetensors)'
        m_root = os.path.dirname(os.path.dirname(m_hits[0]))
        m_bases = [
            os.path.dirname(p) for p in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True))
            if json.load(open(p)).get('model_type') == 'modernbert'
            and json.load(open(p)).get('num_hidden_layers') == 28
        ]
        assert m_bases, 'attach answer-ai/modernbert/Transformers/large/2'
        # answer-ai's model first: an attached dataset can hold another ModernBERT-large config
        # (lightningv08's document-modernbert-07nov/final sorted first in V18 TF-IDF's run)
        m_base = sorted(m_bases, key=lambda p: 'answer-ai' not in p.lower())[0]
        print(f'ModernBERT base: {m_base}', flush=True)
    else:
        m_root = f'../data/interim/{MBERT_DIR}'
        m_base = os.environ.get('NTL_MBERT_BASE', '../data/interim/tiny_modernbert')
    m_meta = json.load(open(f'{m_root}/meta.json'))
    assert m_meta['labels'] == list(CLASSES), 'ModernBERT label order differs from SVM'
    m_cfg = m_meta['cfg']
    m_dev = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    m_amp = torch.float16 if m_dev.type == 'cuda' else torch.float32
    m_tok = load_tokenizer(m_base)
    m_enc = load_encoder(m_base, grad_ckpt=False)
    m_model = ModernBertMultiDepthClassifier(m_enc, tuple(m_cfg['depths']), len(CLASSES), drop=0.0).to(m_dev)
    m_logps = []
    m_probes, m_pairs = {}, []
    if 'replay_probes' in globals():
        m_probes = replay_probes(f'{m_root}/oof_logits.parquet')
    for k in range(5):
        f_dir = f'{m_root}/fold{k}'
        assert os.path.exists(f'{f_dir}/model.safetensors'), f_dir
        load_checkpoint(m_model, f_dir, m_dev)
        z = predict_logits(m_model, m_tok, test.text, batch_size=32, max_len=m_cfg['max_len'], device=m_dev, amp_dtype=m_amp)
        assert np.isfinite(z).all(), f'non-finite ModernBERT logits on fold {k}'
        z = z / MBERT_TEMP
        z = z - z.max(axis=1, keepdims=True)
        m_logps.append(z - np.log(np.exp(z).sum(axis=1, keepdims=True)))
        if k in m_probes:
            r_texts, r_want, r_lab = m_probes[k]
            r_got = predict_logits(m_model, m_tok, r_texts, batch_size=32, max_len=m_cfg['max_len'], device=m_dev, amp_dtype=m_amp)
            m_pairs.append((k, r_got, r_want, r_lab))
    if 'replay_finish' in globals():
        replay_finish('modernbert', m_pairs, m_probes)
    mbert_logp = np.mean(m_logps, axis=0)
    print(f'ModernBERT-large: 5 folds in {time.time() - t0:.0f} s on {m_dev}; '
          f"OOF BA {m_meta.get('oof_balanced_accuracy', float('nan')):.4f}", flush=True)
    del m_model, m_enc
    gc.collect()
    if m_dev.type == 'cuda':
        torch.cuda.empty_cache()
"""

GROUP_SETUP_CODE = """
GROUP_CENTRE, GROUP_ASSIGN = {centre}, {assign}
GROUP_EMBED, GROUP_SIM = {group_embed}, {group_sim}
t0 = time.time()
GROUPS = prompt_groups(test.text.fillna('').astype(str).to_numpy())
_size = np.bincount(GROUPS)
print(f'{{len(_size)}} TF-IDF prompt groups over {{len(test)}} test passages in {{time.time() - t0:.0f}} s; '
      f'passages in groups of 2..18: {{eligible(GROUPS).mean():.3f}}; group sizes {{np.bincount(_size).tolist()}}')
"""

GROUP_EMBED_CODE = """
if GROUP_EMBED and ON_KAGGLE and 'torch' in globals() and torch.cuda.is_available():
    try:
        import subprocess
        import sys
        from pathlib import Path
        qgroup_work = Path('/kaggle/temp/qgroup')
        qgroup_work.mkdir(parents=True, exist_ok=True)
        emb_path = qgroup_work / 'group_emb.npy'
        if emb_path.exists():
            emb_path.unlink()
        hits = sorted(glob.glob('/kaggle/input/**/ntl-native-q8-multidepth-fivefold-0679/manifest.json', recursive=True))
        assert hits, 'attach lightningv08/ntl-olmo2-native24-final-inference-assets (q8)'
        q_assets = os.path.dirname(hits[0])
        q_bases = sorted(
            os.path.dirname(p)
            for p in glob.glob('/kaggle/input/**/model.safetensors.index.json', recursive=True)
            if 'qwen-3-embedding' in p.lower() and not p.startswith(q_assets)
        )
        assert q_bases, 'attach qwen-lm/qwen-3-embedding/Transformers/8b/1'
        t_q = time.time()
        gcmd = [
            sys.executable, '-u', '/kaggle/temp/qgroup/qwen_groups.py',
            '--base', q_bases[0], '--assets', q_assets,
            '--query', f'{COMP}/test.csv', '--out', str(emb_path), '--work', str(qgroup_work),
        ]
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
        gcode = subprocess.run(gcmd, env=env).returncode
        E_q = np.load(emb_path).astype(np.float32)
        assert gcode == 0 and E_q.shape[0] == len(test) and np.isfinite(E_q).all()
        G_q = np.unique(capped_agglo(E_q @ E_q.T, GROUP_MAX, GROUP_SIM), return_inverse=True)[1]
        assert np.bincount(G_q).max() <= GROUP_MAX
        print(f'qwen dense groups ({GROUP_SIM}): {len(np.unique(G_q))} clusters in {time.time() - t_q:.0f} s; '
              f'eligible {eligible(G_q).mean():.3f} (vs TF-IDF {eligible(GROUPS).mean():.3f}); '
              f'sizes {np.bincount(np.bincount(G_q)).tolist()}', flush=True)
        GROUPS = G_q
        del E_q
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as _e:
        print(f'qwen dense groups skipped, keeping TF-IDF groups: {_e!r}', flush=True)
"""

NATIVE_SETUP_CODE = """
# CHEN Han's experts: weight in the blend, worker, fold states, base model, calibration
EXPERTS = {experts}
NATIVE_CHECK_ROWS = 400  # interactive runs: train passages scored for the probe check and the timing
NATIVE_MIN_AGREE = 0.35  # least agreement with the blend's decisions before an expert is trusted
NATIVE_WORK = Path('/kaggle/temp/native')
NATIVE_WORK.mkdir(parents=True, exist_ok=True)
"""

NATIVE_STAGE_CODE = """
def native_inputs(spec):
    hits = sorted(glob.glob(f"/kaggle/input/**/{{spec['asset_dir']}}/manifest.json", recursive=True))
    assert hits, f"attach {assets} ({{spec['asset_dir']}})"
    assets = os.path.dirname(hits[0])
    for k in range(5):
        assert os.path.exists(f'{{assets}}/fold{{k}}/trainables.safetensors'), k
        assert os.path.exists(spec['calibration'].format(assets=assets, k=k)), k
    bases = sorted(os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{{spec['base_file']}}", recursive=True)
                   if spec['base_key'] in p.lower() and not p.startswith(assets))
    assert bases, f"attach the Kaggle model {{spec['model']}}"
    return assets, bases[0]


def native_stage(logp, name):
    # logp plus the expert's weight times its calibrated log-probabilities (None: no time to run it)
    import native_q8
    spec = EXPERTS[name]
    t0 = time.time()
    assets, base = native_inputs(spec)
    # the GLM stage keeps the time it needs for its full cover
    reserve = GLM_SAFETY * (GLM_FIXED_S + GLM_PER_PASSAGE_S * max(1, round(GLM_COVER * len(test))))
    deadline = T_START + DEADLINE_S - reserve
    query = pd.DataFrame({{'id': [f'test:{{i}}' for i in range(len(test))], 'text': test.text.fillna('').astype(str)}})
    probes = None
    if not RERUN:
        # CHEN Han's numeric probes: 24 fold-0 train passages and their published plain logits
        z = np.load(f'{{assets}}/fold0/numeric_probes.npz')
        tok_ids = np.load(f'{{assets}}/tokens.npz')['ids'].astype(str)
        probe_ids = tok_ids[z['rows']]
        extra = train.id[~train.id.astype(str).isin(probe_ids)].astype(str).to_numpy()[:NATIVE_CHECK_ROWS - len(probe_ids)]
        by_id = train.set_index(train.id.astype(str)).text
        check_ids = np.concatenate([probe_ids, extra])
        query = pd.concat([query, pd.DataFrame({{'id': [f'train:{{i}}' for i in check_ids], 'text': by_id.loc[check_ids].to_numpy()}})],
                          ignore_index=True)
        probes = z['plain']
    n_fold_s = spec['fold_s'] * len(query) / 4000
    left = deadline - time.time()
    print(f'{{name}} stage: {{left / 3600:.2f}} h before the GLM reserve; {{len(query)}} passages, '
          f'about {{n_fold_s / 60:.0f}} min a fold', flush=True)
    if left < 600 + n_fold_s:
        return None
    csv = NATIVE_WORK / 'query.csv'
    query.to_csv(csv, index=False)
    out = NATIVE_WORK / f'{{name}}.npz'
    if out.exists():
        out.unlink()
    if 'torch' in globals() and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
    cmd = [sys.executable, '-u', str(NATIVE_WORK / spec['worker']), '--base', base, '--assets', assets,
           '--query', str(csv), '--out', str(out), '--work', str(NATIVE_WORK / f'work_{{name}}'),
           '--deadline', str(deadline - n_fold_s)]
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    p = subprocess.Popen(cmd, env=env, start_new_session=True)
    def _stop_worker():
        # SIGTERM first so multi-GPU workers (native_wemm4.py) kill child GPU groups and flush merged folds
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=15)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
    try:
        code = p.wait(timeout=max(60.0, deadline - time.time()))
    except subprocess.TimeoutExpired:
        _stop_worker()
        code = 'killed at the deadline'
    except BaseException:
        _stop_worker()
        raise
    assert out.exists(), f'the {{name}} worker finished no fold ({{code}})'
    z = np.load(out, allow_pickle=False)
    folds = z['folds'].tolist()
    assert z['ids'].astype(str).tolist() == query.id.tolist(), f'{{name}} row order differs'
    labels = z['labels'].astype(str).tolist()
    order = [labels.index(c) for c in CLASSES]
    plain, cent = z['plain'][:, :, order], z['centered'][:, :, order]
    nt = len(test)
    print(f'{{name}} worker ({{code}}): folds {{folds}} in {{time.time() - t0:.0f}} s, '
          f'{{int((~z["finite"]).sum())}} passages without finite features', flush=True)
    if not RERUN and len(query) > nt:
        print(f'{{name}}: {{(time.time() - t0) / len(query) * 4000 / max(len(folds), 1) / 60:.1f}} min a fold '
              f'per 4,000 passages, measured (load included)', flush=True)
    if probes is not None and 0 in folds:
        got = plain[folds.index(0), nt:nt + len(probes)]
        want = probes[:, order]
        same = (got.argmax(1) == want.argmax(1)).sum()
        print(f'probe check: largest logit gap {{np.abs(got - want).max():.4f}}, same top label for '
              f'{{same}} of {{len(want)}}', flush=True)
        assert same >= len(want) - 1 and np.abs(got - want).max() < 0.5
    states = []
    for k in folds:
        state = json.load(open(spec['calibration'].format(assets=assets, k=k)))
        for key in spec['state_keys']:
            state = state[key.format(k=k)]
        states.append(state)
    lp = native_q8.calibrate(plain[:, :nt], cent[:, :nt], z['centered_bias'][:, order], GROUPS, states)
    agree = [float((lp[i].argmax(1) == logp.argmax(1)).mean()) for i in range(len(folds))]
    print(f'{{name}}: agreement with the blend per fold', [round(a, 3) for a in agree], flush=True)
    if min(agree) < NATIVE_MIN_AGREE and nt >= 100:
        raise RuntimeError(f'{{name}} agreement {{min(agree):.3f}} below {{NATIVE_MIN_AGREE}}')
    lp_mean = log_softmax(lp.mean(0) / spec.get('temp', 1.0))
    return log_softmax(logp + spec['weight'] * np.where(z['finite'][:nt, None], lp_mean, 0.0))


sys.path.insert(0, str(NATIVE_WORK))
for name in EXPERTS:
    try:
        logp_native = native_stage(logp, name)
    except Exception as e:
        if not RERUN:
            raise
        logp_native = None
        print(f'{{name}} stage failed; the blend goes on without it: {{e!r}}', flush=True)
    if logp_native is None:
        print(f'{{name}} stage skipped or failed: not run', flush=True)
    else:
        before = submission.model.to_numpy()
        logp = logp_native
        submission = write_submission(logp)
        print(f'the {{name}} expert changed {{(submission.model.to_numpy() != before).sum()}} predictions')
"""


def experts(groups: dict) -> dict:
    """CHEN Han's experts the notebook runs, in order, with their inputs (weight 0: not run)."""
    specs = {
        "q8": {
            "weight": groups["native_w"],
            "temp": groups.get("native_temp", 1.0),
            "worker": "native_q8.py",
            "asset_dir": "ntl-native-q8-multidepth-fivefold-0679",
            "base_file": "model.safetensors.index.json",
            "base_key": "qwen-3-embedding",
            "model": NATIVE_MODEL,
            "calibration": "{assets}/calibration/fold{k}.json",
            "state_keys": ["models", "qwen8"],
            "fold_s": NATIVE_FOLD_S,
        },
        "wemm4": {
            "weight": groups.get("wemm_w", 0.0),
            "temp": groups.get("wemm_temp", 1.0),
            "worker": "native_wemm4.py",
            "asset_dir": "ntl-native-wemm4-fivefold-0679",
            "base_file": "model.safetensors",
            "base_key": "wemm-embedding-4b",
            "model": WEMM_MODEL,
            "calibration": "{assets}/fold{k}/calibration.json",
            "state_keys": ["fold{k}_four", "models", "wemm4"],
            "fold_s": WEMM_FOLD_S,
        },
    }
    return {k: v for k, v in specs.items() if v["weight"] > 0}


def native_cells(groups: dict) -> list:
    """CHEN Han's native experts: settings, their workers, then one stage per expert."""
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    run = experts(groups)
    cells = [
        md(
            "## CHEN Han's native experts\n\n"
            "CHEN Han's (concyclics) multi-depth LoRA study: "
            + (
                f"the Qwen3-Embedding-8B expert at weight {run['q8']['weight']}"
                if "q8" in run
                else ""
            )
            + (" and " if len(run) == 2 else "")
            + (
                f"the WeMM-Embedding-4B expert at weight {run['wemm4']['weight']}"
                if "wemm4" in run
                else ""
            )
            + ". The five fold states and their calibration come from lightningv08's "
            "`ntl-olmo2-native24-final-inference-assets`. `native_q8.py` is copied unchanged from the "
            "0.716 public notebook; `native_wemm4.py` follows it and reproduces CHEN Han's own WeMM4 "
            "inference code from his 0-679 notebook. Each centred head reads a passage against its "
            "prompt group. Each worker runs in its own process before the GLM stage and stops in time "
            "to leave that stage its full cover."
        ),
        code(NATIVE_SETUP_CODE.format(experts=json.dumps(run, indent=1)).strip() + "\n"),
        code("%%writefile /kaggle/temp/native/native_q8.py\n" + inspect.getsource(native_q8)),
    ]
    if "wemm4" in run:
        cells.append(
            code(
                "%%writefile /kaggle/temp/native/native_wemm4.py\n"
                + inspect.getsource(native_wemm4)
            )
        )
    cells.append(code(NATIVE_STAGE_CODE.format(assets=NATIVE_ASSETS).strip() + "\n"))
    return cells


# one Q8 fold over 4,000 passages. The 9 December commit (403 passages) timed 79 s a fold and
# finished folds 94-95 s apart: 13.1 to 15.7 min at 4,000 if that scales, 17.5 with the start-up
# spread over the folds. 900 s (the public notebooks' 35-55 min for five folds) could stop a fold
# at the deadline unfinished; the extra 150 s costs at most that much unused time.
NATIVE_FOLD_S = 1050
# WeMM-Embedding-4B, one passage at a time as CHEN Han ran it: a guess, the check run logs the speed
WEMM_FOLD_S = 900
WEMM_MODEL = "dangkhoa2016/tencent-wemm-embedding-4b/Transformers/default/1"


def glm_cells(glm: dict) -> list:
    """The GLM-5.3 stage: settings, the member's code, the scoring pipeline, then the stage."""
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    prefix, _, train_features = GLM_FEATURE_SETS[glm["prefix"]]
    setup = GLM_SETUP_CODE.format(
        cover=glm["cover"],
        weight=glm["weight"],
        C=glm["C"],
        C18=glm.get("C18", 0.02),
        mode=glm.get("mode", "18class"),
        w18=glm.get("w18", 0.4),
        llr_cap=glm.get("llr_cap"),
        prefix=prefix,
        max_tokens=MAX_TEXT_TOKENS,
        segments=json.dumps(glm.get("segments", SEGMENTS)),
        train_features=train_features,
        features=glm.get("features", "stored"),
        fixed=glm.get("fixed_s", GLM_FIXED_S),
        per_passage=glm.get("per_passage_s", GLM_PER_PASSAGE_S),
    )
    cells = [
        md(
            "## GLM-5.3 likelihood member\n\n"
            "Scores the test passages the blend most suspects of being GLM (a share `GLM_COVER` of "
            "the test set, fewer if time is short) under the real GLM-5.3 and GLM-5.3-Flash, and adds "
            "a logistic regression on their likelihood features, fitted on train.csv's, to the "
            "blend. The scoring pipeline (`ntl-segrun`, `run_pipeline.py`, `features.py`, "
            "`segio.py`) is José Padilla's, from *0.689 | Real GLM-5.3 Likelihood on 2xT4*; the "
            "segment GGUFs are jamesliebel's mirrors of jinghengwu's quantization of Z.ai's open "
            "weights. The member's code is copied from `name_that_llm/glm_member.py`."
            + (
                "\n\nThe models read each passage after the user-turn prefix of José Padilla's "
                "*0.716 | Robust GLM-5.3 Likelihood + User Prefix* (prvsiyan's idea): a request for "
                "one paragraph of about as many words as the passage has. The train features are "
                "the outputs of his `ntl-glm-prefix-ab` notebook, scored with the same prefix."
                if glm["prefix"] == "user-turn"
                else ""
            )
            + (
                "\n\nThe member reads lumibee's PB-115 inputs (*0.724 | PB-115 Likelihood Unlocked GLM "
                "Coverage*): the 54 likelihood features plus 61 token-aligned GLM-5.3-Flash vs GLM-5.3 "
                "features (`token_features.py`, his code, from the per-token scores of the run). It is "
                "fitted on his train features, `lumibee/ntl-prefixb-full-115`."
                if glm.get("features") == "pb115"
                else ""
            )
            + (
                "\n\nV27: the segments are an alternative quantization ("
                + ", ".join(f"`{ref}`" for ref in glm["segments"])
                + "); train.csv's likelihood features were computed with the IQ3_XXS ones, so "
                "the commit's check passages show the drift."
                if "segments" in glm
                else ""
            )
        ),
        code(setup.strip() + "\n"),
        code(module_body(glm_member)),
    ]
    names = ("segio", "features", "run_pipeline") + (
        ("token_features",) if glm.get("features") == "pb115" else ()
    )
    for name in names:
        cells.append(code(f"%%writefile /kaggle/temp/glm_ll/{name}.py\n" + pipeline_source(name)))
    stage = GLM_STAGE_CODE
    if "check_tol" in glm:  # V27: an alternative quantization drifts more on the check passages
        old = "index('flash:lp_mean')]).max() < 0.05"
        assert stage.count(old) == 1, "GLM check anchor not found"
        stage = stage.replace(old, f"index('flash:lp_mean')]).max() < {float(glm['check_tol'])!r}")
    cells.append(code(stage.strip() + "\n"))
    return cells


# ------------------------------------------------- LoRA members scored after the experts

# A late member takes a share of an earlier LoRA member's weight once the experts are done (plan
# sections 40 and 41). It runs after the submission is first written and stops before the GLM
# reserve, as SPECS.md 4.4 asks of a slow stage, so its time can't cost Q8 or WeMM4 a fold.
# Kaggle sources of the members that are not in V18: (kernel, base model), for --push-dir.
LATE_LORA_SOURCES = {
    "lora_out_gemma4_12b_step4": (
        "muhammadkemalhanan/ntl-lora-gemma4-12b-step4",
        "google/gemma-4/Transformers/gemma-4-12b/2",
    ),
}

# a cell right after the 14B's scoring: modernbert.py's module body, copied next, redefines
# load_tokenizer, load_checkpoint (with a device argument) and predict_logits, so the late stage calls
# lora.py's through LORA_FN. Without it, V22's first commit (13 December) failed at load_checkpoint.
LATE_LORA_FN_CODE = """
# lora.py's functions, kept for the LoRA members scored after the experts: modernbert.py, copied
# below, defines a load_tokenizer, load_checkpoint and predict_logits of its own
from types import SimpleNamespace

LORA_FN = SimpleNamespace(
    load_tokenizer=load_tokenizer,
    load_trunk=load_trunk,
    LoRAClassifier=LoRAClassifier,
    load_checkpoint=load_checkpoint,
    unwrap_lora=unwrap_lora,
    merge_souped_checkpoints=merge_souped_checkpoints,
    predict_logits=predict_logits,
    predict_logits_pipelined=predict_logits_pipelined,
)
"""

# appended to the settings cell: a missing output or base model fails the commit at its start
LATE_LORA_SETUP_CODE = """
# LoRA members scored after CHEN Han's experts, each with a share of an earlier member's weight
LATE_LORA = __LATE__
missing = sorted(set(LATE_LORA) - set(found))
assert not missing, f'Attach the LoRA training notebook outputs {missing}; found {found}'
for name, spec in LATE_LORA.items():
    assert 0 < spec['share'] <= LORA_WEIGHTS[spec['source']], (name, spec)
    if ON_KAGGLE:
        find_base(json.load(open(f'{found[name]}/meta.json'))['cfg'].get('base', DEFAULT_BASE))
    print(f"late LoRA member {name} ({spec['share']} of {spec['source']}'s weight, T {spec['temp']}): "
          f'{found[name]}')
"""

LATE_LORA_CODE = """
# The blend is log-linear and GROUP_CENTRE is 0, so moving weight between members after the experts
# gives the same log-probabilities as moving it in the first blend (on train.csv's out-of-fold
# blend the largest difference is 7.1e-15). The submission written before this stage is the blend
# without the late members, and it stays the submission if a stage has no time or fails in the rerun.
LATE_LOAD_S = 300  # tokenizer, trunk and head, at most (the 14B's took about 100 s on 9 December)
LATE_ADAPTER_S = 0.14  # a passage, one adapter, until one is timed (Gemma 4 12B: 0.137, batch 16)


def late_lora_stage(logp, name, spec):
    # logp with spec['share'] of spec['source']'s weight moved to the member (None: no time for it)
    assert globals().get('GROUP_CENTRE', 0.0) == 0.0, 'centring the blend would change the swap'
    t0 = time.time()
    reserve = GLM_SAFETY * (GLM_FIXED_S + GLM_PER_PASSAGE_S * max(1, round(GLM_COVER * len(test))))
    deadline = T_START + DEADLINE_S - reserve
    lora_dir = found[name]
    adapters = [lora_dir] + sorted(glob.glob(os.path.join(lora_dir, 'fold[0-9]')))  # the full fit first
    per_adapter = LATE_ADAPTER_S * len(test)
    print(f'{name} stage: {(deadline - t0) / 3600:.2f} h before the GLM reserve; {len(adapters)} '
          f'adapters, about {per_adapter / 60:.0f} min each', flush=True)
    if t0 + LATE_LOAD_S + per_adapter > deadline:
        return None
    meta = json.load(open(f'{lora_dir}/meta.json'))
    assert meta['labels'] == list(CLASSES), f'{name}: label order differs from the SVM'
    cfg = meta['cfg']
    base = (find_base(cfg.get('base', DEFAULT_BASE)) if ON_KAGGLE
            else os.environ.get('NTL_LORA_BASE', '../data/interim/tiny_qwen3'))
    eval_bs = int(cfg.get('eval_bs', 16))
    pooling = cfg.get('pooling', 'mean')
    _pred_fn = (LORA_FN.predict_logits_pipelined if globals().get('LORA_PIPELINE', False)
                else LORA_FN.predict_logits)
    use_soup = globals().get('LORA_SOUP', False) and len(adapters) > 1
    trunk = lora_model = None
    try:
        tok = LORA_FN.load_tokenizer(base)
        device2 = torch.device('cuda:1') if torch.cuda.device_count() > 1 else None
        trunk = LORA_FN.load_trunk(base, cfg['keep'], amp, device, device2=device2)
        print(f'{name}: loaded from {base} in {time.time() - t0:.0f} s', flush=True)
        # interactive runs: each fold adapter also scores train passages its fold held out
        probes = (replay_probes(f'{lora_dir}/oof_logits.parquet')
                  if 'replay_probes' in globals() and len(adapters) > 1 else {})
        pairs, logps, took = [], [], []
        if use_soup:
            for adapter in adapters:
                assert json.load(open(f'{adapter}/meta.json'))['labels'] == list(CLASSES)
            if probes:
                lora_model = LORA_FN.LoRAClassifier(
                    trunk, cfg['layers'], len(CLASSES), cfg['r'], cfg['alpha'], 0.0, ckpt=False,
                    pooling=pooling)
                for adapter in adapters:
                    fold = re.search(r'fold(\\d+)$', adapter)
                    if fold and int(fold.group(1)) in probes:
                        LORA_FN.load_checkpoint(lora_model, adapter)
                        k = int(fold.group(1))
                        texts, want, lab = probes[k]
                        got = _pred_fn(lora_model, tok, texts, bs=eval_bs, max_len=cfg['max_len'],
                                       amp_dtype=amp)
                        pairs.append((k, got, want, lab))
                del lora_model
                lora_model = None
                LORA_FN.unwrap_lora(trunk)
                gc.collect()
            if time.time() + per_adapter > deadline:
                print(f'{name}: no time for souped inference', flush=True)
                return None
            t1 = time.time()
            lora_model = LORA_FN.merge_souped_checkpoints(
                trunk, adapters, cfg['layers'], len(CLASSES), cfg['r'], cfg['alpha'],
                pooling=pooling)
            z = _pred_fn(lora_model, tok, test.text, bs=eval_bs, max_len=cfg['max_len'],
                         amp_dtype=amp)
            assert np.isfinite(z).all(), f'{name}: non-finite souped LoRA logits'
            logps.append(log_softmax(z / spec['temp']))
            took.append(time.time() - t1)
            print(f'{name}: merged soup of {len(adapters)} adapters '
                  f"(pipeline={globals().get('LORA_PIPELINE', False)}) in {took[0]:.0f} s",
                  flush=True)
        else:
            lora_model = LORA_FN.LoRAClassifier(trunk, cfg['layers'], len(CLASSES), cfg['r'],
                                                cfg['alpha'], 0.0, ckpt=False, pooling=pooling)
            for adapter in adapters:
                if time.time() + per_adapter > deadline:
                    print(f'{name}: no time for {os.path.basename(adapter)} or the adapters after it',
                          flush=True)
                    break
                t1 = time.time()
                assert json.load(open(f'{adapter}/meta.json'))['labels'] == list(CLASSES)
                LORA_FN.load_checkpoint(lora_model, adapter)
                z = _pred_fn(lora_model, tok, test.text, bs=eval_bs,
                             max_len=cfg['max_len'], amp_dtype=amp)
                assert np.isfinite(z).all(), f'{adapter}: non-finite LoRA logits'
                logps.append(log_softmax(z / spec['temp']))
                took.append(time.time() - t1)
                per_adapter = 1.1 * max(took)
                fold = re.search(r'fold(\\d+)$', adapter)
                if fold and int(fold.group(1)) in probes:
                    k = int(fold.group(1))
                    texts, want, lab = probes[k]
                    got = _pred_fn(lora_model, tok, texts, bs=eval_bs,
                                   max_len=cfg['max_len'], amp_dtype=amp)
                    pairs.append((k, got, want, lab))
    finally:
        del lora_model, trunk  # both GPUs go to the GLM stage
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if not logps:
        return None
    if probes and (use_soup or len(logps) == len(adapters)):
        replay_finish(name, pairs, probes)
    elif probes:
        replay_save(name, {'status': 'SKIPPED', 'why': f'{len(logps)} of {len(adapters)} adapters in time'})
    print(f'{name}: {len(logps)} of {len(adapters)} adapters in {time.time() - t0:.0f} s, '
          f'{np.mean(took) / len(test):.3f} s a test passage each', flush=True)
    member = log_softmax(np.mean(logps, axis=0))
    return log_softmax(logp + spec['share'] * (member - log_softmax(lora_logits[spec['source']])))


for name, spec in LATE_LORA.items():
    try:
        logp_late = late_lora_stage(logp, name, spec)
    except Exception as e:
        if not RERUN:
            raise
        logp_late = None
        print(f"{name} stage failed; {spec['source']} keeps its whole weight: {e!r}", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if logp_late is None:
        print(f"{name} stage skipped or failed: {spec['source']} keeps its whole weight", flush=True)
    else:
        before = submission.model.to_numpy()
        logp = logp_late
        submission = write_submission(logp)
        print(f'the {name} member changed {(submission.model.to_numpy() != before).sum()} predictions',
              flush=True)
"""


def late_lora_cells(late: dict) -> list:
    """The late LoRA members' stage, between CHEN Han's experts and the GLM stage."""
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    parts = [
        f"`{name}` takes {spec['share']} of `{spec['source']}`'s weight (T = {spec['temp']})"
        for name, spec in late.items()
    ]
    return [
        md(
            "## LoRA members after the experts\n\n"
            + "; ".join(parts)
            + ". Each is scored once the experts are done, adapter by adapter (the full fit "
            "first) while the GLM stage's reserve allows. If a stage has no time or fails in the "
            "rerun, the blend keeps its earlier weights."
        ),
        code(LATE_LORA_CODE.strip() + "\n"),
    ]


ATLAS_KERNEL = "muhammadkemalhanan/ntl-atlas-4b-5fold"
ATLAS_MODEL = "qwen-lm/qwen-3/Transformers/4b-base/1"

ATLAS_WORKER_SOURCE = '''
"""Standalone GPU worker scoring candidate classes for assigned ATLAS-4B folds."""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import atlas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--in-npz", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--variant", default="clipped_ll")
    args = ap.parse_args()

    meta = json.loads(open(os.path.join(args.ckpt_dir, "meta.json")).read())
    cfg = meta["cfg"]
    in_z = np.load(args.in_npz, allow_pickle=False)
    in_labels = in_z["labels"].astype(str).tolist()
    assert meta["labels"] == in_labels, "ATLAS label order differs from blend CLASSES"
    texts = in_z["texts"].astype(str).tolist()
    cand = in_z["cand"].astype(np.int64)
    probe_texts = in_z["probe_texts"].astype(str).tolist() if "probe_texts" in in_z else []

    if args.gpu >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        dev = torch.device(f"cuda:{args.gpu}")
        amp = (
            torch.bfloat16
            if torch.cuda.get_device_capability(args.gpu)[0] >= 8
            else torch.float16
        )
    else:
        dev = torch.device("cpu")
        amp = torch.float32

    tok = atlas.load_atlas_tokenizer(args.base)
    lm = atlas.load_causal_lm(args.base, dtype=amp, device=dev, ckpt=False)
    core = atlas.AtlasLikelihoodModel(
        lm,
        n_classes=len(in_labels),
        n_prefix=int(cfg["n_prefix"]),
        r=int(cfg["r"]),
        alpha=float(cfg["alpha"]),
        dropout=0.0,
        chunk_size=int(cfg["chunk_size"]),
        clip_tok_nll=float(cfg["clip_tok_nll"]),
    )

    out_dict = {}
    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    n_cls = len(in_labels)
    for k in folds:
        ckpt_path = os.path.join(args.ckpt_dir, f"fold{k}")
        atlas.load_atlas_checkpoint(core, ckpt_path)
        scores = atlas.score_candidate_classes(
            core, tok, texts, cand, bs=args.bs, max_len=args.max_len, amp_dtype=amp
        )
        arr = scores[args.variant].astype(np.float32)
        assert np.isfinite(arr).all(), f"ATLAS fold {k} non-finite candidate scores"
        out_dict[f"fold{k}"] = arr
        if k == 0 and probe_texts:
            cand_all = np.broadcast_to(np.arange(n_cls, dtype=np.int64), (len(probe_texts), n_cls))
            pscores = atlas.score_candidate_classes(
                core, tok, probe_texts, cand_all, bs=args.bs, max_len=args.max_len, amp_dtype=amp
            )
            parr = pscores[args.variant].astype(np.float32)
            assert np.isfinite(parr).all(), "ATLAS fold 0 non-finite probe scores"
            out_dict["probe_fold0"] = parr
        tmp_p = f"{args.out_npz}.tmp.npz"
        np.savez(tmp_p, **out_dict)
        os.replace(tmp_p, args.out_npz)
        print(
            f"[atlas gpu={args.gpu}] fold {k} done: {arr.shape}",
            flush=True,
        )


if __name__ == "__main__":
    main()
'''

ATLAS_SETUP_CODE = """
ATLAS_W, ATLAS_ALPHA, ATLAS_COVER, ATLAS_TOPK, ATLAS_VARIANT = {weight}, {alpha}, {cover}, {topk}, {variant!r}
ATLAS_WORK = Path('/kaggle/temp/atlas')
ATLAS_WORK.mkdir(parents=True, exist_ok=True)
"""

ATLAS_STAGE_CODE = """
import signal
import subprocess
import sys


def atlas_stage(logp):
    t0 = time.time()
    meta_hits = sorted(glob.glob('/kaggle/input/**/atlas_4b_5fold/meta.json', recursive=True))
    assert meta_hits, f'Attach {ATLAS_KERNEL}; found {sorted(glob.glob("/kaggle/input/*/*", recursive=False))}'
    ckpt_dir = os.path.dirname(meta_hits[0])
    meta = json.loads(open(meta_hits[0]).read())
    assert meta['labels'] == list(CLASSES), 'ATLAS label order differs from CLASSES'

    bases = []
    for cp in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):
        if 'embedding' in cp.lower():
            continue
        try:
            c = json.load(open(cp))
        except Exception:
            continue
        if (
            c.get('model_type') == 'qwen3'
            and c.get('hidden_size') == 2560
            and c.get('num_hidden_layers') == 36
        ):
            bases.append(os.path.dirname(cp))
    assert bases, 'Attach qwen-lm/qwen-3/Transformers/4b-base/1 for ATLAS-4B'
    base_dir = bases[0]

    reserve = GLM_SAFETY * (GLM_FIXED_S + GLM_PER_PASSAGE_S * max(1, round(GLM_COVER * len(test))))
    deadline = T_START + DEADLINE_S - reserve
    left = deadline - t0
    if left < 180.0:
        print(f'ATLAS stage skipped: only {left:.0f}s before GLM reserve', flush=True)
        return None

    n_sel = max(1, round(ATLAS_COVER * len(test)))
    top1_p = np.exp(logp).max(axis=1)
    sel = np.argsort(top1_p, kind='stable')[:n_sel]
    cand = np.argsort(-logp[sel], axis=1, kind='stable')[:, :ATLAS_TOPK]
    sel_texts = test.text.fillna('').astype(str).to_numpy()[sel].tolist()

    probe_texts = []
    probe_want = None
    if not RERUN:
        oof_p = os.path.join(ckpt_dir, 'oof_atlas_scores.parquet')
        assert os.path.exists(oof_p), f'Missing {oof_p} for commit replay check'
        oof_df = pd.read_parquet(oof_p)
        oof_df['id'] = oof_df['id'].astype(str)
        f0 = oof_df[oof_df['fold'] == 0].copy()
        tr_map = dict(zip(train.id.astype(str), train.text.fillna('').astype(str)))
        f0 = f0[f0['id'].isin(tr_map)].iloc[:24]
        assert len(f0) >= 8, f'Too few Fold-0 probe rows: {len(f0)}'
        probe_texts = [tr_map[i] for i in f0['id']]
        probe_want = f0[[f'{ATLAS_VARIANT}__{c}' for c in CLASSES]].to_numpy(dtype=np.float64)

    if 'torch' in globals() and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()

    in_npz = ATLAS_WORK / 'atlas_in.npz'
    np.savez(
        in_npz,
        texts=np.asarray(sel_texts, dtype=np.str_),
        cand=cand.astype(np.int64),
        labels=np.asarray(list(CLASSES), dtype=np.str_),
        probe_texts=np.asarray(probe_texts, dtype=np.str_),
    )

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus >= 2:
        specs = [(0, '0,1,2'), (1, '3,4')]
    else:
        specs = [(0 if n_gpus == 1 else -1, '0,1,2,3,4')]

    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    procs = []
    out_files = []
    for gpu, flist in specs:
        out_p = ATLAS_WORK / f'atlas_out_g{gpu}.npz'
        if out_p.exists():
            out_p.unlink()
        cmd = [
            sys.executable, '-u', str(ATLAS_WORK / 'atlas_worker.py'),
            '--base', base_dir,
            '--ckpt-dir', ckpt_dir,
            '--in-npz', str(in_npz),
            '--out-npz', str(out_p),
            '--folds', flist,
            '--gpu', str(gpu),
            '--bs', str(int(meta['cfg'].get('eval_bs', 16))),
            '--max-len', str(int(meta['cfg'].get('max_len', 384))),
            '--variant', ATLAS_VARIANT,
        ]
        p = subprocess.Popen(cmd, env=env, start_new_session=True)
        procs.append((gpu, flist, p, out_p))
        out_files.append(out_p)

    def _stop_all():
        for _, _, p, _ in procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except Exception:
                    pass
        for _, _, p, _ in procs:
            if p.poll() is None:
                try:
                    p.wait(timeout=15)
                except Exception:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except Exception:
                        pass
                    p.wait()

    codes = {}
    try:
        for gpu, flist, p, _ in procs:
            rem = max(30.0, deadline - time.time())
            codes[gpu] = p.wait(timeout=rem)
    except subprocess.TimeoutExpired:
        _stop_all()
        print('ATLAS stage hit deadline reserve; merging completed folds', flush=True)
    except BaseException:
        _stop_all()
        raise

    fold_arrs = []
    completed_folds = []
    probe_got = None
    for out_p in out_files:
        if not out_p.exists():
            continue
        with np.load(out_p, allow_pickle=False) as z:
            for k in range(5):
                key = f'fold{k}'
                if key in z:
                    arr = z[key].astype(np.float64)
                    if arr.shape == (n_sel, ATLAS_TOPK) and np.isfinite(arr).all():
                        fold_arrs.append(arr)
                        completed_folds.append(k)
            if 'probe_fold0' in z:
                probe_got = z['probe_fold0'].astype(np.float64)

    assert fold_arrs, f'ATLAS stage finished no valid folds (codes={codes})'
    if not RERUN:
        assert sorted(completed_folds) == [0, 1, 2, 3, 4], f'Incomplete commit ATLAS folds: {completed_folds}'
        if probe_want is not None:
            assert probe_got is not None and probe_got.shape == probe_want.shape
            g_c = probe_got - probe_got.mean(axis=1, keepdims=True)
            w_c = probe_want - probe_want.mean(axis=1, keepdims=True)
            gap = np.abs(g_c - w_c)
            same_top = float((g_c.argmax(1) == w_c.argmax(1)).mean())
            mean_gap, max_gap = float(gap.mean()), float(gap.max())
            ok = max_gap < 0.05 and same_top >= 0.90
            info = {
                'status': 'OK' if ok else 'MISMATCH',
                'rows': int(len(probe_want)),
                'same_top': round(same_top, 4),
                'mean_gap': round(mean_gap, 4),
                'max_gap': round(max_gap, 4),
                'variant': ATLAS_VARIANT,
            }
            if 'replay_save' in globals():
                replay_save('atlas_4b_fold0', info)
            print(f'REPLAY {info["status"]} atlas_4b_fold0: {info}', flush=True)
            assert ok, f'ATLAS Fold-0 probe check failed: {info}'

    ll_mean = np.mean(fold_arrs, axis=0)
    sub = ATLAS_ALPHA * (ll_mean - ll_mean.mean(axis=1, keepdims=True))
    out = logp.copy()
    out[sel[:, None], cand] += ATLAS_W * sub
    print(
        f'ATLAS stage: {len(completed_folds)}/5 folds ({ATLAS_VARIANT}) scored {n_sel}x{ATLAS_TOPK} '
        f'in {time.time() - t0:.0f}s (codes={codes})',
        flush=True,
    )
    return log_softmax(out)


try:
    logp_atlas = atlas_stage(logp)
except Exception as e:
    if not RERUN:
        raise
    logp_atlas = None
    print(f'ATLAS stage failed; blend continues without it: {e!r}', flush=True)
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
if logp_atlas is not None:
    before = submission.model.to_numpy()
    logp = logp_atlas
    submission = write_submission(logp)
    print(
        f'the ATLAS-4B reranker changed {(submission.model.to_numpy() != before).sum()} predictions',
        flush=True,
    )
"""


def atlas_cells(atlas_cfg: dict) -> list:
    """Budgeted 2-GPU 5-fold ATLAS-4B candidate reranker stage, before glm_stage."""
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    if atlas_cfg.get("adaptive_budget", 0.0) > 0.0:
        return [
            md(
                "## ATLAS-4B 5-fold adaptive conformal reranker (A3b; copied from `name_that_llm/atlas.py`)\n\n"
                f"Selection-safe APS conformal top-k (`k in {{0, 2, 3, 4, 6}}`, nested budget "
                f"`{atlas_cfg['adaptive_budget']:.2f}` passes/row, `thr_easy={atlas_cfg['thr_easy']}`, "
                f"`q_aps={atlas_cfg['q_aps']}`, safety cap `{atlas_cfg['max_mean_passes']}`) using "
                f"5-fold `Qwen3-4B-Base` ATLAS-4B (`{atlas_cfg['variant']}`, "
                f"`alpha={atlas_cfg['alpha']}`, `w={atlas_cfg['weight']}`) on both T4 GPUs in parallel "
                "before `glm_stage`."
            ),
            code(
                f"ATLAS_KERNEL = {ATLAS_KERNEL!r}\n"
                + ATLAS_ADAPTIVE_SETUP_CODE.format(**atlas_cfg).strip()
                + "\n"
            ),
            code("%%writefile /kaggle/temp/atlas/atlas.py\n" + module_body(atlas)),
            code(
                "%%writefile /kaggle/temp/atlas/atlas_worker.py\n"
                + ATLAS_ADAPTIVE_WORKER_SOURCE.strip()
                + "\n"
            ),
            code(ATLAS_ADAPTIVE_STAGE_CODE.strip() + "\n"),
        ]
    return [
        md(
            "## ATLAS-4B 5-fold candidate reranker (copied from `name_that_llm/atlas.py`)\n\n"
            f"Scores the bottom {atlas_cfg['cover']:.0%} of test passages by base `max(p)` across "
            f"their top-{atlas_cfg['topk']} candidates using 5-fold `Qwen3-4B-Base` ATLAS-4B "
            f"(`{atlas_cfg['variant']}`, `alpha={atlas_cfg['alpha']}`, `w={atlas_cfg['weight']}`) "
            "on both T4 GPUs in parallel before `glm_stage`."
        ),
        code(
            f"ATLAS_KERNEL = {ATLAS_KERNEL!r}\n"
            + ATLAS_SETUP_CODE.format(**atlas_cfg).strip()
            + "\n"
        ),
        code("%%writefile /kaggle/temp/atlas/atlas.py\n" + module_body(atlas)),
        code(
            "%%writefile /kaggle/temp/atlas/atlas_worker.py\n" + ATLAS_WORKER_SOURCE.strip() + "\n"
        ),
        code(ATLAS_STAGE_CODE.strip() + "\n"),
    ]


ATLAS_ADAPTIVE_WORKER_SOURCE = '''
"""Standalone GPU worker scoring bucketed conformal top-k classes for ATLAS-4B folds."""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import atlas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--in-npz", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--variant", default="clipped_ll")
    args = ap.parse_args()

    meta = json.loads(open(os.path.join(args.ckpt_dir, "meta.json")).read())
    cfg = meta["cfg"]
    in_z = np.load(args.in_npz, allow_pickle=False)
    in_labels = in_z["labels"].astype(str).tolist()
    assert meta["labels"] == in_labels, "ATLAS label order differs from blend CLASSES"
    texts = in_z["texts"].astype(str).tolist()
    cand = in_z["cand"].astype(np.int64)
    ks = in_z["ks"].astype(np.int64)
    assert cand.shape == (len(texts), 6) and ks.shape == (len(texts),), (cand.shape, ks.shape)
    probe_texts = in_z["probe_texts"].astype(str).tolist() if "probe_texts" in in_z else []

    if args.gpu >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        dev = torch.device(f"cuda:{args.gpu}")
        amp = (
            torch.bfloat16
            if torch.cuda.get_device_capability(args.gpu)[0] >= 8
            else torch.float16
        )
    else:
        dev = torch.device("cpu")
        amp = torch.float32

    tok = atlas.load_atlas_tokenizer(args.base)
    lm = atlas.load_causal_lm(args.base, dtype=amp, device=dev, ckpt=False)
    core = atlas.AtlasLikelihoodModel(
        lm,
        n_classes=len(in_labels),
        n_prefix=int(cfg["n_prefix"]),
        r=int(cfg["r"]),
        alpha=float(cfg["alpha"]),
        dropout=0.0,
        chunk_size=int(cfg["chunk_size"]),
        clip_tok_nll=float(cfg["clip_tok_nll"]),
    )

    out_dict = {}
    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    n_cls = len(in_labels)
    for k in folds:
        ckpt_path = os.path.join(args.ckpt_dir, f"fold{k}")
        atlas.load_atlas_checkpoint(core, ckpt_path)
        arr = np.full((len(texts), 6), np.nan, dtype=np.float32)
        bucket_counts = {}
        for k_val in (2, 3, 4, 6):
            b_idx = np.flatnonzero(ks == k_val)
            if len(b_idx) == 0:
                continue
            b_texts = [texts[int(i)] for i in b_idx]
            b_cand = cand[b_idx, :k_val]
            assert (b_cand >= 0).all() and (b_cand < n_cls).all(), f"invalid cand k={k_val}"
            scores = atlas.score_candidate_classes(
                core, tok, b_texts, b_cand, bs=args.bs, max_len=args.max_len, amp_dtype=amp
            )
            b_arr = scores[args.variant].astype(np.float32)
            assert np.isfinite(b_arr).all(), f"ATLAS fold {k} k={k_val} non-finite scores"
            arr[b_idx, :k_val] = b_arr
            bucket_counts[k_val] = int(len(b_idx))
        out_dict[f"fold{k}"] = arr
        if k == 0 and probe_texts:
            cand_all = np.broadcast_to(np.arange(n_cls, dtype=np.int64), (len(probe_texts), n_cls))
            pscores = atlas.score_candidate_classes(
                core, tok, probe_texts, cand_all, bs=args.bs, max_len=args.max_len, amp_dtype=amp
            )
            parr = pscores[args.variant].astype(np.float32)
            assert np.isfinite(parr).all(), "ATLAS fold 0 non-finite probe scores"
            out_dict["probe_fold0"] = parr
        tmp_p = f"{args.out_npz}.tmp.npz"
        np.savez(tmp_p, **out_dict)
        os.replace(tmp_p, args.out_npz)
        print(
            f"[atlas gpu={args.gpu}] fold {k} done: {arr.shape} buckets={bucket_counts}",
            flush=True,
        )


if __name__ == "__main__":
    main()
'''

ATLAS_ADAPTIVE_SETUP_CODE = """
ATLAS_W, ATLAS_ALPHA, ATLAS_COVER, ATLAS_TOPK, ATLAS_VARIANT = {weight}, {alpha}, {cover}, {topk}, {variant!r}
ATLAS_ADAPTIVE_BUDGET, ATLAS_THR_EASY, ATLAS_Q_APS, ATLAS_MAX_MEAN_PASSES = {adaptive_budget}, {thr_easy}, {q_aps}, {max_mean_passes}
ATLAS_WORK = Path('/kaggle/temp/atlas')
ATLAS_WORK.mkdir(parents=True, exist_ok=True)
"""

ATLAS_ADAPTIVE_STAGE_CODE = """
import signal
import subprocess
import sys


def _adaptive_ks_np(base_lp, thr_easy, q_aps):
    if len(base_lp) == 0:
        return np.zeros(0, dtype=np.int64)
    probs = np.exp(base_lp)
    top1_p = probs.max(axis=1)
    sorted_p = -np.sort(-probs, axis=1)
    cum_p = np.cumsum(sorted_p, axis=1)
    k_raw = np.argmax(cum_p >= q_aps, axis=1) + 1
    ks = np.where(
        top1_p > thr_easy,
        0,
        np.where(k_raw <= 2, 2, np.where(k_raw <= 3, 3, np.where(k_raw <= 4, 4, 6))),
    )
    return ks.astype(np.int64)


def _cap_q_aps(base_lp, thr_easy, q_aps, max_mean_passes):
    ks = _adaptive_ks_np(base_lp, thr_easy, q_aps)
    mean_p = float(ks.mean()) if len(ks) else 0.0
    if mean_p <= max_mean_passes:
        return float(q_aps), ks, False
    lo_q, hi_q = 0.0, float(q_aps)
    for _ in range(24):
        mid = 0.5 * (lo_q + hi_q)
        if float(_adaptive_ks_np(base_lp, thr_easy, mid).mean()) > max_mean_passes:
            hi_q = mid
        else:
            lo_q = mid
    ks_cap = _adaptive_ks_np(base_lp, thr_easy, lo_q)
    # If >max_mean_passes/2 of rows have top1_p <= thr_easy, q_aps=0 hits the k>=2 floor;
    # keep only the max_active hardest rows at k=2 so mean passes/row <= max_mean_passes always.
    if len(ks_cap) and float(ks_cap.mean()) > max_mean_passes:
        top1_p = np.exp(base_lp).max(axis=1)
        max_active = int(np.floor(max_mean_passes * len(base_lp) / 2.0))
        ks_cap = np.zeros(len(base_lp), dtype=np.int64)
        if max_active > 0:
            keep = np.argsort(top1_p, kind='stable')[:max_active]
            ks_cap[keep] = 2
    return float(lo_q), ks_cap, True


def atlas_stage(logp):
    t0 = time.time()
    meta_hits = sorted(glob.glob('/kaggle/input/**/atlas_4b_5fold/meta.json', recursive=True))
    assert meta_hits, f'Attach {ATLAS_KERNEL}; found {sorted(glob.glob("/kaggle/input/*/*", recursive=False))}'
    ckpt_dir = os.path.dirname(meta_hits[0])
    meta = json.loads(open(meta_hits[0]).read())
    assert meta['labels'] == list(CLASSES), 'ATLAS label order differs from CLASSES'

    bases = []
    for cp in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):
        if 'embedding' in cp.lower():
            continue
        try:
            c = json.load(open(cp))
        except Exception:
            continue
        if (
            c.get('model_type') == 'qwen3'
            and c.get('hidden_size') == 2560
            and c.get('num_hidden_layers') == 36
        ):
            bases.append(os.path.dirname(cp))
    assert bases, 'Attach qwen-lm/qwen-3/Transformers/4b-base/1 for ATLAS-4B'
    base_dir = bases[0]

    reserve = GLM_SAFETY * (GLM_FIXED_S + GLM_PER_PASSAGE_S * max(1, round(GLM_COVER * len(test))))
    deadline = T_START + DEADLINE_S - reserve
    left = deadline - t0
    if left < 180.0:
        print(f'ATLAS stage skipped: only {left:.0f}s before GLM reserve', flush=True)
        return None

    q_used, ks, was_capped = _cap_q_aps(
        logp, ATLAS_THR_EASY, ATLAS_Q_APS, ATLAS_MAX_MEAN_PASSES
    )
    mean_p = float(ks.mean()) if len(ks) else 0.0
    hist = {int(k): int((ks == k).sum()) for k in (0, 2, 3, 4, 6)}
    print(
        f'ATLAS A3b gating: thr_easy={ATLAS_THR_EASY:.4f}, q_aps={ATLAS_Q_APS:.4f}->'
        f'{q_used:.4f} (capped={was_capped}, max_mean={ATLAS_MAX_MEAN_PASSES:.2f}), '
        f'mean_passes={mean_p:.4f}, hist={hist}',
        flush=True,
    )
    if was_capped and mean_p > ATLAS_MAX_MEAN_PASSES:
        print(
            f'ATLAS A3b warning: even q_aps={q_used:.4f} gives mean_passes={mean_p:.4f} > '
            f'{ATLAS_MAX_MEAN_PASSES:.2f} (uncertain rows require k>=2); deadline reserve guards runtime',
            flush=True,
        )

    sel = np.flatnonzero(ks > 0)
    ks_sel = ks[sel]
    n_sel = len(sel)
    if n_sel > 0:
        cand_full = np.argsort(-logp[sel], axis=1, kind='stable')[:, :6].astype(np.int64)
        for _kv in (2, 3, 4):
            cand_full[ks_sel == _kv, _kv:] = -1
        sel_texts = test.text.fillna('').astype(str).to_numpy()[sel].tolist()
    else:
        cand_full = np.zeros((0, 6), dtype=np.int64)
        sel_texts = []

    if n_sel == 0 and RERUN:
        print('ATLAS stage: all rows gated to k=0; returning base logp unchanged', flush=True)
        return logp.copy()

    probe_texts = []
    probe_want = None
    if not RERUN:
        oof_p = os.path.join(ckpt_dir, 'oof_atlas_scores.parquet')
        assert os.path.exists(oof_p), f'Missing {oof_p} for commit replay check'
        oof_df = pd.read_parquet(oof_p)
        oof_df['id'] = oof_df['id'].astype(str)
        f0 = oof_df[oof_df['fold'] == 0].copy()
        tr_map = dict(zip(train.id.astype(str), train.text.fillna('').astype(str)))
        f0 = f0[f0['id'].isin(tr_map)].iloc[:24]
        assert len(f0) >= 8, f'Too few Fold-0 probe rows: {len(f0)}'
        probe_texts = [tr_map[i] for i in f0['id']]
        probe_want = f0[[f'{ATLAS_VARIANT}__{c}' for c in CLASSES]].to_numpy(dtype=np.float64)

    if 'torch' in globals() and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()

    in_npz = ATLAS_WORK / 'atlas_in.npz'
    np.savez(
        in_npz,
        texts=np.asarray(sel_texts, dtype=np.str_),
        cand=cand_full.astype(np.int64),
        ks=ks_sel.astype(np.int64),
        labels=np.asarray(list(CLASSES), dtype=np.str_),
        probe_texts=np.asarray(probe_texts, dtype=np.str_),
    )

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus >= 2:
        specs = [(0, '0,1,2'), (1, '3,4')]
    else:
        specs = [(0 if n_gpus == 1 else -1, '0,1,2,3,4')]

    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    procs = []
    out_files = []
    for gpu, flist in specs:
        out_p = ATLAS_WORK / f'atlas_out_g{gpu}.npz'
        if out_p.exists():
            out_p.unlink()
        cmd = [
            sys.executable, '-u', str(ATLAS_WORK / 'atlas_worker.py'),
            '--base', base_dir,
            '--ckpt-dir', ckpt_dir,
            '--in-npz', str(in_npz),
            '--out-npz', str(out_p),
            '--folds', flist,
            '--gpu', str(gpu),
            '--bs', str(int(meta['cfg'].get('eval_bs', 16))),
            '--max-len', str(int(meta['cfg'].get('max_len', 384))),
            '--variant', ATLAS_VARIANT,
        ]
        p = subprocess.Popen(cmd, env=env, start_new_session=True)
        procs.append((gpu, flist, p, out_p))
        out_files.append(out_p)

    def _stop_all():
        for _, _, p, _ in procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except Exception:
                    pass
        for _, _, p, _ in procs:
            if p.poll() is None:
                try:
                    p.wait(timeout=15)
                except Exception:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except Exception:
                        pass
                    p.wait()

    codes = {}
    try:
        for gpu, flist, p, _ in procs:
            rem = max(30.0, deadline - time.time())
            codes[gpu] = p.wait(timeout=rem)
    except subprocess.TimeoutExpired:
        _stop_all()
        print('ATLAS stage hit deadline reserve; merging completed folds', flush=True)
    except BaseException:
        _stop_all()
        raise

    fold_arrs = []
    completed_folds = []
    probe_got = None
    for out_p in out_files:
        if not out_p.exists():
            continue
        with np.load(out_p, allow_pickle=False) as z:
            for k in range(5):
                key = f'fold{k}'
                if key in z:
                    arr = z[key].astype(np.float64)
                    if arr.shape == (n_sel, 6):
                        _ok = True
                        for _kv in (2, 3, 4, 6):
                            _br = np.flatnonzero(ks_sel == _kv)
                            if len(_br) and not np.isfinite(arr[_br, :_kv]).all():
                                _ok = False
                                break
                        if _ok:
                            fold_arrs.append(arr)
                            completed_folds.append(k)
            if 'probe_fold0' in z:
                probe_got = z['probe_fold0'].astype(np.float64)

    assert fold_arrs, f'ATLAS stage finished no valid folds (codes={codes})'
    if not RERUN:
        assert sorted(completed_folds) == [0, 1, 2, 3, 4], f'Incomplete commit ATLAS folds: {completed_folds}'
        if probe_want is not None:
            assert probe_got is not None and probe_got.shape == probe_want.shape
            g_c = probe_got - probe_got.mean(axis=1, keepdims=True)
            w_c = probe_want - probe_want.mean(axis=1, keepdims=True)
            gap = np.abs(g_c - w_c)
            same_top = float((g_c.argmax(1) == w_c.argmax(1)).mean())
            mean_gap, max_gap = float(gap.mean()), float(gap.max())
            ok = max_gap < 0.05 and same_top >= 0.90
            info = {
                'status': 'OK' if ok else 'MISMATCH',
                'rows': int(len(probe_want)),
                'same_top': round(same_top, 4),
                'mean_gap': round(mean_gap, 4),
                'max_gap': round(max_gap, 4),
                'variant': ATLAS_VARIANT,
            }
            if 'replay_save' in globals():
                replay_save('atlas_4b_fold0', info)
            print(f'REPLAY {info["status"]} atlas_4b_fold0: {info}', flush=True)
            assert ok, f'ATLAS Fold-0 probe check failed: {info}'

    out = logp.copy()
    if n_sel > 0:
        ll_mean = np.mean(fold_arrs, axis=0)
        for _kv in (2, 3, 4, 6):
            _br = np.flatnonzero(ks_sel == _kv)
            if not len(_br):
                continue
            _cols = cand_full[_br, :_kv]
            _sub = ATLAS_ALPHA * (
                ll_mean[_br, :_kv] - ll_mean[_br, :_kv].mean(axis=1, keepdims=True)
            )
            out[sel[_br][:, None], _cols] += ATLAS_W * _sub
    print(
        f'ATLAS stage (A3b): {len(completed_folds)}/5 folds ({ATLAS_VARIANT}) scored {n_sel} rows '
        f'(mean_passes={mean_p:.4f}) in {time.time() - t0:.0f}s (codes={codes})',
        flush=True,
    )
    return log_softmax(out)


try:
    logp_atlas = atlas_stage(logp)
except Exception as e:
    if not RERUN:
        raise
    logp_atlas = None
    print(f'ATLAS stage failed; blend continues without it: {e!r}', flush=True)
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
if logp_atlas is not None:
    before = submission.model.to_numpy()
    logp = logp_atlas
    submission = write_submission(logp)
    print(
        f'the ATLAS-4B reranker changed {(submission.model.to_numpy() != before).sum()} predictions',
        flush=True,
    )
"""


# Verified 5-fold nested mean parameters for A3a (Shrinkage-Anchored Bayesian Hierarchical Stacker)
# Exact match to reports/tier_a_combined_eval.json (0.7602 TF-IDF / 0.6951 NLL / 0.7424 plain / 0.7462 drifted).
_STACKER_NAMES = ["svm", "mbert", "q14", "gemma4", "q8", "wemm4"]
_STACKER_W_PRIOR = [0.1176, 0.14, 0.16375, 0.16375, 0.4203, 0.2254]
_STACKER_MS_TF = {
    "b": [
        [-0.006639, -0.003568, 0.007429, -0.012136],
        [-0.007008, 0.016065, -0.010179, 0.013158],
        [-0.017712, -0.006009, -0.00245, 0.004895],
        [-0.001175, -0.013835, 0.000197, 0.002004],
        [0.029092, 0.070661, 0.004827, -0.012706],
        [0.00843, -0.006124, 0.005446, -0.000815],
        [-0.011009, 0.011713, -0.005903, 0.009641],
        [-0.093142, 0.104707, -0.08242, 0.041314],
    ],
    "lo": [3.688879, 0.003401, 0.008812],
    "hi": [5.514102, 2.066509, 0.999552],
    "mu": [4.609102, 0.801547, 0.541011],
    "sd": [0.52174, 0.554519, 0.349632],
}
_STACKER_MS_P = {
    "b": [
        [-0.002259, -0.00474, 0.013345, -0.015416],
        [0.006411, 0.014512, -0.003673, 0.003615],
        [-0.004102, -0.007086, 0.009129, -0.005909],
        [0.013759, -0.016984, 0.012438, -0.005532],
        [-0.04288, 0.077899, -0.013421, 0.007214],
        [-0.030122, 0.007169, -0.009475, 0.008763],
        [-0.00941, 0.015611, -0.00389, 0.002459],
        [-0.088484, 0.101194, -0.084962, 0.041534],
    ],
    "lo": [3.688879, 0.00385, 0.006951],
    "hi": [5.514102, 2.036981, 0.999489],
    "mu": [4.609102, 0.81428, 0.531221],
    "sd": [0.52174, 0.55051, 0.349251],
}
STACKER_PARAMS: dict[tuple[float, str], dict] = {
    (0.05, "tfidf"): {
        "sigma": 0.05,
        "mode": "tfidf",
        "names": _STACKER_NAMES,
        "w_prior": _STACKER_W_PRIOR,
        "params": {"tfidf": _STACKER_MS_TF},
    },
    (0.05, "plain"): {
        "sigma": 0.05,
        "mode": "plain",
        "names": _STACKER_NAMES,
        "w_prior": _STACKER_W_PRIOR,
        "params": {"plain": _STACKER_MS_P},
    },
    (0.05, "routed"): {
        "sigma": 0.05,
        "mode": "routed",
        "names": _STACKER_NAMES,
        "w_prior": _STACKER_W_PRIOR,
        "params": {"tfidf": _STACKER_MS_TF, "plain": _STACKER_MS_P},
    },
}

STACKER_CAPTURE_INIT_CODE = """
STAGE_CAPTURES = {
    'members': {
        'svm': log_softmax(svm_scores * T_SVM),
        **({'q14': log_softmax(lora_logits['lora_out_14b_full'])} if 'lora_logits' in globals() and 'lora_out_14b_full' in lora_logits else {}),
        **({'mbert': log_softmax(mbert_logp)} if MBERT_WEIGHT > 0 and 'mbert_logp' in globals() else {}),
    },
    'base_lp': None,
    'at_delta': None,
    'glm_eff': None,
    'atlas_ok': False,
    'glm_ok': False,
}
"""

STACKER_STAGE_CODE = """
def apply_stacker(base_lp, members, at_delta, glm_eff, words, groups, cfg):
    p_b = np.exp(base_lp)
    ent = -(p_b * base_lp).sum(axis=1)
    top2 = -np.partition(-p_b, 1, axis=1)[:, :2]
    w_safe = np.clip(np.asarray(words, dtype=np.float64), 1.0, None)
    feats = np.column_stack([np.log(w_safe), ent, top2[:, 0] - top2[:, 1]])
    names = cfg['names']
    w_prior = np.asarray(cfg['w_prior'], dtype=np.float64)
    lp_stack = np.stack([members[m] for m in names], axis=0)
    n_base = len(names)

    def _eval_subset(mask, sp):
        lo = np.asarray(sp['lo'], dtype=np.float64)
        hi = np.asarray(sp['hi'], dtype=np.float64)
        mu = np.asarray(sp['mu'], dtype=np.float64)
        sd = np.asarray(sp['sd'], dtype=np.float64)
        b = np.asarray(sp['b'], dtype=np.float64)
        z = (np.clip(feats[mask], lo, hi) - mu) / sd
        x4 = np.column_stack([np.ones(int(mask.sum())), z])
        sc = np.exp(np.clip(x4 @ b.T, -2.0, 2.0))
        sb = sc[:, :n_base] * w_prior[None, :]
        o = (sb.T[:, :, None] * lp_stack[:, mask, :]).sum(axis=0)
        o = o + sc[:, n_base:n_base + 1] * at_delta[mask]
        o = o + sc[:, n_base + 1:n_base + 2] * glm_eff[mask]
        return o, sc

    mode = cfg['mode']
    sc_all = np.empty((len(words), n_base + 2), dtype=np.float64)
    if mode == 'routed':
        cnt = np.bincount(groups)
        # Match native_q8.py's centered-head eligibility gate (group size in 2..18).
        in_grp = (cnt[groups] >= 2) & (cnt[groups] <= 18)
        out = np.empty_like(base_lp)
        for mask, pk in ((in_grp, 'tfidf'), (~in_grp, 'plain')):
            if mask.any():
                out[mask], sc_all[mask] = _eval_subset(mask, cfg['params'][pk])
    else:
        mask_all = np.ones(len(words), dtype=bool)
        out, sc_all = _eval_subset(mask_all, cfg['params'][mode])
    return log_softmax(out), sc_all


def stacker_stage():
    if len(test) == 0:
        print('A3a stacker skipped: empty test set', flush=True)
        return None
    missing = [m for m in STACKER_CFG['names'] if m not in STAGE_CAPTURES['members']]
    if missing:
        msg = f'A3a stacker skipped: missing base member capture(s) {missing}'
        if not RERUN:
            raise RuntimeError(msg)
        print(msg, flush=True)
        return None
    if not STAGE_CAPTURES['atlas_ok'] or STAGE_CAPTURES['base_lp'] is None or STAGE_CAPTURES['at_delta'] is None:
        msg = 'A3a stacker skipped: ATLAS stage failed or was skipped'
        if not RERUN:
            raise RuntimeError(msg)
        print(msg, flush=True)
        return None
    if not STAGE_CAPTURES['glm_ok'] or STAGE_CAPTURES['glm_eff'] is None:
        msg = 'A3a stacker skipped: GLM stage failed or was skipped'
        if not RERUN:
            raise RuntimeError(msg)
        print(msg, flush=True)
        return None
    want_shape = (len(test), len(CLASSES))
    for k, arr in (
        ('base_lp', STAGE_CAPTURES['base_lp']),
        ('at_delta', STAGE_CAPTURES['at_delta']),
        ('glm_eff', STAGE_CAPTURES['glm_eff']),
        *[(m, STAGE_CAPTURES['members'][m]) for m in STACKER_CFG['names']],
    ):
        if arr.shape != want_shape or not np.isfinite(arr).all():
            msg = f'A3a stacker skipped: invalid/non-finite capture {k} shape={arr.shape}'
            if not RERUN:
                raise RuntimeError(msg)
            print(msg, flush=True)
            return None
    words_te = np.array(
        [len(t.split()) for t in test.text.fillna('').astype(str)], dtype=np.float64
    )
    out, scales = apply_stacker(
        STAGE_CAPTURES['base_lp'],
        STAGE_CAPTURES['members'],
        STAGE_CAPTURES['at_delta'],
        STAGE_CAPTURES['glm_eff'],
        words_te,
        GROUPS,
        STACKER_CFG,
    )
    if not np.isfinite(out).all():
        msg = 'A3a stacker produced non-finite log-probabilities'
        if not RERUN:
            raise RuntimeError(msg)
        print(msg, flush=True)
        return None
    term_names = [*STACKER_CFG['names'], 'atlas', 'glm']
    stats = {
        nm: [round(float(scales[:, j].min()), 3), round(float(scales[:, j].mean()), 3), round(float(scales[:, j].max()), 3)]
        for j, nm in enumerate(term_names)
    }
    print(f"A3a stacker (mode={STACKER_CFG['mode']}, sigma={STACKER_CFG['sigma']}): scales [min,mean,max]={stats}", flush=True)
    return out


logp_stack = None
try:
    logp_stack = stacker_stage()
except Exception as e:
    if not RERUN:
        raise
    print(f'A3a stacker failed; submission stays at previous checkpoint: {e!r}', flush=True)
if logp_stack is not None:
    before = submission.model.to_numpy()
    submission = write_submission(logp_stack)
    print(f'A3a stacker changed {(submission.model.to_numpy() != before).sum()} predictions', flush=True)
    print(submission.model.value_counts().to_string())
"""


def stacker_cells(stacker_cfg: dict) -> list:
    """Shrinkage-anchored Bayesian hierarchical stacker (A3a), after glm_stage."""
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    return [
        md(
            "## A3a Shrinkage-Anchored Bayesian Hierarchical Stacker\n\n"
            f"Scales each calibrated base member (`{', '.join(stacker_cfg['names'])}`), "
            f"`at_delta`, and `glm_eff` as a regularized log-linear function of clamped "
            f"`[log_words, entropy, margin]` (`sigma={stacker_cfg['sigma']}`, "
            f"`mode={stacker_cfg['mode']}`). Skips cleanly if any required stage failed or was skipped."
        ),
        code(f"STACKER_CFG = {stacker_cfg!r}\n"),
        code(STACKER_STAGE_CODE.strip() + "\n"),
    ]


def _inject_capture_hooks(cells: list, stage_kind: str) -> list:
    """Add STAGE_CAPTURES hooks inside generated stage cells ONLY when A3a stacker is enabled."""
    out = []
    for c in cells:
        if c["cell_type"] != "code":
            out.append(c)
            continue
        src = c["source"]
        if stage_kind == "native" and "return log_softmax(logp + spec['weight']" in src:
            old_ret = (
                "    lp_mean = log_softmax(lp.mean(0) / spec.get('temp', 1.0))\n"
                "    return log_softmax(logp + spec['weight'] * np.where(z['finite'][:nt, None], lp_mean, 0.0))"
            )
            new_ret = (
                "    lp_mean = log_softmax(lp.mean(0) / spec.get('temp', 1.0))\n"
                "    _m_lp = np.where(z['finite'][:nt, None], lp_mean, 0.0)\n"
                "    STAGE_CAPTURES['members'][name] = _m_lp\n"
                "    return log_softmax(logp + spec['weight'] * _m_lp)"
            )
            assert old_ret in src, "native capture hook anchor not found"
            src = src.replace(old_ret, new_ret, 1)
            old_skip = "    if logp_native is None:\n        print(f'{name} stage skipped or failed: not run', flush=True)"
            new_skip = (
                "    if logp_native is None:\n"
                "        STAGE_CAPTURES['members'].pop(name, None)\n"
                "        print(f'{name} stage skipped or failed: not run', flush=True)"
            )
            assert old_skip in src, "native skip hook anchor not found"
            src = src.replace(old_skip, new_skip, 1)
        elif stage_kind == "late_lora" and "member = log_softmax(np.mean(logps, axis=0))" in src:
            old_ret = (
                "    member = log_softmax(np.mean(logps, axis=0))\n"
                "    return log_softmax(logp + spec['share'] * (member - log_softmax(lora_logits[spec['source']])))"
            )
            new_ret = (
                "    member = log_softmax(np.mean(logps, axis=0))\n"
                "    _cap_k = 'gemma4' if name == 'lora_out_gemma4_12b_step4' else name\n"
                "    STAGE_CAPTURES['members'][_cap_k] = member\n"
                "    return log_softmax(logp + spec['share'] * (member - log_softmax(lora_logits[spec['source']])))"
            )
            assert old_ret in src, "late_lora capture hook anchor not found"
            src = src.replace(old_ret, new_ret, 1)
            old_skip = "    if logp_late is None:\n        print(f\"{name} stage skipped or failed: {spec['source']} keeps its whole weight\", flush=True)"
            new_skip = (
                "    if logp_late is None:\n"
                "        STAGE_CAPTURES['members'].pop('gemma4' if name == 'lora_out_gemma4_12b_step4' else name, None)\n"
                "        print(f\"{name} stage skipped or failed: {spec['source']} keeps its whole weight\", flush=True)"
            )
            assert old_skip in src, "late_lora skip hook anchor not found"
            src = src.replace(old_skip, new_skip, 1)
        elif stage_kind == "atlas" and "if logp_atlas is not None:" in src:
            old_ok = (
                "if logp_atlas is not None:\n"
                "    before = submission.model.to_numpy()\n"
                "    logp = logp_atlas"
            )
            new_ok = (
                "if logp_atlas is not None:\n"
                "    STAGE_CAPTURES['base_lp'] = logp.copy()\n"
                "    STAGE_CAPTURES['at_delta'] = logp_atlas - logp\n"
                "    STAGE_CAPTURES['atlas_ok'] = True\n"
                "    before = submission.model.to_numpy()\n"
                "    logp = logp_atlas"
            )
            assert old_ok in src, "atlas capture hook anchor not found"
            src = src.replace(old_ok, new_ok, 1)
        elif stage_kind == "glm" and "out[sel[ok]] = log_softmax(" in src:
            old_d = (
                "    out[sel[ok]] = log_softmax(\n"
                "        out[sel[ok]] + glm_log_delta(member, x[ok], GLM_WEIGHT, GLM_W18, llr_cap=GLM_LLR_CAP)\n"
                "    )"
            )
            new_d = (
                "    _d_glm_ok = glm_log_delta(member, x[ok], GLM_WEIGHT, GLM_W18, llr_cap=GLM_LLR_CAP)\n"
                "    _g_eff = np.zeros_like(logp)\n"
                "    _g_eff[sel[ok]] = _d_glm_ok\n"
                "    STAGE_CAPTURES['glm_eff'] = _g_eff\n"
                "    out[sel[ok]] = log_softmax(out[sel[ok]] + _d_glm_ok)"
            )
            assert old_d in src, "glm capture hook anchor not found"
            src = src.replace(old_d, new_d, 1)
            old_ok = "if logp_glm is not None:\n    before = submission.model.to_numpy()"
            new_ok = (
                "if logp_glm is not None:\n"
                "    STAGE_CAPTURES['glm_ok'] = True\n"
                "    before = submission.model.to_numpy()"
            )
            assert old_ok in src, "glm ok hook anchor not found"
            src = src.replace(old_ok, new_ok, 1)
        out.append(nbf.v4.new_code_cell(src))
    return out


# ------------------------------------------------- V27: extra ATLAS rerankers (ws12, 2026-12-19)

# Static facts of each extra reranker; the CLI (--atlas8b-*, --llama3b-*) adds weight, alpha,
# mode, cover, top-k, variant, folds and the stage budget. Each one's inputs are found by a
# specific glob: the training output folder name (out_leaf, with every fold it scores) and a base
# model matched on shape AND path tokens, never shape alone (Qwen3-Embedding-8B has
# Qwen3-8B-Base's shape: AGENTS.md, find_base). sec_per_pass is the time-guard estimate of one
# passage x candidate x fold on one worker: measured for Qwen-4B (0.1291) and Llama-3B (0.0949,
# reports/tier_b1_llama3b_eval.json); for the 8B split over both T4s, from ws01's measured
# ~103 min (replace) / ~144 min (average, with ATLAS-4B) at top4_budget40 on 4,000 rows.
RERANKERS = {
    "atlas8b": {
        "title": "ATLAS-8B (Qwen3-8B-Base, GenCE)",
        "kernel": "muhammadkemalhanan/ntl-atlas-qwen8b-gence-5fold",
        "model": "qwen-lm/qwen-3/Transformers/8b-base/1",
        "out_leaf": "atlas_qwen8b_gence_5fold",
        "base_spec": {"model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36},
        "base_path_has": ["8b-base"],
        "split": True,  # 16.4 GB in fp16: one worker over both T4s, folds in turn
        "sec_per_pass": 0.18,
        "load_s": 300.0,
    },
    "llama3b": {
        "title": "ATLAS Llama-3.2-3B SimPO",
        "kernel": "muhammadkemalhanan/ntl-atlas-llama3b-simpo-5fold",
        "model": "hark99/unsloth-llama-3-2-3b/Transformers/default/1",
        "out_leaf": "atlas_llama3b_simpo_5fold",
        "base_spec": {"model_type": "llama", "hidden_size": 3072, "num_hidden_layers": 28},
        "base_path_has": ["llama-3-2-3b"],
        "split": False,  # one worker per T4, folds shared out like ATLAS-4B's
        "sec_per_pass": 0.0949,
        "load_s": 120.0,
    },
}
RERANK_MODES = ("replace", "average", "second")

RERANK_WORKER_SOURCE = '''
"""Standalone worker scoring candidate classes with one V27 ATLAS reranker's folds.

``--split`` puts a model too large for one T4 (Qwen3-8B-Base, 16.4 GB in fp16) over both GPUs."""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import atlas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="rerank")
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--in-npz", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--variant", default="clipped_ll")
    ap.add_argument("--split", action="store_true")
    args = ap.parse_args()

    meta = json.loads(open(os.path.join(args.ckpt_dir, "meta.json")).read())
    cfg = meta["cfg"]
    in_z = np.load(args.in_npz, allow_pickle=False)
    in_labels = in_z["labels"].astype(str).tolist()
    assert meta["labels"] == in_labels, "reranker label order differs from blend CLASSES"
    texts = in_z["texts"].astype(str).tolist()
    cand = in_z["cand"].astype(np.int64)
    probe_texts = in_z["probe_texts"].astype(str).tolist() if "probe_texts" in in_z else []

    if args.gpu >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        dev = torch.device(f"cuda:{args.gpu}")
        amp = (
            torch.bfloat16
            if torch.cuda.get_device_capability(args.gpu)[0] >= 8
            else torch.float16
        )
    else:
        dev = torch.device("cpu")
        amp = torch.float32
    dev2 = None
    if args.split and dev.type == "cuda" and torch.cuda.device_count() >= 2:
        dev2 = torch.device("cuda:1")

    t_load = time.time()
    tok = atlas.load_atlas_tokenizer(args.base)
    lm = atlas.load_causal_lm(args.base, dtype=amp, device=dev, ckpt=False, device2=dev2)
    core = atlas.AtlasLikelihoodModel(
        lm,
        n_classes=len(in_labels),
        n_prefix=int(cfg["n_prefix"]),
        r=int(cfg["r"]),
        alpha=float(cfg["alpha"]),
        dropout=0.0,
        chunk_size=int(cfg["chunk_size"]),
        clip_tok_nll=float(cfg["clip_tok_nll"]),
    )
    print(f"[{args.name} gpu={args.gpu}] loaded in {time.time() - t_load:.0f} s", flush=True)

    out_dict = {}
    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    n_cls = len(in_labels)
    for k in folds:
        t_fold = time.time()
        atlas.load_atlas_checkpoint(core, os.path.join(args.ckpt_dir, f"fold{k}"))
        scores = atlas.score_candidate_classes(
            core, tok, texts, cand, bs=args.bs, max_len=args.max_len, amp_dtype=amp
        )
        arr = scores[args.variant].astype(np.float32)
        assert np.isfinite(arr).all(), f"{args.name} fold {k} non-finite candidate scores"
        out_dict[f"fold{k}"] = arr
        if k == 0 and probe_texts:
            cand_all = np.broadcast_to(np.arange(n_cls, dtype=np.int64), (len(probe_texts), n_cls))
            pscores = atlas.score_candidate_classes(
                core, tok, probe_texts, cand_all, bs=args.bs, max_len=args.max_len, amp_dtype=amp
            )
            parr = pscores[args.variant].astype(np.float32)
            assert np.isfinite(parr).all(), f"{args.name} fold 0 non-finite probe scores"
            out_dict["probe_fold0"] = parr
        tmp_p = f"{args.out_npz}.tmp.npz"
        np.savez(tmp_p, **out_dict)
        os.replace(tmp_p, args.out_npz)
        took = time.time() - t_fold
        print(
            f"[{args.name} gpu={args.gpu}] fold {k} done: {arr.shape} in {took:.0f} s "
            f"({took / max(1, arr.size):.4f} s a passage x candidate)",
            flush=True,
        )


if __name__ == "__main__":
    main()
'''

RERANK_SETUP_CODE = """
# V27 extra ATLAS rerankers, in order; each is a no-op when its inputs are missing in the rerun
RR_STAGES = {stages}
RR_WORK = Path('/kaggle/temp/rerank')
RR_WORK.mkdir(parents=True, exist_ok=True)
RR_INPUT_ROOT = '/kaggle/input'
"""

# the blend before any ATLAS reranker: the extra rerankers pick their rows and candidates from it,
# as ATLAS-4B does, and 'average' mode rescales what the rerankers before them added to it
RERANK_PRE_CODE = """
LOGP_PRE_ATLAS = logp.copy()  # V27: the blend before the ATLAS rerankers
"""

RERANK_STAGE_CODE = """
import signal
import subprocess
import sys


def rr_find_ckpt(cfg):
    # the training output: <out_leaf>/meta.json next to a folder for every fold it scores
    pat = f"{RR_INPUT_ROOT}/**/{cfg['out_leaf']}/meta.json"
    hits = [h for h in sorted(glob.glob(pat, recursive=True))
            if all(os.path.isdir(os.path.join(os.path.dirname(h), f'fold{k}')) for k in cfg['folds'])]
    if not hits:
        return None
    pref = [h for h in hits if cfg['kernel'].split('/')[-1] in h] or hits
    if len(hits) > 1:
        print(f"{cfg['name']}: {len(hits)} checkpoint folders match, using {pref[0]}: {hits}", flush=True)
    return os.path.dirname(pref[0])


def rr_base_ok(cfg, d):
    # shape AND path tokens: Qwen3-Embedding-8B has Qwen3-8B-Base's shape (see find_base)
    low = str(d).lower()
    if 'embedding' in low or any(t not in low for t in cfg['base_path_has']):
        return False
    try:
        c = json.load(open(os.path.join(d, 'config.json')))
    except Exception:
        return False
    return all(c.get(k) == v for k, v in cfg['base_spec'].items())


def rr_find_base(cfg, meta):
    # the folder the reranker was trained on, if mounted at the same place; else a search
    trained = meta.get('cfg', {}).get('base_dir')
    if trained and rr_base_ok(cfg, trained):
        return trained
    hits = [os.path.dirname(p) for p in sorted(glob.glob(f'{RR_INPUT_ROOT}/**/config.json', recursive=True))]
    hits = [d for d in hits if rr_base_ok(cfg, d)]
    if len(hits) > 1:
        print(f"{cfg['name']}: {len(hits)} base models match, using {hits[0]}: {hits}", flush=True)
    return hits[0] if hits else None


def rr_stage(logp, cfg):
    # logp with this reranker's delta (None: skipped, no inputs in the rerun, or no time)
    name, t0 = cfg['name'], time.time()
    if len(test) == 0:
        print(f'{name}: empty test set; stage skipped', flush=True)
        return None

    def _missing(msg):
        if not RERUN:
            raise FileNotFoundError(msg)
        print(f'{msg}; {name} stage skipped', flush=True)
        return None

    ckpt_dir = rr_find_ckpt(cfg)
    if ckpt_dir is None:
        return _missing(f"{name}: attach {cfg['kernel']} ({cfg['out_leaf']}/meta.json, folds {cfg['folds']})")
    meta = json.load(open(os.path.join(ckpt_dir, 'meta.json')))
    assert meta['labels'] == list(CLASSES), f'{name}: label order differs from CLASSES'
    base_dir = rr_find_base(cfg, meta)
    if base_dir is None:
        return _missing(f"{name}: attach the base model {cfg['model']} "
                        f"({cfg['base_spec']}, path with {cfg['base_path_has']})")

    # time guard: stop before the GLM reserve and within this stage's own budget
    reserve = GLM_SAFETY * (GLM_FIXED_S + GLM_PER_PASSAGE_S * max(1, round(GLM_COVER * len(test))))
    deadline = min(T_START + DEADLINE_S - reserve, t0 + 60.0 * cfg['max_min'])

    base_lp = globals().get('LOGP_PRE_ATLAS', logp)
    n_sel = min(len(test), max(1, round(cfg['cover'] * len(test))))
    topk = min(int(cfg['topk']), len(CLASSES))
    sel = np.argsort(np.exp(base_lp).max(axis=1), kind='stable')[:n_sel]
    cand = np.argsort(-base_lp[sel], axis=1, kind='stable')[:, :topk].astype(np.int64)
    sel_texts = test.text.fillna('').astype(str).to_numpy()[sel].tolist()

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    folds = [int(k) for k in cfg['folds']]
    if n_gpus >= 2 and not cfg['split']:
        half = (len(folds) + 1) // 2
        specs = [s for s in ((0, folds[:half]), (1, folds[half:])) if s[1]]
    else:
        specs = [(0 if n_gpus >= 1 else -1, folds)]
    per_fold = cfg['sec_per_pass'] * n_sel * topk
    left = deadline - time.time() - cfg['load_s']
    most = max(len(f) for _, f in specs)
    fit = most if per_fold <= 0 else int(left // per_fold)
    if fit < 1:
        print(f'{name} stage skipped: {left:.0f} s left in its budget, a fold takes about '
              f'{per_fold:.0f} s', flush=True)
        return None
    if fit < most:
        specs = [(g, f[:fit]) for g, f in specs]
        print(f'{name}: time for {fit} of {most} folds a worker', flush=True)
    want = sorted(k for _, f in specs for k in f)

    probe_texts, probe_want = [], None
    if not RERUN and 0 in want:
        oof_p = os.path.join(ckpt_dir, 'oof_atlas_scores.parquet')
        assert os.path.exists(oof_p), f'Missing {oof_p} for the commit replay check'
        oof_df = pd.read_parquet(oof_p)
        oof_df['id'] = oof_df['id'].astype(str)
        tr_map = dict(zip(train.id.astype(str), train.text.fillna('').astype(str)))
        f0 = oof_df[(oof_df['fold'] == 0) & oof_df['id'].isin(tr_map)].iloc[:24]
        assert len(f0) >= 8, f'{name}: too few fold-0 probe rows: {len(f0)}'
        probe_texts = [tr_map[i] for i in f0['id']]
        probe_want = f0[[f"{cfg['variant']}__{c}" for c in CLASSES]].to_numpy(dtype=np.float64)

    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
    in_npz = RR_WORK / f'{name}_in.npz'
    np.savez(
        in_npz,
        texts=np.asarray(sel_texts, dtype=np.str_),
        cand=cand,
        labels=np.asarray(list(CLASSES), dtype=np.str_),
        probe_texts=np.asarray(probe_texts, dtype=np.str_),
    )
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    procs = []
    for gpu, flist in specs:
        out_p = RR_WORK / f'{name}_out_g{gpu}.npz'
        if out_p.exists():
            out_p.unlink()
        cmd = [
            sys.executable, '-u', str(RR_WORK / 'rerank_worker.py'),
            '--name', name,
            '--base', str(base_dir),
            '--ckpt-dir', str(ckpt_dir),
            '--in-npz', str(in_npz),
            '--out-npz', str(out_p),
            '--folds', ','.join(str(k) for k in flist),
            '--gpu', str(gpu),
            '--bs', str(int(meta['cfg'].get('eval_bs', 16))),
            '--max-len', str(int(meta['cfg'].get('max_len', 384))),
            '--variant', cfg['variant'],
        ] + (['--split'] if cfg['split'] else [])
        procs.append((gpu, subprocess.Popen(cmd, env=env, start_new_session=True), out_p))

    def _stop_all():
        for _, p, _ in procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except Exception:
                    p.terminate()
        for _, p, _ in procs:
            if p.poll() is None:
                try:
                    p.wait(timeout=15)
                except Exception:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except Exception:
                        p.kill()
                    p.wait()

    codes = {}
    try:
        for gpu, p, _ in procs:
            codes[gpu] = p.wait(timeout=max(1.0, deadline - time.time()))
    except subprocess.TimeoutExpired:
        _stop_all()
        print(f'{name} stage reached its deadline; merging the folds done', flush=True)
    except BaseException:
        _stop_all()
        raise

    fold_arrs, done, probe_got = [], [], None
    for _, _, out_p in procs:
        if not out_p.exists():
            continue
        with np.load(out_p, allow_pickle=False) as z:
            for k in want:
                if f'fold{k}' in z:
                    arr = z[f'fold{k}'].astype(np.float64)
                    if arr.shape == (n_sel, topk) and np.isfinite(arr).all():
                        fold_arrs.append(arr)
                        done.append(k)
            if 'probe_fold0' in z:
                probe_got = z['probe_fold0'].astype(np.float64)
    if not fold_arrs:
        msg = f'{name} stage finished no valid folds (codes={codes})'
        if not RERUN:
            raise RuntimeError(msg)
        print(msg, flush=True)
        return None
    if not RERUN:
        assert sorted(done) == want, f'{name}: incomplete commit folds {sorted(done)} of {want}'
        if probe_want is not None:
            assert probe_got is not None and probe_got.shape == probe_want.shape
            g_c = probe_got - probe_got.mean(axis=1, keepdims=True)
            w_c = probe_want - probe_want.mean(axis=1, keepdims=True)
            gap = np.abs(g_c - w_c)
            same_top = float((g_c.argmax(1) == w_c.argmax(1)).mean())
            ok = float(gap.max()) < cfg['probe_max_gap'] and same_top >= cfg['probe_min_top']
            info = {'status': 'OK' if ok else 'MISMATCH', 'rows': int(len(probe_want)),
                    'same_top': round(same_top, 4), 'mean_gap': round(float(gap.mean()), 4),
                    'max_gap': round(float(gap.max()), 4), 'variant': cfg['variant']}
            if 'replay_save' in globals():
                replay_save(f'{name}_fold0', info)
            print(f"REPLAY {info['status']} {name}_fold0: {info}", flush=True)
            assert ok, f'{name}: fold-0 probe check failed: {info}'

    ll = np.mean(fold_arrs, axis=0)
    delta = np.zeros_like(logp)
    delta[sel[:, None], cand] = cfg['alpha'] * (ll - ll.mean(axis=1, keepdims=True))
    prev_ok = globals().get('logp_atlas') is not None
    if cfg['mode'] == 'average' and prev_ok:
        keep, w = 1.0 - cfg['mix'], cfg['mix'] * cfg['weight']
    else:  # 'second', 'replace', or 'average' with no ATLAS-4B result: this reranker alone
        keep, w = 1.0, cfg['weight']
    out = base_lp + keep * (logp - base_lp) + w * delta
    print(f"{name} stage ({cfg['mode']}, keep={keep:.4f}, w={w:.4f}): {len(done)} folds "
          f"{sorted(done)} ({cfg['variant']}) scored {n_sel}x{topk} in {time.time() - t0:.0f} s "
          f'(codes={codes})', flush=True)
    return log_softmax(out)


for _rr in RR_STAGES:
    try:
        logp_rr = rr_stage(logp, _rr)
    except Exception as e:
        if not RERUN:
            raise
        logp_rr = None
        print(f"{_rr['name']} stage failed; the blend continues without it: {e!r}", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if logp_rr is not None:
        before = submission.model.to_numpy()
        logp = logp_rr
        submission = write_submission(logp)
        print(f"the {_rr['name']} reranker changed {(submission.model.to_numpy() != before).sum()} "
              'predictions', flush=True)
"""


def rerank_cells(stages: list[dict]) -> list:
    """V27 extra ATLAS rerankers (``stages``, in order), after ATLAS-4B and before glm_stage."""
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    parts = [
        f"`{s['name']}` ({RERANKERS[s['name']]['title']}, mode `{s['mode']}`, "
        f"`w={s['weight']}`, `alpha={s['alpha']}`"
        + (f", `mix={s['mix']}`" if s["mode"] == "average" else "")
        + f", bottom {s['cover']:.0%} by max(p), top-{s['topk']}, folds {s['folds']}, "
        f"budget {s['max_min']} min)"
        for s in stages
    ]
    return [
        md(
            "## V27 extra ATLAS rerankers (copied from `name_that_llm/atlas.py`)\n\n"
            + "; ".join(parts)
            + ". Each picks its rows and candidates from the blend before the ATLAS rerankers, "
            "stops at the GLM reserve or its own budget (merging the folds done), and is skipped "
            "in the rerun when its inputs are missing or it fails. `replace` runs instead of "
            "ATLAS-4B; `average` gives ATLAS-4B `1 - mix` of its delta and this reranker "
            "`mix * w`; `second` adds `w` on top."
        ),
        code(RERANK_SETUP_CODE.format(stages=repr(stages)).strip() + "\n"),
        code("%%writefile /kaggle/temp/rerank/atlas.py\n" + module_body(atlas)),
        code(
            "%%writefile /kaggle/temp/rerank/rerank_worker.py\n"
            + RERANK_WORKER_SOURCE.strip()
            + "\n"
        ),
        code(RERANK_STAGE_CODE.strip() + "\n"),
    ]


def rerank_cfg(
    name: str,
    weight: float,
    mode: str,
    alpha: float,
    mix: float,
    cover: float,
    topk: int,
    variant: str,
    folds: str,
    max_min: float,
    sec_per_pass: float,
    probe_max_gap: float = 0.05,
) -> dict:
    """One extra reranker's stage settings from its CLI flags (validated)."""
    reg = RERANKERS[name]
    assert mode in RERANK_MODES, f"--{name}-mode must be one of {RERANK_MODES}, not {mode!r}"
    assert alpha > 0, f"give --{name}-alpha (the score temperature fitted out-of-fold)"
    assert variant in ("clipped_ll", "mean_ll", "sum_ll"), variant
    assert 0 < cover <= 1 and topk >= 2, (cover, topk)
    assert mode != "average" or 0 < mix <= 1, f"--{name}-mix must be in (0, 1]"
    fold_list = [int(k) for k in folds.split(",") if k.strip()]
    assert fold_list and set(fold_list) <= set(range(5)), folds
    assert len(set(fold_list)) == len(fold_list), folds
    assert max_min > 0, max_min
    return {
        "name": name,
        "mode": mode,
        "weight": float(weight),
        "alpha": float(alpha),
        "mix": float(mix),
        "cover": float(cover),
        "topk": int(topk),
        "variant": variant,
        "folds": fold_list,
        "max_min": float(max_min),
        "sec_per_pass": float(sec_per_pass if sec_per_pass > 0 else reg["sec_per_pass"]),
        "load_s": float(reg["load_s"]),
        "split": bool(reg["split"]),
        "kernel": reg["kernel"],
        "model": reg["model"],
        "out_leaf": reg["out_leaf"],
        "base_spec": dict(reg["base_spec"]),
        "base_path_has": list(reg["base_path_has"]),
        "probe_max_gap": float(probe_max_gap),
        "probe_min_top": 0.90,
    }


# ------------------------------------------------- V27: exact 6-adapter ensembles (no soup)

# --lora-ens6 NAME scores that member's full fit and five folds one by one and averages their
# log-probabilities (the exact ensemble the blend weights were fitted on) instead of the souped
# single pass. Soup and ensemble give the same top label on the speed bench, but differ in
# calibration; the exact ensemble costs about 6 passes (14B pipelined: about 0.089 s a passage an
# adapter, about 36 min for 4,000 passages; reports/lora_t4_speed_bench.json).
ENS6_MAIN_SOUP_OLD = "    use_soup = LORA_SOUP and not use_cent and len(LORA_ADAPTERS[name]) > 1\n"
ENS6_MAIN_SOUP_NEW = (
    "    use_soup = (LORA_SOUP and not use_cent and len(LORA_ADAPTERS[name]) > 1\n"
    "                and name not in LORA_ENS6)\n"
)
ENS6_MAIN_LOOP_OLD = (
    "        for adapter in LORA_ADAPTERS[name]:\n"
    "            assert json.load(open(f'{adapter}/meta.json'))['labels'] == list(CLASSES)\n"
    "            load_checkpoint(lora_model, adapter)\n"
)
ENS6_MAIN_GUARD = (
    "        for adapter in LORA_ADAPTERS[name]:\n"
    "            if name in LORA_ENS6 and logps and time.time() - T_START > LORA_ENS6_MAX_S:\n"
    "                print(f'{name}: exact-ensemble budget spent after {len(logps)} of '\n"
    "                      f'{len(LORA_ADAPTERS[name])} adapters', flush=True)\n"
    "__REPLAY_TRIM__"
    "                break\n"
    "            assert json.load(open(f'{adapter}/meta.json'))['labels'] == list(CLASSES)\n"
    "            load_checkpoint(lora_model, adapter)\n"
)
ENS6_REPLAY_TRIM = (
    "                probes = {k: v for k, v in probes.items() if k in {p[0] for p in pairs}}\n"
)
ENS6_LATE_SOUP_OLD = "    use_soup = globals().get('LORA_SOUP', False) and len(adapters) > 1\n"
ENS6_LATE_SOUP_NEW = (
    "    use_soup = (globals().get('LORA_SOUP', False) and len(adapters) > 1\n"
    "                and name not in globals().get('LORA_ENS6', ()))\n"
)


def _ens6_patch(src: str, old: str, new: str) -> str:
    assert src.count(old) == 1, f"ens6 anchor not found exactly once: {old!r}"
    return src.replace(old, new, 1)


# ------------------------------------------------- V27: presets and the blend-parameter JSON

# V25 (0.712 public), exactly as built (modeling/v26_verify.py V25_CLI_ARGS). V27 branches from it,
# not from V26 (0.704): A3b (--atlas-adaptive-budget) and A3a (--stacker-sigma) stay off.
V25_PARAMS = {
    "lora": ["lora_out_14b_full=0.3275"],
    "lora_temp": ["lora_out_14b_full=1.6615", "lora_out_gemma4_12b_step4=1.7678"],
    "late_lora": ["lora_out_gemma4_12b_step4=0.16375:lora_out_14b_full"],
    "pool_clean": True,
    "lora_soup": True,
    "lora_pipeline": True,
    "t_svm": 3.5298,
    "w_svm": 0.1176,
    "modernbert_w": 0.14,
    "modernbert_temp": 1.0797,
    "modernbert_dir": "modernbert_out",
    "groups": True,
    "group_embed": False,
    "centre_f": 0.0,
    "assign": False,
    "native_w": 0.4203,
    "native_temp": 1.0259,
    "wemm_w": 0.2254,
    "wemm_temp": 1.0411,
    "atlas_w": 0.25,
    "atlas_alpha": 41.96,
    "atlas_cover": 0.4,
    "atlas_topk": 4,
    "atlas_variant": "clipped_ll",
    "glm_cover": 0.3,
    "glm_weight": 1.25,
    "glm_c": 1.0,
    "glm_c18": 0.02,
    "glm_mode": "hybrid_rbf_svc",
    "glm_w18": 0.35,
    "glm_llr_cap": 2.0,
    "glm_prefix": "user-turn",
    "glm_features": "pb115",
    "balance": 0.0,
    "replay_rows": 24,
    "svm_check": True,
}
PRESETS = {
    "v25": V25_PARAMS,
    "v27": {**V25_PARAMS, "atlas_adaptive_budget": 0.0, "stacker_sigma": 0.0},
}

# --blend-params FILE (ws06 writes reports/v27_ws06_params.json):
#   {"schema": "ntl-v27-blend-params/1",       required, exact
#    "params": {"<main() parameter>": value},  required: the snake_case name of any CLI option
#    ...}                                      anything else (source, tag, gate, notes) is ignored
# Scalars take the option's type (float, int, bool, str, path). The repeatable options take a
# mapping: lora / lora_temp / lora_cent / lora_cent_temp {member: number}, late_lora {member:
# {"share": x, "source": member}} or {member: "x:source"}, lora_ens6 [member, ...].
# Precedence: built-in defaults < --preset < --blend-params < options given on the command line.
BLEND_PARAMS_SCHEMA = "ntl-v27-blend-params/1"
NOT_PARAMS = ("ctx", "path", "push_dir", "preset", "blend_params")
MAP_PARAMS = ("lora", "lora_temp", "lora_cent", "lora_cent_temp")


def load_blend_params(path: Path, signature: inspect.Signature) -> dict:
    """The ``params`` of a blend-parameter JSON as main() keyword values (validated)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    assert isinstance(doc, dict) and doc.get("schema") == BLEND_PARAMS_SCHEMA, (
        f"{path}: 'schema' must be {BLEND_PARAMS_SCHEMA!r}"
    )
    params = doc.get("params")
    assert isinstance(params, dict) and params, f"{path}: 'params' must be a non-empty object"
    out = {}
    for key, val in params.items():
        assert key in signature.parameters and key not in NOT_PARAMS, (
            f"{path}: unknown or forbidden parameter {key!r}"
        )
        if key in MAP_PARAMS:
            assert isinstance(val, dict), f"{path}: {key} must map member -> number"
            out[key] = [f"{k}={float(v)!r}" for k, v in val.items()]
        elif key == "late_lora":
            assert isinstance(val, dict), f"{path}: late_lora must map member -> share:source"
            out[key] = [
                f"{k}={float(v['share'])!r}:{v['source']}" if isinstance(v, dict) else f"{k}={v}"
                for k, v in val.items()
            ]
        elif key == "lora_ens6":
            assert isinstance(val, list) and all(isinstance(v, str) for v in val), key
            out[key] = list(val)
        else:
            want = signature.parameters[key].annotation
            if isinstance(val, bool) or want is bool:
                assert isinstance(val, bool) and want is bool, f"{path}: {key} type {val!r}"
                out[key] = val
            elif want is float:
                assert isinstance(val, (int, float)), f"{path}: {key} must be a number"
                out[key] = float(val)
            elif want is int:
                assert isinstance(val, int), f"{path}: {key} must be an integer"
                out[key] = val
            elif want is str:
                assert isinstance(val, str), f"{path}: {key} must be a string"
                out[key] = val
            else:  # paths: Path | None
                assert val is None or isinstance(val, str), f"{path}: {key} must be a path"
                out[key] = None if val is None else Path(val)
    return out


def resolve_params(ctx, preset: str, blend_params: Path | None) -> dict:
    """main()'s keyword values with ``preset`` and ``blend_params`` applied to every option not
    given on the command line."""
    sig = inspect.signature(main)
    params = {k: v for k, v in ctx.params.items() if k != "ctx"}
    for key, val in params.items():  # ctx.params holds paths as str and lists as tuples
        ann = sig.parameters[key].annotation
        if isinstance(val, str) and (ann is Path or ann == Path | None):
            params[key] = Path(val)
        elif isinstance(val, tuple):
            params[key] = list(val)
    over = {}
    if preset:
        assert preset in PRESETS, f"--preset must be one of {sorted(PRESETS)}"
        over.update(PRESETS[preset])
    if blend_params is not None:
        over.update(load_blend_params(blend_params, sig))
    for key, val in over.items():
        assert key in params, key
        src = ctx.get_parameter_source(key)
        if src is None or src.name != "COMMANDLINE":
            params[key] = val
    if preset == "v27":
        assert params["atlas_adaptive_budget"] == 0.0 and params["stacker_sigma"] == 0.0, (
            "V27 branches from V25 (0.712), not V26 (0.704): A3b and A3a stay off"
        )
    params["preset"], params["blend_params"] = "", None
    return params


# ------------------------------------------------- V27: alternative GLM GGUF segments


def load_glm_segments(path: Path) -> dict:
    """An alternative to kaggle_glm_features.SEGMENTS: {dataset ref: [[file name, bytes], ...]}.
    The names must start with flash_ or glm53_ (glm_inputs sorts them by that) and end in .gguf."""
    seg = json.loads(Path(path).read_text(encoding="utf-8"))
    assert isinstance(seg, dict) and seg, f"{path}: not a {{dataset: [[name, bytes], ...]}} map"
    names = []
    for ref, files in seg.items():
        assert isinstance(ref, str) and ref.count("/") == 1, f"{path}: bad dataset ref {ref!r}"
        for name, size in files:
            assert isinstance(name, str) and name.endswith(".gguf"), f"{path}: {name!r}"
            assert name.startswith(("flash_", "glm53_")), f"{path}: {name!r}"
            assert isinstance(size, int) and size > 0, f"{path}: {name} size {size!r}"
            names.append(name)
    assert len(set(names)) == len(names), f"{path}: duplicate segment names"
    assert any(n.startswith("flash_") for n in names), f"{path}: no flash_ segments"
    assert any(n.startswith("glm53_") for n in names), f"{path}: no glm53_ segments"
    return seg


def build(
    lora_weights: dict[str, float] | None = None,
    t_svm: float = 1.0,
    glm: dict | None = None,
    groups: dict | None = None,
    balance: float = 0.3,
    w_svm: float = 1.0,
    lora_temps: dict[str, float] | None = None,
    lora_cent_weights: dict[str, float] | None = None,
    lora_cent_temps: dict[str, float] | None = None,
    modernbert_cfg: dict | None = None,
    docsvc_cfg: dict | None = None,
    replay_rows: int = 24,
    svm_check: bool = False,
    late_lora: dict[str, dict] | None = None,
    drop_after_ruling: bool = False,
    pool_clean: bool = False,
    lora_soup: bool = False,
    lora_pipeline: bool = False,
    atlas_cfg: dict | None = None,
    stacker_cfg: dict | None = None,
    rerank_stages: list[dict] | None = None,
    lora_ens6: list[str] | None = None,
    lora_ens6_max_s: float = 7200.0,
) -> nbf.NotebookNode:
    """The submission notebook; ``lora_weights`` ({checkpoint folder: weight}) adds LoRA members,
    ``lora_temps`` ({checkpoint folder: T}) divides each LoRA member's logits by T before
    log-softmax, ``lora_cent_weights`` / ``lora_cent_temps`` add per-adapter prompt-centered
    linear heads on eligible groups (size 2..18), ``w_svm`` scales the SVM log-probabilities in
    the blend, ``glm`` ({cover, weight, C, prefix, features, mode, w18}) adds the GLM-5.3
    likelihood member, ``groups`` ({centre, assign, native_w, wemm_w, native_temp, wemm_temp})
    adds the test prompt groups and native experts before it; ``balance`` is the Sinkhorn class
    balancing strength; ``replay_rows`` train.csv passages per fold are scored again in interactive
    runs and compared with the LoRA and ModernBERT members' stored out-of-fold logits (0: off);
    ``svm_check`` refits the SVM without fold 0 there. ``late_lora`` ({checkpoint folder: {share,
    source, temp}}) scores LoRA members after the experts, each taking ``share`` of the weight of
    ``source``, a member of ``lora_weights``. ``drop_after_ruling`` keeps every Open Pool text made
    through Kaggle's Benchmarks proxy after staff's ruling out of the SVM's sample.
    V27: ``rerank_stages`` (rerank_cfg dicts) adds extra ATLAS rerankers after ATLAS-4B (a
    ``replace`` stage drops ATLAS-4B's cells); ``lora_ens6`` (member names) scores those members
    as the exact mean of their 6 adapters instead of the soup, the main-loop ones within
    ``lora_ens6_max_s`` seconds of T_START. With all three unset the notebook is unchanged."""
    rerank_stages = list(rerank_stages or [])
    lora_ens6 = list(lora_ens6 or [])
    if rerank_stages:
        assert glm and stacker_cfg is None, "extra rerankers need the GLM notebook, without A3a"
        assert not (atlas_cfg and atlas_cfg.get("adaptive_budget", 0.0) > 0), (
            "extra rerankers are built on the fixed top-k ATLAS-4B (A3b off)"
        )
        assert sum(s["mode"] == "replace" for s in rerank_stages) <= 1, "one replace stage at most"
        assert all(s["mode"] != "average" or atlas_cfg for s in rerank_stages), (
            "'average' needs ATLAS-4B (--atlas-w > 0)"
        )
    if lora_ens6:
        assert glm and lora_soup, "--lora-ens6 changes the souped GLM notebook (T_START, soup)"
        unknown = set(lora_ens6) - set(lora_weights or {}) - set(late_lora or {})
        assert not unknown, f"--lora-ens6 names no LoRA member: {sorted(unknown)}"
        assert not set(lora_ens6) & set(lora_cent_weights or {}), "centred members are not souped"
    lora_cent_weights = {k: float(w) for k, w in (lora_cent_weights or {}).items() if w > 0}
    lora_weights = {
        k: float(w) for k, w in (lora_weights or {}).items() if w > 0 or k in lora_cent_weights
    }
    for k in lora_cent_weights:
        lora_weights.setdefault(k, 0.0)
    lora_temps = {k: float(t) for k, t in (lora_temps or {}).items() if k in lora_weights}
    lora_cent_temps = {
        k: float(t) for k, t in (lora_cent_temps or {}).items() if k in lora_cent_weights
    }
    use_lora = bool(lora_weights)
    assert use_lora or (glm and groups), (
        "without LoRAs, the GLM stage ranks passages by the SVM and the experts"
    )
    assert glm or not groups, "the prompt-group steps are built on the GLM notebook"
    late_lora = late_lora or {}
    for name, spec in late_lora.items():
        assert glm and name not in lora_weights, f"{name}: a late member needs the GLM notebook"
        assert 0 < spec["share"] <= lora_weights.get(spec["source"], 0.0), (name, spec)
        assert not (groups and groups["centre"]), "a late member needs the blend uncentred"
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md(
            "# Name That LLM: TF-IDF + stylometry LinearSVC with a style-matched Open Pool sample"
            + (f" + {len(lora_weights)} two-stage LoRA classifiers" if use_lora else "")
            + "\n\nGenerated by `name_that_llm/kaggle_notebook.py`; do not edit by hand.\n\n"
            "* **Model:** character 1-5-grams + word 1-2-grams + 28 punctuation/style features, then LinearSVC.\n"
            "* **Data:** `train.csv` plus 2,000 passages per model from the public "
            "[Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool), "
            "sampled by its `match_weight` so typography and length match the real passages.\n"
            + (
                "* **LoRA members:** checkpoints from the training notebooks, blended by adding "
                "calibrated log-probabilities with weights "
                + ", ".join(
                    f"`{k}` {w}" + (f" (T={lora_temps[k]})" if k in lora_temps else "")
                    for k, w in lora_weights.items()
                )
                + ".\n"
                if use_lora
                else ""
            )
            + (
                f"* **GLM-5.3 likelihood member:** the {glm['cover']:.0%} of test passages the "
                "blend most suspects of being GLM, scored under the real GLM-5.3 and "
                f"GLM-5.3-Flash; mode `{glm.get('mode', '18class')}`, weight {glm['weight']}, C {glm['C']}.\n"
                if glm
                else ""
            )
            + (
                "* **Prompt groups:** test passages grouped by TF-IDF similarity; the blend is "
                f"centred within its group (share {groups['centre']})"
                + (
                    f", CHEN Han's native Qwen3-Embedding-8B expert is added at weight "
                    f"{groups['native_w']}"
                    if groups["native_w"] > 0
                    else ""
                )
                + (
                    f", his WeMM-Embedding-4B expert at weight {groups['wemm_w']}"
                    if groups.get("wemm_w", 0) > 0
                    else ""
                )
                + (", and a group's passages get different models" if groups["assign"] else "")
                + ".\n"
                if groups
                else ""
            )
            + "* **Post-processing:** partial Sinkhorn class balancing over the test set.\n"
            "* **Local grouped CV** (5 folds by `prompt_id`): balanced accuracy 0.451"
            + (" for the SVM alone.\n\n" if use_lora else ".\n\n")
            + (
                "Needs GPU T4 x2 and no internet; the GLM stage takes about 25 minutes plus "
                "5 s per passage scored, as many as fit before 8.5 h."
                if glm
                else "Needs GPU T4 and no internet; about 15 minutes for the SVM plus a few per LoRA."
                if use_lora
                else "Needs no GPU and no internet; trains in about 15 minutes."
            )
        ),
        code(
            "import gc\nimport glob\nimport json\nimport os\nimport re\nimport time\n\n"
            + (
                "T_START = time.time()  # the GLM stage stops in time for the 9 h limit\n"
                if glm
                else ""
            )
            + "import numpy as np\nimport pandas as pd\n"
            "from sklearn.pipeline import Pipeline\nfrom sklearn.svm import LinearSVC\n\n"
            "ON_KAGGLE = os.path.exists('/kaggle/input')\n"
            "if ON_KAGGLE:\n"
            "    # find the inputs wherever Kaggle mounts them; list /kaggle/input if one is missing\n"
            "    attached = sorted(glob.glob('/kaggle/input/*/*', recursive=False))\n"
            "    print('attached inputs:', attached)\n"
            "    comps = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', "
            "recursive=True)\n"
            "             if os.path.exists(os.path.join(os.path.dirname(p), 'test.csv'))]\n"
            "    assert comps, f'Attach the name-that-llm competition data; found {attached}'\n"
            "    COMP = comps[0]\n"
            "    pools = glob.glob('/kaggle/input/**/ntl_open_pool.parquet', recursive=True)\n"
            "    assert pools, f'Attach crtproduction/name-that-llm-open-pool; found {attached}'\n"
            "    POOL = pools[0]\n"
            "    OUT = 'submission.parquet'\n"
            "else:  # running from this project's notebooks/ folder\n"
            "    COMP = '../data/raw'\n"
            "    POOL = '../data/external/open_pool/ntl_open_pool.parquet'\n"
            "    OUT = '../data/processed/submission_from_notebook.parquet'\n\n"
            "# settings of the committed local model (reports/pool2000_w1_cv_metrics.json)\n"
            "N_PER_LABEL, POOL_SEED, POOL_WEIGHT = 2000, 0, 1.0\n"
            "C, STYLE_WEIGHT = 0.5, 0.2\n"
            f"BALANCE_TEMPERATURE, BALANCE_STRENGTH = 1.0, {balance}\n"
            f"USE_LORA, LORA_WEIGHTS, LORA_TEMPS = {use_lora}, {lora_weights!r}, {lora_temps!r}\n"
            f"LORA_SOUP, LORA_PIPELINE = {lora_soup}, {lora_pipeline}\n"
            f"LORA_CENT_WEIGHTS, LORA_CENT_TEMPS = {lora_cent_weights!r}, {lora_cent_temps!r}\n"
            f"MBERT_WEIGHT = {float((modernbert_cfg or {}).get('weight', 0.0))}\n"
            f"MBERT_TEMP = {float((modernbert_cfg or {}).get('temp', 1.0797))}\n"
            f"MBERT_DIR = {(modernbert_cfg or {}).get('dir', 'modernbert_out')!r}\n"
            f"MODERNBERT_KERNEL = {MODERNBERT_KERNEL!r}\n"
            f"DOCSVC_WEIGHT = {float((docsvc_cfg or {}).get('weight', 0.0))}\n"
            f"DOCSVC_ALPHA = {float((docsvc_cfg or {}).get('alpha', 2.8707))}\n"
            f"T_SVM, W_SVM = {t_svm}, {w_svm}\n"
            "print('competition data:', COMP)\nprint('open pool:', POOL)"
            + (LORA_SETUP_CODE if use_lora else "")
            + (LATE_LORA_SETUP_CODE.replace("__LATE__", repr(late_lora)) if late_lora else "")
            + (
                "\n# V27: members scored as the exact mean of their adapters, not the soup; the\n"
                "# main loop stops adding adapters LORA_ENS6_MAX_S after T_START\n"
                f"LORA_ENS6, LORA_ENS6_MAX_S = {lora_ens6!r}, {float(lora_ens6_max_s)!r}\n"
                if lora_ens6
                else ""
            )
        ),
        md("## Features (copied from `name_that_llm/features.py`)"),
        code(module_body(features)),
        md("## Class balancing (copied from `name_that_llm/modeling/postprocess.py`)"),
        code(
            "\n\n".join(inspect.getsource(f) for f in (postprocess.softmax, postprocess.sinkhorn))
        ),
        md("## Data: train.csv + a style-matched Open Pool sample"),
        code(
            "import pyarrow.parquet as pq\n\n"
            "POOL_ROWS = pq.ParquetFile(POOL).metadata.num_rows\n"
            "train = pd.read_csv(f'{COMP}/train.csv', dtype={'id': str})\n"
            "test = pd.read_csv(f'{COMP}/test.csv', dtype={'id': str})\n"
            + (
                POOL_READ_CLEAN_CODE + POOL_HASH_DRAW_CODE
                if pool_clean
                else (
                    (POOL_READ_AFTER_RULING_CODE if drop_after_ruling else POOL_READ_CODE)
                    + POOL_DRAW_CODE
                )
            )
            + "\nLABELS = sorted(train.model.unique())\n"
            "assert len(LABELS) == 18 and set(pool_sample.model) <= set(LABELS)\n"
            "print(f'train {len(train)}, pool {POOL_ROWS} rows, sample {len(pool_sample)}, test {len(test)}')"
        ),
        md("## Train"),
        code(
            "X = pd.concat([train.text, pool_sample.text], ignore_index=True)\n"
            "y = np.concatenate([train.model.to_numpy(), pool_sample.model.to_numpy()])\n"
            "w = np.concatenate([np.ones(len(train)), np.full(len(pool_sample), POOL_WEIGHT)])\n\n"
            "model = Pipeline([\n"
            "    ('features', build_features(STYLE_WEIGHT)),\n"
            "    ('clf', LinearSVC(C=C, class_weight='balanced', max_iter=5000)),\n"
            "])\n"
            "t0 = time.time()\n"
            "model.fit(X, y, clf__sample_weight=w)\n"
            "print(f'trained in {time.time() - t0:.0f}s; in-sample balanced acc on train.csv: '\n"
            "      f'{np.mean([np.mean(model.predict(train.text[train.model == m]) == m) for m in LABELS]):.3f}')"
        ),
        md("## SVM scores for the test set"),
        code(
            "svm_scores = model.decision_function(test.text)\n"
            "CLASSES = np.asarray(model.classes_)\n"
            "del model, X, y, w, pool_sample\n"
            "gc.collect()"
        ),
    ]
    use_mbert = bool(modernbert_cfg and float(modernbert_cfg.get("weight", 0.0)) > 0)
    use_replay = replay_rows > 0 and (use_lora or use_mbert)
    if use_replay or svm_check:  # before the SVM scores, the last cell so far: it frees the pool
        checks = [
            md("## Replay checks against the stored results (interactive runs only)"),
            code(REPLAY_CODE.replace("__PER_FOLD__", str(replay_rows)).strip() + "\n"),
        ]
        if svm_check:
            checks += [
                md("## Replay check: the SVM without fold 0 (interactive runs only)"),
                code(
                    f"SVM_FOLD0_BA = {SVM_FOLD0_BA}\n"
                    f"SVM_REF = json.loads('{SVM_REFERENCE.read_text().strip()}')\n"
                    + SVM_CHECK_CODE.strip()
                    + "\n"
                ),
            ]
        cells[-2:-2] = checks
    if docsvc_cfg and float(docsvc_cfg.get("weight", 0.0)) > 0:
        cells += [
            md("## Prefit 236k 4-view DocSVC (copied from `name_that_llm/docsvc_member.py`)"),
            code(module_body(docsvc_member)),
            code(DOCSVC_STAGE_CODE.strip() + "\n"),
        ]
    if use_lora:
        cells += [
            md("## LoRA classifier (copied from `name_that_llm/lora.py`)"),
            code(module_body(lora)),
            md("## LoRA logits for the test set, one member at a time"),
            code(
                "if torch.cuda.is_available():\n"
                "    device = torch.device('cuda:0')\n"
                "    amp = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 "
                "else torch.float16\n"
                "else:\n"
                "    device, amp = torch.device('cpu'), torch.float32\n"
                "def log_softmax(z):\n"
                "    z = z - z.max(axis=1, keepdims=True)\n"
                "    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))\n\n\n"
                "lora_logits = {}  # per member: the mean log-probabilities of its adapters\n"
                "lora_cent_raws = {}  # per centered member: list of (c_raw, c_bias) per adapter\n"
                "for name, lora_dir in LORA_DIRS.items():\n"
                "    meta = json.load(open(f'{lora_dir}/meta.json'))\n"
                "    assert meta['labels'] == list(CLASSES), f'{name}: label order differs from "
                "the SVM'\n"
                "    cfg = meta['cfg']\n"
                "    base = find_base(cfg.get('base', DEFAULT_BASE)) if ON_KAGGLE else "
                "os.environ.get('NTL_LORA_BASE', '../data/interim/tiny_qwen3')\n"
                "    t0 = time.time()\n"
                "    tok = load_tokenizer(base)\n"
                "    print(f'{name}: end-of-text {tok.eos_token!r} id {tok.eos_token_id}')\n"
                "    # a trunk too large for one GPU (Qwen3-14B / Llama-3.1-8B 32L) is split over both\n"
                "    device2 = torch.device('cuda:1') if torch.cuda.device_count() > 1 else None\n"
                "    trunk = load_trunk(base, cfg['keep'], amp, device, device2=device2)\n"
                "    pooling = cfg.get('pooling', 'mean')\n"
                "    _pred_fn = predict_logits_pipelined if LORA_PIPELINE else predict_logits\n"
                "    use_cent = name in LORA_CENT_WEIGHTS\n"
                "    use_soup = LORA_SOUP and not use_cent and len(LORA_ADAPTERS[name]) > 1\n"
                "    if use_cent:\n"
                "        from safetensors.torch import load_file as _load_st\n"
                "    logps, cents = [], []\n"
                + (
                    "    # a member with only a full fit has nothing to replay\n"
                    "    probes = (replay_probes(f'{lora_dir}/oof_logits.parquet')\n"
                    "              if len(LORA_ADAPTERS[name]) > 1 else {})\n"
                    "    pairs = []\n"
                    if use_replay
                    else ""
                )
                + ""
                "    t_lora = LORA_TEMPS.get(name, 1.0)\n"
                "    eval_bs = int(cfg.get('eval_bs', 16))\n"
                "    if use_soup:\n"
                "        for adapter in LORA_ADAPTERS[name]:\n"
                "            assert json.load(open(f'{adapter}/meta.json'))['labels'] == list(CLASSES)\n"
                + (
                    "        if probes:\n"
                    "            lora_model = LoRAClassifier(trunk, cfg['layers'], len(CLASSES), "
                    "cfg['r'], cfg['alpha'], 0.0, ckpt=False, pooling=pooling)\n"
                    "            for adapter in LORA_ADAPTERS[name]:\n"
                    "                fold = re.search(r'fold(\\d+)$', adapter)\n"
                    "                if fold and int(fold.group(1)) in probes:\n"
                    "                    load_checkpoint(lora_model, adapter)\n"
                    "                    k = int(fold.group(1))\n"
                    "                    texts, want, lab = probes[k]\n"
                    "                    got = _pred_fn(lora_model, tok, texts, bs=eval_bs, "
                    "max_len=cfg['max_len'], amp_dtype=amp)\n"
                    "                    pairs.append((k, got, want, lab))\n"
                    "            del lora_model\n"
                    "            unwrap_lora(trunk)\n"
                    "            gc.collect()\n"
                    if use_replay
                    else ""
                )
                + ""
                "        lora_model = merge_souped_checkpoints(trunk, LORA_ADAPTERS[name], "
                "cfg['layers'], len(CLASSES), cfg['r'], cfg['alpha'], pooling=pooling)\n"
                "        z = _pred_fn(lora_model, tok, test.text, bs=eval_bs, "
                "max_len=cfg['max_len'], amp_dtype=amp)\n"
                "        assert np.isfinite(z).all(), f'{name}: non-finite souped LoRA logits'\n"
                "        logps.append(log_softmax(z / t_lora))\n"
                "        print(f'{name}: merged soup of {len(LORA_ADAPTERS[name])} adapters "
                "(pipeline={LORA_PIPELINE})')\n"
                "    else:\n"
                "        lora_model = LoRAClassifier(trunk, cfg['layers'], len(CLASSES), "
                "cfg['r'], cfg['alpha'], 0.0, ckpt=False, pooling=pooling)\n"
                "        for adapter in LORA_ADAPTERS[name]:\n"
                "            assert json.load(open(f'{adapter}/meta.json'))['labels'] == list(CLASSES)\n"
                "            load_checkpoint(lora_model, adapter)\n"
                "            if use_cent:\n"
                "                z, feats = predict_features(lora_model, tok, test.text, bs=eval_bs, "
                "max_len=cfg['max_len'], amp_dtype=amp)\n"
                "                st = _load_st(f'{adapter}/centered_head.safetensors')\n"
                "                c_raw = (feats.astype(np.float32) @ st['weight'].float().numpy().T).astype(np.float32)\n"
                "                c_bias = st['bias'].float().numpy().astype(np.float32)\n"
                "                assert np.isfinite(c_raw).all() and np.isfinite(c_bias).all(), "
                "f'{adapter}: non-finite centered head'\n"
                "                cents.append((c_raw, c_bias))\n"
                "                del feats\n"
                "            else:\n"
                "                z = _pred_fn(lora_model, tok, test.text, bs=eval_bs, "
                "max_len=cfg['max_len'], amp_dtype=amp)\n"
                "            assert np.isfinite(z).all(), f'{adapter}: non-finite LoRA logits'\n"
                "            logps.append(log_softmax(z / t_lora))\n"
                + (
                    "            fold = re.search(r'fold(\\d+)$', adapter)  # the full fit has no held-out rows\n"
                    "            if fold and int(fold.group(1)) in probes:\n"
                    "                k = int(fold.group(1))\n"
                    "                texts, want, lab = probes[k]\n"
                    "                got = _pred_fn(lora_model, tok, texts, bs=eval_bs, "
                    "max_len=cfg['max_len'], amp_dtype=amp)\n"
                    "                pairs.append((k, got, want, lab))\n"
                    if use_replay
                    else ""
                )
                + ""
                "    lora_logits[name] = np.mean(logps, axis=0)\n"
                "    if use_cent:\n"
                "        lora_cent_raws[name] = cents\n"
                "    print(f'{name}: {len(logps)} adapter(s) in {time.time() - t0:.0f}s on {device} "
                "from {base}; '\n"
                '          f"held-out balanced accuracy at training: fold 0 '
                "{meta.get('holdout_balanced_accuracy', float('nan')):.4f}, \"\n"
                "          f\"all folds {meta.get('oof_balanced_accuracy', float('nan')):.4f}\")\n"
                + ("    replay_finish(name, pairs, probes)\n" if use_replay else "")
                + "    del lora_model, trunk  # free the GPU for the next member\n"
                "    gc.collect()\n"
                "    if device.type == 'cuda':\n"
                "        torch.cuda.empty_cache()"
            ),
            *([code(LATE_LORA_FN_CODE.strip() + "\n")] if late_lora else []),
        ]
        if lora_ens6:  # V27: no soup for these members, within a time budget
            i = next(
                j
                for j, c in enumerate(cells)
                if c.cell_type == "code" and ENS6_MAIN_SOUP_OLD in c.source
            )
            src = _ens6_patch(cells[i].source, ENS6_MAIN_SOUP_OLD, ENS6_MAIN_SOUP_NEW)
            guard = ENS6_MAIN_GUARD.replace(
                "__REPLAY_TRIM__", ENS6_REPLAY_TRIM if use_replay else ""
            )
            cells[i] = code(_ens6_patch(src, ENS6_MAIN_LOOP_OLD, guard))
    if modernbert_cfg and float(modernbert_cfg.get("weight", 0.0)) > 0:
        cells += [
            md(
                "## ModernBERT-large 5-fold classifier (copied from `name_that_llm/modernbert.py`)"
            ),
            code(module_body(modernbert)),
            code(MODERNBERT_STAGE_CODE.strip() + "\n"),
        ]
    if glm:
        if groups:
            cells += [
                md(
                    "## Test prompt groups (copied from `name_that_llm/native_member.py`)\n\n"
                    "Every train.csv prompt has one passage from each model. The test passages are "
                    "grouped by TF-IDF similarity (`capped_agglo` from the 0.716 public notebook); "
                    f"the blend's log-probabilities lose {groups['centre']} of their group mean"
                    + (
                        ", and within a group no two passages get the same model"
                        if groups["assign"]
                        else ""
                    )
                    + "."
                ),
                code(module_body(native_member)),
                code(
                    GROUP_SETUP_CODE.format(
                        centre=groups["centre"],
                        assign=groups["assign"],
                        group_embed=bool(groups.get("group_embed", False)),
                        group_sim=float(groups.get("group_sim", 0.70)),
                    ).strip()
                    + "\n"
                ),
            ]
            if groups.get("group_embed", False):
                cells += [
                    code("import os\nos.makedirs('/kaggle/temp/qgroup', exist_ok=True)\n"),
                    code(
                        "%%writefile /kaggle/temp/qgroup/qwen_groups.py\n"
                        + inspect.getsource(qwen_groups)
                    ),
                    code(GROUP_EMBED_CODE.strip() + "\n"),
                ]
        glm_part = glm_cells(glm)
        native_c = native_cells(groups) if groups and experts(groups) else []
        late_c = late_lora_cells(late_lora) if late_lora else []
        atlas_c = atlas_cells(atlas_cfg) if atlas_cfg else []
        glm_last = [glm_part[-1]]
        stacker_c = []
        if stacker_cfg is not None:
            native_c = _inject_capture_hooks(native_c, "native")
            late_c = _inject_capture_hooks(late_c, "late_lora")
            atlas_c = _inject_capture_hooks(atlas_c, "atlas")
            glm_last = _inject_capture_hooks(glm_last, "glm")
            stacker_c = stacker_cells(stacker_cfg)
        if lora_ens6 and late_c:
            late_c = [
                code(_ens6_patch(c.source, ENS6_LATE_SOUP_OLD, ENS6_LATE_SOUP_NEW))
                if c.cell_type == "code" and ENS6_LATE_SOUP_OLD in c.source
                else c
                for c in late_c
            ]
        rerank_c = []
        if rerank_stages:  # V27: the pre-ATLAS blend, ATLAS-4B (unless replaced), the extras
            if any(s["mode"] == "replace" for s in rerank_stages):
                atlas_c = []
            atlas_c = [code(RERANK_PRE_CODE.strip() + "\n"), *atlas_c]
            rerank_c = rerank_cells(rerank_stages)
        cells += [
            md("## Blend, balance, write `submission.parquet`"),
            code(
                blend_code(groups).strip()
                + ("\n" + STACKER_CAPTURE_INIT_CODE.strip() if stacker_cfg is not None else "")
                + "\n"
            ),
            *glm_part[:-1],
            *native_c,
            *late_c,
            *atlas_c,
            *rerank_c,
            *glm_last,
            *stacker_c,
        ]
        return nbf.v4.new_notebook(
            cells=cells,
            metadata={
                "kernelspec": {
                    "name": "python3",
                    "display_name": "Python 3",
                    "language": "python",
                },
                "language_info": {"name": "python"},
            },
        )
    cells += [
        md("## Blend, balance, write `submission.parquet`"),
        code(
            "def log_softmax(z):\n"
            "    z = z - z.max(axis=1, keepdims=True)\n"
            "    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))\n\n\n"
            "if USE_LORA:\n"
            "    logp = W_SVM * log_softmax(svm_scores * T_SVM)\n"
            "    for name, w_lora in LORA_WEIGHTS.items():\n"
            "        logp = logp + w_lora * log_softmax(lora_logits[name])\n"
            "    proba = softmax(logp, 1.0)\n"
            "else:\n"
            "    proba = softmax(svm_scores, BALANCE_TEMPERATURE)\n"
            "pred = CLASSES[sinkhorn(proba, BALANCE_STRENGTH).argmax(axis=1)]\n"
            "submission = pd.DataFrame({'id': test.id, 'model': pred})\n\n"
            "assert submission.id.is_unique and len(submission) == len(test)\n"
            "assert submission.model.notna().all() and submission.model.isin(LABELS).all()\n"
            "submission.to_parquet(OUT, index=False)\n"
            "print(submission.model.value_counts().to_string())\n"
            "submission.head()"
        ),
    ]
    return nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
    )


LORA_OPTION = typer.Option(
    [],
    help="A LoRA member as checkpoint-folder=weight, e.g. lora_out=0.5 (repeatable; "
    "none = SVM only).",
)
LORA_TEMP_OPTION = typer.Option(
    [],
    help="Optional temperature T per LoRA member as checkpoint-folder=T (divides logits by T "
    "before log_softmax; repeatable; default 1.0).",
)
LATE_LORA_OPTION = typer.Option(
    [],
    help="A LoRA member scored after the experts, as checkpoint-folder=share:source, e.g. "
    "lora_out_gemma4_12b_step4=0.16375:lora_out_14b_full: it takes that share of the source's "
    "weight. Its temperature comes from --lora-temp. Repeatable.",
)
LORA_CENT_OPT = typer.Option(
    [],
    help="Centered linear head weight for a LoRA member, e.g. lora_out_llama8b_full32=0.18 "
    "(applied on eligible groups of size 2..18).",
)
LORA_CENT_TEMP_OPT = typer.Option(
    [],
    help="Temperature divisor for a LoRA centered head, e.g. lora_out_llama8b_full32=0.7996.",
)
PUSH_DIR_OPT = typer.Option(
    None,
    help="A pulled copy of the Kaggle notebook (kaggle kernels pull <id> -p <dir> -m): its "
    "notebook is replaced and the GLM inputs are added to its kernel-metadata.json.",
)
BLEND_PARAMS_OPT = typer.Option(
    None,
    help=f"V27: a JSON of option values ({BLEND_PARAMS_SCHEMA!r}, e.g. "
    "reports/v27_ws06_params.json): {'schema': ..., 'params': {'<option_name>': value}}. "
    "Overrides --preset; options given on the command line override it.",
)
LORA_ENS6_OPT = typer.Option(
    [],
    help="V27: score this LoRA member (e.g. lora_out_14b_full, lora_out_gemma4_12b_step4) as "
    "the exact mean of its 6 adapters instead of the soup. Repeatable.",
)
GLM_SEGMENTS_OPT = typer.Option(
    None,
    help="V27: JSON {dataset: [[file, bytes], ...]} of alternative GLM GGUF segments "
    "(flash_* and glm53_*), replacing the IQ3_XXS ones in the notebook and push dir.",
)


def add_glm_sources(meta: dict, glm: dict) -> dict:
    """The GLM stage's inputs added to a notebook's kernel-metadata.json (each once)."""
    user = meta["id"].split("/")[0]
    _, kind, slug = GLM_FEATURE_SETS[glm["prefix"]]
    seg_refs = list(glm.get("segments", SEGMENTS))
    if "segments" in glm:  # V27: an alternative quantization replaces the IQ3_XXS segments
        meta["dataset_sources"] = [
            s
            for s in meta.get("dataset_sources", [])
            if s not in SEGMENT_DATASETS or s in seg_refs
        ]
    extra = {"dataset_sources": seg_refs, "kernel_sources": [BINARY_NOTEBOOK]}
    extra[kind].append(f"{user}/{slug}")
    if glm.get("features") == "pb115":
        extra["dataset_sources"].append(PB115_DATASET)
    for key, refs in extra.items():
        meta[key] = list(dict.fromkeys([*meta.get(key, []), *refs]))
    return meta


def add_native_sources(meta: dict, groups: dict) -> dict:
    """The experts' fold states and base models, added to kernel-metadata.json."""
    refs = [("dataset_sources", NATIVE_ASSETS)] + [
        ("model_sources", s["model"]) for s in experts(groups).values()
    ]
    for key, ref in refs:
        meta[key] = list(dict.fromkeys([*meta.get(key, []), ref]))
    return meta


@app.command()
def main(
    ctx: typer.Context,
    path: Path = NOTEBOOK_PATH,
    lora: list[str] = LORA_OPTION,
    lora_temp: list[str] = LORA_TEMP_OPTION,
    t_svm: float = typer.Option(1.0, help="Multiplier on SVM scores before log_softmax."),
    w_svm: float = typer.Option(1.0, help="Weight of the SVM log-probabilities in the blend."),
    glm_cover: float = typer.Option(
        0.0, help="Share of test passages the GLM-5.3 stage scores (0: no GLM stage)."
    ),
    glm_weight: float = typer.Option(2.0, help="Weight of the GLM-5.3 member in the blend."),
    glm_c: float = typer.Option(0.05, help="Inverse regularisation of the GLM-5.3 member."),
    glm_c18: float = typer.Option(
        0.02, help="Inverse regularisation of the 18-class LR component in hybrid modes."
    ),
    glm_mode: str = typer.Option(
        "18class",
        help=f"GLM likelihood head mode: {', '.join(glm_member.GLM_MODES)}.",
    ),
    glm_w18: float = typer.Option(
        0.4,
        help="Weight of the 18-class LR component when --glm-mode is a hybrid mode.",
    ),
    glm_llr_cap: float = typer.Option(
        0.0,
        help="Optional soft tanh LLR cap in glm_log_delta (0: uncapped).",
    ),
    glm_prefix: str = typer.Option(
        "max", help=f"Prompt prefix of the GLM models: {' or '.join(GLM_FEATURE_SETS)}."
    ),
    groups: bool = typer.Option(
        False, help="Group the test passages by prompt (TF-IDF) for the steps below."
    ),
    group_embed: bool = typer.Option(
        False,
        help="Refine test prompt groups using dense Qwen3-Embedding-8B cosine similarity "
        "(falls back to TF-IDF on failure).",
    ),
    group_sim: float = typer.Option(
        0.70, help="Cosine similarity threshold for dense Qwen3-Embedding-8B prompt grouping."
    ),
    centre_f: float = typer.Option(0.5, help="Share of its group mean taken off the blend."),
    assign: bool = typer.Option(
        True, help="Within a group, give every passage a different model."
    ),
    native_w: float = typer.Option(
        2.0, help="Weight of the native Qwen3-Embedding-8B expert (0: not run)."
    ),
    native_temp: float = typer.Option(
        1.0, help="Temperature divisor on the native Qwen3-Embedding-8B expert log-probs."
    ),
    wemm_w: float = typer.Option(
        0.0, help="Weight of CHEN Han's WeMM-Embedding-4B expert (0: not run)."
    ),
    wemm_temp: float = typer.Option(
        1.0, help="Temperature divisor on CHEN Han's WeMM-Embedding-4B expert log-probs."
    ),
    modernbert_w: float = typer.Option(
        0.0, help="Weight of the 5-fold ModernBERT-large v17 classifier (0: not run)."
    ),
    modernbert_temp: float = typer.Option(
        1.0797, help="Temperature divisor on ModernBERT-large logits before log_softmax."
    ),
    modernbert_dir: str = typer.Option(
        "modernbert_out", help="Output folder name inside the attached ModernBERT-large kernel."
    ),
    docsvc_w: float = typer.Option(
        0.0, help="Weight of the prefit 236k 4-view document-svc-07nov member (0: not run)."
    ),
    docsvc_alpha: float = typer.Option(
        2.8707, help="Multiplier on document-svc-07nov decision scores before log_softmax."
    ),
    lora_cent: list[str] = LORA_CENT_OPT,
    lora_cent_temp: list[str] = LORA_CENT_TEMP_OPT,
    glm_features: str = typer.Option(
        "stored",
        help="GLM member inputs: 'stored' (54 likelihood features, train from GLM_TRAIN_FEATURES) "
        "or 'pb115' (lumibee's 54 + 61 token-aligned features, train from lumibee/ntl-prefixb-full-115).",
    ),
    balance: float = typer.Option(0.3, help="Strength of the Sinkhorn class balancing (0: none)."),
    replay_rows: int = typer.Option(
        24,
        help="Train passages per fold rescored in interactive runs and compared with the LoRA and "
        "ModernBERT members' stored out-of-fold logits (0: no check).",
    ),
    svm_check: bool = typer.Option(
        False,
        help="In interactive runs, refit the SVM without fold 0 on train.csv alone and compare it with "
        "the local fit; with the pool too (about 14 min) when the pool sample is the local one.",
    ),
    late_lora: list[str] = LATE_LORA_OPTION,
    drop_after_ruling: bool = typer.Option(
        False,
        help="Leave out of the SVM's Open Pool sample every text that a row made through Kaggle's "
        "Benchmarks proxy after staff's ruling holds (SPECS.md 2.3). Pass it for new submissions.",
    ),
    pool_clean: bool = typer.Option(
        False,
        help="Harden SVM Open Pool draw: drop proxy/near-train/zero-audited rows and use "
        "hash-keyed Efraimidis-Spirakis sampling invariant to adds/drops.",
    ),
    lora_soup: bool = typer.Option(
        False,
        help="Merge each multi-adapter LoRA member's checkpoints into its base trunk before "
        "scoring once (5.7x-6.1x faster on T4s, exact delta folding).",
    ),
    lora_pipeline: bool = typer.Option(
        False,
        help="Use 2-GPU ping-pong pipelining (predict_logits_pipelined) for split-trunk LoRA inference.",
    ),
    atlas_w: float = typer.Option(0.0, help="Weight of 5-fold ATLAS-4B reranker (0: disabled)."),
    atlas_alpha: float = typer.Option(41.96, help="Temperature multiplier on ATLAS-4B LL."),
    atlas_cover: float = typer.Option(
        0.40, help="Bottom share of test passages by base max(p) scored by ATLAS-4B."
    ),
    atlas_topk: int = typer.Option(
        4, help="Top-k candidate classes per passage scored by ATLAS-4B."
    ),
    atlas_variant: str = typer.Option(
        "clipped_ll", help="ATLAS-4B score variant: clipped_ll, mean_ll, or sum_ll."
    ),
    atlas_adaptive_budget: float = typer.Option(
        0.0,
        help="A3b selection-safe conformal adaptive top-k mean passes/row budget "
        "(0: disabled, fixed top-k mode).",
    ),
    atlas_thr_easy: float = typer.Option(
        0.0, help="A3b nested-fit easy-row top1 probability threshold (k=0 above this)."
    ),
    atlas_q_aps: float = typer.Option(
        0.0, help="A3b nested-fit APS cumulative probability threshold."
    ),
    atlas_max_mean_passes: float = typer.Option(
        1.35,
        help="A3b hard runtime safety cap: binary-search q_aps downward ONLY if test mean passes/row exceeds this.",
    ),
    stacker_sigma: float = typer.Option(
        0.0,
        help="A3a shrinkage-anchored Bayesian hierarchical stacker prior sigma (0: disabled).",
    ),
    stacker_mode: str = typer.Option(
        "tfidf",
        help="A3a stacker parameter mode: 'tfidf', 'plain', or 'routed' (group_size>=2 uses ms_tf, singleton uses ms_p).",
    ),
    preset: str = typer.Option(
        "",
        help="V27: start from a known build's options: 'v27' (V25's exact configuration, A3b and "
        "A3a off) or 'v25'. Options given on the command line and --blend-params override it.",
    ),
    blend_params: Path | None = BLEND_PARAMS_OPT,
    atlas8b_w: float = typer.Option(
        0.0, help="V27: weight of the 5-fold ATLAS-8B (Qwen3-8B-Base GenCE) reranker (0: off)."
    ),
    atlas8b_mode: str = typer.Option(
        "second",
        help="V27: ATLAS-8B's role: 'replace' (instead of ATLAS-4B), 'average' (ATLAS-4B gets "
        "1 - mix of its delta, ATLAS-8B mix * w) or 'second' (added after ATLAS-4B).",
    ),
    atlas8b_alpha: float = typer.Option(0.0, help="V27: temperature multiplier on ATLAS-8B LL."),
    atlas8b_mix: float = typer.Option(0.5, help="V27: ATLAS-8B's share in 'average' mode."),
    atlas8b_cover: float = typer.Option(
        0.0, help="V27: bottom share of passages by max(p) ATLAS-8B scores (0: --atlas-cover)."
    ),
    atlas8b_topk: int = typer.Option(
        0, help="V27: candidate classes a passage for ATLAS-8B (0: --atlas-topk)."
    ),
    atlas8b_variant: str = typer.Option("clipped_ll", help="V27: ATLAS-8B score variant."),
    atlas8b_folds: str = typer.Option("0,1,2,3,4", help="V27: ATLAS-8B folds to average."),
    atlas8b_max_min: float = typer.Option(
        120.0, help="V27: ATLAS-8B stage budget in minutes (it also stops at the GLM reserve)."
    ),
    atlas8b_sec_per_pass: float = typer.Option(
        0.0, help="V27: ATLAS-8B time-guard estimate, s a passage x candidate x fold (0: 0.18)."
    ),
    llama3b_w: float = typer.Option(
        0.0, help="V27: weight of the 5-fold Llama-3.2-3B SimPO ATLAS reranker (0: off)."
    ),
    llama3b_mode: str = typer.Option(
        "second", help="V27: Llama-3B ATLAS's role: 'second', 'average' or 'replace'."
    ),
    llama3b_alpha: float = typer.Option(
        24.4592,
        help="V27: temperature multiplier on Llama-3B ATLAS LL (clipped_ll fit, "
        "reports/tier_b1_llama3b_eval.json).",
    ),
    llama3b_mix: float = typer.Option(0.5, help="V27: Llama-3B's share in 'average' mode."),
    llama3b_cover: float = typer.Option(
        0.0, help="V27: bottom share of passages Llama-3B scores (0: --atlas-cover)."
    ),
    llama3b_topk: int = typer.Option(
        0, help="V27: Llama-3B candidates a passage (0: --atlas-topk)."
    ),
    llama3b_variant: str = typer.Option("clipped_ll", help="V27: Llama-3B score variant."),
    llama3b_folds: str = typer.Option("0,1,2,3,4", help="V27: Llama-3B folds to average."),
    llama3b_max_min: float = typer.Option(
        60.0, help="V27: Llama-3B stage budget in minutes (it also stops at the GLM reserve)."
    ),
    llama3b_sec_per_pass: float = typer.Option(
        0.0, help="V27: Llama-3B time-guard estimate, s a passage x candidate x fold (0: 0.0949)."
    ),
    lora_ens6: list[str] = LORA_ENS6_OPT,
    lora_ens6_max_h: float = typer.Option(
        2.0,
        help="V27: the main LoRA loop stops adding --lora-ens6 adapters this many hours after "
        "T_START (late members stop at the GLM reserve as before).",
    ),
    glm_segments: Path | None = GLM_SEGMENTS_OPT,
    glm_fixed_s: float = typer.Option(
        0.0, help=f"V27: GLM fixed cost for the time guards, s (0: {GLM_FIXED_S})."
    ),
    glm_per_passage_s: float = typer.Option(
        0.0, help=f"V27: GLM cost a passage for the time guards, s (0: {GLM_PER_PASSAGE_S})."
    ),
    glm_check_tol: float = typer.Option(
        0.0,
        help="V27: largest Flash lp_mean gap the commit's GLM check passages may show "
        "(0: 0.05 as in V25); for an alternative quantization.",
    ),
    push_dir: Path = PUSH_DIR_OPT,
):
    if preset or blend_params is not None:  # V27: fill the options not given, then build
        return main(None, **resolve_params(ctx, preset, blend_params))
    weights = {k: float(w) for k, w in (s.split("=", 1) for s in lora)}
    temps = {k: float(t) for k, t in (s.split("=", 1) for s in lora_temp)}
    late = {}
    for s in late_lora:
        name, rest = s.split("=", 1)
        share, source = rest.split(":", 1)
        assert name in temps, f"give {name}'s temperature with --lora-temp {name}=T"
        late[name] = {"share": float(share), "source": source, "temp": temps[name]}
    cent_weights = {k: float(w) for k, w in (s.split("=", 1) for s in lora_cent)}
    cent_temps = {k: float(t) for k, t in (s.split("=", 1) for s in lora_cent_temp)}
    assert glm_prefix in GLM_FEATURE_SETS, glm_prefix
    assert glm_features in ("stored", "pb115"), glm_features
    assert glm_mode in glm_member.GLM_MODES, glm_mode
    assert glm_features == "stored" or glm_prefix == "user-turn", (
        "the PB-115 train features use the user-turn prefix"
    )
    glm = (
        {
            "cover": glm_cover,
            "weight": glm_weight,
            "C": glm_c,
            "C18": glm_c18,
            "mode": glm_mode,
            "w18": glm_w18,
            "llr_cap": float(glm_llr_cap) if glm_llr_cap > 0 else None,
            "prefix": glm_prefix,
            "features": glm_features,
        }
        if glm_cover > 0
        else None
    )
    if glm:  # V27: each key only when set, so that a build without them is unchanged
        if glm_segments is not None:
            glm["segments"] = load_glm_segments(glm_segments)
        if glm_fixed_s > 0:
            glm["fixed_s"] = float(glm_fixed_s)
        if glm_per_passage_s > 0:
            glm["per_passage_s"] = float(glm_per_passage_s)
        if glm_check_tol > 0:
            glm["check_tol"] = float(glm_check_tol)
    else:
        assert glm_segments is None and glm_fixed_s == glm_per_passage_s == glm_check_tol == 0, (
            "the GLM options need --glm-cover > 0"
        )
    group_steps = (
        {
            "centre": centre_f,
            "assign": assign,
            "group_embed": group_embed,
            "group_sim": group_sim,
            "native_w": native_w,
            "native_temp": native_temp,
            "wemm_w": wemm_w,
            "wemm_temp": wemm_temp,
        }
        if groups
        else None
    )
    mbert_cfg = (
        {"weight": modernbert_w, "temp": modernbert_temp, "dir": modernbert_dir}
        if modernbert_w > 0
        else None
    )
    docsvc_cfg = {"weight": docsvc_w, "alpha": docsvc_alpha} if docsvc_w > 0 else None
    atlas_cfg = (
        {
            "weight": atlas_w,
            "alpha": atlas_alpha,
            "cover": atlas_cover,
            "topk": atlas_topk,
            "variant": atlas_variant,
            "adaptive_budget": atlas_adaptive_budget,
            "thr_easy": atlas_thr_easy,
            "q_aps": atlas_q_aps,
            "max_mean_passes": atlas_max_mean_passes,
        }
        if atlas_w > 0
        else None
    )
    if atlas_cfg:
        assert glm, "ATLAS-4B stage is wired onto the GLM notebook"
        assert atlas_variant in ("clipped_ll", "mean_ll", "sum_ll"), atlas_variant
        if atlas_adaptive_budget > 0.0:
            assert 0.0 < atlas_thr_easy < 1.0, atlas_thr_easy
            assert 0.0 < atlas_q_aps <= 1.0, atlas_q_aps
            assert atlas_max_mean_passes > 0.0, atlas_max_mean_passes
    stacker_cfg = None
    if stacker_sigma > 0.0:
        assert glm and atlas_cfg and late_lora and group_steps, (
            "A3a stacker requires GLM, ATLAS-4B, late Gemma-4, and native expert stages"
        )
        assert stacker_mode in ("tfidf", "plain", "routed"), stacker_mode
        _skey = (round(stacker_sigma, 4), stacker_mode)
        assert _skey in STACKER_PARAMS, (
            f"No verified embedded stacker params for {_skey}; available: {sorted(STACKER_PARAMS)}"
        )
        stacker_cfg = STACKER_PARAMS[_skey]
    rerank_stages = []  # V27: ATLAS-8B first (it may replace or average ATLAS-4B), then Llama-3B
    for name, w, mode, alpha, mix, cover, topk, variant, folds, max_min, spp in (
        (
            "atlas8b",
            atlas8b_w,
            atlas8b_mode,
            atlas8b_alpha,
            atlas8b_mix,
            atlas8b_cover,
            atlas8b_topk,
            atlas8b_variant,
            atlas8b_folds,
            atlas8b_max_min,
            atlas8b_sec_per_pass,
        ),
        (
            "llama3b",
            llama3b_w,
            llama3b_mode,
            llama3b_alpha,
            llama3b_mix,
            llama3b_cover,
            llama3b_topk,
            llama3b_variant,
            llama3b_folds,
            llama3b_max_min,
            llama3b_sec_per_pass,
        ),
    ):
        if w > 0:
            rerank_stages.append(
                rerank_cfg(
                    name,
                    w,
                    mode,
                    alpha,
                    mix,
                    cover if cover > 0 else atlas_cover,
                    topk if topk > 0 else atlas_topk,
                    variant,
                    folds,
                    max_min,
                    spp,
                )
            )
    nb = build(
        weights,
        t_svm,
        glm,
        group_steps,
        balance,
        w_svm=w_svm,
        lora_temps=temps,
        lora_cent_weights=cent_weights,
        lora_cent_temps=cent_temps,
        modernbert_cfg=mbert_cfg,
        docsvc_cfg=docsvc_cfg,
        replay_rows=replay_rows,
        svm_check=svm_check,
        late_lora=late,
        drop_after_ruling=drop_after_ruling,
        pool_clean=pool_clean,
        lora_soup=lora_soup,
        lora_pipeline=lora_pipeline,
        atlas_cfg=atlas_cfg,
        stacker_cfg=stacker_cfg,
        rerank_stages=rerank_stages,
        lora_ens6=lora_ens6,
        lora_ens6_max_s=3600.0 * lora_ens6_max_h,
    )
    nbf.write(nb, path)
    glm_print = (
        {k: v for k, v in glm.items() if k != "segments"} | {"segments": list(glm["segments"])}
        if glm and "segments" in glm
        else glm
    )
    print(
        f"wrote {path} (lora={weights}, lora_temps={temps}, lora_cent={cent_weights}, "
        f"lora_cent_temps={cent_temps}, t_svm={t_svm}, w_svm={w_svm}, "
        f"modernbert={mbert_cfg}, docsvc={docsvc_cfg}, atlas={atlas_cfg}, "
        f"stacker={'enabled:' + stacker_mode if stacker_cfg else None}, "
        f"glm={glm_print}, groups={group_steps}, balance={balance}, "
        f"late_lora={late}, drop_after_ruling={drop_after_ruling}, pool_clean={pool_clean}, "
        f"lora_soup={lora_soup}, lora_pipeline={lora_pipeline}, "
        f"rerank={[(s['name'], s['mode'], s['weight']) for s in rerank_stages]}, "
        f"lora_ens6={lora_ens6})"
    )
    if push_dir is not None:
        meta_path = push_dir / "kernel-metadata.json"
        assert meta_path.exists(), f"no {meta_path}: pull the notebook first (-m for metadata)"
        meta = json.loads(meta_path.read_text())
        if glm:
            meta = add_glm_sources(meta, glm)
        if group_steps and experts(group_steps):
            meta = add_native_sources(meta, group_steps)
        if mbert_cfg:
            meta["kernel_sources"] = list(
                dict.fromkeys([*meta.get("kernel_sources", []), MODERNBERT_KERNEL])
            )
            meta["model_sources"] = list(
                dict.fromkeys([*meta.get("model_sources", []), MODERNBERT_MODEL])
            )
        if atlas_cfg and not any(s["mode"] == "replace" for s in rerank_stages):
            meta["kernel_sources"] = list(
                dict.fromkeys([*meta.get("kernel_sources", []), ATLAS_KERNEL])
            )
            meta["model_sources"] = list(
                dict.fromkeys([*meta.get("model_sources", []), ATLAS_MODEL])
            )
        for s in rerank_stages:  # V27: each extra reranker's training output and base model
            meta["kernel_sources"] = list(
                dict.fromkeys([*meta.get("kernel_sources", []), s["kernel"]])
            )
            meta["model_sources"] = list(
                dict.fromkeys([*meta.get("model_sources", []), s["model"]])
            )
        if "lora_out_llama8b_full32" in weights or "lora_out_llama8b_full32" in cent_weights:
            meta["kernel_sources"] = list(
                dict.fromkeys([*meta.get("kernel_sources", []), LLAMA32_KERNEL])
            )
            meta["model_sources"] = list(
                dict.fromkeys([*meta.get("model_sources", []), LLAMA32_MODEL])
            )
        for name in [*weights, *late]:
            if name in LATE_LORA_SOURCES:
                kernel, model = LATE_LORA_SOURCES[name]
                meta["kernel_sources"] = list(
                    dict.fromkeys([*meta.get("kernel_sources", []), kernel])
                )
                meta["model_sources"] = list(
                    dict.fromkeys([*meta.get("model_sources", []), model])
                )
        if "lora_out_mistral7b" not in weights:
            meta["dataset_sources"] = [
                s for s in meta.get("dataset_sources", []) if "mistral7b" not in s.lower()
            ]
            meta["model_sources"] = [
                s for s in meta.get("model_sources", []) if "mistral" not in s.lower()
            ]
        nbf.write(nb, push_dir / meta["code_file"])
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"wrote {push_dir / meta['code_file']} and {meta_path}")


if __name__ == "__main__":
    app()
