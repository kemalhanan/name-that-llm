"""Build ``data.js`` for the 3D model explorer from the out-of-fold predictions and ``reports/``.

    uv run python gui3d/build_data.py

The explorer (``gui3d/index.html``) describes the V18 submission (public LB 0.705). This script
recomputes from the stored out-of-fold logits what can be recomputed locally:

* each base member's balanced accuracy and per-model recall on its own;
* the V18 base blend before the GLM stage, with V18's weights and temperatures, both plain and with
  TF-IDF prompt groups (the groups only enter through CHEN Han's centred heads, as in the notebook);
* the base blend's 18 x 18 confusion matrix (rows: true model, columns: predicted).

The GLM-5.3 stage, the test-like validation and the public scores are not recomputed: they are
copied from ``reports/*.json`` and the README results table, and each value says where it came from.
The output holds only aggregate numbers (no passage text), so it can be committed.
"""

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from name_that_llm.modeling.calibrated_blend import (
    calibrate_native_rows,
    load_native_expert,
)
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.native_member import prompt_groups

GUI = Path(__file__).resolve().parent
INTERIM = ROOT / "data" / "interim"
EXTERNAL = ROOT / "data" / "external"
REPORTS = ROOT / "reports"

# V18 (notebooks/kaggle_submission_v17_cal_14b_mbert18_q8_wemm4_qgroup_pb115hybrid.ipynb)
V18 = {
    "svm": {"weight": 0.1176, "scale": 3.5298},  # log_softmax(scale * svm scores)
    "q14": {"weight": 0.3275, "temp": 1.6615},
    "mbert": {"weight": 0.14, "temp": 1.0797},
    "q8": {"weight": 0.4203, "temp": 1.0259},
    "wemm4": {"weight": 0.2254, "temp": 1.0411},
}

# public leaderboard history, copied from the README results table
LB_HISTORY = [
    ("SVM + LoRA 4B", 0.537),
    ("+ LoRA 8B", 0.544),
    ("+ 4B LoRA on a 96k pool sample", 0.563),
    ("+ 8B LoRA on an 88k pool sample", 0.569),
    ("+ 5-fold 4B LoRA (186k)", 0.589),
    ("SVM + 5-fold 4B + 5-fold 8B", 0.607),
    ("+ 5-fold Mistral-7B LoRA", 0.611),
    ("+ 5-fold Qwen3-14B LoRA", 0.629),
    ("+ GLM-5.3 likelihood member (20%)", 0.655),
    ("GLM scored after a user-turn prefix", 0.662),
    ("+ prompt groups, Qwen3-Emb-8B expert, one model per passage", 0.663),
    ("without one model per passage", 0.684),
    ("without centring within groups", 0.690),
    ("re-weighted on test-like validation", 0.689),
    ("8B LoRA on its own base", 0.687),
    ("Tier 1: calibrated 5 members + PB-115 3-way RBF-SVC", 0.704),
    ("V18: ModernBERT-large replaces Mistral-7B + hybrid GLM head", 0.705),
    ("V19: + DocSVC-07nov + dense Qwen3-Emb-8B prompt groups", 0.701),
]


def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def recall(y, pred, k):
    support = np.bincount(y, minlength=k)
    hits = np.bincount(y[pred == y], minlength=k)
    return hits / np.maximum(support, 1)


def r4(x):
    return [round(float(v), 4) for v in x]


def main():
    train = pd.read_csv(ROOT / "data" / "raw" / "train.csv")
    q14 = pd.read_parquet(INTERIM / "lora14b_full" / "oof_logits.parquet")
    ids = q14.id.to_numpy()
    q14 = q14.set_index("id").loc[ids]
    labels = [c for c in q14.columns if c not in ("model", "fold")]
    k = len(labels)
    y = q14.model.map({lab: i for i, lab in enumerate(labels)}).to_numpy()
    fold = q14.fold.to_numpy()
    idx = pd.Series(np.arange(len(train)), index=train.id).loc[ids].to_numpy()
    texts = train.text.to_numpy()[idx]
    prompts = train.prompt_id.to_numpy()[idx]

    svm = joblib.load(INTERIM / "pool2000_w1_oof_scores.joblib")
    assert list(svm["classes"]) == labels
    mb = (
        pd.read_parquet(INTERIM / "modernbert_v17" / "oof_logits.parquet").set_index("id").loc[ids]
    )
    assert (mb.model.to_numpy() == q14.model.to_numpy()).all()
    q8 = load_native_expert(EXTERNAL / "native_q8", ids, "qwen8")
    wemm4 = load_native_expert(EXTERNAL / "native_wemm4", ids, "wemm4")
    assert q8["classes"] == labels and wemm4["classes"] == labels

    rows = np.arange(len(y))
    singletons = np.arange(len(y))
    tfidf = prompt_groups(texts)

    # each member's log-probabilities as the V18 blend uses them
    lp = {
        "svm": log_softmax(V18["svm"]["scale"] * svm["scores"][idx]),
        "q14": log_softmax(q14[labels].to_numpy(np.float64) / V18["q14"]["temp"]),
        "mbert": log_softmax(mb[labels].to_numpy(np.float64) / V18["mbert"]["temp"]),
    }
    native = {}
    for key, expert in (("q8", q8), ("wemm4", wemm4)):
        for name, groups, cent in (("plain", singletons, False), ("groups", tfidf, True)):
            cal = calibrate_native_rows(expert, rows, groups, cent)
            native[key, name] = log_softmax(cal / V18[key]["temp"])
    lp["q8"], lp["wemm4"] = native["q8", "plain"], native["wemm4", "plain"]

    def base_blend(variant):
        z = V18["svm"]["weight"] * lp["svm"]
        z = z + V18["q14"]["weight"] * lp["q14"] + V18["mbert"]["weight"] * lp["mbert"]
        z = log_softmax(z)
        for key in ("q8", "wemm4"):
            z = log_softmax(z + V18[key]["weight"] * native[key, variant])
        return z

    members = {}
    for key, z in lp.items():
        pred = z.argmax(1)
        members[key] = {
            "ba": round(balanced_accuracy(y, pred, k), 4),
            "recall": r4(recall(y, pred, k)),
            "fold_ba": [
                round(balanced_accuracy(y[fold == f], pred[fold == f], k), 4) for f in range(5)
            ],
        }

    blend = {}
    for variant in ("plain", "groups"):
        z = base_blend(variant)
        pred = z.argmax(1)
        conf = np.zeros((k, k), dtype=int)
        np.add.at(conf, (y, pred), 1)
        p = np.exp(z)
        blend[variant] = {
            "ba": round(balanced_accuracy(y, pred, k), 4),
            "recall": r4(recall(y, pred, k)),
            "confusion": conf.tolist(),
            "mean_top_prob": round(float(p.max(1).mean()), 4),
            "glm_mass_cut_30": round(float(np.quantile(p[:, [9, 10]].sum(1), 0.7)), 4),
        }
    # agreement: how often each pair of members picks the same model
    keys = list(lp)
    preds = {kk: lp[kk].argmax(1) for kk in keys}
    agree = [[round(float((preds[a] == preds[b]).mean()), 4) for b in keys] for a in keys]

    # prompt x model grid for the validation scene: fold of every prompt
    prompt_ids, prompt_ix = np.unique(prompts, return_inverse=True)
    prompt_fold = np.full(len(prompt_ids), -1)
    prompt_fold[prompt_ix] = fold
    assert all(len(set(fold[prompt_ix == p])) == 1 for p in range(len(prompt_ids)))
    present = np.zeros((len(prompt_ids), k), dtype=bool)
    present[prompt_ix, y] = True
    missing = [[int(p), int(c)] for p, c in zip(*np.nonzero(~present))]

    rep = {
        f: json.loads((REPORTS / f).read_text())
        for f in (
            "phase1_pb115_sinkhorn.json",
            "phase2_modernbert_eval.json",
            "v19_docsvc_eval.json",
            "pool2000_w1_cv_metrics.json",
        )
    }
    p1, p2 = rep["phase1_pb115_sinkhorn.json"], rep["phase2_modernbert_eval.json"]
    win = p2["drifted_4structure_testlike_vs_v16"]["winner_dropM7_mb18_w014_hybrid"]
    v16 = p2["drifted_4structure_testlike_vs_v16"]["v16_baseline"]

    data = {
        "labels": labels,
        "families": [lab.split("-")[0].rstrip("0123456789.") for lab in labels],
        "n": len(y),
        "n_prompts": len(prompt_ids),
        "support": np.bincount(y, minlength=k).tolist(),
        "prompt_fold": prompt_fold.tolist(),
        "grid_missing": missing,  # [prompt index, label index] cells with no passage
        "v18": V18,
        "members": members,
        "agreement": {"keys": keys, "matrix": agree},
        "base_blend": blend,
        "glm_stage": {
            "source": "reports/phase1_pb115_sinkhorn.json (winner_hybrid_rbf_svc)",
            **{
                kk: p1["winner_hybrid_rbf_svc"][kk]
                for kk in (
                    "glm_mode",
                    "glm_c",
                    "glm_c18",
                    "glm_weight",
                    "glm_w18",
                    "claude_fable_5_recall",
                    "glm_recall",
                    "plain_oof_ba",
                    "tfidf_oof_ba",
                )
            },
            "cover": 0.3,
            "max_tokens": 512,
            "features": 115,
            "v16_glm_recall": p1["baseline_v16"]["glm_recall"],
        },
        "v18_scores": {
            "source": "reports/phase2_modernbert_eval.json (winner_dropM7_mb18_w014_hybrid)",
            "full_oof": win["full"],
            "testlike_drifted": {s: win[s] for s in ("sparse", "bestfit", "flat", "full")},
            "testlike_mean": win["mean_drifted"],
            "v16_testlike": {s: v16[s] for s in ("sparse", "bestfit", "flat", "full")},
            "v16_mean": v16["mean_drifted"],
            "public_lb": 0.705,
            "modernbert": p2["modernbert_18c_standalone"],
        },
        "v19_candidate": rep["v19_docsvc_eval.json"]["selected_v19_config"],
        "svm_report": {
            "family_accuracy": round(rep["pool2000_w1_cv_metrics.json"]["family_accuracy"], 4),
            "within_family_accuracy": round(
                rep["pool2000_w1_cv_metrics.json"]["within_family_accuracy"], 4
            ),
        },
        "lb_history": [{"step": s, "lb": v} for s, v in LB_HISTORY],
    }
    out = GUI / "data.js"
    out.write_text("window.NTL3D = " + json.dumps(data, separators=(",", ":")) + ";\n", "utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")
    for key, m in members.items():
        print(f"  {key:6s} BA {m['ba']:.4f}")
    for variant, b in blend.items():
        print(f"  base blend ({variant}) BA {b['ba']:.4f}")


if __name__ == "__main__":
    main()
