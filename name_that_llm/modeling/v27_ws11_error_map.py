"""V25 error-cluster map, oracle-member headroom and a nested per-pair gate (V27 workstream 11).

Redoes the V18 cluster table of ``references/2026-12-14-major-error-clusters-plan.md`` for V25
(``tier_a_v25_eval._build_v25_components`` + the nested ATLAS-4B update + GLM step, plain and
TF-IDF-grouped OOF), so V27 effort goes where the points are:

  1. per-class recall, the disjoint cluster table (errors, BA ceiling, top-2 hit, mean words,
     share under 100 words) and what V18 -> V25 fixed or broke per cluster;
  2. per cluster, which existing member is right when V25 is wrong: Qwen3-14B, Gemma-4, Q8,
     WeMM4, ModernBERT, SVM, ATLAS-4B, the unpromoted Llama-3B ATLAS, the DeBERTa cliques, a
     SPO/DivEye logistic head and the GLM head. ATLAS-8B has only a stage-1 checkpoint (the 5-fold
     failed), so it has no OOF scores and is not usable;
  3. a nested, non-group-dependent gate: for the rows whose V25 top-2 is a given pair, a member
     is trusted to break the tie only if it beat V25 on that pair in the training folds. The rules
     are selected on the four training folds only and applied to the held-out fold.

All CV is ``GroupKFold(5)`` by ``prompt_id`` with the existing folds. Writes
``reports/v27_ws11_error_map.json``. Inputs are cached in ``data/interim/v27_ws11_error_map``.

    uv run python -m name_that_llm.modeling.v27_ws11_error_map
"""

from collections import Counter
import json
import pickle
import time

from loguru import logger
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import typer

from name_that_llm.clique_verifier import CLIQUE_SPECS
from name_that_llm.config import INTERIM_DATA_DIR, REPORTS_DIR
from name_that_llm.modeling.ambiguity_audit import V18_GLM_W3
from name_that_llm.modeling.calibrated_blend import make_prompt_bootstrap, nll_score, paired_ci
from name_that_llm.modeling.honest_readers import V18
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.modeling.tier_a_v25_eval import (
    _build_v25_components,
    _fit_glm_oof,
    _nll_paired_ci,
    _v25_pre_glm_and_post,
)

app = typer.Typer()

WORK_DIR = INTERIM_DATA_DIR / "v27_ws11_error_map"
OUT_PATH = REPORTS_DIR / "v27_ws11_error_map.json"
SPO_PATH = (
    INTERIM_DATA_DIR
    / "spo_diveye_5fold_out"
    / "spo_diveye_5fold"
    / "oof_spo_diveye_features.parquet"
)
LL3_PATH = (
    INTERIM_DATA_DIR
    / "atlas_llama3b_simpo_out"
    / "atlas_llama3b_simpo_5fold"
    / "oof_atlas_scores.parquet"
)
CLIQUE_DIR = INTERIM_DATA_DIR / "deberta_clique_5fold_out" / "deberta_clique_5fold"

CLUSTERS = (
    "GPT within-family",
    "Gemini within-family",
    "Claude<->GLM",
    "Claude within-family",
    "GPT<->Kimi",
    "Kimi<->Claude/GLM",
    "Remainder",
)
# Class set of each cluster, used as the context for the member override test.
CLUSTER_FAMILIES = {
    "GPT within-family": ("gpt",),
    "Gemini within-family": ("gemini",),
    "Claude<->GLM": ("claude", "glm"),
    "Claude within-family": ("claude",),
    "GPT<->Kimi": ("gpt", "kimi"),
    "Kimi<->Claude/GLM": ("kimi", "claude", "glm"),
}


def family(label: str) -> str:
    return label.split("-")[0]


def cluster_of(true_label: str, pred_label: str) -> str:
    """Disjoint cluster of one error, in the order of the V18 table."""
    a, b = family(true_label), family(pred_label)
    if a == b == "gpt":
        return CLUSTERS[0]
    if a == b == "gemini":
        return CLUSTERS[1]
    if {a, b} == {"claude", "glm"}:
        return CLUSTERS[2]
    if a == b == "claude":
        return CLUSTERS[3]
    if {a, b} == {"gpt", "kimi"}:
        return CLUSTERS[4]
    if "kimi" in (a, b) and ({a, b} - {"kimi"}) <= {"claude", "glm"}:
        return CLUSTERS[5]
    return CLUSTERS[6]


def v18_post(v, tfidf_groups: np.ndarray, tfidf: bool) -> np.ndarray:
    """V18 post-GLM log-probabilities (honest_readers.V18Parts.predict without the argmax)."""
    rows = np.arange(len(v.y))
    nat = v.native_lp(rows, tfidf_groups if tfidf else rows, tfidf)
    z = log_softmax(sum(V18[m][0] * v.lp[m] for m in v.lp) + nat)
    mass = np.exp(z)[:, v.glm].sum(1)
    sel = np.argsort(-mass, kind="stable")[: round(0.30 * len(rows))]
    z[sel] += v.delta[sel]
    return log_softmax(z)


def _centered(df: pd.DataFrame, prefix: str, labels: list[str]) -> np.ndarray:
    raw = df[[f"{prefix}__{c}" for c in labels]].to_numpy(dtype=np.float64)
    return raw - raw.mean(axis=1, keepdims=True)


def build_inputs() -> dict:
    """V25/V18 posts and every OOF member, cached as plain arrays."""
    cache = WORK_DIR / "inputs.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    comp = _build_v25_components()
    v, labels, n_cls = comp["v"], comp["labels"], comp["n_cls"]
    d_glm, _, _ = _fit_glm_oof(
        comp["x_pb"],
        comp["x_drift"],
        comp["col_names"],
        v.y,
        v.fold,
        labels,
        mode="hybrid_rbf_svc",
        llr_cap=2.0,
        w3=V18_GLM_W3,
    )
    _, _, v25_tf, _ = _v25_pre_glm_and_post(
        comp["v24_tfidf"], comp["cen_at"], d_glm, v.y, v.fold, labels
    )
    _, _, v25_p, _ = _v25_pre_glm_and_post(
        comp["v24_plain"], comp["cen_at"], d_glm, v.y, v.fold, labels
    )
    ll3 = pd.read_parquet(LL3_PATH).set_index("id").loc[v.ids]
    assert np.array_equal(ll3["fold"].to_numpy(), v.fold)
    spo = pd.read_parquet(SPO_PATH)
    spo["id"] = spo["id"].astype(str)
    spo = spo.set_index("id").loc[v.ids]
    assert np.array_equal(spo["fold"].to_numpy(dtype=np.int64), v.fold)
    feats = spo[[c for c in spo.columns if c not in ("model", "prompt_id", "fold")]]
    x_spo = feats.to_numpy(dtype=np.float64)
    spo_lp = np.zeros((len(v.y), n_cls))
    for f in range(5):
        tr, va = v.fold != f, v.fold == f
        sc = StandardScaler().fit(x_spo[tr])
        clf = LogisticRegression(C=0.1, max_iter=1000).fit(sc.transform(x_spo[tr]), v.y[tr])
        spo_lp[va] = np.log(np.clip(clf.predict_proba(sc.transform(x_spo[va])), 1e-12, 1.0))
    cliques = {}
    for cname, cl_labels in CLIQUE_SPECS.items():
        df = pd.read_parquet(CLIQUE_DIR / cname / "oof_clique_logits.parquet").set_index("id")
        raw = df.loc[v.ids][[f"logit__{c}" for c in cl_labels]].to_numpy(dtype=np.float64)
        full = np.full((len(v.y), n_cls), np.nan)
        for j, c in enumerate(cl_labels):
            full[:, labels.index(c)] = raw[:, j] - raw.mean(axis=1)
        cliques[f"deberta_{cname}"] = full
    members_p = {k: x for k, x in comp["lp_base_p"].items()}
    members_tf = {k: x for k, x in comp["lp_base_tf"].items()}
    extra = {
        "atlas4b": comp["cen_at"],
        "llama3b_atlas": _centered(ll3, "clipped_ll", labels),
        "spo_diveye_lr": log_softmax(spo_lp),
        "glm_head": d_glm,
        **cliques,
    }
    out = {
        "labels": labels,
        "y": v.y,
        "fold": v.fold,
        "prompt": v.prompt,
        "words": comp["words"],
        "v25_tf": v25_tf,
        "v25_p": v25_p,
        "v18_tf": v18_post(v, comp["tfidf_groups"], True),
        "v18_p": v18_post(v, comp["tfidf_groups"], False),
        "members_p": {**members_p, **extra},
        "members_tf": {**members_tf, **extra},
    }
    cache.write_bytes(pickle.dumps(out))
    return out


# --------------------------------------------------------------------------- part 1: cluster map


def per_class_recall(y, pred, labels):
    k = len(labels)
    sup = np.bincount(y, minlength=k)
    hit = np.bincount(y[pred == y], minlength=k)
    return hit / sup


def error_clusters(y, lp, labels, words) -> dict:
    pred = lp.argmax(1)
    k = len(labels)
    sup = np.bincount(y, minlength=k)
    top2 = np.argsort(-lp, axis=1)[:, :2]
    err = np.flatnonzero(pred != y)
    cl = np.array([cluster_of(labels[y[i]], labels[pred[i]]) for i in err])
    out = {}
    for name in CLUSTERS:
        rows = err[cl == name]
        out[name] = {
            "errors": len(rows),
            "share_of_errors": round(len(rows) / max(len(err), 1), 4),
            "ba_ceiling": round(float((1.0 / (sup[y[rows]] * k)).sum()), 4),
            "top2_hit": round(float((top2[rows] == y[rows, None]).any(1).mean()), 4)
            if len(rows)
            else None,
            "mean_words": round(float(words[rows].mean()), 1) if len(rows) else None,
            "share_lt100w": round(float((words[rows] < 100).mean()), 4) if len(rows) else None,
            "top_confusions": [
                [labels[a], labels[b], c]
                for (a, b), c in Counter(zip(y[rows], pred[rows], strict=True)).most_common(5)
            ],
        }
    out["_total_errors"] = len(err)
    return out


def v18_to_v25_change(y, lp18, lp25, labels) -> dict:
    p18, p25 = lp18.argmax(1), lp25.argmax(1)
    k = len(labels)
    sup = np.bincount(y, minlength=k)
    fixed = np.flatnonzero((p18 != y) & (p25 == y))
    broke = np.flatnonzero((p18 == y) & (p25 != y))
    out = {}
    for name in CLUSTERS:
        fx = [i for i in fixed if cluster_of(labels[y[i]], labels[p18[i]]) == name]
        bk = [i for i in broke if cluster_of(labels[y[i]], labels[p25[i]]) == name]
        out[name] = {
            "fixed": len(fx),
            "broken": len(bk),
            "net": len(fx) - len(bk),
            "net_ba": round(
                float(sum(1 / (sup[y[i]] * k) for i in fx) - sum(1 / (sup[y[i]] * k) for i in bk)),
                4,
            ),
        }
    out["_total"] = {"fixed": len(fixed), "broken": len(broke)}
    return out


def class_breakdown(y, lp, labels, n_worst: int = 7) -> dict:
    """Errors of the weakest classes by cluster and their main destinations."""
    pred = lp.argmax(1)
    rec = per_class_recall(y, pred, labels)
    out = {}
    for c in np.argsort(rec)[:n_worst]:
        rows = np.flatnonzero((y == c) & (pred != y))
        cl = Counter(cluster_of(labels[c], labels[pred[i]]) for i in rows)
        out[labels[c]] = {
            "recall": round(float(rec[c]), 4),
            "errors": len(rows),
            "by_cluster": dict(cl.most_common()),
            "to": [[labels[a], k] for a, k in Counter(pred[rows]).most_common(4)],
        }
    return out


def length_buckets(y, lp_v25, lp_v18, words, n_cls: int) -> dict:
    out = {}
    for name, lo, hi in (
        ("lt60", 0, 60),
        ("60_100", 60, 100),
        ("100_150", 100, 150),
        ("ge150", 150, 1e9),
    ):
        m = (words >= lo) & (words < hi)
        e25 = int((lp_v25.argmax(1)[m] != y[m]).sum())
        e18 = int((lp_v18.argmax(1)[m] != y[m]).sum())
        out[name] = {
            "n": int(m.sum()),
            "error_rate_v25": round(e25 / max(int(m.sum()), 1), 4),
            "errors_v25": e25,
            "errors_v18": e18,
        }
    return out


# --------------------------------------------------------------------------- part 2: oracle members


def member_pred(m: np.ndarray) -> np.ndarray:
    """Argmax of a member; NaN columns (clique members) are excluded."""
    x = np.where(np.isnan(m), -np.inf, m)
    return x.argmax(1)


def oracle_by_cluster(y, lp, members: dict, labels, words) -> dict:
    n, k = lp.shape
    pred = lp.argmax(1)
    top2 = np.argsort(-lp, axis=1)[:, :2]
    err_cl = np.array(
        [cluster_of(labels[y[i]], labels[pred[i]]) if pred[i] != y[i] else "" for i in range(n)]
    )
    fam_arr = np.array([family(c) for c in labels])
    mpred = {name: member_pred(m) for name, m in members.items()}
    # member prefers the truth over V25's choice inside V25's top-2 (override test)
    runner = np.where(top2[:, 0] == pred, top2[:, 1], top2[:, 0])
    out = {}
    for name in CLUSTERS[:-1]:
        fams = set(CLUSTER_FAMILIES[name])
        rows = np.flatnonzero(err_cl == name)
        in_set = np.isin(fam_arr[y], list(fams)) & np.isin(fam_arr[pred], list(fams))
        ctx_ok = np.flatnonzero(in_set & (pred == y))
        res = {"errors": len(rows), "members": {}}
        any_existing = np.zeros(len(rows), dtype=bool)
        any_pair = np.zeros(len(rows), dtype=bool)
        for mname, m in members.items():
            right = mpred[mname][rows] == y[rows]
            valid = ~np.isnan(m[rows, y[rows]])
            # override: member picks the better of V25's top-2
            a, b = pred, runner
            ma = np.where(np.isnan(m[np.arange(n), a]), np.nan, m[np.arange(n), a])
            mb = np.where(np.isnan(m[np.arange(n), b]), np.nan, m[np.arange(n), b])
            prefers_runner = mb > ma
            resc = prefers_runner[rows] & (runner[rows] == y[rows])
            brk = prefers_runner[ctx_ok]
            res["members"][mname] = {
                "right_when_v25_wrong": round(float(right[valid].mean()), 4)
                if valid.any()
                else None,
                "n_valid": int(valid.sum()),
                "pair_rescues": int(resc.sum()),
                "pair_breaks_on_v25_right": int(brk.sum()),
                "pair_net": int(resc.sum() - brk.sum()),
            }
            if not mname.startswith("deberta_") and mname != "glm_head":
                any_existing |= right
            any_pair |= resc
        res["any_member_right"] = int(any_existing.sum())
        res["any_member_right_frac"] = round(float(any_existing.mean()), 4) if len(rows) else None
        res["no_member_right"] = int((~any_existing).sum())
        res["any_member_prefers_truth_in_top2"] = int(any_pair.sum())
        sup = np.bincount(y, minlength=k)
        res["ba_ceiling_no_member_right"] = round(
            float((1.0 / (sup[y[rows[~any_existing]]] * k)).sum()), 4
        )
        out[name] = res
    return out


# --------------------------------------------------------------------------- part 3: nested gate

W_GRID = (0.5, 1.0, 2.0, 4.0, 8.0)
MIN_ROWS = 40
MIN_NET = 5
MIN_Z = 2.0


def _pair_stats(lp, members, rows, a, b, y):
    """Z-scored member log-odds for the pair (a,b) on ``rows``; V25 log-odds and truth flags."""
    s_v = lp[rows, a] - lp[rows, b]
    in_pair = (y[rows] == a) | (y[rows] == b)
    truth_a = y[rows] == a
    out = {}
    for mname, m in members.items():
        s = m[rows, a] - m[rows, b]
        if np.isnan(s).any():
            continue
        out[mname] = s
    return s_v, in_pair, truth_a, out


def select_rules(
    lp, members, y, tr_mask, pairs_arr, min_net: int = MIN_NET, min_z: float = MIN_Z
) -> list[dict]:
    """Per V25 top-2 pair, the (member, weight) with the best net gain on the training rows."""
    rules = []
    pair_keys = Counter(map(tuple, pairs_arr[tr_mask]))
    for (a, b), cnt in pair_keys.items():
        if cnt < MIN_ROWS:
            continue
        rows = np.flatnonzero(tr_mask & (pairs_arr[:, 0] == a) & (pairs_arr[:, 1] == b))
        s_v, in_pair, truth_a, ms = _pair_stats(lp, members, rows, a, b, y)
        if in_pair.sum() < MIN_ROWS:
            continue
        v_ok = (s_v > 0) == truth_a
        best = None
        for mname, s in ms.items():
            sd = float(s.std())
            if sd < 1e-9:
                continue
            sz = s / sd
            for w in W_GRID:
                new_ok = ((s_v + w * sz) > 0) == truth_a
                resc = int((new_ok & ~v_ok & in_pair).sum())
                brk = int((~new_ok & v_ok & in_pair).sum())
                net = resc - brk
                z = net / np.sqrt(max(resc + brk, 1))
                if best is None or net > best["net"]:
                    best = {
                        "pair": (int(a), int(b)),
                        "member": mname,
                        "w": w,
                        "sd": sd,
                        "net": net,
                        "z": float(z),
                        "n_pair_rows": int(in_pair.sum()),
                    }
        if best and best["net"] >= min_net and best["z"] >= min_z:
            rules.append(best)
    return rules


def apply_rules(lp, members, rules, rows_mask, pairs_arr) -> np.ndarray:
    out = lp.copy()
    for r in rules:
        a, b = r["pair"]
        rows = np.flatnonzero(rows_mask & (pairs_arr[:, 0] == a) & (pairs_arr[:, 1] == b))
        if not len(rows):
            continue
        m = members[r["member"]]
        delta = r["w"] * (m[rows, a] - m[rows, b]) / r["sd"]
        out[rows, a] += 0.5 * delta
        out[rows, b] -= 0.5 * delta
    return log_softmax(out)


def nested_gate(
    lp, members, y, fold, labels, boot, tag: str, min_net: int = MIN_NET, min_z: float = MIN_Z
) -> tuple[dict, np.ndarray]:
    n_cls = len(labels)
    top2 = np.argsort(-lp, axis=1)[:, :2]
    pairs_arr = np.sort(top2, axis=1)
    post = lp.copy()
    chosen = []
    for f in range(5):
        rules = select_rules(lp, members, y, fold != f, pairs_arr, min_net, min_z)
        post = np.where(
            (fold == f)[:, None], apply_rules(lp, members, rules, fold == f, pairs_arr), post
        )
        chosen.append(
            [
                {
                    "pair": [labels[r["pair"][0]], labels[r["pair"][1]]],
                    "member": r["member"],
                    "w": r["w"],
                    "train_net": r["net"],
                    "train_z": round(r["z"], 2),
                }
                for r in rules
            ]
        )
    pred_g, pred_v = post.argmax(1), lp.argmax(1)
    res = {
        "tag": tag,
        "min_net": min_net,
        "min_z": min_z,
        "v25_ba": round(balanced_accuracy(y, pred_v, n_cls), 4),
        "gate_ba": round(balanced_accuracy(y, pred_g, n_cls), 4),
        "ba_delta_ci": paired_ci(y, pred_g, pred_v, n_cls, boot),
        "v25_nll": round(nll_score(lp, y), 4),
        "gate_nll": round(nll_score(post, y), 4),
        "nll_delta_ci": _nll_paired_ci(post, lp, y, boot),
        "rows_changed": int((pred_g != pred_v).sum()),
        "fixed": int(((pred_g == y) & (pred_v != y)).sum()),
        "broken": int(((pred_g != y) & (pred_v == y)).sum()),
        "rules_per_fold": [len(c) for c in chosen],
        "rules_by_fold": chosen,
    }
    return res, post


def insample_pair_table(lp, members, y, labels, top_n: int = 20) -> list[dict]:
    """Descriptive only: best member per V25 top-2 pair on ALL rows (not nested, optimistic)."""
    top2 = np.argsort(-lp, axis=1)[:, :2]
    pairs_arr = np.sort(top2, axis=1)
    allm = np.ones(len(y), dtype=bool)
    rules = select_rules_loose(lp, members, y, allm, pairs_arr)
    rules.sort(key=lambda r: -r["net"])
    return [
        {
            "pair": [labels[r["pair"][0]], labels[r["pair"][1]]],
            "member": r["member"],
            "w": r["w"],
            "net": r["net"],
            "z": round(r["z"], 2),
            "pair_rows": r["n_pair_rows"],
            "v25_pair_acc": r["v25_acc"],
            "member_alone_pair_acc": r["member_acc"],
        }
        for r in rules[:top_n]
    ]


def select_rules_loose(lp, members, y, mask, pairs_arr) -> list[dict]:
    out = []
    for (a, b), cnt in Counter(map(tuple, pairs_arr[mask])).items():
        if cnt < MIN_ROWS:
            continue
        rows = np.flatnonzero(mask & (pairs_arr[:, 0] == a) & (pairs_arr[:, 1] == b))
        s_v, in_pair, truth_a, ms = _pair_stats(lp, members, rows, a, b, y)
        if in_pair.sum() < MIN_ROWS:
            continue
        v_ok = ((s_v > 0) == truth_a)[in_pair]
        best = None
        for mname, s in ms.items():
            sd = float(s.std())
            if sd < 1e-9:
                continue
            m_ok = ((s > 0) == truth_a)[in_pair]
            for w in W_GRID:
                new_ok = (((s_v + w * s / sd) > 0) == truth_a)[in_pair]
                resc = int((new_ok & ~v_ok).sum())
                brk = int((~new_ok & v_ok).sum())
                net = resc - brk
                if best is None or net > best["net"]:
                    best = {
                        "pair": (int(a), int(b)),
                        "member": mname,
                        "w": w,
                        "net": net,
                        "z": net / np.sqrt(max(resc + brk, 1)),
                        "n_pair_rows": int(in_pair.sum()),
                        "v25_acc": round(float(v_ok.mean()), 4),
                        "member_acc": round(float(m_ok.mean()), 4),
                    }
        if best:
            out.append(best)
    return out


@app.command()
def main(draws: int = 2000):
    t0 = time.time()
    d = build_inputs()
    labels, y, fold, words = d["labels"], d["y"], d["fold"], d["words"]
    n_cls = len(labels)
    boot = make_prompt_bootstrap(d["prompt"], draws)
    report: dict = {}
    for tag in ("plain", "tfidf"):
        v25 = d["v25_p"] if tag == "plain" else d["v25_tf"]
        v18 = d["v18_p"] if tag == "plain" else d["v18_tf"]
        members = d["members_p"] if tag == "plain" else d["members_tf"]
        rec25 = per_class_recall(y, v25.argmax(1), labels)
        rec18 = per_class_recall(y, v18.argmax(1), labels)
        sec = {
            "v25_ba": round(balanced_accuracy(y, v25.argmax(1), n_cls), 4),
            "v18_ba": round(balanced_accuracy(y, v18.argmax(1), n_cls), 4),
            "v25_errors": int((v25.argmax(1) != y).sum()),
            "v18_errors": int((v18.argmax(1) != y).sum()),
            "per_class_recall": {
                c: {
                    "v25": round(float(rec25[i]), 4),
                    "v18": round(float(rec18[i]), 4),
                    "delta": round(float(rec25[i] - rec18[i]), 4),
                    "n": int((y == i).sum()),
                }
                for i, c in enumerate(labels)
            },
            "clusters_v25": error_clusters(y, v25, labels, words),
            "clusters_v18": error_clusters(y, v18, labels, words),
            "v18_to_v25": v18_to_v25_change(y, v18, v25, labels),
            "oracle_members": oracle_by_cluster(y, v25, members, labels, words),
            "member_solo_ba": {
                m: round(
                    balanced_accuracy(
                        y[~np.isnan(x).any(1)], member_pred(x)[~np.isnan(x).any(1)], n_cls
                    ),
                    4,
                )
                for m, x in members.items()
                if not m.startswith("deberta_")
            },
        }
        logger.info(f"[{tag}] v25 BA {sec['v25_ba']} v18 BA {sec['v18_ba']}")
        sec["insample_best_member_per_pair"] = insample_pair_table(v25, members, y, labels)
        gate, _ = nested_gate(v25, members, y, fold, labels, boot, tag)
        sec["nested_pair_gate"] = gate
        sec["gate_sensitivity"] = [
            {
                k: g[k]
                for k in (
                    "min_net",
                    "min_z",
                    "gate_ba",
                    "ba_delta_ci",
                    "nll_delta_ci",
                    "rows_changed",
                    "fixed",
                    "broken",
                    "rules_per_fold",
                )
            }
            for g in (
                nested_gate(v25, members, y, fold, labels, boot, tag, mn, mz)[0]
                for mn, mz in ((3, 1.5), (2, 1.0), (1, 0.0))
            )
        ]
        sec["weakest_classes"] = class_breakdown(y, v25, labels)
        sec["length_buckets"] = length_buckets(y, v25, v18, words, n_cls)
        logger.info(
            f"[{tag}] gate BA {gate['gate_ba']} vs {gate['v25_ba']} "
            f"{gate['ba_delta_ci']} fixed {gate['fixed']} broken {gate['broken']}"
        )
        report[tag] = sec
    short = words < 60
    report["_meta"] = {
        "n": len(y),
        "short_lt60": int(short.sum()),
        "atlas_8b": "stage-1 checkpoint only (5-fold failed); no OOF scores, not usable",
        "gate_rules": {"min_rows": MIN_ROWS, "min_net": MIN_NET, "min_z": MIN_Z, "w_grid": W_GRID},
        "bootstrap_draws": draws,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    logger.info(f"Wrote {OUT_PATH} in {report['_meta']['elapsed_s']}s")


if __name__ == "__main__":
    app()
