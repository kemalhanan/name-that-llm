"""Judge step 4 of references/2026-12-02-top10-zero-budget-plan.md: is the new 14B a better member?

The step-4 14B (``14b-step4``: one stage-1 pass over the 206,188-row capped pool, then the same
5-fold stage 2) is judged by the rule of section 20: put it in the old 14B's place in V18 with every
weight and temperature refitted by log-loss inside the other folds (``nested_cv_base_calibration``)
and the GLM step after. It must lower log-loss with the 95% paired prompt-bootstrap range below
zero, and not lose on the three test-like checks. Score after the GLM step is reported too, but it
cannot resolve a member of this size.

Each refit runs twice: with Q8's and WeMM4's plain heads (as ``step3_blend.py`` does), and with
their centred heads on TF-IDF prompt groups of all of ``train.csv`` (what V18 runs on Kaggle). On
``train.csv`` those groups split the 150 prompts into 375 pieces, 372 of them from a single prompt,
so the centring there leans on how ``train.csv`` is built; the test-like checks are the fair test
of it. Log-loss is given before and after the GLM step (section 24 of the plan asked for both).

Also printed: each 14B alone and the two averaged (plain balanced accuracy, and log-loss after one
temperature per fold fitted on the other folds, with a paired range); per label, the change in
log-loss and recall with its standard error, and what the capped pool holds for that label (how many
Open Pool rows the cap left out, the mb2k and Claude-set shares, and the typography gap to
``train.csv`` with uniform draws and with ``match_weight`` draws); and how much each model's
per-passage log-loss and errors overlap with the others (Pearson raw and capped at 4 and 5,
Spearman, and the correlation of being wrong).

The test-like checks keep V18's own weights and change only the 14B: swapped for the new one, or
half of its weight moved to the new one ("both 14Bs"), each at its own fitted temperature, as
``step3_blend.py`` adds a member: refitting every weight inside each of 200 draws per structure
would take hours.

Needs ``data/interim/lora14b_step4/oof_logits.parquet`` (from the Kaggle kernel
``ntl-lora-14b-step4``, ``lora_out_14b_step4/``), the step-3 and older runs' out-of-fold logits,
``data/interim/step4/pool_capped.parquet`` and V18's inputs, as ``honest_readers.py`` does.

    uv run python -m name_that_llm.modeling.step4_blend

Writes ``reports/step4_blend_v18.json``.

With ``--member mbert`` it judges step 4's ModernBERT-large the same way, in ModernBERT v17's place:
``data/interim/modernbert_step4/oof_logits.parquet`` from the Kaggle kernel
``ntl-modernbert-large-step4`` (``modernbert_step4_out/``), trained on
``step4_pool.py --draw match_weight``. Writes ``reports/step4_mbert_v18.json``.

    uv run python -m name_that_llm.modeling.step4_blend --member mbert
"""

import json

from loguru import logger
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import typer

from name_that_llm.config import INTERIM_DATA_DIR, REPORTS_DIR
from name_that_llm.modeling.calibrated_blend import (
    STRESS_STRUCTURES,
    calibrate_native_rows,
    fit_temperature,
    make_prompt_bootstrap,
    nested_cv_base_calibration,
    paired_ci,
)
from name_that_llm.modeling.honest_readers import V18, V18Parts
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.step3_blend import V18_MEMBERS, calibrated_rows, load_run, mean_ci
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.native_member import prompt_groups
from name_that_llm.step3_pool import NEW_POOL
from name_that_llm.step4_pool import KEEP_ALL, available

app = typer.Typer()

# the V18 member step 4 replaces -> its run, step 4's run, and the names and report used for them
CANDIDATES = {
    "q14": {
        "old_run": "lora14b_full",
        "new_run": "lora14b_step4",
        "old": "old 14b-full",
        "new": "14b-step4",
        "both": "14Bs",
        "place": "the 14B's place",
        "report": "step4_blend_v18.json",
    },
    "mbert": {
        "old_run": "modernbert_v17",
        "new_run": "modernbert_step4",
        "old": "old mbert-v17",
        "new": "mbert-step4",
        "both": "ModernBERTs",
        "place": "ModernBERT's place",
        "report": "step4_mbert_v18.json",
    },
}
# for the overlap audit: folder, and how its stage-1 pool was drawn
OTHERS = {
    "4b-full": ("lora4b_full", "match_weight"),
    "8b-full": ("lora8b_full", "match_weight"),
    "mistral7b": ("lora_mistral7b_full", "match_weight"),
    "qwen25-7b": ("lora_qwen25_7b_full", "match_weight"),
    "4b-A": ("lora4b_step3a", "match_weight"),
    "4b-B": ("lora4b_step3b", "uniform"),
    "4b-C": ("lora4b_step3c", "uniform"),
    "4b-D": ("lora4b_step3d", "uniform"),
}
MARKS = {"curly_apos": "’", "straight_apos": "'", "straight_dq": '"', "em_dash": "—"}


def glm_lp(v: V18Parts, lp: np.ndarray) -> np.ndarray:
    """V18's GLM step on all of train.csv, as log-probabilities (its argmax is the prediction)."""
    z = log_softmax(lp)
    sel = np.argsort(-np.exp(z)[:, v.glm].sum(1), kind="stable")[: round(0.30 * len(z))]
    z[sel] += v.delta[sel]
    return log_softmax(z)


def refit(v: V18Parts, members: dict, sets: dict, boot: list) -> dict:
    """Every weight and temperature refitted inside the other folds; changes against the first set."""
    rows = np.arange(len(v.y))
    out, ll, ll_glm, base = {}, {}, {}, None
    for name, ms in sets.items():
        r = nested_cv_base_calibration(members, ms, v.y, v.fold)
        z = glm_lp(v, r["oof_lp"])
        pred = z.argmax(1)
        ll[name], ll_glm[name] = -r["oof_lp"][rows, v.y], -z[rows, v.y]
        row = {
            "before_glm": round(balanced_accuracy(v.y, r["oof_lp"].argmax(1), v.k), 4),
            "after_glm": round(balanced_accuracy(v.y, pred, v.k), 4),
            "log_loss": round(float(ll[name].mean()), 4),
            "log_loss_after_glm": round(float(ll_glm[name].mean()), 4),
            "mean_weights": r["mean_w_eff"],
        }
        if base is None:
            base = (pred, name)
        else:
            row["change"] = paired_ci(v.y, pred, base[0], v.k, boot)
            row["log_loss_change"] = mean_ci(ll[name] - ll[base[1]], boot)
            row["log_loss_after_glm_change"] = mean_ci(ll_glm[name] - ll_glm[base[1]], boot)
        out[name] = row
        logger.info(f"refit, {name}: {row}")
    return out


def overlap(v: V18Parts, lps: dict, cal: dict, a: str, b: str) -> dict:
    """How alike two members' per-passage calibrated log-losses and errors are."""
    x, y = cal[a], cal[b]
    wrong_a, wrong_b = lps[a].argmax(1) != v.y, lps[b].argmax(1) != v.y
    r = lambda p, q: round(float(np.corrcoef(p, q)[0, 1]), 3)
    return {
        "pearson": r(x, y),
        "pearson_cap4": r(np.minimum(x, 4), np.minimum(y, 4)),
        "pearson_cap5": r(np.minimum(x, 5), np.minimum(y, 5)),
        "spearman": round(float(spearmanr(x, y)[0]), 3),
        "error_corr": r(wrong_a.astype(float), wrong_b.astype(float)),
    }


def pool_by_label(labels: list[str], train: pd.DataFrame) -> dict:
    """Per label: what the cap left out, mb2k and Claude-set shares, and the typography gap to
    train.csv (summed over the four marks' passage shares) with uniform and match_weight draws."""
    d, _ = available(set(labels))
    mw = pd.read_parquet(NEW_POOL, columns=["text", "match_weight"]).drop_duplicates("text")
    d = d.merge(mw, on="text", how="left")
    pool = pd.read_parquet(INTERIM_DATA_DIR / "step4" / "pool_capped.parquet")
    share = lambda t: {k: t.str.contains(m, regex=False).mean() for k, m in MARKS.items()}
    gap = lambda a, b: round(float(sum(abs(a[k] - b[k]) for k in MARKS)), 3)
    out = {}
    for i, (label, g) in enumerate(d.groupby("model")):
        keep, rest = g[g.source.isin(KEEP_ALL)], g[~g.source.isin(KEEP_ALL)]
        rng = np.random.default_rng([12, i])  # step4_pool's seed and order
        w = rest.match_weight.fillna(1.0).clip(lower=1e-6).to_numpy()
        keys = rng.random(len(rest)) ** (1.0 / w)
        weighted = pd.concat([keep, rest.iloc[np.argsort(-keys)[: 13_000 - len(keep)]]])
        uni = pool[pool.model == label]
        tr = share(train.text[train.model == label])
        out[label] = {
            "open_pool_rows": len(rest),
            "open_pool_left_out": max(0, len(rest) - (13_000 - len(keep))),
            "mb2k_share": round(float((uni.source == "mb2k").mean()), 3),
            "claude_set_share": round(float((uni.source == "newauth_cg").mean()), 3),
            "typography_gap_uniform": gap(share(uni.text), tr),
            "typography_gap_match_weight": gap(share(weighted.text), tr),
        }
    return out


@app.command()
def main(
    draws: int = 2000,
    stress_draws: int = 200,
    member: str = typer.Option("q14", help="The V18 member step 4 replaces: q14 or mbert."),
):
    spec = CANDIDATES[member]
    new_name, old_name = spec["new"], spec["old"]
    v = V18Parts()
    rows = np.arange(len(v.y))
    ba = lambda p: balanced_accuracy(v.y, p, v.k)
    boot = make_prompt_bootstrap(v.prompt, draws)
    new = load_run(v, spec["new_run"])
    old = load_run(v, spec["old_run"])
    avg = log_softmax((old + new) / 2)
    t_old, t_new = 1 / fit_temperature(old, v.y), 1 / fit_temperature(new, v.y)
    out = {"temperature": {old_name: round(t_old, 4), new_name: round(t_new, 4)}}

    # each run alone, and the two averaged
    cal_old, cal_new, cal_avg = (calibrated_rows(v, x) for x in (old, new, avg))
    out["alone"] = {
        old_name: {
            "plain": round(ba(old.argmax(1)), 4),
            "cal_log_loss": round(cal_old.mean(), 4),
        },
        new_name: {
            "plain": round(ba(new.argmax(1)), 4),
            "cal_log_loss": round(cal_new.mean(), 4),
        },
        "both averaged": {
            "plain": round(ba(avg.argmax(1)), 4),
            "cal_log_loss": round(cal_avg.mean(), 4),
        },
        "new - old": {
            "plain": paired_ci(v.y, new.argmax(1), old.argmax(1), v.k, boot),
            "cal_log_loss": mean_ci(cal_new - cal_old, boot),
        },
        "averaged - old": {
            "plain": paired_ci(v.y, avg.argmax(1), old.argmax(1), v.k, boot),
            "cal_log_loss": mean_ci(cal_avg - cal_old, boot),
        },
    }
    logger.info(f"alone: {out['alone']}")

    # per label: log-loss and recall changes with their standard errors, and the pool behind them
    members = dict(v.lp)
    for n in v.native:
        members[n] = calibrate_native_rows(v.native[n], rows, rows, False)
    cal_q8 = calibrated_rows(v, members["q8"])
    train = pd.DataFrame({"text": v.text, "model": np.array(v.labels)[v.y]})
    pool = pool_by_label(v.labels, train)
    per_label = {}
    for c, lab in enumerate(v.labels):
        m = v.y == c
        d = cal_new[m] - cal_old[m]
        hit_new, hit_old = (new.argmax(1)[m] == c), (old.argmax(1)[m] == c)
        r_q8 = lambda x, m=m: float(np.corrcoef(x[m], cal_q8[m])[0, 1])
        per_label[lab] = {
            "log_loss_change": round(float(d.mean()), 3),
            "log_loss_change_se": round(float(d.std(ddof=1) / np.sqrt(m.sum())), 3),
            "recall_change": round(float(hit_new.mean() - hit_old.mean()), 3),
            "q8_corr_change": round(r_q8(cal_new) - r_q8(cal_old), 3),
            **pool[lab],
        }
    out["per_label"] = per_label
    z = np.array([p["log_loss_change"] / p["log_loss_change_se"] for p in per_label.values()])
    out["per_label_summary"] = {
        "labels_better": int((z < 0).sum()),
        "beyond_2_se": [
            lab
            for lab, p in per_label.items()
            if abs(p["log_loss_change"]) > 2 * p["log_loss_change_se"]
        ],
    }
    logger.info(f"per label: {out['per_label_summary']}")

    # refitted V18: swap, add, drop; plain native heads, then V18's centred ones on TF-IDF groups
    members[new_name] = new
    sets = {
        "V18 refitted": V18_MEMBERS,
        f"{new_name} in {spec['place']}": [m if m != member else new_name for m in V18_MEMBERS],
        f"+ {new_name} (both {spec['both']})": V18_MEMBERS + [new_name],
        f"{member} dropped": [m for m in V18_MEMBERS if m != member],
    }
    out["refit"] = refit(v, members, sets, boot)
    groups = prompt_groups(v.text)
    one = [len(set(v.prompt[groups == g])) == 1 for g in np.unique(groups)]
    whole = [
        o and (groups == g).sum() == (v.prompt == v.prompt[groups == g][0]).sum()
        for g, o in zip(np.unique(groups), one)
    ]
    out["tfidf_groups"] = {
        "groups": int(groups.max() + 1),
        "prompts": int(v.prompt.max() + 1),
        "from_one_prompt": int(sum(one)),
        "whole_prompt": int(sum(whole)),
        "median_size": float(np.median(np.bincount(groups))),
    }
    logger.info(f"TF-IDF groups on train.csv: {out['tfidf_groups']}")
    cent = dict(members)
    for n in v.native:
        cent[n] = calibrate_native_rows(v.native[n], rows, groups, True)
    out["refit_centred_natives"] = refit(
        v, cent, {k: s for k, s in sets.items() if "dropped" not in k}, boot
    )

    # overlap audit
    lps = dict(members)
    for name, (folder, _) in OTHERS.items():
        try:
            lps[name] = load_run(v, folder)
        except (AssertionError, FileNotFoundError, KeyError) as e:  # other folds, or not here
            logger.warning(f"overlap: skipping {name} ({type(e).__name__}: {e})")
    cal = {m: calibrated_rows(v, lps[m]) for m in lps}
    others = ["q8", "wemm4", *(m for m in ("mbert", "q14") if m != member), "svm"]
    others += [n for n in OTHERS if n in lps]
    out["overlap"] = {
        a: {b: overlap(v, lps, cal, a, b) for b in others if b != a}
        for a in (member, new_name, "4b-B", "4b-C")
    }
    out["overlap"][f"{member} vs {new_name}"] = overlap(v, lps, cal, member, new_name)
    out["overlap_sampling"] = {name: s for name, (_, s) in OTHERS.items()}
    logger.info(
        f"overlap, {new_name} vs q8: {out['overlap'][new_name]['q8']}; "
        f"{member} vs q8: {out['overlap'][member]['q8']}"
    )

    # test-like checks: V18's weights kept; the member swapped, or half its weight moved to the new one
    new_lp = log_softmax(new / t_new)
    w = V18[member][0]
    variants = {"swap": 1.0, f"both {spec['both']}, half each": 0.5}
    out["testlike"] = {}
    for st in STRESS_STRUCTURES:
        n_draws = 1 if (st.base >= 1.0 and st.sigma == 0.0) else stress_draws
        rng = np.random.default_rng(0)
        d = {name: [] for name in variants}
        for _ in range(n_draws):
            rs, grp = st.draw(v.y, v.prompt, v.text, v.k, rng)
            nat = v.native_lp(rs, grp, st.native_cent)
            b = balanced_accuracy(v.y[rs], v.predict(rs, nat), v.k)
            for name, f in variants.items():
                extra = f * w * (new_lp[rs] - v.lp[member][rs])
                d[name].append(balanced_accuracy(v.y[rs], v.predict(rs, nat, extra), v.k) - b)
        out["testlike"][st.name] = {
            name: {
                "mean": round(float(np.mean(x)), 4),
                "sd": round(float(np.std(x)), 4),
                "se": round(float(np.std(x) / np.sqrt(len(x))), 4),
                "share_above_zero": round(float(np.mean(np.array(x) > 0)), 3),
            }
            for name, x in d.items()
        }
        logger.info(f"test-like {st.name}: {out['testlike'][st.name]}")
    native = v.native_lp(rows, rows, False)
    base_pred = v.predict(rows, native)
    out["fixed_weights_plain"] = {
        name: paired_ci(
            v.y, v.predict(rows, native, f * w * (new_lp - v.lp[member])), base_pred, v.k, boot
        )
        for name, f in variants.items()
    }
    logger.info(f"fixed weights, plain: {out['fixed_weights_plain']}")

    path = REPORTS_DIR / spec["report"]
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    logger.info(f"wrote {path}")


if __name__ == "__main__":
    app()
