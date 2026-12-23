"""V27 ws07: what would a larger GLM cover (35/40/50% of passages) gain over V25's 30%?

The GLM stage scores the top ``cover`` share of test passages by GLM mass of the pre-GLM blend, and
its cost is linear in the cover (about 5.94 s a passage, x1.25 reserve; see
``references/2026-12-19-v27-ws07-time-budget.md``). The GLM features are stored for all 2,699
train passages (``data/external/pb115``), so the gain of a larger cover is measurable offline,
with the V25 gate: nested ATLAS OOF (``tier_a_v25_eval`` helpers), paired prompt-bootstrap CI
against V25, the three drifted ``testlike`` structures, Dirichlet prior shifts and the <10-token
OOD clamp. The pre-GLM blend (ATLAS weight fitted with the 30% cover inside) is reused unchanged,
so the covers differ only in which passages receive the GLM log-delta.

    uv run python -m name_that_llm.modeling.v27_ws07_glm_cover_eval
"""

import json
import time

from loguru import logger
import numpy as np
import typer

from name_that_llm.config import REPORTS_DIR
from name_that_llm.modeling.ambiguity_audit import V18_GLM_W3, _apply_glm_delta, _glm_top_mask
from name_that_llm.modeling.calibrated_blend import (
    STRESS_STRUCTURES,
    make_prompt_bootstrap,
    nll_score,
    paired_ci,
)
from name_that_llm.modeling.postprocess import balanced_accuracy
from name_that_llm.modeling.tier_a_v25_eval import (
    CONCENTRATIONS,
    _build_v25_components,
    _draw_prior_shift_indices,
    _fit_glm_oof,
    _min_class_recall,
    _nll_paired_ci,
    _stress_eval_posts,
    _v25_pre_glm_and_post,
)

app = typer.Typer()

COVERS = (0.0, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 1.0)


def _stress_raw(post_p, post_tf, v, stress_draws, seed_offset=0):
    """Per-draw BA per structure, for paired deltas between covers (same rng seeds)."""
    n_cls = len(v.labels)
    out = {}
    for si, st in enumerate(STRESS_STRUCTURES[:3]):
        rng = np.random.default_rng(700 + seed_offset + si)
        bas = []
        for di in range(stress_draws):
            idx_s, _ = st.draw(v.y, v.prompt, v.text, n_cls, rng)
            src = post_tf[di % len(post_tf)] if st.native_cent else post_p[di % len(post_p)]
            bas.append(balanced_accuracy(v.y[idx_s], src[idx_s].argmax(1), n_cls))
        out[st.name] = np.asarray(bas)
    return out


@app.command()
def main(draws: int = 2000, stress_draws: int = 200):
    t0 = time.time()
    comp = _build_v25_components()
    v, labels, n_cls = comp["v"], comp["labels"], comp["n_cls"]
    boot = make_prompt_bootstrap(v.prompt, draws)
    d_glm, d_drift, d_s10 = _fit_glm_oof(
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
    lp_pre_tf, _, v25_tf, _ = _v25_pre_glm_and_post(
        comp["v24_tfidf"], comp["cen_at"], d_glm, v.y, v.fold, labels
    )
    lp_pre_p, _, v25_p, _ = _v25_pre_glm_and_post(
        comp["v24_plain"], comp["cen_at"], d_glm, v.y, v.fold, labels
    )
    assert abs(balanced_accuracy(v.y, v25_tf.argmax(1), n_cls) - 0.7572) <= 0.0005
    assert abs(balanced_accuracy(v.y, v25_p.argmax(1), n_cls) - 0.7424) <= 0.0005

    rng = np.random.default_rng(2026)
    prior_idx = {}
    for conc in CONCENTRATIONS:
        key = "uniform" if conc is None else f"conc_{conc:g}"
        prior_idx[key] = [
            _draw_prior_shift_indices(v.y, n_cls, conc, 2000, rng) for _ in range(100)
        ]

    rows, stress_ref = {}, None
    for cover in COVERS:
        if cover == 0.0:
            m_tf = m_p = np.zeros(len(v.y), dtype=bool)
        else:
            m_tf = _glm_top_mask(lp_pre_tf, labels, cover)
            m_p = _glm_top_mask(lp_pre_p, labels, cover)
        post_tf = _apply_glm_delta(lp_pre_tf, d_glm, m_tf)
        post_p = _apply_glm_delta(lp_pre_p, d_glm, m_p)
        pt, pp = post_tf.argmax(1), post_p.argmax(1)
        dr_tf = [_apply_glm_delta(lp_pre_tf, dg, m_tf) for dg in d_drift]
        dr_p = [_apply_glm_delta(lp_pre_p, dg, m_p) for dg in d_drift]
        stress = _stress_eval_posts(dr_p, dr_tf, v, stress_draws, seed_offset=0)
        raw = _stress_raw(dr_p, dr_tf, v, stress_draws, seed_offset=0)
        if cover == 0.30:
            stress_ref = raw
        pri = {}
        for key, lst in prior_idx.items():
            bas = [balanced_accuracy(v.y[i], post_tf[i].argmax(1), n_cls) for i in lst]
            mrs = [_min_class_recall(v.y[i], post_tf[i].argmax(1), n_cls) for i in lst]
            pri[key] = {
                "ba": round(float(np.mean(bas)), 4),
                "min_rec": round(float(np.mean(mrs)), 4),
            }
        s10 = _apply_glm_delta(lp_pre_tf, d_s10, m_tf)
        rows[f"{cover:.2f}"] = {
            "cover": cover,
            "tfidf_ba": round(balanced_accuracy(v.y, pt, n_cls), 4),
            "tfidf_ba_vs_v25": paired_ci(v.y, pt, v25_tf.argmax(1), n_cls, boot),
            "tfidf_nll": round(nll_score(post_tf, v.y), 4),
            "tfidf_nll_vs_v25": _nll_paired_ci(post_tf, v25_tf, v.y, boot),
            "plain_ba": round(balanced_accuracy(v.y, pp, n_cls), 4),
            "plain_ba_vs_v25": paired_ci(v.y, pp, v25_p.argmax(1), n_cls, boot),
            "plain_nll": round(nll_score(post_p, v.y), 4),
            "plain_nll_vs_v25": _nll_paired_ci(post_p, v25_p, v.y, boot),
            "stress_drifted": stress,
            "prior_shift_tfidf": pri,
            "ood_short10_ba": round(balanced_accuracy(v.y, s10.argmax(1), n_cls), 4),
            "_stress_raw": raw,
        }
    # paired stress deltas vs the 30% cover (same draws), in SE units
    for r in rows.values():
        d = {}
        for name, arr in r.pop("_stress_raw").items():
            diff = arr - stress_ref[name]
            d[name] = {
                "delta": round(float(diff.mean()), 4),
                "se": round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 4),
            }
        r["stress_delta_vs_30"] = d
        r["stress_mean_drifted_delta_vs_30"] = round(
            float(np.mean([x["delta"] for x in d.values()])), 4
        )
    out = {
        "note": "GLM cover sweep on V25 nested OOF, pre-GLM blend held at its 30%-fitted weights",
        "covers": rows,
        "elapsed_s": round(time.time() - t0, 1),
    }
    path = REPORTS_DIR / "v27_ws07_glm_cover_eval.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    logger.info(f"Wrote {path}")


if __name__ == "__main__":
    app()
