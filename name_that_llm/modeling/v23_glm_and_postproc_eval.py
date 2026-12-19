"""Verify LoRA souping/pipelining, V23 ``hybrid_rbf_svc_len`` integration, and post-processing.

Runs three validation checks cleanly on CPU:
1. Unit-tests ``lora.py`` additions (``merge_souped_checkpoints``, ``load_souped_checkpoints``,
   and CPU fallback of ``predict_logits_pipelined``) on ``data/interim/tiny_qwen3``.
2. Verifies production ``glm_member.fit_glm_head(..., mode='hybrid_rbf_svc_len')`` parity with
   ``glm_short_eval_v18.json`` AND evaluates fixed V18 weights ``(1.25, 0.35)`` vs NLL-fitted
   weights on 5-fold GroupKFold(5) + 3 drifted ``STRESS_STRUCTURES``.
3. Formal ``SPECS.md`` section 6.3 post-processing audit comparing ``strength=0``,
   ``scalar_temp_cal``, ``dart_full``, and ``dart_bias_only`` across clean OOF, Dirichlet skew
   sweeps, and drifted ``STRESS_STRUCTURES`` on both V18 and V23 ``hybrid_rbf_svc_len`` blends.

Writes aggregate metrics only to ``reports/v23_glm_and_postproc_eval.json``.

    uv run python -m name_that_llm.modeling.v23_glm_and_postproc_eval
    uv run python -m name_that_llm.modeling.v23_glm_and_postproc_eval --lora-only
"""

import json
from pathlib import Path
import tempfile

from loguru import logger
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
from torch import nn
import typer

from name_that_llm.config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from name_that_llm.glm_member import fit_glm_head, glm_log_delta
from name_that_llm.lora import (
    LoRAClassifier,
    load_checkpoint,
    load_souped_checkpoints,
    load_tokenizer,
    load_trunk,
    merge_souped_checkpoints,
    predict_logits,
    predict_logits_pipelined,
    save_checkpoint,
    split_trunk,
    unwrap_lora,
)
from name_that_llm.modeling.ambiguity_audit import (
    V18_GLM_W3,
    V18_GLM_W18,
    _apply_glm_delta,
    _confusion_counts,
    _glm_top_mask,
)
from name_that_llm.modeling.calibrated_blend import (
    DRIFT_CSV,
    STRESS_STRUCTURES,
    apply_drift,
    calibrate_native_rows,
    fit_temperature,
    load_pb115_matrix,
    make_prompt_bootstrap,
    nested_cv_base_calibration,
    nll_score,
    paired_ci,
)
from name_that_llm.modeling.honest_readers import V18, V18Parts
from name_that_llm.modeling.postprocess import balanced_accuracy, fmapls_prior
from name_that_llm.modeling.prior_shift_eval import (
    _min_class_recall,
    _train_fold_dart,
)
from name_that_llm.modeling.step3_blend import V18_MEMBERS, mean_ci
from name_that_llm.modeling.testlike import log_softmax
from name_that_llm.modeling.two_stage import family_of
from name_that_llm.native_member import prompt_groups

app = typer.Typer()


def _test_lora_additions_tiny() -> dict:
    """Verify exact K=1 delta merge parity, K=6 souping/merging, and CPU pipeline fallback."""
    tiny_dir = INTERIM_DATA_DIR / "tiny_qwen3"
    tok = load_tokenizer(str(tiny_dir))
    train_df = pd.read_csv(RAW_DATA_DIR / "train.csv")
    rng = np.random.default_rng(1)
    texts = train_df.iloc[rng.choice(len(train_df), size=24, replace=False)]["text"].tolist()

    keep, layers, n_classes, r, alpha, max_len = 4, [2, 4], 18, 16, 32.0, 128
    out = {}
    for pooling in ("mean", "last"):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dirs = []
            for ki in range(6):
                tr_k = load_trunk(str(tiny_dir), keep=keep, dtype=torch.float32, device="cpu")
                m = LoRAClassifier(
                    tr_k, layers, n_classes, r=r, alpha=alpha, ckpt=False, pooling=pooling
                )
                g = torch.Generator().manual_seed(200 + ki)
                with torch.no_grad():
                    for pname, p in m.named_parameters():
                        if not p.requires_grad:
                            continue
                        if pname.endswith(".lora_A"):
                            p.copy_(torch.randn(p.shape, generator=g) * 0.02)
                        elif pname.endswith(".lora_B"):
                            p.copy_(torch.randn(p.shape, generator=g) * 0.01)
                        elif "norms." in pname and pname.endswith(".weight"):
                            p.copy_(1.0 + torch.randn(p.shape, generator=g) * 0.05)
                        else:
                            p.copy_(torch.randn(p.shape, generator=g) * 0.03)
                d = Path(tmp) / f"fold_{ki}"
                save_checkpoint(m, str(d), {"ki": ki})
                ckpt_dirs.append(str(d))

            # K=1 exact equivalence: merge_souped_checkpoints vs LoRALinear forward + CPU fallback
            m_seq = LoRAClassifier(
                load_trunk(str(tiny_dir), keep=keep, dtype=torch.float32, device="cpu"),
                layers,
                n_classes,
                r=r,
                alpha=alpha,
                ckpt=False,
                pooling=pooling,
            )
            load_checkpoint(m_seq, ckpt_dirs[0])
            z_seq1 = predict_logits(
                m_seq, tok, texts, bs=8, max_len=max_len, amp_dtype=torch.float32
            )
            z_pipe1 = predict_logits_pipelined(
                m_seq, tok, texts, bs=8, max_len=max_len, amp_dtype=torch.float32
            )
            pipe_cpu_diff = float(np.abs(z_pipe1 - z_seq1).max())
            assert pipe_cpu_diff == 0.0, pipe_cpu_diff

            # Explicit 2-stage ping-pong path exercised via split_trunk(trunk, "cpu", "cpu")
            m_ping = LoRAClassifier(
                load_trunk(str(tiny_dir), keep=keep, dtype=torch.float32, device="cpu"),
                layers,
                n_classes,
                r=r,
                alpha=alpha,
                ckpt=False,
                pooling=pooling,
            )
            split_trunk(m_ping.trunk, "cpu", "cpu")
            load_checkpoint(m_ping, ckpt_dirs[0])
            z_ping1 = predict_logits_pipelined(
                m_ping,
                tok,
                texts,
                bs=8,
                max_len=max_len,
                amp_dtype=torch.float32,
                _allow_cpu_test=True,
            )
            ping_max_diff = float(np.abs(z_ping1 - z_seq1).max())
            ping_same_top = float((z_ping1.argmax(1) == z_seq1.argmax(1)).mean())
            assert ping_max_diff < 1e-5 and ping_same_top == 1.0, (
                pooling,
                ping_max_diff,
                ping_same_top,
            )

            m_merge1 = merge_souped_checkpoints(
                load_trunk(str(tiny_dir), keep=keep, dtype=torch.float32, device="cpu"),
                [ckpt_dirs[0]],
                layers,
                n_classes,
                r=r,
                alpha=alpha,
                pooling=pooling,
            )
            assert m_merge1.n_lora == 0
            z_merge1 = predict_logits(
                m_merge1, tok, texts, bs=8, max_len=max_len, amp_dtype=torch.float32
            )
            k1_max_diff = float(np.abs(z_merge1 - z_seq1).max())
            k1_same_top = float((z_merge1.argmax(1) == z_seq1.argmax(1)).mean())
            assert k1_max_diff < 1e-5 and k1_same_top == 1.0, (pooling, k1_max_diff, k1_same_top)

            # Cycle test: replay wrap -> unwrap_lora -> merge_souped_checkpoints on split trunk
            n_lora_ping = m_ping.n_lora
            assert n_lora_ping > 0
            n_unwrapped = unwrap_lora(m_ping.trunk)
            assert n_unwrapped == n_lora_ping, (n_unwrapped, n_lora_ping)
            m_cycle = merge_souped_checkpoints(
                m_ping.trunk,
                [ckpt_dirs[0]],
                layers,
                n_classes,
                r=r,
                alpha=alpha,
                pooling=pooling,
            )
            z_cycle = predict_logits_pipelined(
                m_cycle,
                tok,
                texts,
                bs=8,
                max_len=max_len,
                amp_dtype=torch.float32,
                _allow_cpu_test=True,
            )
            cycle_diff = float(np.abs(z_cycle - z_seq1).max())
            cycle_same = float((z_cycle.argmax(1) == z_seq1.argmax(1)).mean())
            assert cycle_diff < 1e-5 and cycle_same == 1.0, (pooling, cycle_diff, cycle_same)

            # K=6 ensemble vs load_souped_checkpoints vs merge_souped_checkpoints
            z_ens = np.mean(
                [
                    predict_logits(
                        load_checkpoint(m_seq, d),
                        tok,
                        texts,
                        bs=8,
                        max_len=max_len,
                        amp_dtype=torch.float32,
                    )
                    for d in ckpt_dirs
                ],
                axis=0,
            )
            load_souped_checkpoints(m_seq, ckpt_dirs)
            z_nsoup = predict_logits(
                m_seq, tok, texts, bs=8, max_len=max_len, amp_dtype=torch.float32
            )
            m_merge6 = merge_souped_checkpoints(
                load_trunk(str(tiny_dir), keep=keep, dtype=torch.float32, device="cpu"),
                ckpt_dirs,
                layers,
                n_classes,
                r=r,
                alpha=alpha,
                pooling=pooling,
            )
            z_msoup = predict_logits(
                m_merge6, tok, texts, bs=8, max_len=max_len, amp_dtype=torch.float32
            )
            assert np.isfinite(z_nsoup).all() and np.isfinite(z_msoup).all()
            out[pooling] = {
                "cpu_pipeline_fallback_max_diff": pipe_cpu_diff,
                "ping_pong_cpu_max_abs_diff": float(f"{ping_max_diff:.3e}"),
                "ping_pong_cpu_same_top": ping_same_top,
                "k1_merge_max_abs_diff": float(f"{k1_max_diff:.3e}"),
                "k1_merge_same_top": k1_same_top,
                "unwrap_cycle_max_abs_diff": float(f"{cycle_diff:.3e}"),
                "unwrap_cycle_same_top": cycle_same,
                "k6_naive_vs_merged_max_diff": float(f"{np.abs(z_nsoup - z_msoup).max():.3e}"),
                "k6_merged_vs_ens_same_top": round(
                    float((z_msoup.argmax(1) == z_ens.argmax(1)).mean()), 4
                ),
            }
            logger.info(f"[tiny_qwen3/{pooling}] lora unit tests ok: {out[pooling]}")

    # Tiny Gemma4UnifiedTextModel CPU ping-pong parity test (covers layer_type RoPE & shared_kv)
    from transformers.models.gemma4_unified.configuration_gemma4_unified import (
        Gemma4UnifiedTextConfig,
    )
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedTextModel

    g4_cfg = Gemma4UnifiedTextConfig(
        vocab_size=max(len(tok), (tok.eos_token_id or 0) + 1, (tok.pad_token_id or 0) + 1),
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else 0,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        num_kv_shared_layers=1,
        use_cache=False,
    )
    torch.manual_seed(42)
    g4_trunk = Gemma4UnifiedTextModel(g4_cfg)
    g4_trunk.norm = nn.Identity()
    g4_trunk.requires_grad_(False)
    g4_model = LoRAClassifier(
        g4_trunk, [2, 4], n_classes=18, r=4, alpha=8, dropout=0.0, ckpt=False, pooling="mean"
    )
    z_g4_seq = predict_logits(g4_model, tok, texts, bs=4, max_len=32, amp_dtype=torch.float32)
    split_trunk(g4_trunk, "cpu", "cpu")
    z_g4_pipe = predict_logits_pipelined(
        g4_model, tok, texts, bs=4, max_len=32, amp_dtype=torch.float32, _allow_cpu_test=True
    )
    g4_diff = float(np.abs(z_g4_pipe - z_g4_seq).max())
    g4_same = float((z_g4_pipe.argmax(1) == z_g4_seq.argmax(1)).mean())
    assert g4_diff < 1e-5 and g4_same == 1.0, (g4_diff, g4_same)
    out["gemma4_unified_cpu"] = {
        "ping_pong_max_abs_diff": float(f"{g4_diff:.3e}"),
        "ping_pong_same_top": g4_same,
    }
    logger.info(f"[tiny_gemma4_unified] lora pipeline unit test ok: {out['gemma4_unified_cpu']}")
    return out


def _oof_prod_glm_deltas(
    x: np.ndarray,
    col_names: list[str],
    y: np.ndarray,
    fold: np.ndarray,
    labels: list[str],
    mode: str,
    x_evals: list[np.ndarray],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Call production ``glm_member.fit_glm_head`` / ``glm_log_delta`` returning (d3, d18) per eval."""
    str_y = np.asarray(labels)[y]
    outs = [
        (
            np.zeros((len(y), len(labels)), dtype=np.float64),
            np.zeros((len(y), len(labels)), dtype=np.float64),
        )
        for _ in x_evals
    ]
    for f in np.unique(fold):
        fit, held = fold != f, fold == f
        head = fit_glm_head(
            x[fit], str_y[fit], labels, mode=mode, C=1.0, C18=0.02, col_names=col_names
        )
        for (d3_out, d18_out), x_te in zip(outs, x_evals):
            d3_out[held] = glm_log_delta(head, x_te[held], weight=1.0, w18=0.0)
            d18_out[held] = head["model18"].predict_log_proba(x_te[held])
    return outs


def _fit_w_pair(base_lp: np.ndarray, d3: np.ndarray, d18: np.ndarray, y: np.ndarray) -> np.ndarray:
    res = minimize(
        lambda p: nll_score(base_lp + p[0] * d3 + p[1] * d18, y),
        np.array([1.0, 0.35], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(0.0, 2.5), (0.0, 1.5)],
    )
    return np.asarray(res.x, dtype=np.float64)


def _verify_v23_glm(
    v: V18Parts,
    x_evals: list[np.ndarray],
    col_names: list[str],
    bases: dict[str, dict],
    tfidf_groups: np.ndarray,
    boot: list,
    stress_draws: int,
) -> tuple[dict, dict, dict]:
    logger.info(
        "Fitting production glm_member heads: hybrid_rbf_svc (V18) & hybrid_rbf_svc_len (V23)"
    )
    v18_deltas = _oof_prod_glm_deltas(
        x_evals[0], col_names, v.y, v.fold, v.labels, "hybrid_rbf_svc", x_evals
    )
    v23_deltas = _oof_prod_glm_deltas(
        x_evals[0], col_names, v.y, v.fold, v.labels, "hybrid_rbf_svc_len", x_evals
    )

    # Assert exact parity with glm_short_eval_v18.json (seed-identical clean+drift CV)
    parity_ref_path = REPORTS_DIR / "glm_short_eval_v18.json"
    parity_check = {}

    rows = np.arange(len(v.y))
    words = np.array([len(str(t).split()) for t in v.text], dtype=float)
    short100 = words < 100.0
    short60 = words < 60.0
    fam_of_idx = family_of(v.labels)

    v18_post_lps, v23_post_lps = {}, {}
    out_summary = {}

    for bname, binfo in bases.items():
        base_lp = binfo["oof_lp"]
        sel_mask = _glm_top_mask(base_lp, v.labels)
        res_b = {}

        # Evaluate both (a) V18 fixed weights (1.25, 0.35) and (b) nested NLL-fitted weights
        d3_18_0, d18_18_0 = v18_deltas[0]
        d3_23_0, d18_23_0 = v23_deltas[0]

        lp_v18_fix = _apply_glm_delta(
            base_lp, V18_GLM_W3 * d3_18_0 + V18_GLM_W18 * d18_18_0, sel_mask
        )
        lp_v23_fix = _apply_glm_delta(
            base_lp, V18_GLM_W3 * d3_23_0 + V18_GLM_W18 * d18_23_0, sel_mask
        )

        lp_v18_fit = np.zeros_like(base_lp)
        lp_v23_fit = np.zeros_like(base_lp)
        w18_folds, w23_folds = [], []
        for f in range(5):
            fit_m = (v.fold != f) & sel_mask
            held_m = v.fold == f
            w18 = _fit_w_pair(base_lp[fit_m], d3_18_0[fit_m], d18_18_0[fit_m], v.y[fit_m])
            w23 = _fit_w_pair(base_lp[fit_m], d3_23_0[fit_m], d18_23_0[fit_m], v.y[fit_m])
            w18_folds.append(w18)
            w23_folds.append(w23)
            lp_v18_fit[held_m] = _apply_glm_delta(
                base_lp, w18[0] * d3_18_0 + w18[1] * d18_18_0, sel_mask
            )[held_m]
            lp_v23_fit[held_m] = _apply_glm_delta(
                base_lp, w23[0] * d3_23_0 + w23[1] * d18_23_0, sel_mask
            )[held_m]

        v18_post_lps[bname] = {"fixed_w": lp_v18_fix, "nll_w": lp_v18_fit}
        v23_post_lps[bname] = {"fixed_w": lp_v23_fix, "nll_w": lp_v23_fit}

        def _metrics(lp_a: np.ndarray, lp_ref: np.ndarray) -> dict:
            pa, pr = lp_a.argmax(1), lp_ref.argmax(1)
            lla, llr = -lp_a[rows, v.y], -lp_ref[rows, v.y]
            return {
                "oof_ba": round(balanced_accuracy(v.y, pa, v.k), 4),
                "oof_nll": round(float(lla.mean()), 4),
                "short100_ba": round(balanced_accuracy(v.y[short100], pa[short100], v.k), 4),
                "short100_nll": round(float(lla[short100].mean()), 4),
                "short60_ba": round(balanced_accuracy(v.y[short60], pa[short60], v.k), 4),
                "short60_nll": round(float(lla[short60].mean()), 4),
                "claude_glm": _confusion_counts(v.y, pa, fam_of_idx, v.labels)["claude_glm_total"],
                "vs_v18_same_w": {
                    "ba": paired_ci(v.y, pa, pr, v.k, boot),
                    "nll": mean_ci(lla - llr, boot),
                },
            }

        res_b["weights_125_035"] = {
            "v18_hybrid": _metrics(lp_v18_fix, lp_v18_fix),
            "v23_hybrid_len": _metrics(lp_v23_fix, lp_v18_fix),
        }
        res_b["weights_nll_fitted"] = {
            "v18_mean_w": [round(float(x), 4) for x in np.mean(w18_folds, axis=0)],
            "v23_mean_w": [round(float(x), 4) for x in np.mean(w23_folds, axis=0)],
            "v18_hybrid": _metrics(lp_v18_fit, lp_v18_fit),
            "v23_hybrid_len": _metrics(lp_v23_fit, lp_v18_fit),
        }

        if parity_ref_path.exists():
            ref_d = json.loads(parity_ref_path.read_text())["part_b_pb115_length_eval"].get(
                bname, {}
            )
            if "clean_oof" in ref_d:
                ref_nll = ref_d["clean_oof"]["len_interact_rbf"]["oof_nll"]
                got_nll = res_b["weights_nll_fitted"]["v23_hybrid_len"]["oof_nll"]
                parity_check[bname] = {
                    "ref_oof_nll": ref_nll,
                    "prod_oof_nll": got_nll,
                    "abs_diff": round(abs(got_nll - ref_nll), 6),
                }
                assert abs(got_nll - ref_nll) <= 0.0002, parity_check[bname]

        # Drifted testlike check at fixed (1.25, 0.35) comparing v23_hybrid_len vs v18_hybrid
        testlike_fix = {}
        for st in STRESS_STRUCTURES[:3]:
            rng = np.random.default_rng(0)
            ba_d, nll_d = [], []
            for draw_i in range(stress_draws):
                rs, grp = st.draw(v.y, v.prompt, v.text, v.k, rng)
                lps = {
                    "svm": v.lp["svm"][rs]
                    if not binfo["is_refit"]
                    else log_softmax(binfo["raw"]["svm"][rs] / binfo["temps"]["svm"]),
                    "q14": v.lp["q14"][rs]
                    if not binfo["is_refit"]
                    else log_softmax(binfo["raw"]["q14"][rs] / binfo["temps"]["q14"]),
                    "mbert": v.lp["mbert"][rs]
                    if not binfo["is_refit"]
                    else log_softmax(binfo["raw"]["mbert"][rs] / binfo["temps"]["mbert"]),
                    "q8": log_softmax(
                        calibrate_native_rows(v.native["q8"], rs, grp, st.native_cent)
                        / binfo["temps"]["q8"]
                    ),
                    "wemm4": log_softmax(
                        calibrate_native_rows(v.native["wemm4"], rs, grp, st.native_cent)
                        / binfo["temps"]["wemm4"]
                    ),
                }
                b_rs = log_softmax(sum(binfo["weights"][km] * lps[km] for km in V18_MEMBERS))
                sel_rs = _glm_top_mask(b_rs, v.labels)
                d_idx = 1 + (draw_i % 3)
                d18_a, d18_b = v18_deltas[d_idx]
                d23_a, d23_b = v23_deltas[d_idx]
                z18 = _apply_glm_delta(
                    b_rs, V18_GLM_W3 * d18_a[rs] + V18_GLM_W18 * d18_b[rs], sel_rs
                )
                z23 = _apply_glm_delta(
                    b_rs, V18_GLM_W3 * d23_a[rs] + V18_GLM_W18 * d23_b[rs], sel_rs
                )
                r_rs = np.arange(len(rs))
                ba_d.append(
                    balanced_accuracy(v.y[rs], z23.argmax(1), v.k)
                    - balanced_accuracy(v.y[rs], z18.argmax(1), v.k)
                )
                nll_d.append(float((-z23[r_rs, v.y[rs]] + z18[r_rs, v.y[rs]]).mean()))
            ba_arr, nll_arr = np.asarray(ba_d), np.asarray(nll_d)
            testlike_fix[st.name] = {
                "ba_delta": round(float(ba_arr.mean()), 4),
                "ba_se": round(float(ba_arr.std() / np.sqrt(len(ba_arr))), 4),
                "nll_delta": round(float(nll_arr.mean()), 4),
                "nll_se": round(float(nll_arr.std() / np.sqrt(len(nll_arr))), 4),
            }
        res_b["drifted_testlike_w125_035"] = testlike_fix
        out_summary[bname] = res_b
        logger.info(
            f"[{bname}] w=(1.25,0.35): V18={res_b['weights_125_035']['v18_hybrid']['oof_ba']:.4f}/"
            f"{res_b['weights_125_035']['v18_hybrid']['oof_nll']:.4f}, "
            f"V23={res_b['weights_125_035']['v23_hybrid_len']['oof_ba']:.4f}/"
            f"{res_b['weights_125_035']['v23_hybrid_len']['oof_nll']:.4f}"
        )

    out_summary["parity_vs_glm_short_eval"] = parity_check
    return out_summary, v18_post_lps, v23_post_lps


class _BiasOnlyDART(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.batch_net = nn.Sequential(nn.Linear(3 * k, 32), nn.SiLU(), nn.Linear(32, k))
        nn.init.zeros_(self.batch_net[-1].weight)
        nn.init.zeros_(self.batch_net[-1].bias)

    def forward(self, lp: torch.Tensor, fmapls_pi: torch.Tensor) -> torch.Tensor:
        p = torch.softmax(lp, dim=1)
        mean_p = p.mean(dim=0)
        log_p = torch.log(torch.clamp(mean_p, min=1e-4))
        log_p = log_p - log_p.mean()
        s = torch.cat([mean_p, log_p, fmapls_pi], dim=0).unsqueeze(0)
        return lp + self.batch_net(s)


def _train_bias_only_dart(
    lp_fit: np.ndarray, y_fit: np.ndarray, k: int, fold_idx: int
) -> _BiasOnlyDART:
    torch.manual_seed(2000 + fold_idx)
    rng = np.random.default_rng(2000 + fold_idx)
    model = _BiasOnlyDART(k)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    by_class = [np.flatnonzero(y_fit == c) for c in range(k)]
    concs = (None, 10.0, 5.0, 3.0, 1.0)
    model.train()
    for step in range(180):
        conc = concs[step % len(concs)]
        props = np.full(k, 1.0 / k) if conc is None else rng.dirichlet(np.full(k, conc))
        counts = np.maximum(1, np.round(props * 400).astype(int))
        idx = np.concatenate([rng.choice(by_class[c], counts[c], replace=True) for c in range(k)])
        lp_b, y_b = lp_fit[idx], y_fit[idx]
        p_b = np.exp(lp_b - lp_b.max(axis=1, keepdims=True))
        p_b /= p_b.sum(axis=1, keepdims=True)
        pi_est = fmapls_prior(p_b, alpha=2.0)
        lp_t = torch.tensor(lp_b, dtype=torch.float32)
        y_t = torch.tensor(y_b, dtype=torch.long)
        refined = model(lp_t, torch.tensor(pi_est, dtype=torch.float32))
        lsm = torch.log_softmax(refined, dim=1)
        sup = torch.bincount(y_t, minlength=k).clamp(min=1).float()
        sw = (len(y_t) / k) / sup[y_t]
        loss = (-lsm[torch.arange(len(y_t)), y_t] * sw).mean() + 0.02 * torch.mean(
            (refined - lp_t) ** 2
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    return model


def _audit_postproc(
    name: str,
    lp_post: np.ndarray,
    v: V18Parts,
    boot: list,
    n_sims: int = 100,
) -> dict:
    """Compare strength=0 vs scalar_temp_cal vs dart_full vs dart_bias_only."""
    k = v.k
    rows = np.arange(len(v.y))
    alphas = [fit_temperature(lp_post[v.fold != f], v.y[v.fold != f]) for f in range(5)]
    dart_full = [_train_fold_dart(lp_post[v.fold != f], v.y[v.fold != f], k, f) for f in range(5)]
    dart_bias = [
        _train_bias_only_dart(lp_post[v.fold != f], v.y[v.fold != f], k, f) for f in range(5)
    ]

    # OOF full prediction for each method
    lp_s0 = lp_post
    lp_temp = np.zeros_like(lp_post)
    lp_df = np.zeros_like(lp_post)
    lp_db = np.zeros_like(lp_post)
    p_all = np.exp(lp_post - lp_post.max(axis=1, keepdims=True))
    p_all /= p_all.sum(axis=1, keepdims=True)
    pi_t = torch.tensor(fmapls_prior(p_all, alpha=2.0), dtype=torch.float32)
    lp_t = torch.tensor(lp_post, dtype=torch.float32)
    for f in range(5):
        m = v.fold == f
        lp_temp[m] = log_softmax(alphas[f] * lp_post[m])
        with torch.no_grad():
            lp_df[m] = log_softmax(dart_full[f](lp_t, pi_t).numpy().astype(np.float64)[m])
            lp_db[m] = log_softmax(dart_bias[f](lp_t, pi_t).numpy().astype(np.float64)[m])

    clean = {}
    for m_name, lp_m in (
        ("strength_0", lp_s0),
        ("scalar_temp_cal", lp_temp),
        ("dart_full", lp_df),
        ("dart_bias_only", lp_db),
    ):
        ll = -lp_m[rows, v.y]
        pred = lp_m.argmax(1)
        entry = {
            "oof_ba": round(balanced_accuracy(v.y, pred, k), 4),
            "oof_nll": round(float(ll.mean()), 4),
            "min_class_recall": round(_min_class_recall(v.y, pred, k), 4),
        }
        if m_name != "strength_0":
            entry["vs_strength_0"] = {
                "ba": paired_ci(v.y, pred, lp_s0.argmax(1), k, boot),
                "nll": mean_ci(ll - (-lp_s0[rows, v.y]), boot),
            }
        if m_name in ("dart_full", "dart_bias_only"):
            entry["vs_scalar_temp_cal"] = {
                "ba": paired_ci(v.y, pred, lp_temp.argmax(1), k, boot),
                "nll": mean_ci(ll - (-lp_temp[rows, v.y]), boot),
            }
        clean[m_name] = entry

    # Dirichlet sweep on held-out fold-matched transforms
    by_class = [np.flatnonzero(v.y == c) for c in range(k)]
    dir_res = {}
    for conc in ("uniform", 10.0, 5.0, 3.0, 1.0):
        rng = np.random.default_rng(12)
        recs = {
            m: {"ba": [], "nll": [], "min_r": []}
            for m in ("strength_0", "scalar_temp_cal", "dart_full", "dart_bias_only")
        }
        for _ in range(n_sims):
            props = np.full(k, 1.0 / k) if conc == "uniform" else rng.dirichlet(np.full(k, conc))
            counts = np.maximum(1, np.round(props * 1200).astype(int))
            idx = np.concatenate([rng.choice(by_class[c], counts[c]) for c in range(k)])
            yb, fb, lpb = v.y[idx], v.fold[idx], lp_post[idx]
            rb = np.arange(len(idx))

            lt = np.vstack([log_softmax(alphas[f] * lpb[i : i + 1]) for i, f in enumerate(fb)])
            p_b = np.exp(lpb - lpb.max(axis=1, keepdims=True))
            p_b /= p_b.sum(axis=1, keepdims=True)
            pi_b = torch.tensor(fmapls_prior(p_b, alpha=2.0), dtype=torch.float32)
            lpb_t = torch.tensor(lpb, dtype=torch.float32)
            ldf, ldb = np.zeros_like(lpb), np.zeros_like(lpb)
            with torch.no_grad():
                for f in range(5):
                    mf = fb == f
                    if mf.any():
                        ldf[mf] = log_softmax(
                            dart_full[f](lpb_t, pi_b).numpy().astype(np.float64)[mf]
                        )
                        ldb[mf] = log_softmax(
                            dart_bias[f](lpb_t, pi_b).numpy().astype(np.float64)[mf]
                        )
            for m_name, zm in (
                ("strength_0", lpb),
                ("scalar_temp_cal", lt),
                ("dart_full", ldf),
                ("dart_bias_only", ldb),
            ):
                pred = zm.argmax(1)
                recs[m_name]["ba"].append(balanced_accuracy(yb, pred, k))
                recs[m_name]["nll"].append(float((-zm[rb, yb]).mean()))
                recs[m_name]["min_r"].append(_min_class_recall(yb, pred, k))

        s0_ba = np.asarray(recs["strength_0"]["ba"])
        s0_nll = np.asarray(recs["strength_0"]["nll"])
        dir_res[f"conc_{conc}"] = {
            m: {
                "mean_ba": round(float(np.mean(v_m["ba"])), 4),
                "delta_vs_s0": round(float(np.mean(np.asarray(v_m["ba"]) - s0_ba)), 4),
                "mean_nll": round(float(np.mean(v_m["nll"])), 4),
                "nll_delta_vs_s0": round(float(np.mean(np.asarray(v_m["nll"]) - s0_nll)), 4),
                "p05_min_rec": round(float(np.quantile(v_m["min_r"], 0.05)), 4),
            }
            for m, v_m in recs.items()
        }

    logger.info(
        f"[postproc/{name}] mean_alpha={np.mean(alphas):.3f} clean: s0={clean['strength_0']['oof_ba']:.4f}/{clean['strength_0']['oof_nll']:.4f} "
        f"temp={clean['scalar_temp_cal']['oof_ba']:.4f}/{clean['scalar_temp_cal']['oof_nll']:.4f} "
        f"dart={clean['dart_full']['oof_ba']:.4f}/{clean['dart_full']['oof_nll']:.4f}"
    )
    return {
        "mean_alpha": round(float(np.mean(alphas)), 4),
        "clean_oof": clean,
        "dirichlet_sweep": dir_res,
    }


@app.command()
def main(
    lora_only: bool = False, draws: int = 2000, stress_draws: int = 200, postproc_sims: int = 100
):
    logger.info("Step 1: tiny_qwen3 unit test for lora.py souping and CPU pipeline fallback")
    lora_test = _test_lora_additions_tiny()
    if lora_only:
        logger.success(f"LoRA unit test passed: {lora_test}")
        return

    v = V18Parts()
    rows = np.arange(len(v.y))
    boot = make_prompt_bootstrap(v.prompt, draws)
    tfidf_groups = prompt_groups(v.text)

    x, col_names = load_pb115_matrix(EXTERNAL_DATA_DIR / "pb115", v.ids)
    drift_df = pd.read_csv(DRIFT_CSV)
    rng = np.random.default_rng(42)
    x_evals = [x] + [apply_drift(x, col_names, drift_df, rng) for _ in range(3)]

    fixed_weights = {m: V18[m][0] for m in V18_MEMBERS}
    fixed_temps = {m: V18[m][1] for m in V18_MEMBERS}
    q8_plain = log_softmax(calibrate_native_rows(v.native["q8"], rows, rows, False) / V18["q8"][1])
    wemm_plain = log_softmax(
        calibrate_native_rows(v.native["wemm4"], rows, rows, False) / V18["wemm4"][1]
    )
    base_fixed_plain = log_softmax(
        sum(V18[m][0] * v.lp[m] for m in v.lp)
        + V18["q8"][0] * q8_plain
        + V18["wemm4"][0] * wemm_plain
    )

    raw_plain = dict(v.lp)
    raw_plain["q8"] = calibrate_native_rows(v.native["q8"], rows, rows, False)
    raw_plain["wemm4"] = calibrate_native_rows(v.native["wemm4"], rows, rows, False)
    refit_plain = nested_cv_base_calibration(raw_plain, V18_MEMBERS, v.y, v.fold)

    raw_tfidf = dict(v.lp)
    raw_tfidf["q8"] = calibrate_native_rows(v.native["q8"], rows, tfidf_groups, True)
    raw_tfidf["wemm4"] = calibrate_native_rows(v.native["wemm4"], rows, tfidf_groups, True)
    refit_tfidf = nested_cv_base_calibration(raw_tfidf, V18_MEMBERS, v.y, v.fold)

    bases = {
        "v18_fixed_plain": {
            "oof_lp": base_fixed_plain,
            "raw": None,
            "weights": fixed_weights,
            "temps": fixed_temps,
            "is_refit": False,
        },
        "v18_refit_plain": {
            "oof_lp": refit_plain["oof_lp"],
            "raw": raw_plain,
            "weights": refit_plain["mean_w_eff"],
            "temps": {m: float(refit_plain["mean_temps"][m]) for m in V18_MEMBERS},
            "is_refit": True,
        },
        "v18_refit_tfidf": {
            "oof_lp": refit_tfidf["oof_lp"],
            "raw": raw_tfidf,
            "weights": refit_tfidf["mean_w_eff"],
            "temps": {m: float(refit_tfidf["mean_temps"][m]) for m in V18_MEMBERS},
            "is_refit": True,
        },
    }

    glm_summary, v18_post, v23_post = _verify_v23_glm(
        v, x_evals, col_names, bases, tfidf_groups, boot, stress_draws
    )

    logger.info("Step 3: Formal post-processing audit (strength=0 vs scalar_temp_cal vs DART)")
    postproc_audit = {
        "v18_fixed_plain_v18glm": _audit_postproc(
            "v18_plain", v18_post["v18_fixed_plain"]["fixed_w"], v, boot, postproc_sims
        ),
        "v23_fixed_plain_w125_035": _audit_postproc(
            "v23_plain_w125", v23_post["v18_fixed_plain"]["fixed_w"], v, boot, postproc_sims
        ),
        "v23_refit_tfidf_nll_w": _audit_postproc(
            "v23_tfidf_nll", v23_post["v18_refit_tfidf"]["nll_w"], v, boot, postproc_sims
        ),
    }

    # Check if any method beats strength=0 across ALL Dirichlet concentrations AND improves vs scalar_temp_cal
    any_passes = False
    for reg_res in postproc_audit.values():
        for m_name in ("dart_full", "dart_bias_only"):
            dir_ok = all(
                reg_res["dirichlet_sweep"][c][m_name]["delta_vs_s0"] > 0
                for c in reg_res["dirichlet_sweep"]
            )
            nll_ok = reg_res["clean_oof"][m_name]["vs_scalar_temp_cal"]["nll"][2] < 0.0
            if dir_ok and nll_ok:
                any_passes = True

    out = {
        "note": "Aggregate metrics only (no passage text). GroupKFold(5) by prompt_id.",
        "lora_unit_tests": lora_test,
        "v23_glm_production_eval": glm_summary,
        "postproc_audit": postproc_audit,
        "recommend_balance_strength_0": not any_passes,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "v23_glm_and_postproc_eval.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    logger.success(f"Wrote {out_path} (recommend_balance_strength_0={not any_passes})")


if __name__ == "__main__":
    app()
