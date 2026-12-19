"""Literature-inspired per-token short-text GLM likelihood features (companion module).

Implements zero-extra-GPU-cost trajectory features from ``ATLAS`` (clipped token LLR/z),
``Exons-Detect`` (entropy-filtered informative token means), ``FourierGPT`` (normalized 4-band
FFT spectral ratios), and ``Lastde`` (sliding-window local std and lag-1 autocorrelation) on the
``{tag}_scores.npz`` arrays produced by ``glm_ll/``. Kept separate from third-party
``glm_ll/token_features.py`` so third-party files and their sha256 checks remain untouched.

    uv run python -m name_that_llm.modeling.glm_short_eval
"""

import numpy as np
import pandas as pd


def _fft_stats(x: np.ndarray, prefix: str) -> dict[str, float]:
    """Normalized 4-band FFT power ratios, hi/lo ratio, and spectral entropy on ``x``."""
    keys = (
        f"{prefix}_b0",
        f"{prefix}_b1",
        f"{prefix}_b2",
        f"{prefix}_b3",
        f"{prefix}_hi_lo",
        f"{prefix}_ent",
    )
    n = len(x)
    if n < 8:
        return {k: 0.0 for k in keys}
    xc = x - x.mean()
    power = np.abs(np.fft.rfft(xc))[1:] ** 2
    tot = float(power.sum())
    if tot <= 1e-12 or len(power) < 4:
        return {k: 0.0 for k in keys}
    edges = np.linspace(0, len(power), 5, dtype=int)
    bands = [float(power[edges[i] : edges[i + 1]].sum()) / tot for i in range(4)]
    p_norm = power / tot
    p_pos = p_norm[p_norm > 1e-12]
    ent = float(-np.sum(p_pos * np.log(p_pos)) / np.log(max(len(power), 2)))
    hi_lo = float((bands[2] + bands[3]) / (bands[0] + bands[1] + 1e-6))
    return {
        f"{prefix}_b0": bands[0],
        f"{prefix}_b1": bands[1],
        f"{prefix}_b2": bands[2],
        f"{prefix}_b3": bands[3],
        f"{prefix}_hi_lo": min(hi_lo, 20.0),
        f"{prefix}_ent": ent,
    }


def _lastde_stats(x: np.ndarray, prefix: str, w: int = 8) -> dict[str, float]:
    """Sliding-window local diversity std and lag-1 autocorrelation on ``x``."""
    keys = (f"{prefix}_loc_std_mean", f"{prefix}_loc_std_max", f"{prefix}_lag1_ac")
    n = len(x)
    if n < 4:
        return {k: 0.0 for k in keys}
    win = min(w, max(2, n // 2))
    windows = np.lib.stride_tricks.sliding_window_view(x, win)
    loc_std = windows.std(axis=1)
    x0, x1 = x[:-1], x[1:]
    c0, c1 = x0 - x0.mean(), x1 - x1.mean()
    denom = float(np.sqrt(np.sum(c0 * c0) * np.sum(c1 * c1)))
    ac = float(np.sum(c0 * c1) / denom) if denom > 1e-12 else 0.0
    return {
        f"{prefix}_loc_std_mean": float(loc_std.mean()),
        f"{prefix}_loc_std_max": float(loc_std.max()),
        f"{prefix}_lag1_ac": float(np.clip(ac, -1.0, 1.0)),
    }


def _single_extra_lit(s: np.ndarray, prefix: str) -> dict[str, float]:
    n = len(s)
    if n == 0:
        out = {
            f"{prefix}:z_clip3_mean": 0.0,
            f"{prefix}:z_clip3_std": 0.0,
            f"{prefix}:lp_clip8_mean": 0.0,
            f"{prefix}:fdg_clip3": 0.0,
            f"{prefix}:lp_exonic": 0.0,
            f"{prefix}:z_exonic": 0.0,
            f"{prefix}:exonic_frac": 0.0,
        }
        out.update(_fft_stats(np.empty(0), f"{prefix}:z_fft"))
        out.update(_lastde_stats(np.empty(0), f"{prefix}:z_ld"))
        return out

    lp = s[:, 0].astype(np.float64)
    h = s[:, 1].astype(np.float64)
    m2 = s[:, 2].astype(np.float64)
    var = np.maximum(m2 - h * h, 1e-9)
    sd = np.sqrt(var)
    z = (lp + h) / sd
    z_clip = np.clip(z, -3.0, 3.0)
    lp_clip = np.clip(lp, -8.0, 0.0)
    disc_clip = np.clip(lp + h, -3.0 * sd, 3.0 * sd)
    fdg_clip3 = float(disc_clip.sum() / np.sqrt(var.sum()))

    exo = (h > 0.5) & (h < 4.0)
    lp_exo = float(lp[exo].mean()) if exo.any() else float(lp.mean())
    z_exo = float(z[exo].mean()) if exo.any() else float(z.mean())

    out = {
        f"{prefix}:z_clip3_mean": float(z_clip.mean()),
        f"{prefix}:z_clip3_std": float(z_clip.std()),
        f"{prefix}:lp_clip8_mean": float(lp_clip.mean()),
        f"{prefix}:fdg_clip3": fdg_clip3,
        f"{prefix}:lp_exonic": lp_exo,
        f"{prefix}:z_exonic": z_exo,
        f"{prefix}:exonic_frac": float(exo.mean()),
    }
    out.update(_fft_stats(z, f"{prefix}:z_fft"))
    out.update(_lastde_stats(z, f"{prefix}:z_ld"))
    return out


def _paired_extra_lit(sf: np.ndarray, sg: np.ndarray) -> dict[str, float]:
    n = min(len(sf), len(sg))
    if n == 0:
        out = {
            "p:dlp_clip2_mean": 0.0,
            "p:dlp_clip2_tstat": 0.0,
            "p:dlp_clip1_mean": 0.0,
            "p:dz_clip3_mean": 0.0,
            "p:dz_clip3_tstat": 0.0,
            "p:dlp_trim10_mean": 0.0,
            "p:dlp_exonic": 0.0,
            "p:dz_exonic": 0.0,
            "p:dlp_exonic_rk": 0.0,
            "p:exonic_frac": 0.0,
            "p:dlp_sign_flip": 0.0,
            "p:dz_sign_flip": 0.0,
        }
        out.update(_fft_stats(np.empty(0), "p:dlp_fft"))
        out.update(_fft_stats(np.empty(0), "p:dz_fft"))
        out.update(_lastde_stats(np.empty(0), "p:dlp_ld"))
        out.update(_lastde_stats(np.empty(0), "p:dz_ld"))
        return out

    sf, sg = sf[:n], sg[:n]
    lpf, hf, m2f, rkf = (sf[:, i].astype(np.float64) for i in range(4))
    lpg, hg, m2g, rkg = (sg[:, i].astype(np.float64) for i in range(4))
    zf = (lpf + hf) / np.sqrt(np.maximum(m2f - hf * hf, 1e-9))
    zg = (lpg + hg) / np.sqrt(np.maximum(m2g - hg * hg, 1e-9))
    dlp = lpf - lpg
    dz = zf - zg

    sqn = np.sqrt(float(n))
    dlp_c2 = np.clip(dlp, -2.0, 2.0)
    dlp_c1 = np.clip(dlp, -1.0, 1.0)
    dz_c3 = np.clip(dz, -3.0, 3.0)

    k_trim = int(0.10 * n)
    if 2 * k_trim < n and k_trim > 0:
        dlp_trim10 = float(np.sort(dlp)[k_trim:-k_trim].mean())
    else:
        dlp_trim10 = float(dlp.mean())

    h_avg = 0.5 * (hf + hg)
    exo = (h_avg > 0.5) & (h_avg < 4.0)
    exo_rk = exo & ((rkf > 0) | (rkg > 0))
    dlp_exo = float(dlp[exo].mean()) if exo.any() else float(dlp.mean())
    dz_exo = float(dz[exo].mean()) if exo.any() else float(dz.mean())
    dlp_exo_rk = float(dlp[exo_rk].mean()) if exo_rk.any() else dlp_exo

    sign_dlp = float(np.mean((dlp[1:] > 0.0) != (dlp[:-1] > 0.0))) if n >= 2 else 0.0
    sign_dz = float(np.mean((dz[1:] > 0.0) != (dz[:-1] > 0.0))) if n >= 2 else 0.0

    out = {
        "p:dlp_clip2_mean": float(dlp_c2.mean()),
        "p:dlp_clip2_tstat": float(dlp_c2.mean() * sqn / (dlp_c2.std() + 1e-6)),
        "p:dlp_clip1_mean": float(dlp_c1.mean()),
        "p:dz_clip3_mean": float(dz_c3.mean()),
        "p:dz_clip3_tstat": float(dz_c3.mean() * sqn / (dz_c3.std() + 1e-6)),
        "p:dlp_trim10_mean": dlp_trim10,
        "p:dlp_exonic": dlp_exo,
        "p:dz_exonic": dz_exo,
        "p:dlp_exonic_rk": dlp_exo_rk,
        "p:exonic_frac": float(exo.mean()),
        "p:dlp_sign_flip": sign_dlp,
        "p:dz_sign_flip": sign_dz,
    }
    out.update(_fft_stats(dlp, "p:dlp_fft"))
    out.update(_fft_stats(dz, "p:dz_fft"))
    out.update(_lastde_stats(dlp, "p:dlp_ld"))
    out.update(_lastde_stats(dz, "p:dz_ld"))
    return out


def extract_extra_score_features(flash_npz_path, glm53_npz_path) -> pd.DataFrame:
    """Build finite DataFrame indexed by string ``id`` with clipped/exonic/FFT/Lastde features."""
    with (
        np.load(flash_npz_path, allow_pickle=True) as fz,
        np.load(glm53_npz_path, allow_pickle=True) as gz,
    ):
        f_ids = fz["ids"].astype(str).tolist()
        g_ids = gz["ids"].astype(str).tolist()
        f_off, g_off = fz["offsets"], gz["offsets"]
        f_sc, g_sc = fz["scores"], gz["scores"]

    g_pos = {tid: idx for idx, tid in enumerate(g_ids)}
    common_ids = [tid for tid in f_ids if tid in g_pos]
    f_pos = {tid: idx for idx, tid in enumerate(f_ids)}

    rows = []
    for tid in common_ids:
        fi, gi = f_pos[tid], g_pos[tid]
        sf = f_sc[f_off[fi] : f_off[fi + 1]]
        sg = g_sc[g_off[gi] : g_off[gi + 1]]
        row = {"id": tid}
        row.update(_single_extra_lit(sf, "flash"))
        row.update(_single_extra_lit(sg, "glm53"))
        row.update(_paired_extra_lit(sf, sg))
        rows.append(row)

    df = pd.DataFrame(rows).set_index("id")
    assert np.isfinite(df.to_numpy(np.float64)).all(), "Non-finite extra token features"
    return df
