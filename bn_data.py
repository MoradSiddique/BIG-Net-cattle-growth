"""Tensor builders for BIG-Net: real animals (per forecast origin) and simulated animals.

Batch dict (B animals)
  static   [B,6]      male, frac Friesian/Local/Sahiwal/Brahman, birth weight / 100
  rec      [B,3,4]    slot (birth, M1, M2): weight, body length, leg length, BCS (scaled)
  rec_mask [B,3,4]    1 where observed
  age      [B,3]      age in days of each slot
  vis_valid[B,3]      slot is an input (birth always; M_t only if t <= origin.last)
  views    [B,3,4,zs] z_state per view (zeros at birth)
  view_valid [B,3,4]
  bw, w_last, age_last [B]
  y_age, y_w, y_bcs [B,3]   visits 1..3 (scored / fitted points)
  y_wmask, y_bmask   [B,3]  which of them enter the loss
  y_lw               [B,3]  loss weight (input visits vs forecast target)
"""
from __future__ import annotations

import numpy as np
import torch

from bn_common import SCALE

STATIC_COLS = ["male", "frac_friesian", "frac_local", "frac_sahiwal", "frac_brahman"]


def real_batch(w, rows, z_state, last: int, fit_upto: int, target: int, input_weight=0.5, target_weight=1.0,
               zs_mu=None, zs_sd=None, view_ok=None):
    """rows: animal row indices. fit_upto: last visit whose weight/BCS enters the loss (0 = none,
    i.e. a test batch). Visits > last are never placed in the input tokens."""
    wr = w.iloc[rows]
    B = len(rows)
    bw = wr.birth_weight.values.astype(np.float32)
    static = np.concatenate([wr[STATIC_COLS].values, bw[:, None] / SCALE["w"]], 1).astype(np.float32)
    rec = np.zeros((B, 3, 4), np.float32)
    rm = np.zeros((B, 3, 4), np.float32)
    age = np.zeros((B, 3), np.float32)
    vv = np.zeros((B, 3), bool)
    rec[:, 0, 0], rm[:, 0, 0], vv[:, 0] = bw / SCALE["w"], 1, True
    for t in (1, 2):
        age[:, t] = wr[f"age_days_m{t}"].values
        if t <= last:
            rec[:, t] = np.stack([wr[f"weight_m{t}"] / SCALE["w"], wr[f"body_length_m{t}"] / SCALE["len"],
                                  wr[f"leg_length_m{t}"] / SCALE["len"], wr[f"bcs_m{t}"] / SCALE["bcs"]], 1)
            rm[:, t] = np.isfinite(rec[:, t])
            vv[:, t] = True
    rec = np.nan_to_num(rec)
    zs = 0 if z_state is None else z_state.shape[-1]
    views = np.zeros((B, 3, 4, max(zs, 1)), np.float32)
    view_valid = np.zeros((B, 3, 4), bool)
    if z_state is not None:
        z = (z_state[rows] - zs_mu) / zs_sd
        for t in (1, 2):
            if t <= last:
                views[:, t] = z[:, t - 1]
                view_valid[:, t] = True if view_ok is None else view_ok[rows, t - 1]
    y_age = np.stack([wr[f"age_days_m{t}"].values for t in (1, 2, 3)], 1).astype(np.float32)
    y_w = np.stack([wr[f"weight_m{t}"].values for t in (1, 2, 3)], 1).astype(np.float32)
    y_b = np.stack([wr[f"bcs_m{t}"].values for t in (1, 2, 3)], 1).astype(np.float32)
    vis = np.array([1, 2, 3])
    fit = (vis <= fit_upto)[None].repeat(B, 0)
    lw = np.where(vis == target, target_weight, np.where(vis <= last, input_weight, target_weight * 0.5))
    lw = lw[None].repeat(B, 0).astype(np.float32)
    ok_w, ok_b = np.isfinite(y_w), np.isfinite(y_b)
    b = dict(static=static, rec=rec, rec_mask=rm, age=age, vis_valid=vv, views=views, view_valid=view_valid,
             bw=bw, w_last=wr[f"weight_m{last}"].values.astype(np.float32),
             age_last=wr[f"age_days_m{last}"].values.astype(np.float32),
             bcs_last=np.nan_to_num(wr[f"bcs_m{last}"].values.astype(np.float32), nan=3.0),
             y_age=y_age, y_w=np.nan_to_num(y_w), y_bcs=np.nan_to_num(y_b, nan=3.0),
             y_wmask=(fit & ok_w).astype(np.float32), y_bmask=(fit & ok_b).astype(np.float32), y_lw=lw)
    return to_torch(b)


def to_torch(b):
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in b.items()}


def subset(b, idx):
    return {k: v[idx] for k, v in b.items()}


# ----------------------------------------------------------------------------------------
# Simulator (prior-fitted growth network pretraining)
# ----------------------------------------------------------------------------------------
def simulate(n: int, zs: int, rng: np.random.Generator, proj: np.ndarray | None = None):
    """Synthetic animals with Brody growth plus stochastic deviations, observed at a birth
    record and three monthly visits with 2-4 % multiplicative weighing noise.

    Prior ranges (broad; deliberately wider than the study herd):
      breed: Local, Friesian, Local x Friesian, Sahiwal/Brahman crosses (fractions as in records)
      A  (mature weight, kg)  ~ LogNormal(log(170 + 230 * f_Friesian + 80 * f_Sahiwal/Brahman), 0.25)
                                 x 0.85 for females
      k  (Brody rate, 1/day)  ~ LogNormal(log 1.5e-3, 0.6) in physiological time u = 365 (a/365)^g,
                                 g ~ U(1, 3)  (g = 1: plain Brody)
      BW (kg)                 ~ N(0.08 * A^0.75 ... ) clipped to [14, 38]
      growth deviation        ~ OU process on ADG, SD 0.10 kg/d, monthly autocorrelation 0.5
      first visit age         ~ U(40, 500) days; gaps ~ U(26, 35) days
      noise                   ~ weighing CV U(2 %, 4 %); tape 1.5 %; BCS from condition, quarter steps
      visual tokens           = fixed random projection of (log W, BCS, length, condition, view) + N(0, 0.5)
    """
    proj = proj if proj is not None else np.random.default_rng(12345).normal(size=(4, 6, zs)) / np.sqrt(6)
    breed = rng.choice(5, n, p=[0.2, 0.15, 0.4, 0.15, 0.1])     # L, F, LxF, SL-cross, BR-cross
    fr = np.zeros((n, 4))                                         # friesian, local, sahiwal, brahman
    fr[breed == 0, 1] = 1
    fr[breed == 1, 0] = 1
    fr[breed == 2] = [0.5, 0.5, 0, 0]
    fr[breed == 3] = [0.25, 0.25, 0.5, 0]
    fr[breed == 4] = [0.25, 0.25, 0, 0.5]
    male = rng.random(n) < 0.5
    A = np.exp(rng.normal(np.log(170 + 230 * fr[:, 0] + 80 * (fr[:, 2] + fr[:, 3])), 0.25)) * np.where(male, 1, 0.85)
    k = np.exp(rng.normal(np.log(1.5e-3), 0.6, n))
    gam = rng.uniform(1.0, 3.0, n)                               # physiological-time warp (1 = Brody)
    bw = np.clip(rng.normal(0.012 * A + 18, 4.0), 10, 38)
    a1 = rng.uniform(40, 500, n)
    ages = np.stack([np.zeros(n), a1, a1 + rng.uniform(26, 35, n), a1 + rng.uniform(26, 35, n)], 1)
    ages[:, 3] = ages[:, 2] + rng.uniform(26, 35, n)
    u = 365.0 * (ages / 365.0) ** gam[:, None]
    wb = A[:, None] * (1 - (1 - bw / A)[:, None] * np.exp(-k[:, None] * u))
    # stochastic growth deviations: cumulative OU-driven ADG offsets between visits
    dev = np.zeros((n, 4))
    u = rng.normal(0, 0.06, n)                                   # persistent deviation before visit 1
    dev[:, 1] = u * ages[:, 1] * 0.3
    prev = rng.normal(0, 0.10, n)
    for t in (2, 3):
        e = 0.5 * prev + np.sqrt(1 - 0.25) * rng.normal(0, 0.10, n)
        dev[:, t] = dev[:, t - 1] + e * (ages[:, t] - ages[:, t - 1])
        prev = e
    wt = np.maximum(wb + dev, bw[:, None] * 1.05)
    wt[:, 0] = bw
    cv = rng.uniform(0.02, 0.04, n)
    wo = wt * (1 + cv[:, None] * rng.standard_normal((n, 4)))
    wo[:, 0] = bw
    length = 30 * wt ** (1 / 3) * (1 + 0.015 * rng.standard_normal((n, 4))) + rng.normal(0, 3, n)[:, None]
    leg = 0.72 * length * (1 + 0.02 * rng.standard_normal((n, 4)))
    cond = (wt - wb) / np.maximum(wb, 1) + 0.15 * rng.standard_normal((n, 1))
    bcs = np.clip(np.round((2.9 + 2.5 * cond + 0.25 * rng.standard_normal((n, 4))) * 4) / 4, 1.5, 4.5)
    latent = np.stack([np.log(wt / 60), (bcs - 3) / 0.4, (length - 120) / 10, cond * 5,
                       (ages / 365 - 1), np.ones_like(wt)], -1)                       # [n, 4, 6]
    views = np.einsum("ntl,vlz->ntvz", latent[:, 1:3], proj) + 0.5 * rng.standard_normal((n, 2, 4, zs))
    last = rng.choice([1, 2], n, p=[0.4, 0.6])
    static = np.concatenate([male[:, None], fr, bw[:, None] / SCALE["w"]], 1).astype(np.float32)
    rec = np.zeros((n, 3, 4), np.float32)
    rm = np.zeros((n, 3, 4), np.float32)
    vv = np.zeros((n, 3), bool)
    rec[:, 0, 0], rm[:, 0, 0], vv[:, 0] = bw / SCALE["w"], 1, True
    for t in (1, 2):
        on = last >= t
        rec[on, t] = np.stack([wo[on, t] / SCALE["w"], length[on, t] / SCALE["len"], leg[on, t] / SCALE["len"],
                               bcs[on, t] / SCALE["bcs"]], 1)
        rm[on, t] = 1
        vv[on, t] = True
    vw = np.zeros((n, 3, 4, zs), np.float32)
    vval = np.zeros((n, 3, 4), bool)
    for t in (1, 2):
        on = last >= t
        vw[on, t] = views[on, t - 1]
        vval[on, t] = True
    vval &= rng.random((n, 3, 4)) > 0.1                                  # random missing photos
    fit_lw = np.where(np.arange(1, 4)[None] <= last[:, None], 0.5, 1.0).astype(np.float32)
    b = dict(static=static, rec=rec, rec_mask=rm, age=ages[:, :3].astype(np.float32), vis_valid=vv, views=vw,
             view_valid=vval, bw=bw.astype(np.float32),
             w_last=wo[np.arange(n), last].astype(np.float32), age_last=ages[np.arange(n), last].astype(np.float32),
             bcs_last=bcs[np.arange(n), last].astype(np.float32),
             y_age=ages[:, 1:].astype(np.float32), y_w=wo[:, 1:].astype(np.float32), y_bcs=bcs[:, 1:].astype(np.float32),
             y_wmask=np.ones((n, 3), np.float32), y_bmask=np.ones((n, 3), np.float32), y_lw=fit_lw)
    b["age"][:, 1:] = ages[:, 1:3]
    return to_torch(b)
