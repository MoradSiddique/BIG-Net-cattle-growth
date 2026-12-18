"""BIG-Net training: simulation pretraining, per-fold fine-tuning of a 5-member ensemble,
and conformal predictive distributions.

Ensemble + conformal (CV+ style, all inside the training fold)
  The training animals are split into 5 inner folds; member m is fine-tuned on the other 4,
  so every training animal has exactly one out-of-bag (OOB) prediction. The OOB standardised
  residuals e = (y - mu_m) / sigma_m of the target weight define a conformal predictive
  distribution for a test animal:  W = mu_ens + sigma_ens * e*,  e* drawn from the OOB set
  (with a small Gaussian jitter), where mu_ens is the member mean and
  sigma_ens^2 = mean(sigma_m^2) + var(mu_m). 80 % / 95 % intervals and P(ADG < 0.25) are read
  from these samples, so calibration is learnt from training animals only.
"""
from __future__ import annotations

import time
from dataclasses import asdict, replace

import numpy as np
import torch
from sklearn.model_selection import KFold

from bn_common import BCS_LEVELS, OUT_BN_SIM
from bn_data import real_batch, simulate, subset
from bn_model import BIGNet, ModelCfg

S = 2000


# ----------------------------------------------------------------------------------------
# Simulation pretraining
# ----------------------------------------------------------------------------------------
def _tag(cfg: ModelCfg):
    return f"d{cfg.d}_L{cfg.layers}_zs{cfg.zs}_curve{int(cfg.curve)}_warp{int(cfg.warp)}_anchor{int(cfg.anchor)}_views{int(cfg.use_views)}"


def pretrain(cfg: ModelCfg, n: int = 100_000, epochs: int = 8, batch: int = 512, lr: float = 2e-3, seed: int = 7,
             verbose: bool = True):
    path = OUT_BN_SIM / f"pretrained_{_tag(cfg)}.pt"
    if path.exists():
        return torch.load(path)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = simulate(n, cfg.zs, rng)
    val = simulate(5000, cfg.zs, np.random.default_rng(seed + 1))
    model = BIGNet(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (n // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    t0, step = time.time(), 0
    for ep in range(epochs):
        perm = torch.randperm(n)
        model.train()
        for i in range(0, n - batch + 1, batch):
            out = model.loss(subset(data, perm[i:i + batch]), sim=True)
            opt.zero_grad()
            out["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
        model.eval()
        with torch.no_grad():
            vb = subset(val, torch.arange(2000))
            mu = model.predict(vb, vb["y_age"], sim=True)[0]
            last = (vb["vis_valid"].sum(1) - 1).long()
            tgt = torch.clamp(last, max=2)          # next visit after the last input (index in y: last)
            e = (mu.gather(1, tgt[:, None]) - vb["y_w"].gather(1, tgt[:, None])).abs().mean()
        if verbose:
            print(f"  sim epoch {ep + 1}/{epochs}  loss {float(out['total']):.3f}  val MAE next-visit {float(e):.2f} kg"
                  f"  {time.time() - t0:.0f}s", flush=True)
    state = {"cfg": asdict(cfg), "state": model.state_dict(), "val_mae_next": float(e)}
    torch.save(state, path)
    return state


# ----------------------------------------------------------------------------------------
# Fine-tuning
# ----------------------------------------------------------------------------------------
def fit_member(cfg: ModelCfg, b_tr: dict, pre: dict | None, steps: int, lr: float, seed: int):
    torch.manual_seed(seed)
    model = BIGNet(cfg)
    if pre is not None:
        model.load_state_dict(pre["state"])
        torch.nn.init.xavier_uniform_(model.view.weight)        # real z_state projection starts fresh
        torch.nn.init.zeros_(model.view.bias)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    n = len(b_tr["bw"])
    for s in range(steps):
        model.train()
        idx = torch.randint(0, n, (min(32, n),))
        out = model.loss(subset(b_tr, idx))
        opt.zero_grad()
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    return model


def _member_job(cfg, b_tr, pre, steps, lr, seed):
    """Worker entry point (one CPU thread per member) -> trained state dict."""
    torch.set_num_threads(1)
    return fit_member(cfg, b_tr, pre, steps, lr, seed).state_dict()


_POOL = None


def member_pool(n_workers: int = 5):
    """Persistent process pool for parallel ensemble members (Windows: spawn)."""
    global _POOL
    if _POOL is None and n_workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(n_workers)
    return _POOL


def _bcs_samples(p: np.ndarray, rng, n=S):
    lv = np.asarray(BCS_LEVELS)
    c = np.cumsum(p, 1)
    u = rng.random((len(p), n))
    idx = (u[..., None] > c[:, None, :]).sum(-1).clip(0, len(lv) - 1)
    return lv[idx]


def fit_predict(w, tr, te, z_state, spec: dict, cfg: ModelCfg, pre: dict | None, rng: np.random.Generator,
                n_members: int = 5, steps: int = 200, lr: float = 5e-4, seed: int = 0, view_ok=None,
                parallel: bool = True):
    """spec: train_last, fit_upto, target, test_last. Returns w_samples, bcs_samples [n_te, S] and extras."""
    if z_state is not None:
        zt = z_state[tr, :spec["train_last"]].reshape(-1, z_state.shape[-1])
        mu_z, sd_z = zt.mean(0), zt.std(0) + 1e-6
    else:
        mu_z = sd_z = None
    kw = dict(zs_mu=mu_z, zs_sd=sd_z, view_ok=view_ok)
    tgt_i = spec["target"] - 1
    b_te = real_batch(w, te, z_state, spec["test_last"], 0, spec["target"], **kw)
    a_te = b_te["y_age"][:, [tgt_i]]
    mus, sigs, pbs, params = [], [], [], []
    # Out-of-bag configuration: the test configuration when the training animals' target is the
    # test target; otherwise (Transfer) the training configuration, so June data is never read.
    oob_last, oob_tgt = (spec["test_last"], spec["target"]) if spec["train_target"] == spec["target"] else \
        (spec["train_last"], spec["train_target"])
    n_tr = len(tr)
    oob_mu, oob_sig, oob_bcs = np.full(n_tr, np.nan), np.full(n_tr, np.nan), np.full(n_tr, np.nan)
    inner = list(KFold(n_members, shuffle=True, random_state=seed).split(tr))
    jobs = [(cfg, real_batch(w, tr[itr], z_state, spec["train_last"], spec["fit_upto"], spec["train_target"],
                             target_weight=cfg.target_weight, input_weight=cfg.input_weight, **kw),
             pre, steps, lr, seed * 100 + m) for m, (itr, _) in enumerate(inner)]
    pool = member_pool(n_members) if parallel else None
    if pool is not None:
        states = [f.result() for f in [pool.submit(_member_job, *j) for j in jobs]]
    else:
        states = [fit_member(*j).state_dict() for j in jobs]
    lv = np.asarray(BCS_LEVELS)
    for m, (itr, ival) in enumerate(inner):
        model = BIGNet(cfg)
        model.load_state_dict(states[m])
        model.eval()
        mu, sig, pb, prm, _ = model.predict(b_te, a_te)
        mus.append(mu[:, 0].numpy())
        sigs.append(sig[:, 0].numpy())
        pbs.append(pb[:, 0].numpy())
        if prm is not None:
            params.append(np.stack([p.numpy() for p in prm], 1))
        b_v = real_batch(w, tr[ival], z_state, oob_last, 0, oob_tgt, **kw)
        mv, sv, pv, _, _ = model.predict(b_v, b_v["y_age"][:, [oob_tgt - 1]])
        oob_mu[ival], oob_sig[ival] = mv[:, 0].numpy(), sv[:, 0].numpy()
        oob_bcs[ival] = (pv[:, 0].numpy() * lv).sum(-1)

    # --- out-of-bag shrinkage toward the training-mean gain (fitted on training animals only) ---
    def _days(rows, last, tgt):
        return (w[f"age_days_m{tgt}"].values[rows] - w[f"age_days_m{last}"].values[rows]).astype(float)
    wl_o, d_o = w[f"weight_m{oob_last}"].values[tr], _days(tr, oob_last, oob_tgt)
    y_inc = w[f"weight_m{oob_tgt}"].values[tr] - wl_o
    m_adg = float(np.mean(y_inc / d_o))
    u, v = (oob_mu - wl_o) - m_adg * d_o, y_inc - m_adg * d_o
    lam = float(np.clip(np.sum(u * v) / max(np.sum(u * u), 1e-9), 0.0, 1.0))
    oob_shrunk = wl_o + lam * (oob_mu - wl_o) + (1 - lam) * m_adg * d_o
    e = (w[f"weight_m{oob_tgt}"].values[tr] - oob_shrunk) / oob_sig
    e = e[np.isfinite(e)]
    bl_o = w[f"bcs_m{oob_last}"].values[tr]
    yb = w[f"bcs_m{oob_tgt}"].values[tr] - bl_o
    m_db = float(np.mean(yb))
    ub, vb = (oob_bcs - bl_o) - m_db, yb - m_db
    lam_b = float(np.clip(np.sum(ub * vb) / max(np.sum(ub * ub), 1e-9), 0.0, 1.0))

    mus, sigs = np.stack(mus), np.stack(sigs)
    wl_t = w[f"weight_m{spec['test_last']}"].values[te]
    d_t = _days(te, spec["test_last"], spec["target"])
    mu_model = mus.mean(0)
    mu = wl_t + lam * (mu_model - wl_t) + (1 - lam) * m_adg * d_t
    sig = np.sqrt((sigs ** 2).mean(0))          # same scale as the OOB normalisation (member sigma)
    draws = rng.choice(e, size=(len(te), S)) + 0.1 * rng.standard_normal((len(te), S))
    w_s = mu[:, None] + sig[:, None] * draws
    pb = np.mean(pbs, 0)
    bl_t = w[f"bcs_m{spec['test_last']}"].values[te]
    eb_model = (pb * lv).sum(-1)
    eb = bl_t + lam_b * (eb_model - bl_t) + (1 - lam_b) * m_db
    b_s = _bcs_samples(pb, rng) + (eb - eb_model)[:, None]
    extras = {"mu": mu, "mu_model": mu_model, "sig": sig, "oob_e": e, "lam": lam, "lam_bcs": lam_b,
              "params": np.mean(params, 0) if params else None}
    return w_s, b_s, extras

SPECS = {
    # name: (train_last, fit_upto, train_target, test_last, target)
    "May": dict(train_last=2, fit_upto=3, train_target=3, test_last=2, target=3),
    "April": dict(train_last=1, fit_upto=2, train_target=2, test_last=1, target=2),
    "Apr2m": dict(train_last=1, fit_upto=3, train_target=3, test_last=1, target=3),
    # train Apr->May on training animals (no June data at all), test May->Jun (any horizon)
    "Transfer": dict(train_last=1, fit_upto=2, train_target=2, test_last=2, target=3),
}
