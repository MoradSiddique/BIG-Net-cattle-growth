"""BIG-Net self-supervised photo encoder: DINOv2 ViT-S/14 + LoRA with an identity/state split.

z = [z_id | z_state] for every photo (animal, visit in {1,2}, view).

Self-supervised and weakly supervised losses (all computed on TRAINING-fold animals only)
  L_view   cross-view : the 4 views of one animal-visit agree on z_state     (SupCon, tau = 0.1)
  L_time   cross-time : the same animal+view at visits 1 and 2 agree on z_id  (SupCon, tau = 0.1)
  L_order  order head : from (z_state_a, z_state_b) of one animal+view, which photo came first?
  L_weak   weak label : measured scale weight at that visit from view-averaged z_state (MSE, z-scored)
  L_hsic   independence of z_id and z_state (normalised HSIC, Gaussian kernels, median bandwidth)

Representation checks on the TEST animals of the fold
  re-ID top-1 : z_id of each test photo at visit 2 retrieves the same animal (same view) at visit 1
  BCS probe   : ridge on view-averaged z_state (training animals) -> R2 on test animals' BCS

Variants (ablations): "full", "nosplit" (one 64-d z, all losses on it, no HSIC),
"frozen" (no SSL / no LoRA: masked mean-pooled frozen DINOv2 features, PCA to 64 on train photos).
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from bn_common import (FROZEN_UPTO, N_AUG, OUT_BN_ENC, OUT_BN_LOG, OUT_BN_TOK, PHOTO_VISITS, VIEWS, Z_ID, Z_STATE,
                       load_dino)

D = 384


# ----------------------------------------------------------------------------------------
# LoRA
# ----------------------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


class Encoder(nn.Module):
    def __init__(self, dino, variant: str = "full", r: int = 8):
        super().__init__()
        self.variant = variant
        self.blocks = nn.ModuleList([copy.deepcopy(b) for b in dino.blocks[FROZEN_UPTO:]])
        self.norm = copy.deepcopy(dino.norm)
        for p in self.parameters():
            p.requires_grad_(False)
        for b in self.blocks:
            b.attn.qkv = LoRALinear(b.attn.qkv, r)
            b.attn.proj = LoRALinear(b.attn.proj, r)
        zdim = Z_ID + Z_STATE
        if variant == "full":
            self.head_id = nn.Sequential(nn.Linear(2 * D, 256), nn.GELU(), nn.Linear(256, Z_ID))
            self.head_state = nn.Sequential(nn.Linear(2 * D, 256), nn.GELU(), nn.Linear(256, Z_STATE))
        else:
            self.head = nn.Sequential(nn.Linear(2 * D, 256), nn.GELU(), nn.Linear(256, zdim))
        zs = Z_STATE if variant == "full" else zdim
        self.order = nn.Sequential(nn.Linear(3 * zs, 64), nn.GELU(), nn.Linear(64, 1))
        self.weak = nn.Linear(zs, 1)

    def n_params(self):
        lora = sum(p.numel() for n, p in self.named_parameters() if n.endswith((".A", ".B")))
        heads = sum(p.numel() for n, p in self.named_parameters() if p.requires_grad and not n.endswith((".A", ".B")))
        return lora, heads

    def features(self, tok, pw):
        x = tok
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        cls, pt = x[:, 0], x[:, 1:]
        w = pw / pw.sum(1, keepdim=True).clamp_min(1e-6)
        return torch.cat([cls, (pt * w[..., None]).sum(1)], 1)

    def forward(self, tok, pw):
        f = self.features(tok, pw)
        if self.variant == "full":
            return self.head_id(f), self.head_state(f)
        z = self.head(f)
        return z, z


# ----------------------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------------------
def supcon(z: torch.Tensor, groups: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    z = F.normalize(z, dim=1)
    sim = z @ z.t() / tau
    n = len(z)
    eye = torch.eye(n, dtype=torch.bool)
    pos = (groups[:, None] == groups[None, :]) & ~eye
    sim = sim.masked_fill(eye, -1e9)
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    has = pos.any(1)
    return -((logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()


def _gram(x):
    d = torch.cdist(x, x) ** 2
    bw = d.detach()[d.detach() > 0].median().clamp_min(1e-6)
    return torch.exp(-d / bw)


def nhsic(x, y):
    n = len(x)
    h = torch.eye(n) - 1.0 / n
    kx, ky = h @ _gram(x) @ h, h @ _gram(y) @ h
    return (kx * ky).sum() / ((kx * kx).sum().sqrt() * (ky * ky).sum().sqrt() + 1e-8)


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------
class TokenStore:
    """Memory-mapped frozen token cache, indexed by (animal row, visit index, view index)."""

    def __init__(self, animal_ids: list[str]):
        idx = pd.read_csv(OUT_BN_TOK / "index.csv", dtype={"animal_id": str})
        assert set(idx.visit) <= set(PHOTO_VISITS), "June photos must not be in the cache"
        self.tok = np.load(OUT_BN_TOK / f"tokens_b{FROZEN_UPTO}.npy", mmap_mode="r")
        self.pw = np.load(OUT_BN_TOK / "patchw.npy")
        pos = {(a, v, vw): i for i, (a, v, vw) in enumerate(zip(idx.animal_id, idx.visit, idx.view))}
        self.row = np.array([[[pos[(a, v, vw)] for vw in VIEWS] for v in PHOTO_VISITS] for a in animal_ids])

    def get(self, rows: np.ndarray, copies: np.ndarray):
        tok = torch.from_numpy(np.stack([self.tok[r, c] for r, c in zip(rows, copies)]).astype(np.float32))
        pw = torch.from_numpy(self.pw[rows, copies])
        return tok, pw


# ----------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------
def drop_tokens(tok, pw, k, rng):
    """Random patch-token dropout for SSL training (FLIP-style): keep CLS + k patches, drawn
    without replacement with probability proportional to (mask coverage + 0.05). Also an
    augmentation; inference always uses all 256 patches."""
    keep = []
    for p in pw.numpy():
        q = p + 0.05
        keep.append(np.sort(rng.choice(256, size=k, replace=False, p=q / q.sum())))
    keep = torch.from_numpy(np.stack(keep))
    pt = torch.gather(tok[:, 1:], 1, keep[..., None].expand(-1, -1, tok.shape[-1]))
    return torch.cat([tok[:, :1], pt], 1), torch.gather(pw, 1, keep)


def train_encoder(store: TokenStore, w: pd.DataFrame, tr: np.ndarray, variant: str = "full", steps: int = 60,
                  animals_per_step: int = 8, lr: float = 1e-3, seed: int = 0, dino=None, verbose=False,
                  keep_patches: int = 96):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dino = dino or load_dino()
    enc = Encoder(dino, variant)
    params = [p for p in enc.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    wt = np.stack([w[f"weight_m{v}"].values for v in PHOTO_VISITS], 1)
    mu, sd = wt[tr].mean(), wt[tr].std()
    nv = len(VIEWS)
    hist = []
    for step in range(steps):
        a = rng.choice(tr, size=min(animals_per_step, len(tr)), replace=False)
        # items: animal x visit x view, one random augmented copy each
        ai = np.repeat(a, 2 * nv)
        vi = np.tile(np.repeat([0, 1], nv), len(a))
        wi = np.tile(np.arange(nv), 2 * len(a))
        rows = store.row[ai, vi, wi]
        copies = rng.integers(1, 1 + N_AUG, len(rows))
        tok, pw = store.get(rows, copies)
        if keep_patches:
            tok, pw = drop_tokens(tok, pw, keep_patches, rng)
        z_id, z_st = enc(tok, pw)
        g_av = torch.from_numpy(ai * 2 + vi)                 # animal-visit groups (cross-view)
        g_aw = torch.from_numpy(ai * nv + wi)                # animal-view groups (cross-time)
        l_view = supcon(z_st, g_av)
        l_time = supcon(z_id, g_aw)
        # order head on (animal, view) pairs
        zs = z_st.view(len(a), 2, nv, -1)
        first, second = zs[:, 0].reshape(-1, zs.shape[-1]), zs[:, 1].reshape(-1, zs.shape[-1])
        flip = torch.from_numpy(rng.random(len(first)) < 0.5)
        za = torch.where(flip[:, None], second, first)
        zb = torch.where(flip[:, None], first, second)
        logit = enc.order(torch.cat([za, zb, zb - za], 1)).squeeze(1)
        l_order = F.binary_cross_entropy_with_logits(logit, (~flip).float())
        # weak label: weight at the visit from view-averaged z_state
        y = torch.from_numpy(((wt[a] - mu) / sd).astype(np.float32))          # [A, 2]
        l_weak = F.mse_loss(enc.weak(zs.mean(2)).squeeze(-1), y)
        loss = l_view + l_time + 0.5 * l_order + l_weak
        l_h = torch.tensor(0.0)
        if variant == "full":
            l_h = nhsic(z_id, z_st)
            loss = loss + 1.0 * l_h
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        hist.append([float(x) for x in (loss, l_view, l_time, l_order, l_weak, l_h)])
        if verbose and (step % 10 == 0 or step == steps - 1):
            print(f"  step {step:3d} loss {hist[-1][0]:.3f} view {hist[-1][1]:.3f} time {hist[-1][2]:.3f} "
                  f"order {hist[-1][3]:.3f} weak {hist[-1][4]:.3f} hsic {hist[-1][5]:.3f}", flush=True)
    return enc, np.array(hist)


@torch.no_grad()
def embed_all(enc: Encoder, store: TokenStore, batch: int = 64):
    """Clean-copy embeddings of every photo -> z_id, z_state [n_animals, 2, n_views, d]."""
    enc.eval()
    n = store.row.shape[0]
    rows = store.row.reshape(-1)
    outs_id, outs_st = [], []
    for i in range(0, len(rows), batch):
        r = rows[i:i + batch]
        tok, pw = store.get(r, np.zeros(len(r), int))
        a, b = enc(tok, pw)
        outs_id.append(a)
        outs_st.append(b)
    z_id = torch.cat(outs_id).view(n, 2, len(VIEWS), -1).numpy()
    z_st = torch.cat(outs_st).view(n, 2, len(VIEWS), -1).numpy()
    return z_id, z_st


@torch.no_grad()
def frozen_features(store: TokenStore, dino=None):
    dino = dino or load_dino()
    enc = Encoder(dino, "nosplit")
    n = store.row.shape[0]
    rows = store.row.reshape(-1)
    feats = []
    for i in range(0, len(rows), 64):
        r = rows[i:i + 64]
        tok, pw = store.get(r, np.zeros(len(r), int))
        feats.append(enc.features(tok, pw))
    return torch.cat(feats).view(n, 2, len(VIEWS), -1).numpy()


def representation_checks(z_id, z_st, w, tr, te) -> dict:
    from sklearn.linear_model import RidgeCV
    out = {}
    zi = z_id / np.linalg.norm(z_id, axis=-1, keepdims=True)
    hits = []
    for k in range(len(VIEWS)):
        q, g = zi[te, 1, k], zi[te, 0, k]       # visit-2 queries against visit-1 gallery (test animals)
        hits.append((np.argmax(q @ g.T, 1) == np.arange(len(te))).mean())
    out["reid_top1"] = float(np.mean(hits))
    out["reid_chance"] = 1.0 / len(te)
    zc = np.concatenate([zi[te, 1].reshape(len(te), -1)], 1)
    gc = zi[te, 0].reshape(len(te), -1)
    out["reid_top1_allviews"] = float((np.argmax(zc @ gc.T, 1) == np.arange(len(te))).mean())
    x = z_st.mean(2)                                                    # [n, 2, d]
    y = np.stack([w[f"bcs_m{v}"].values for v in PHOTO_VISITS], 1)
    m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(x[tr].reshape(-1, x.shape[-1]), y[tr].reshape(-1))
    p = m.predict(x[te].reshape(-1, x.shape[-1]))
    yt = y[te].reshape(-1)
    out["bcs_probe_r2"] = float(1 - np.sum((yt - p) ** 2) / np.sum((yt - yt.mean()) ** 2))
    return out


def fold_features(w, tr, te, rep, fold, variant="full", store=None, dino=None, steps=60, verbose=False,
                  cache_key: str | None = None):
    """Train (or load) the fold's encoder and return z_id, z_state for ALL animals.
    Cached at outputs/bignet/encoders/r{rep}_f{fold}_{variant}.npz."""
    path = OUT_BN_ENC / f"r{rep}_f{fold}_{cache_key or variant}.npz"
    if path.exists():
        z = np.load(path)
        assert np.array_equal(z["tr"], tr)
        return z["z_id"], z["z_state"]
    store = store or TokenStore(w.animal_id.tolist())
    t0 = time.time()
    if variant == "frozen":
        from sklearn.decomposition import PCA
        f = frozen_features(store, dino)
        n, t, v, d = f.shape
        k = Z_ID + Z_STATE
        pca = PCA(k, random_state=0).fit(f[tr].reshape(-1, d))
        z = pca.transform(f.reshape(-1, d)).reshape(n, t, v, k)
        z = z / z[tr].reshape(-1, k).std(0)
        z_id = z_st = z.astype(np.float32)
        hist = np.zeros((0, 6))
    else:
        enc, hist = train_encoder(store, w, tr, variant, steps=steps, seed=1000 * rep + fold, dino=dino,
                                  verbose=verbose)
        z_id, z_st = embed_all(enc, store)
    chk = representation_checks(z_id, z_st, w, tr, te)
    np.savez(path, z_id=z_id, z_state=z_st, tr=tr, te=te, hist=hist)
    row = {"repeat": rep, "fold": fold, "variant": cache_key or variant, "n_train": len(tr), "seconds": time.time() - t0, **chk}
    if len(hist):
        row.update({f"final_{k}": float(x) for k, x in zip(["loss", "view", "time", "order", "weak", "hsic"],
                                                             hist[-5:].mean(0))})
    lp = OUT_BN_LOG / "encoder_checks.csv"
    pd.DataFrame([row]).to_csv(lp, mode="a", header=not lp.exists(), index=False)
    if verbose:
        print("  checks:", {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    return z_id, z_st
