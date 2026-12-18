"""BIG-Net multimodal transformer and biology-informed growth-curve head.

Tokens per animal (all on fixed, non-data-derived scales, see bn_common.SCALE)
  [CLS] | static (sex, 4 breed fractions, birth weight) | per visit slot t in {birth, M1, M2}:
          record token (weight, body length, leg length, BCS + missingness flags)
          4 view tokens (z_state of Front/Back/Side/Upper; none at birth)
  Every visit token gets a continuous age embedding (Fourier features of age in days) and a
  type embedding (static / record / one per view).
Encoder: 2 pre-norm self-attention layers (4 heads, d = 64), then one bidirectional
cross-attention layer (records <-> views). h_i = CLS output.

Growth head (curve as output layer)
  (A_i, k_i, r_i) = f(h_i),  A_i > BW_i, k_i > 0, r_i >= 0
  W_i(a) = A_i (1 - (1 - BW_i / A_i) e^{-k_i a}) + r_i a      (passes through BW_i, monotone)
  log sigma_i(a) / W_i(a) = g(h_i, age(a))                      (heteroscedastic, per visit)
  BCS: cumulative-logit ordinal head on (h_i, age(a), W_i(a)).

Loss = Student-t NLL of observed weights (nu = 4)
     + lam_ode * mean (dW/da - k (A - W))^2   at collocation ages (autograd; = r (1 + k a))
     + lam_pl  * hinge(ADG outside [-0.2, 1.5] kg/d) between collocation ages
     + lam_bcs * ordinal NLL of observed BCS.
Ablations: curve=False (direct regression head: W(target) = W_last + days * softplus-free ADG),
lam_ode = 0 (no ODE residual).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bn_common import ADG_BOUNDS, BCS_LEVELS, SCALE

N_VIEWS = 4
T_SLOTS = 3                       # birth, M1, M2 (input slots)
NU = 4.0


@dataclass
class ModelCfg:
    d: int = 64
    heads: int = 4
    layers: int = 2
    zs: int = 32                  # view-token input size (z_state dim)
    dropout: float = 0.1
    curve: bool = True
    warp: bool = True              # time-warped Brody (False = plain Brody as in the design)
    anchor: bool = True            # forecast = last weighing + curve increment
    lam_ode: float = 1.0
    lam_pl: float = 1.0
    lam_bcs: float = 1.0
    bcs_delta_scale: float = 1.0
    use_views: bool = True
    target_weight: float = 1.0    # loss weight of the forecast-target visit
    input_weight: float = 0.5     # loss weight of the observed input visits
    extra: dict = field(default_factory=dict)


class AgeEmb(nn.Module):
    def __init__(self, d, n_freq=8):
        super().__init__()
        self.register_buffer("freq", 2.0 ** torch.arange(n_freq) * math.pi / 4)
        self.lin = nn.Linear(2 * n_freq + 1, d)

    def forward(self, age_days):
        a = (age_days / SCALE["age"])[..., None]
        return self.lin(torch.cat([a, torch.sin(a * self.freq), torch.cos(a * self.freq)], -1))


class BIGNet(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.static = nn.Linear(6, d)
        self.rec = nn.Linear(8, d)
        self.view = nn.Linear(cfg.zs, d)          # real z_state -> token (re-initialised after sim pretraining)
        self.view_sim = nn.Linear(cfg.zs, d)      # simulated visual tokens -> token (pretraining only)
        self.age = AgeEmb(d)
        self.age_h = AgeEmb(d)                    # forecast-horizon embedding (noise head)
        self.type_emb = nn.Embedding(2 + N_VIEWS, d)  # 0 static, 1 record, 2.. views
        layer = nn.TransformerEncoderLayer(d, cfg.heads, 2 * d, cfg.dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.xattn_rv = nn.MultiheadAttention(d, cfg.heads, cfg.dropout, batch_first=True)
        self.xattn_vr = nn.MultiheadAttention(d, cfg.heads, cfg.dropout, batch_first=True)
        self.ln_x = nn.LayerNorm(d)
        self.ln_out = nn.LayerNorm(d)
        self.curve_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4))
        self.direct_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.sig_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.bcs_glob = nn.Sequential(nn.Linear(2, 8), nn.GELU(), nn.Linear(8, 1))
        self.bcs_proj = nn.Linear(d, 4)              # low-dimensional animal summary for BCS (limits overfitting)
        self.bcs_head = nn.Sequential(nn.Linear(4 + d + 1, d), nn.GELU(), nn.Linear(d, 1))
        k = len(BCS_LEVELS) - 1
        self.bcs_log_s = nn.Parameter(torch.tensor(math.log(12.0)))
        self.cut_off = nn.Parameter(torch.zeros(k))
        self.last_attn = None

    # ------------------------------------------------------------------------------------
    def encode(self, b: dict, sim: bool = False):
        B = b["static"].shape[0]
        d = self.cfg.d
        toks = [self.cls.expand(B, 1, d), (self.static(b["static"]) + self.type_emb.weight[0])[:, None]]
        valid = [torch.ones(B, 2, dtype=torch.bool)]
        rec = self.rec(torch.cat([b["rec"] * b["rec_mask"], b["rec_mask"]], -1)) + self.age(b["age"]) + self.type_emb.weight[1]
        toks.append(rec)
        valid.append(b["vis_valid"])
        n_rec = rec.shape[1]
        if self.cfg.use_views:
            proj = self.view_sim if sim else self.view
            vt = proj(b["views"]) + self.age(b["age"])[:, :, None] + self.type_emb.weight[2:2 + N_VIEWS][None, None]
            toks.append(vt.flatten(1, 2))
            valid.append(b["view_valid"].flatten(1, 2))
        x = torch.cat(toks, 1)
        v = torch.cat(valid, 1)
        x = self.enc(x, src_key_padding_mask=~v)
        if self.cfg.use_views:
            r0, r1 = 2, 2 + n_rec
            rec_t, view_t = x[:, r0:r1], x[:, r1:]
            rv_mask, vv_mask = ~b["vis_valid"], ~b["view_valid"].flatten(1, 2)
            # guard: a row with no valid views attends to nothing -> unmask one slot, zero its output
            no_view = vv_mask.all(1)
            vv_mask = vv_mask.clone()
            vv_mask[no_view, 0] = False
            a_rv, w_rv = self.xattn_rv(self.ln_x(rec_t), self.ln_x(view_t), self.ln_x(view_t),
                                       key_padding_mask=vv_mask)
            a_rv = a_rv.masked_fill(no_view[:, None, None], 0.0)
            a_vr, _ = self.xattn_vr(self.ln_x(view_t), self.ln_x(rec_t), self.ln_x(rec_t), key_padding_mask=rv_mask)
            self.last_attn = w_rv.detach()
            x = torch.cat([x[:, :r0], rec_t + a_rv, view_t + a_vr], 1)
        return self.ln_out(x[:, 0])

    # ------------------------------------------------------------------------------------
    def curve_params(self, h, bw):
        """(A, k, r, gamma). gamma = 1 gives the plain Brody curve of the study design; gamma > 1
        is Brody growth in a warped physiological time u(a) = 365 (a/365)^gamma, which lets the
        curve accelerate after a slow pre-weaning phase while still passing through BW and
        staying monotone."""
        p = self.curve_head(h)
        A = bw + 20.0 + torch.exp(math.log(150.0) + p[:, 0].clamp(-4, 4))
        k = torch.exp(math.log(1.5e-3) + p[:, 1].clamp(-5, 5))
        r = 0.05 * F.softplus(p[:, 2])
        g = 1.0 + 3.0 * torch.sigmoid(p[:, 3]) if self.cfg.warp else torch.ones_like(A)
        return A, k, r, g

    @staticmethod
    def warp(a, g):
        return 365.0 * (a.clamp_min(0.0) / 365.0) ** g

    @staticmethod
    def dwarp(a, g):
        return g * (a.clamp_min(1e-3) / 365.0) ** (g - 1.0)

    @classmethod
    def brody(cls, P, bw, a):
        """a: [B, K] ages in days; P = (A, k, r, gamma), each [B]; bw [B]."""
        A, k, r, g = (p[:, None] for p in P)
        bw = bw[:, None]
        return A * (1 - (1 - bw / A) * torch.exp(-k * cls.warp(a, g))) + r * a

    @classmethod
    def dbrody(cls, P, bw, a):
        """Closed-form dW/da of the (time-warped) Brody curve, kg/day."""
        A, k, r, g = (p[:, None] for p in P)
        return (A - bw[:, None]) * k * cls.dwarp(a, g) * torch.exp(-k * cls.warp(a, g)) + r

    def weight_at(self, h, b, a):
        """Predicted mean weight (kg) at ages a [B, K]. Ages up to the last input visit are read
        off the curve itself; later ages are forecast as the last observed weight plus the curve's
        increment from the last input age (the curve supplies the growth, the scale reading
        supplies the level, as in the ADG definition)."""
        if self.cfg.curve:
            P = self.curve_params(h, b["bw"])
            raw = self.brody(P, b["bw"], a)
            if not self.cfg.anchor:
                return raw
            al = b["age_last"][:, None]
            anch = b["w_last"][:, None] + raw - self.brody(P, b["bw"], al.expand_as(a))
            return torch.where(a > al + 0.5, anch, raw)
        # direct regression: weight = last observed weight + (a - age_last) * adg(h, age)
        ae = self.age(a)
        adg = self.direct_head(torch.cat([h[:, None].expand(-1, a.shape[1], -1), ae], -1)).squeeze(-1)
        return b["w_last"][:, None] + (a - b["age_last"][:, None]) * adg

    def sigma_at(self, h, a, w_mean, age_last=None):
        ae = self.age(a)
        if age_last is not None:                       # forecast horizon enters the noise scale
            ae = ae + self.age_h((a - age_last[:, None]).clamp_min(0.0))
        s = self.sig_head(torch.cat([h[:, None].expand(-1, a.shape[1], -1), ae], -1)).squeeze(-1)
        return w_mean.clamp_min(5.0) * torch.exp(math.log(0.03) + s.clamp(-3, 3)) + 0.2

    def bcs_logits(self, h, a, w_mean, bcs_last, age_last):
        """Cumulative-logit ordinal BCS, anchored at the last observed score:
        eta = s * (BCS_last + delta(h, age, W)), cut-points at s * (level midpoints + learned offsets)."""
        ae = self.age(a)
        hb = self.bcs_proj(h)
        # population change by time from the last score + bounded animal-specific deviation
        hor = (a - age_last[:, None]) / 30.0
        glob = self.bcs_glob(torch.stack([hor, hor ** 2], -1)).squeeze(-1)
        dev = self.bcs_head(torch.cat([hb[:, None].expand(-1, a.shape[1], -1), ae, (w_mean / SCALE["w"])[..., None]],
                                      -1)).squeeze(-1)
        delta = glob + 0.3 * torch.tanh(dev)
        s = torch.exp(self.bcs_log_s)
        eta = s * (bcs_last[:, None] + self.cfg.bcs_delta_scale * delta)
        mids = torch.as_tensor(BCS_LEVELS[:-1]) + 0.125
        cuts = s * (mids + 0.1 * self.cut_off)
        cdf = torch.sigmoid(cuts[None, None] - eta[..., None])          # P(Y <= level j)
        cdf = torch.cat([cdf, torch.ones_like(cdf[..., :1])], -1)
        p = torch.diff(cdf, dim=-1, prepend=torch.zeros_like(cdf[..., :1]))
        return p.clamp_min(1e-6)

    # ------------------------------------------------------------------------------------
    def loss(self, b: dict, sim: bool = False, n_coll: int = 8):
        h = self.encode(b, sim)
        a = b["y_age"]
        mu = self.weight_at(h, b, a)
        sig = self.sigma_at(h, a, mu, b["age_last"])
        nll = -torch.distributions.StudentT(NU, mu, sig).log_prob(b["y_w"])
        m = b["y_wmask"] * b["y_lw"]
        l_fit = (nll * m).sum() / m.sum().clamp_min(1.0)
        out = {"fit": l_fit}
        total = l_fit
        if self.cfg.curve:
            P = self.curve_params(h, b["bw"])
            A, k, r, g = P
            amax = b["y_age"].max(1).values + 60.0
            ac = 1.0 + torch.rand(len(h), n_coll) * amax[:, None]
            wc = self.brody(P, b["bw"], ac)
            dw = self.dbrody(P, b["bw"], ac)
            # Brody ODE in physiological time: dW/da = k u'(a) (A - W)
            res = dw - k[:, None] * self.dwarp(ac, g[:, None]) * (A[:, None] - wc)
            l_ode = (res ** 2).mean() * 100.0            # (kg/d)^2 scaled so 0.1 kg/d ~ 1
            # plausibility on a sorted grid
            grid = torch.sort(ac.detach(), 1).values
            wg = self.brody(P, b["bw"], grid)
            adg = (wg[:, 1:] - wg[:, :-1]) / (grid[:, 1:] - grid[:, :-1]).clamp_min(1.0)
            l_pl = (F.relu(ADG_BOUNDS[0] - adg) + F.relu(adg - ADG_BOUNDS[1])).mean()
            total = total + self.cfg.lam_ode * l_ode + self.cfg.lam_pl * l_pl
            out.update(ode=l_ode, pl=l_pl)
        if self.cfg.lam_bcs > 0:
            p = self.bcs_logits(h, a, mu, b["bcs_last"], b["age_last"])
            lv = torch.as_tensor(BCS_LEVELS)
            idx = torch.argmin((b["y_bcs"][..., None] - lv).abs(), -1)
            l_b = -torch.log(torch.gather(p, -1, idx[..., None]).squeeze(-1))
            mb = b["y_bmask"] * b["y_lw"]
            l_bcs = (l_b * mb).sum() / mb.sum().clamp_min(1.0)
            total = total + self.cfg.lam_bcs * l_bcs
            out["bcs"] = l_bcs
        out["total"] = total
        return out

    @torch.no_grad()
    def predict(self, b: dict, a_query: torch.Tensor, sim: bool = False):
        """a_query [B, K] -> mean weight, sigma, BCS probabilities [B, K, L], curve params."""
        h = self.encode(b, sim)
        mu = self.weight_at(h, b, a_query)
        sig = self.sigma_at(h, a_query, mu, b["age_last"])
        pb = self.bcs_logits(h, a_query, mu, b["bcs_last"], b["age_last"])
        params = self.curve_params(h, b["bw"]) if self.cfg.curve else None
        return mu, sig, pb, params, h

