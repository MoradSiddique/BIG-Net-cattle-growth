"""New baselines for the BIG-Net study (same signature and fold protocol as lgs_baselines):
  * LSTM / GRU sequence models over the visit records (birth, M1[, M2]) + static covariates
  * M7 MobileNet fusion: frozen ImageNet MobileNetV3-Small embeddings of the raw photos
    (visit 1, visit 2, and their difference per view), PCA fitted on training animals, ridge
    fusion with the tabular features (the multimodal model of the earlier SAT manuscript)
  * TabPFN v2 regressor on the tabular features (only if the `tabpfn` package is installed)

f(w, tr, te, origin, img, rng) -> (w_samples [n_te, S], bcs_samples [n_te, S]); Gaussian
predictive with the inner out-of-fold residual SD, as for B3/B6.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from bn_common import PROJECT_DIR, SCALE, VIEWS
from bn_data import STATIC_COLS
from lgs_baselines import _ridge, _rms, _to_samples, tab_features, targets


# ----------------------------------------------------------------------------------------
# LSTM / GRU
# ----------------------------------------------------------------------------------------
def _seq(w, last):
    n = len(w)
    T = last + 1
    x = np.zeros((n, T, 6 + 6), np.float32)
    st = np.concatenate([w[STATIC_COLS].values, w[["birth_weight"]].values / SCALE["w"]], 1)
    x[:, :, 6:] = st[:, None]
    x[:, 0, 0] = w.birth_weight / SCALE["w"]
    x[:, 0, 5] = 1.0                                     # birth-slot flag (lengths/BCS missing)
    for t in range(1, T):
        x[:, t, 0] = w[f"weight_m{t}"] / SCALE["w"]
        x[:, t, 1] = w[f"body_length_m{t}"] / SCALE["len"]
        x[:, t, 2] = w[f"leg_length_m{t}"] / SCALE["len"]
        x[:, t, 3] = w[f"bcs_m{t}"] / SCALE["bcs"]
        x[:, t, 4] = w[f"age_days_m{t}"] / SCALE["age"]
    return np.nan_to_num(x)


class _RNN(nn.Module):
    def __init__(self, cell, d_in, h=32):
        super().__init__()
        self.rnn = (nn.LSTM if cell == "lstm" else nn.GRU)(d_in, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, 2))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


def _fit_rnn(cell, x, y, seed, epochs=400):
    torch.manual_seed(seed)
    m = _RNN(cell, x.shape[-1])
    opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-2)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    for _ in range(epochs):
        loss = ((m(xt) - yt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.eval()


def _rnn(cell):
    def f(w, tr, te, o, img, rng):
        torch.set_num_threads(2)
        x = _seq(w, o.last)
        adg, db = targets(w, o)
        y = np.stack([adg, db], 1)
        mu, sd = y[tr].mean(0), y[tr].std(0) + 1e-9
        ys = (y - mu) / sd
        oof = np.zeros((len(tr), 2))
        pte = []
        for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=0).split(tr)):
            m = _fit_rnn(cell, x[tr[a]], ys[tr[a]], seed=k)
            with torch.no_grad():
                oof[b] = m(torch.from_numpy(x[tr[b]])).numpy()
                pte.append(m(torch.from_numpy(x[te])).numpy())
        p = np.mean(pte, 0) * sd + mu
        oof = oof * sd + mu
        return _to_samples(w, te, o, p[:, 0], p[:, 1], _rms(y[tr, 0] - oof[:, 0]), _rms(y[tr, 1] - oof[:, 1]), rng)
    return f


# ----------------------------------------------------------------------------------------
# M7 MobileNet fusion
# ----------------------------------------------------------------------------------------
_MNET = None
# frozen ImageNet MobileNetV3-Small embeddings of the masked photos (784 = 98 animals x 2 visits x 4 views)
MNET_CACHE = PROJECT_DIR / "outputs" / "features" / "mobilenet_embedding_cache.joblib"
if not MNET_CACHE.exists():   # original location on the authors' PC
    MNET_CACHE = PROJECT_DIR.parent / "Cattle test" / "time_series_results" / "05_multimodal_model" / \
        "image_embedding_cache.joblib"


def _mnet_emb(w):
    """[n, 2 visits, 4 views, 576] MobileNetV3-Small embeddings (visit-3 entries are never read)."""
    global _MNET
    if _MNET is None:
        import joblib
        c = joblib.load(MNET_CACHE)
        keys = {(str(k[0]).split(".")[0], int(k[1]), str(k[2])): v for k, v in c.items()}
        _MNET = np.stack([[[keys[(a, v, vw[0])] for vw in VIEWS] for v in (1, 2)] for a in w.animal_id])
    return _MNET


def m7_mobilenet_fusion(w, tr, te, o, img, rng, k=8):
    e = _mnet_emb(w)
    blocks = [tab_features(w, o).values]
    for j, _ in enumerate(VIEWS):
        parts = [e[:, t, j] for t in range(o.last)]
        if o.last == 2:
            parts.append(e[:, 1, j] - e[:, 0, j])
        v = np.concatenate(parts, 1)
        sc = StandardScaler().fit(v[tr])
        pca = PCA(k, random_state=42).fit(sc.transform(v[tr]))
        blocks.append(pca.transform(sc.transform(v)))
    x = np.concatenate(blocks, 1)
    adg, db = targets(w, o)
    preds, sds = [], []
    from sklearn.model_selection import cross_val_predict
    for y in (adg, db):
        oof = cross_val_predict(_ridge(), x[tr], y[tr], cv=KFold(5, shuffle=True, random_state=0))
        preds.append(_ridge().fit(x[tr], y[tr]).predict(x[te]))
        sds.append(_rms(y[tr] - oof))
    return _to_samples(w, te, o, preds[0], preds[1], sds[0], sds[1], rng)


# ----------------------------------------------------------------------------------------
# TabPFN v2 (optional dependency)
# ----------------------------------------------------------------------------------------
def tabpfn_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("tabpfn") is not None


def tabpfn_v2(w, tr, te, o, img, rng):
    from sklearn.model_selection import cross_val_predict
    from tabpfn import TabPFNRegressor
    x = tab_features(w, o).values
    adg, db = targets(w, o)
    preds, sds = [], []
    for y in (adg, db):
        oof = cross_val_predict(TabPFNRegressor(device="cpu", random_state=0), x[tr], y[tr],
                                cv=KFold(5, shuffle=True, random_state=0))
        preds.append(TabPFNRegressor(device="cpu", random_state=0).fit(x[tr], y[tr]).predict(x[te]))
        sds.append(_rms(y[tr] - oof))
    return _to_samples(w, te, o, preds[0], preds[1], sds[0], sds[1], rng)


NEW_BASELINES = {
    "N1 LSTM": _rnn("lstm"),
    "N2 GRU": _rnn("gru"),
    "M7 MobileNet fusion": m7_mobilenet_fusion,
}
if tabpfn_available():
    NEW_BASELINES["N3 TabPFN v2"] = tabpfn_v2
