"""BIG-Net step 5: explainability on one CV fold (repeat 0, fold 0, May origin).

  * Shapley values of input token groups for the forecast ADG23 of each test animal
    (Monte-Carlo permutation Shapley, 200 permutations; a group is "absent" when its tokens are
    masked out of the transformer, i.e. key-padding / missing flags, so no baseline values are
    invented). Groups: sex, breed, birth weight, M1 record, M2 record, M1 photos, M2 photos.
  * Record -> view cross-attention, averaged over test animals, per visit and view.
  * Grad-CAM-style patch saliency per view: |d ADG / d patch token| x token norm at the output of
    the last LoRA block, mapped back to the 16 x 16 patch grid and overlaid on the photo.

Outputs: outputs/bignet/tables/BN7_shapley.csv, BN8_attention.csv, figures/gradcam_<id>.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from bn_common import OUT_BN_FIG, OUT_BN_TAB, OUT_DATA, VIEWS, load_dino, set_threads
from bn_data import real_batch
from bn_encoder import TokenStore, embed_all, train_encoder
from bn_model import ModelCfg
from bn_train import SPECS, fit_member, pretrain
from lgs_data import load_wide, repeated_folds

GROUPS = ["sex", "breed", "birth weight", "M1 record", "M2 record", "M1 photos", "M2 photos"]


def mask_groups(b, present: set):
    b = {k: v.clone() for k, v in b.items()}
    if "sex" not in present:
        b["static"][:, 0] = 0.5
    if "breed" not in present:
        b["static"][:, 1:5] = 0.25
    if "birth weight" not in present:
        b["static"][:, 5] = 0.0
        b["rec_mask"][:, 0] = 0.0
    for t in (1, 2):
        if f"M{t} record" not in present:
            b["rec_mask"][:, t] = 0.0
        if f"M{t} photos" not in present:
            b["view_valid"][:, t] = False
    return b


@torch.no_grad()
def adg_pred(model, b, a_tgt):
    mu = model.predict(b, a_tgt)[0][:, 0]
    return (mu - b["w_last"]) / (a_tgt[:, 0] - b["age_last"])


def shapley(model, b, a_tgt, n_perm=200, seed=0):
    rng = np.random.default_rng(seed)
    phi = np.zeros((len(b["bw"]), len(GROUPS)))
    for _ in range(n_perm):
        order = rng.permutation(len(GROUPS))
        present = set()
        prev = adg_pred(model, mask_groups(b, present), a_tgt).numpy()
        for j in order:
            present.add(GROUPS[j])
            cur = adg_pred(model, mask_groups(b, present), a_tgt).numpy()
            phi[:, j] += cur - prev
            prev = cur
    return phi / n_perm


def gradcam(enc, store, model, w, row, spec, zs_mu, zs_sd, b_one, a_tgt):
    """Saliency of the ADG forecast w.r.t. each patch token of the 8 input photos of one animal."""
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = store.row[row].reshape(-1)
    tok, pw = store.get(rows, np.zeros(len(rows), int))
    x = tok
    for blk in enc.blocks:
        x = blk(x)
    x.retain_grad()
    xn = enc.norm(x)
    wgt = pw / pw.sum(1, keepdim=True).clamp_min(1e-6)
    f = torch.cat([xn[:, 0], (xn[:, 1:] * wgt[..., None]).sum(1)], 1)
    z = enc.head_state(f).view(2, len(VIEWS), -1)
    b = {k: v.clone() for k, v in b_one.items()}
    b["views"] = b["views"].clone()
    b["views"][0, 1:3] = (z - torch.from_numpy(zs_mu)) / torch.from_numpy(zs_sd)
    model.eval()
    h = model.encode(b)
    mu = model.weight_at(h, b, a_tgt)[:, 0]
    adg = (mu - b["w_last"]) / (a_tgt[:, 0] - b["age_last"])
    adg.sum().backward()
    sal = (x.grad[:, 1:].norm(dim=-1) * x[:, 1:].detach().norm(dim=-1))
    sal = (sal * pw).view(-1, 16, 16).numpy()      # only patches on the animal (background is masked out)
    aid = w.animal_id.iloc[row]
    import torch.nn.functional as F
    from torchvision.transforms.functional import to_tensor
    from bn_common import MASK_DIR
    from s20_bn_tokens import MEAN, STD, crop
    fig, ax = plt.subplots(2, 4, figsize=(12, 6.4))
    for k in range(8):
        v, vw = k // 4 + 1, VIEWS[k % 4]
        img = to_tensor(Image.open(OUT_DATA / "images" / f"M{v}" / f"{aid}_{vw}.jpg").convert("RGB"))
        mask = torch.from_numpy(np.array(Image.open(MASK_DIR / f"M{v}" / f"{aid}_{vw}.png")) > 127)
        if mask.shape != img.shape[1:]:
            mask = F.interpolate(mask[None, None].float(), size=img.shape[1:], mode="nearest")[0, 0] > 0.5
        im, mk = crop(img, mask, None)               # the exact clean crop the encoder saw
        im = ((im * STD + MEAN) * mk[None] + (1 - mk[None])).clamp(0, 1).permute(1, 2, 0).numpy()
        a = ax[k // 4, k % 4]
        a.imshow(im)
        s = np.kron(sal[k] / (sal.max() + 1e-12), np.ones((14, 14)))
        ov = np.zeros((224, 224, 4))
        ov[..., 0] = 1.0                              # red, opacity proportional to saliency
        ov[..., 3] = 0.85 * s
        a.imshow(np.asarray(im) * 0.6 + 0.4 * np.asarray(im).mean(-1, keepdims=True))   # desaturate photo
        a.imshow(ov)
        a.set_title(f"M{v} {vw}", fontsize=9)
        a.axis("off")
    fig.suptitle(f"Animal {aid}: patch saliency of the ADG23 forecast on the masked crop the encoder saw\n"
                 f"(|grad| x token norm at the last LoRA block, background patches set to 0; shared colour scale)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("redalpha", [(1, 1, 1), (1, 0.15, 0.15)])
    cax = fig.add_axes([0.945, 0.15, 0.012, 0.65])
    fig.colorbar(plt.cm.ScalarMappable(cmap=cm), cax=cax, label="relative saliency")
    fig.savefig(OUT_BN_FIG / f"gradcam_{aid}.png", dpi=150)
    plt.close(fig)


def main():
    set_threads()
    w = load_wide()
    store = TokenStore(w.animal_id.tolist())
    rep, fold, tr, te = next(repeated_folds(len(w), 1))
    dino = load_dino()
    enc, _ = train_encoder(store, w, tr, "full", steps=60, seed=1000 * rep + fold, dino=dino)
    _, z_state = embed_all(enc, store)
    spec = SPECS["May"]
    cfg = ModelCfg()
    pre = pretrain(cfg)
    zt = z_state[tr, :2].reshape(-1, z_state.shape[-1])
    mu_z, sd_z = zt.mean(0), zt.std(0) + 1e-6
    b_tr = real_batch(w, tr, z_state, 2, 3, 3, zs_mu=mu_z, zs_sd=sd_z)
    model = fit_member(cfg, b_tr, pre, steps=300, lr=5e-4, seed=0)
    b_te = real_batch(w, te, z_state, 2, 0, 3, zs_mu=mu_z, zs_sd=sd_z)
    a_tgt = b_te["y_age"][:, [2]]
    phi = shapley(model, b_te, a_tgt)
    sh = pd.DataFrame(phi, columns=GROUPS)
    sh.insert(0, "animal_id", w.animal_id.values[te])
    sh.to_csv(OUT_BN_TAB / "BN7_shapley_per_animal.csv", index=False)
    summ = pd.DataFrame({"group": GROUPS, "mean_abs_shapley_kg_d": np.abs(phi).mean(0)}).sort_values(
        "mean_abs_shapley_kg_d", ascending=False)
    summ.to_csv(OUT_BN_TAB / "BN7_shapley.csv", index=False)
    print(summ.to_string(index=False))
    with torch.no_grad():
        model.encode(b_te)
    att = model.last_attn.mean(0).numpy()          # [records(3), views(12)]
    a = pd.DataFrame(att, index=["birth", "M1 record", "M2 record"],
                     columns=[f"{s}:{v}" for s in ("birth", "M1", "M2") for v in VIEWS])
    a.to_csv(OUT_BN_TAB / "BN8_attention.csv")
    print(a.round(3).to_string())
    for j in range(3):
        row = int(te[j])
        gradcam(enc, store, model, w, row, spec, mu_z, sd_z,
                real_batch(w, np.array([row]), z_state, 2, 0, 3, zs_mu=mu_z, zs_sd=sd_z), a_tgt[j:j + 1])
    print("figures in", OUT_BN_FIG)


if __name__ == "__main__":
    main()
