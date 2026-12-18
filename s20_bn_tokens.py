"""BIG-Net step 1: frozen DINOv2 token cache for the LoRA encoder.

For every visit-1 and visit-2 photo (784 photos; June photos are never read):
  * crop the Mask R-CNN animal mask's bounding box (5 % margin), set the background to the
    ImageNet mean (= 0 after normalisation), resize to 224 x 224;
  * run DINOv2 ViT-S/14 blocks 0 .. FROZEN_UPTO-1 (frozen, no labels involved) and store the
    257 tokens in float16, together with the 16 x 16 mask-coverage weights of the patches;
  * repeat for N_AUG augmented copies (box jitter, horizontal flip, colour jitter) used as SSL
    views. Copy 0 is always the clean crop.

The last LORA_BLOCKS blocks are run (with LoRA) inside the per-fold training, so caching here
contains no information from any label and is identical for every fold.

Output: outputs/bignet/tokens/tokens_b{FROZEN_UPTO}.npy  [n_photo, 1+N_AUG, 257, 384] float16
        outputs/bignet/tokens/patchw.npy                 [n_photo, 1+N_AUG, 256] float32
        outputs/bignet/tokens/index.csv                  photo index (animal_id, visit, view)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import adjust_brightness, adjust_contrast, adjust_saturation, to_tensor

from bn_common import FROZEN_UPTO, MASK_DIR, N_AUG, OUT_BN_TOK, OUT_DATA, PHOTO_VISITS, SEED, VIEWS, load_dino, set_threads

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def crop(img: torch.Tensor, mask: torch.Tensor, rng: np.random.Generator | None):
    """img [3,H,W] in [0,1], mask [H,W] bool -> normalised [3,224,224], mask [224,224]."""
    h, w = mask.shape
    ys, xs = torch.nonzero(mask, as_tuple=True)
    y0, y1, x0, x1 = ys.min().item(), ys.max().item() + 1, xs.min().item(), xs.max().item() + 1
    by, bx = y1 - y0, x1 - x0
    m = 0.05
    if rng is not None:                      # box jitter: margin 0-12 %, shift +-5 %
        m = rng.uniform(0.0, 0.12)
        sy, sx = rng.uniform(-0.05, 0.05, 2)
        y0, y1 = y0 + sy * by, y1 + sy * by
        x0, x1 = x0 + sx * bx, x1 + sx * bx
    y0, y1 = int(max(0, y0 - m * by)), int(min(h, y1 + m * by))
    x0, x1 = int(max(0, x0 - m * bx)), int(min(w, x1 + m * bx))
    im = img[:, y0:y1, x0:x1]
    mk = mask[y0:y1, x0:x1].float()
    if rng is not None:
        im = adjust_brightness(im, rng.uniform(0.75, 1.25))
        im = adjust_contrast(im, rng.uniform(0.75, 1.25))
        im = adjust_saturation(im, rng.uniform(0.75, 1.25))
        if rng.random() < 0.5:
            im, mk = im.flip(-1), mk.flip(-1)
    im = F.interpolate(im[None], size=(224, 224), mode="bilinear", align_corners=False)[0]
    mk = F.interpolate(mk[None, None], size=(224, 224), mode="nearest")[0, 0]
    im = (im - MEAN) / STD
    im = im * mk[None]                       # background -> ImageNet mean
    return im, mk


@torch.no_grad()
def main():
    set_threads()
    dino = load_dino()
    w = pd.read_csv(OUT_DATA / "wide.csv", dtype={"animal_id": str}).sort_values("animal_id")
    rows = [(a, v, view) for v in PHOTO_VISITS for a in w.animal_id for view in VIEWS]
    n = len(rows)
    path = OUT_BN_TOK / f"tokens_b{FROZEN_UPTO}.npy"
    toks = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(n, 1 + N_AUG, 257, 384))
    pw = np.zeros((n, 1 + N_AUG, 256), np.float32)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    for i, (a, v, view) in enumerate(rows):
        img = to_tensor(Image.open(OUT_DATA / "images" / f"M{v}" / f"{a}_{view}.jpg").convert("RGB"))
        mask = torch.from_numpy(np.array(Image.open(MASK_DIR / f"M{v}" / f"{a}_{view}.png")) > 127)
        if mask.shape != img.shape[1:]:
            mask = F.interpolate(mask[None, None].float(), size=img.shape[1:], mode="nearest")[0, 0] > 0.5
        xs, ms = zip(*[crop(img, mask, None if k == 0 else rng) for k in range(1 + N_AUG)])
        x = dino.prepare_tokens_with_masks(torch.stack(xs))
        for blk in dino.blocks[:FROZEN_UPTO]:
            x = blk(x)
        toks[i] = x.numpy().astype(np.float16)
        pw[i] = F.adaptive_avg_pool2d(torch.stack(ms)[:, None], (16, 16)).flatten(1).numpy()
        if (i + 1) % 50 == 0:
            el = time.time() - t0
            print(f"{i + 1}/{n} photos  {el:.0f}s  eta {el / (i + 1) * (n - i - 1):.0f}s", flush=True)
    toks.flush()
    np.save(OUT_BN_TOK / "patchw.npy", pw)
    pd.DataFrame(rows, columns=["animal_id", "visit", "view"]).to_csv(OUT_BN_TOK / "index.csv", index=False)
    print("done", path, toks.shape)


if __name__ == "__main__":
    main()
