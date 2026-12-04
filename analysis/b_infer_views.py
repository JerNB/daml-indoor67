"""Stage B: change ONLY the inference-time view of existing fold-0 checkpoints.

Every variant below is averaged with its horizontal flip (same as the current --tta),
so the only difference from the baseline is how the image is turned into a square input.

  base   Resize(img/0.875, bilinear) -> CenterCrop(img)        (what finetune.py does now)
  E01    same, but bicubic interpolation (what timm's config says for all 4 models)
  E02    crop_pct 1.0: Resize(img) -> CenterCrop(img)           (bilinear, wider field of view)
  E03    3 crops along the long side (left/centre/right) of the base resize, averaged
         -> covers the whole width of a landscape photo; 6 forward passes per image
  E04    whole image squashed to img x img (aspect distorted, nothing cropped)
  E04c   base + E04 averaged (4 forward passes)

Writes analysis/out/b_probs/<member>__<variant>.npz and prints per-model timing.
Run:  DATA_ROOT=data python analysis/b_infer_views.py
"""
import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch, timm
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode as IM

sys.path.insert(0, "src")
from common import data_root

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=0, help="0 = original loc_* checkpoints; k = queue4's c_*_fk checkpoints")
ap.add_argument("--variants", nargs="+", default=None, help="subset of variants to run (default: all)")
ap.add_argument("--custom", nargs=3, metavar=("NAME", "ARCH", "IMG"),
                help="run one other checkpoint instead of the 4 baseline members")
args = ap.parse_args()
F0 = ["loc_l22k", "loc_vitb21k_lr3e5", "loc_swinb22k", "loc_b22k_sm005"]
FK = [f"c_l22k_f{args.fold}", f"c_vit_f{args.fold}", f"c_swin_f{args.fold}", f"c_b22k_f{args.fold}"]
NAMES = F0 if args.fold == 0 else FK
MEMBERS = [  # name, timm model, img, extra create kwargs  (same as the training runs)
    (NAMES[0], "convnext_large.fb_in22k_ft_in1k", 288, {}),
    (NAMES[1], "vit_base_patch16_224.augreg2_in21k_ft_in1k", 288, {"img_size": 288}),
    (NAMES[2], "swin_base_patch4_window7_224.ms_in22k_ft_in1k", 224, {}),
    (NAMES[3], "convnext_base.fb_in22k_ft_in1k", 288, {}),
]
if args.custom:
    MEMBERS = [(args.custom[0], args.custom[1], int(args.custom[2]), {})]
root = data_root()
OUT = Path("analysis/out/b_probs"); OUT.mkdir(parents=True, exist_ok=True)
classes = pd.read_csv(root / "classes.csv")["label"].tolist()
df = pd.read_csv(root / "train.csv").merge(pd.read_csv("splits/folds.csv"), on="id")
va = df[df.fold == args.fold].reset_index(drop=True)  # same order as finetune.py's val loader
dev = "cuda"


def views(im, img):
    """Return {variant: list of PIL views} for one image."""
    s = int(img / 0.875)
    base = T.Resize(s)(im)                                 # bilinear (torchvision default)
    w, h = base.size
    c = lambda x: T.CenterCrop(img)(x)
    if w >= h:   # three crops along the long side
        xs = [0, (w - img) // 2, w - img]; three = [base.crop((x, (h - img) // 2, x + img, (h - img) // 2 + img)) for x in xs]
    else:
        ys = [0, (h - img) // 2, h - img]; three = [base.crop(((w - img) // 2, y, (w - img) // 2 + img, y + img)) for y in ys]
    squash = im.resize((img, img), Image.BILINEAR)
    return {
        "base": [c(base)],
        "E01": [c(T.Resize(s, interpolation=IM.BICUBIC)(im))],
        "E02": [c(T.Resize(img)(im))],
        "E03": three,
        "E04": [squash],
        "E04c": [c(base), squash],
    }


@torch.no_grad()
def run(name, arch, img, kw):
    model = timm.create_model(arch, pretrained=False, num_classes=len(classes), **kw)
    model.load_state_dict(torch.load(root / "checkpoints" / f"{name}.pt", map_location="cpu"))
    model = model.to(dev).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    tt = T.Compose([T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
    probs, secs = {}, {}
    for i, fp in enumerate(va.file_path):
        im = Image.open(root / "images" / fp).convert("RGB")
        for v, ims in views(im, img).items():
            if args.variants and v not in args.variants:
                continue
            x = torch.stack([tt(a) for a in ims]).to(dev)
            t0 = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                p = model(x).float().softmax(1) + model(torch.flip(x, dims=[3])).float().softmax(1)
            p = (p.sum(0) / (2 * len(ims))).cpu().numpy()
            torch.cuda.synchronize(); secs[v] = secs.get(v, 0) + time.time() - t0
            probs.setdefault(v, []).append(p)
    for v, ps in probs.items():
        np.savez_compressed(OUT / f"{name}__{v}.npz", ids=np.asarray(va.id.tolist(), dtype=str),
                            probs=np.stack(ps).astype(np.float32))
    print(name, {v: f"{s:.0f}s" for v, s in secs.items()}, flush=True)


for m in MEMBERS:
    run(*m)
print("done")
