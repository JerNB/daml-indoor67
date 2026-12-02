"""Final candidate: full-data ConvNeXt-L + ConvNeXt-B, E03 inference (3 crops along the long side,
each with its horizontal flip = 6 views per model), equal-weight probability average.

E03 was chosen on folds 0-2 (retest stage B/C): it helped all 4 single models and +0.28 on L+B.
Writes submissions/<time>_ens_LB_full_e03.csv and results/probs/<member>_e03_test.npz.
Run:  DATA_ROOT=data python analysis/predict_test_e03.py
"""
import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch, timm
from PIL import Image
from torchvision import transforms as T

sys.path.insert(0, "src")
from common import data_root

root = data_root()
classes = pd.read_csv(root / "classes.csv")["label"].tolist()
sample = pd.read_csv(root / "sample_submission.csv")
MEMBERS = [("loc_l22k_full", "convnext_large.fb_in22k_ft_in1k"), ("loc_b22k_sm005_full", "convnext_base.fb_in22k_ft_in1k")]
IMG = 288


def three_crops(im):
    base = T.Resize(int(IMG / 0.875))(im)                  # same resize as training-time eval (bilinear)
    w, h = base.size
    if w >= h:
        return [base.crop((x, (h - IMG) // 2, x + IMG, (h - IMG) // 2 + IMG)) for x in [0, (w - IMG) // 2, w - IMG]]
    return [base.crop(((w - IMG) // 2, y, (w - IMG) // 2 + IMG, y + IMG)) for y in [0, (h - IMG) // 2, h - IMG]]


@torch.no_grad()
def run(name, arch):
    model = timm.create_model(arch, pretrained=False, num_classes=len(classes))
    model.load_state_dict(torch.load(root / "checkpoints" / f"{name}.pt", map_location="cpu"))
    model = model.cuda().eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    tt = T.Compose([T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
    out = []
    for i in sample["id"]:
        x = torch.stack([tt(c) for c in three_crops(Image.open(root / "images" / "test" / f"{i}.jpg").convert("RGB"))]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            p = model(x).float().softmax(1) + model(torch.flip(x, dims=[3])).float().softmax(1)
        out.append((p.sum(0) / 6).cpu().numpy())
    probs = np.stack(out)
    np.savez_compressed(f"results/probs/{name}_e03_test.npz", ids=np.asarray(sample["id"].tolist(), dtype=str),
                        probs=probs.astype(np.float16), model=arch, fold=-1, img=IMG, tta=True)
    return probs


t0 = time.time()
P = [run(n, a) for n, a in MEMBERS]
pred = (sum(P) / len(P)).argmax(1)
sub = pd.DataFrame({"id": sample["id"], "label": [classes[k] for k in pred]})
assert len(sub) == len(sample) and sub["id"].is_unique and sub["label"].isin(classes).all()
out = f"submissions/{time.strftime('%Y%m%d-%H%M')}_ens_LB_full_e03.csv"
sub.to_csv(out, index=False)
print(f"wrote {out} in {time.time() - t0:.0f}s")
for f in ["20261201-1416_ens_convnext_LB_full_tta", "20261130-2338_ens4_full_tta", "20261130-2252_loc_l22k_full"]:
    o = pd.read_csv(f"submissions/{f}.csv")
    print(f"agreement with {f}: {(o.label.values == sub.label.values).mean():.4f}")
