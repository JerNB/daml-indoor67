"""Fine-tune an ImageNet-pretrained backbone end to end (all layers unfrozen).

Difference from the baseline: the baseline froze the network and only trained a
logistic regression on its features. Here the whole network keeps learning on
Indoor67, so the features themselves adapt to indoor scenes.

Examples:
  # model selection: train on folds 1-4, validate on fold 0
  python src/finetune.py --model convnext_base.fb_in1k --epochs 10 --name ft_convnext
  # final run: train on ALL labeled images, then write a Kaggle submission
  python src/finetune.py --model convnext_base.fb_in1k --epochs 10 --fold -1 --name ft_convnext_full
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import timm
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

from common import data_root, set_seed, who, SEED

# ---------------------------------------------------------------------------
# 1. Hyperparameters (the knobs you will experiment with)
# ---------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="convnext_base.fb_in1k")
ap.add_argument("--epochs", type=int, default=10, help="passes over the training set")
ap.add_argument("--bs", type=int, default=32, help="images per training step")
ap.add_argument("--lr", type=float, default=1e-4, help="learning rate of the pretrained backbone")
ap.add_argument("--head_lr", type=float, default=1e-3, help="learning rate of the new 67-class layer")
ap.add_argument("--wd", type=float, default=0.05, help="weight decay: regularization, plays the role 1/C did")
ap.add_argument("--smoothing", type=float, default=0.1, help="label smoothing")
ap.add_argument("--img", type=int, default=224, help="input image size")
ap.add_argument("--fold", type=int, default=0, help="validation fold; -1 = train on all data + write submission")
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--limit", type=int, default=0, help="debug only: use N random labeled images")
ap.add_argument("--name", default="finetune")
ap.add_argument("--tta", action="store_true", help="test-time augmentation: average original + flipped image")
ap.add_argument("--eval_ckpt", default="", help="skip training; load these weights and only evaluate / predict")
ap.add_argument("--accum", type=int, default=1,
                help="gradient accumulation: effective batch = bs * accum (big models on small GPUs)")
ap.add_argument("--set_img_size", action="store_true",
                help="pass --img to the model (needed for ViT/Swin at a non-native resolution; not for ConvNeXt)")
ap.add_argument("--save_probs", action="store_true",
                help="save val + test class probabilities to results/probs/ (input for src/ensemble.py)")
ap.add_argument("--no_wd_1d", action="store_true",
                help="no weight decay on 1-D params (biases, norm weights) and pos/cls tokens")
ap.add_argument("--llrd", type=float, default=1.0,
                help="layer-wise lr decay: each layer below the top gets lr *= llrd (1 = off; use on ViT)")
ap.add_argument("--ema", type=float, default=0.0,
                help="also keep an exponential moving average of the weights with this decay (0 = off)")
a = ap.parse_args()

set_seed()
dev = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = dev == "cuda"  # mixed precision: faster + less GPU memory, GPU only
root = data_root()

# ---------------------------------------------------------------------------
# 2. Data: labels -> integers, and the shared train/val split
# ---------------------------------------------------------------------------
classes = pd.read_csv(root / "classes.csv")["label"].tolist()
cls2idx = {c: i for i, c in enumerate(classes)}          # "bedroom" -> 7, etc.
df = pd.read_csv(root / "train.csv").merge(pd.read_csv("splits/folds.csv"), on="id")
df["y"] = df["label"].map(cls2idx)
if a.limit:
    df = df.sample(a.limit, random_state=SEED)
tr_df = df[df["fold"] != a.fold]
va_df = df[df["fold"] == a.fold]                          # empty when fold == -1

# ---------------------------------------------------------------------------
# 3. Model: pretrained backbone + a NEW classifier layer with 67 outputs
# ---------------------------------------------------------------------------
extra = {"img_size": a.img} if a.set_img_size else {}    # ViT/Swin: resize position embeddings to --img
model = timm.create_model(a.model, pretrained=True, num_classes=len(classes), **extra).to(dev)

# Preprocessing. Training uses random augmentation so the network sees a slightly
# different version of each image every epoch (fights overfitting on 5k images).
cfg = timm.data.resolve_data_config({}, model=model)
norm = T.Normalize(cfg["mean"], cfg["std"])               # same normalization as ImageNet training
train_tf = T.Compose([
    T.RandomResizedCrop(a.img, scale=(0.5, 1.0)),         # random zoom / crop
    T.RandomHorizontalFlip(),                             # a mirrored kitchen is still a kitchen
    T.ColorJitter(0.2, 0.2, 0.2),                         # small brightness/contrast/saturation changes
    T.ToTensor(), norm,
])
eval_tf = T.Compose([                                     # no randomness when evaluating
    T.Resize(int(a.img / 0.875)), T.CenterCrop(a.img),
    T.ToTensor(), norm,
])


class Imgs(Dataset):
    def __init__(self, paths, ys, tf):
        self.paths, self.ys, self.tf = list(paths), list(ys), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.ys[i]


def loader(frame, tf, shuffle):
    paths = [root / "images" / p for p in frame["file_path"]]
    g = torch.Generator().manual_seed(SEED)               # reproducible shuffling
    return DataLoader(Imgs(paths, frame["y"], tf), a.bs, shuffle=shuffle, drop_last=shuffle,
                      num_workers=a.workers, generator=g, pin_memory=use_amp)


train_loader = loader(tr_df, train_tf, shuffle=True)
val_loader = loader(va_df, eval_tf, shuffle=False) if len(va_df) else None

# ---------------------------------------------------------------------------
# 4. Optimizer: two learning rates. The backbone already knows how to see, so it
#    moves slowly; the new head starts from random numbers, so it moves faster.
# ---------------------------------------------------------------------------
head = list(model.get_classifier().parameters())
head_ids = {id(p) for p in head}
body = [p for p in model.parameters() if id(p) not in head_ids]
if not a.no_wd_1d and a.llrd == 1.0:                      # default: exactly the original two groups
    groups = [{"params": body, "lr": a.lr}, {"params": head, "lr": a.head_lr}]
else:
    # Finer groups keyed by (lr, weight decay). Layer ids come from timm's group_matcher
    # (ViT: patch_embed=0, block i = i+1, final norm = 12); the top backbone layer keeps lr = --lr.
    from timm.models._manipulate import group_parameters
    layer = group_parameters(model, model.group_matcher(coarse=False), reverse=True)
    top = max(layer[n] for n, p in model.named_parameters() if id(p) not in head_ids)
    skip_wd = set(getattr(model, "no_weight_decay", lambda: set())())
    by_key = {}
    for n, p in model.named_parameters():
        is_head = id(p) in head_ids
        lr = a.head_lr if is_head else a.lr * a.llrd ** (top - layer[n])
        wd = 0.0 if a.no_wd_1d and (p.ndim <= 1 or n in skip_wd) else a.wd
        by_key.setdefault((lr, wd, is_head), []).append(p)
    groups = [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd, _), ps in by_key.items()]
    n_grouped = sum(len(g["params"]) for g in groups)
    assert n_grouped == len(list(model.parameters())) == len({id(p) for g in groups for p in g["params"]})
    lrs = sorted({g["lr"] for g in groups})
    print(f"param groups: {len(groups)}, lr min {lrs[0]:.2e} max-backbone {a.lr:.2e} head {a.head_lr:.2e}, "
          f"no-wd params {sum(p.numel() for g in groups if g['weight_decay'] == 0 for p in g['params']):,}")
opt = torch.optim.AdamW(groups, weight_decay=a.wd)

# Learning-rate schedule: 1 epoch of warmup (ramp up from ~0), then cosine decay to 0.
per_ep = len(train_loader) // a.accum                     # optimizer steps per epoch
steps, warm = a.epochs * per_ep, per_ep
def lr_factor(s):
    if s < warm:
        return (s + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

loss_fn = nn.CrossEntropyLoss(label_smoothing=a.smoothing)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)


ema = None
if a.ema:                                                 # a slow-moving copy of the weights
    import copy
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
n_updates, n_skipped = 0, 0


@torch.no_grad()
def ema_update():
    d = min(a.ema, (1 + n_updates) / (10 + n_updates))    # warm-up: early on, follow the model closely
    for e, p in zip(ema.state_dict().values(), model.state_dict().values()):
        if e.dtype.is_floating_point:
            e.mul_(d).add_(p.detach(), alpha=1 - d)
        else:
            e.copy_(p)


@torch.no_grad()
def predict(dl, net=None):
    net = net or model
    net.eval()                                            # evaluation mode (no dropout etc.)
    out = []
    for x, _ in dl:
        x = x.to(dev)
        with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_amp):
            prob = net(x).float().softmax(1)              # 67 class probabilities per image
            if a.tta:                                     # also look at the mirrored image
                prob = (prob + net(torch.flip(x, dims=[3])).float().softmax(1)) / 2
        out.append(prob.cpu())
    return torch.cat(out).numpy()                         # (n_images, 67); argmax(1) = predicted class


def test_loader():
    sample = pd.read_csv(root / "sample_submission.csv")
    test = pd.DataFrame({"file_path": [f"test/{i}.jpg" for i in sample["id"]], "y": -1})
    return sample, loader(test, eval_tf, shuffle=False)


def save_probs(split, ids, probs, tag=""):
    Path("results/probs").mkdir(parents=True, exist_ok=True)
    fn = f"results/probs/{a.name}{tag}_{split}.npz"
    np.savez_compressed(fn, ids=np.asarray(ids).astype(str), probs=probs.astype(np.float16),
                        model=a.model, fold=a.fold, img=a.img, tta=a.tta)
    print("probs ->", fn)


# ---------------------------------------------------------------------------
# 5. Training loop: for each epoch, go over every training batch once
# ---------------------------------------------------------------------------
ckpt_dir = root / "checkpoints"
ckpt_dir.mkdir(exist_ok=True)
ckpt = ckpt_dir / f"{a.name}.pt"
best_acc, best_ep, history = -1.0, 0, []
ema_ckpt = ckpt_dir / f"{a.name}_ema.pt"
best_ema, best_ema_ep, ema_history = -1.0, 0, []

if a.eval_ckpt:                                           # reuse trained weights, no training
    model.load_state_dict(torch.load(a.eval_ckpt, map_location=dev))
    ckpt = Path(a.eval_ckpt)
    if val_loader is not None:
        best_acc = float((predict(val_loader).argmax(1) == va_df["y"].values).mean())
        print(f"eval {ckpt.name}  tta={a.tta}  val_acc {best_acc:.4f}")

for ep in range(1, 0 if a.eval_ckpt else a.epochs + 1):
    model.train()                                         # training mode
    t0, total, n = time.time(), 0.0, 0
    opt.zero_grad(set_to_none=True)
    for i, (x, y) in enumerate(train_loader):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_amp):
            loss = loss_fn(model(x), y)                   # forward pass: how wrong are we?
        scaler.scale(loss / a.accum).backward()           # backward pass: gradients ADD UP across batches
        if (i + 1) % a.accum == 0:                        # every `accum` batches: one real update
            scale_before = scaler.get_scale()
            scaler.step(opt)                              # nudge every parameter downhill
            scaler.update()
            if use_amp and scaler.get_scale() < scale_before:
                n_skipped += 1                            # fp16 overflow: AMP skipped this update
            else:
                n_updates += 1
                if ema is not None:
                    ema_update()
            sched.step()
            opt.zero_grad(set_to_none=True)
        total += loss.item() * len(y)
        n += len(y)

    msg = f"epoch {ep}/{a.epochs}  train_loss {total / n:.3f}"
    if val_loader is not None:
        acc = float((predict(val_loader).argmax(1) == va_df["y"].values).mean())
        history.append(round(acc, 4))
        msg += f"  val_acc {acc:.4f}"
        if acc > best_acc:                                # keep the best epoch's weights
            best_acc, best_ep = acc, ep
            torch.save(model.state_dict(), ckpt)
        if ema is not None:
            e_acc = float((predict(val_loader, ema).argmax(1) == va_df["y"].values).mean())
            ema_history.append(round(e_acc, 4))
            msg += f"  ema_acc {e_acc:.4f}"
            if e_acc > best_ema:
                best_ema, best_ema_ep = e_acc, ep
                torch.save(ema.state_dict(), ema_ckpt)
    print(msg + f"  ({time.time() - t0:.0f}s)", flush=True)

# ---------------------------------------------------------------------------
# 6. Outputs
# ---------------------------------------------------------------------------
stamp = time.strftime("%Y%m%d-%H%M%S")
rec = dict(name=a.name, user=who(), model=a.model, fold=a.fold, seed=SEED, val_acc=None,
           best_epoch=None, epochs=a.epochs, lr=a.lr, head_lr=a.head_lr, wd=a.wd,
           smoothing=a.smoothing, bs=a.bs, accum=a.accum, img=a.img, limit=a.limit, tta=a.tta,
           eval_ckpt=a.eval_ckpt, history=history, time=stamp,
           no_wd_1d=a.no_wd_1d, llrd=a.llrd, ema=a.ema, n_updates=n_updates, n_skipped_amp=n_skipped)
print(f"optimizer updates {n_updates}, skipped by AMP overflow {n_skipped}")

if val_loader is not None:
    print(f"best val_acc {best_acc:.4f} at epoch {best_ep}; weights -> {ckpt}")
    rec.update(val_acc=best_acc, best_epoch=best_ep)
    if ema is not None:
        print(f"best ema_acc {best_ema:.4f} at epoch {best_ema_ep}; weights -> {ema_ckpt}")
        rec.update(ema_val_acc=best_ema, ema_best_epoch=best_ema_ep, ema_history=ema_history, ema_weights=str(ema_ckpt))
    if a.save_probs:
        if not a.eval_ckpt:                               # model holds the LAST epoch; reload the best one
            model.load_state_dict(torch.load(ckpt, map_location=dev))
        save_probs("val", va_df["id"].values, predict(val_loader))
        sample, tl = test_loader()
        save_probs("test", sample["id"].values, predict(tl))
        if ema is not None:                               # best EMA weights, saved as <name>_ema
            ema.load_state_dict(torch.load(ema_ckpt, map_location=dev))
            save_probs("val", va_df["id"].values, predict(val_loader, ema), "_ema")
            save_probs("test", sample["id"].values, predict(tl, ema), "_ema")
else:
    # fold == -1: trained on everything; save final weights and predict the test set
    if not a.eval_ckpt:
        torch.save(model.state_dict(), ckpt)
    sample, tl = test_loader()
    probs = predict(tl)
    if a.save_probs:
        save_probs("test", sample["id"].values, probs)
    pred = probs.argmax(1)
    sub = pd.DataFrame({"id": sample["id"], "label": [classes[i] for i in pred]})
    assert len(sub) == len(sample) and sub["id"].is_unique
    Path("submissions").mkdir(exist_ok=True)
    out = f"submissions/{time.strftime('%Y%m%d-%H%M')}_{a.name}.csv"
    sub.to_csv(out, index=False)
    print("weights ->", ckpt, "\nwrote", out)
    rec.update(submission=out, weights=str(ckpt))       # full-data run: no val_acc, record what was produced

Path("results/runs").mkdir(parents=True, exist_ok=True)
fn = f"results/runs/{stamp}_{who()}_{a.name}.json"
json.dump(rec, open(fn, "w"), indent=1)
print("saved", fn)
