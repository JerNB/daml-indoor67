# DAML AITP Fall 2026 Challenge: Gradescope Submission

**Team 14**: Jerry, Kevin, Cheney, Sylvia, Lydia
Kaggle team name: **Team 14**
Repository: https://github.com/JerNB/daml-indoor67 (branch `Jerry-Experiment`; code at commit `3a8bb44`, later commits change documentation only)

---

## 1. Final submission

| | File | What it is | Kaggle public | Kaggle private |
|---|---|---|---|---|
| **Final pick 1** | `team14_pick1_convnext_large_e03.csv` | ConvNeXt-Large, trained on all 5327 labeled images, 3-crop + flip test-time augmentation | | |
| Final pick 2 | `team14_pick2_convnext_large_base_e03.csv` | Equal-weight average of ConvNeXt-Large and ConvNeXt-Base, same training and test-time augmentation | | |

**Expected accuracy (our own validation, not a Kaggle score):** about 0.912 for pick 1 and 0.917 for pick 2.

These numbers come from 3 folds of a stratified 5-fold split: 3197 held-out images, with each model trained on the other 4 folds. The submitted models were retrained on all labeled data, so they have no held-out set of their own. Their accuracy is therefore estimated, not measured.

## 2. Final model

**Encoder.** `convnext_large.fb_in22k_ft_in1k` from timm, 196M parameters, pretrained on ImageNet-22k and then fine-tuned on ImageNet-1k.
- No Places, SUN or Indoor67 weights were used, and no external scene data.
- ImageNet-22k pretraining was **confirmed allowed by the TA** (2026-12-04).

**Fine-tuning.** All layers are unfrozen and the 1000-class head is replaced by a 67-class head.

| Setting | Value |
|---|---|
| Optimizer | AdamW, weight decay 0.05 |
| Learning rate | backbone 1e-4, new head 2e-3 |
| Schedule | 1 epoch linear warm-up, then cosine decay to 0; 10 epochs |
| Batch | 8 images × 2 gradient-accumulation steps = effective 16 (fits an 8 GB GPU) |
| Loss | cross-entropy with label smoothing 0.05 |
| Input | 288 × 288 |
| Train augmentation | RandomResizedCrop(scale 0.5–1.0), horizontal flip, ColorJitter(0.2, 0.2, 0.2) |
| Precision | mixed precision (fp16 autocast + GradScaler) |
| Seed | 42 |
| Weights used | last epoch (training on all data leaves no validation set for early stopping) |

**Test-time augmentation ("E03").**
1. Resize the short side to 329 px.
2. Take three 288 × 288 crops along the long side: left/top, centre and right/bottom.
3. Add the horizontal flip of each crop, giving 6 views per image.
4. Average the softmax probabilities of the 6 views.

On 3 folds this beat the usual centre crop + flip for all four architectures we tried; for ConvNeXt-Large it raised accuracy from 0.9080 to 0.9121.

**Pick 2** additionally averages the probabilities with `convnext_base.fb_in22k_ft_in1k`. Its training settings are the same except batch 16 with no accumulation.

## 3. How to run

```bash
pip install -r requirements.txt          # tested: torch 2.11.0+cu128, torchvision 0.26.0, timm 1.0.31, numpy 2.5.4, pandas 3.1.2, pillow 13.0.0, scipy 1.18.1
export DATA_ROOT=/path/to/data            # folder with train.csv, classes.csv, sample_submission.csv, images/
python src/split.py                       # (already committed as splits/folds.csv) stratified 5-fold split, seed 42

# 1) train ConvNeXt-Large on all labeled data (~27 min on an RTX 5070 Laptop, 8 GB)
python src/finetune.py --model convnext_large.fb_in22k_ft_in1k --img 288 --bs 8 --accum 2 \
  --epochs 10 --head_lr 2e-3 --smoothing 0.05 --fold -1 --tta --save_probs --workers 0 --name loc_l22k_full
#    -> $DATA_ROOT/checkpoints/loc_l22k_full.pt

# 2) predict the test set with 3-crop + flip TTA and write the submission
python analysis/predict_test_e03.py --members L          # pick 1 (single model)
python analysis/predict_test_e03.py --members L B        # pick 2 (needs loc_b22k_sm005_full.pt, see below)

# (pick 2 only) ConvNeXt-Base on all data
python src/finetune.py --model convnext_base.fb_in22k_ft_in1k --img 288 --bs 16 \
  --epochs 10 --head_lr 2e-3 --smoothing 0.05 --fold -1 --tta --save_probs --workers 0 --name loc_b22k_sm005_full
```

To validate a configuration instead of training on all data, use `--fold k` (k = 0..4). This trains on the other 4 folds, keeps the best-epoch weights and prints validation accuracy. On Windows, `--workers 0` is required.

**Final weights:** `loc_l22k_full.pt` (749 MB) and `loc_b22k_sm005_full.pt` (334 MB). They are too large for git: **[FILL IN upload location / link]**.

Re-running step 2 with the provided weights reproduces the submitted csv exactly (we checked: all 1340 predictions identical). Re-training is deterministic on our machine, since a repeated run gave identical per-image predictions. On a different GPU or library version, expect differences of up to about 1 point.

## 4. Experiments (what we compared and what we learned)

Fold-0 validation (1066 images) unless marked 3-fold:

| Change | Result | Takeaway |
|---|---|---|
| Baseline: frozen ResNet50 features + logistic regression | 0.771 | starting point |
| Frozen ConvNeXt-B (ImageNet-1k) features | 0.812 | better backbone +4 |
| Unfreeze and fine-tune the whole network (224 px) | 0.844 | +3.2 |
| Input 224 → 288 | 0.856 | +1.1 |
| ImageNet-1k → ImageNet-22k pretraining (ConvNeXt-B) | 0.902 | **+4.7, largest single gain** |
| ConvNeXt-B → ConvNeXt-L | 0.915 | +1.3 |
| Other architectures: ViT-B/16 (in21k), Swin-B (in22k) | 0.892 / 0.890 | ViT needed a 3× smaller backbone lr (1e-4 gave 0.852) |
| Ensembles, 3-fold: L+B / L+ViT+Swin+B | 0.914 / 0.913 | ensembling beats L alone (0.908, p = 0.035); which members are used makes no measurable difference |
| Test-time view, 3-fold: centre crop → 3 crops (E03) | L 0.908 → 0.912; all 4 models improve | cheap, no retraining |
| 384 px, head lr, label smoothing (ConvNeXt-B) | within ±0.6 | no gain |
| 3-fold ablations: EMA of weights, no weight decay on norms/biases | no gain | |
| 3-fold: layer-wise lr decay 0.8 on ViT | +1.16 (0.879 → 0.891) | helps ViT alone, but adds nothing to the ensemble |
| ConvNeXt V2-L (FCMAE, in22k), same settings, folds 0–1, E03 | 0.903 vs L 0.915 (paired p = 0.024) | newer architecture is worse here; kept ConvNeXt-L |

**Error analysis.** Most remaining errors are confusions between semantically adjacent classes: concert_hall/auditorium, deli/grocerystore, children_room/kindergarden, bookstore/library, office/computerroom. A few labels look ambiguous.

**Lesson on validation.** Choosing models on one fold inflated the 4-model ensemble from 0.913 (3-fold) to 0.921 (fold 0). Cross-fold, paired comparisons were necessary to tell real gains from selection noise.

Full write-ups (Chinese): `docs/REPORT_zh.md`, `docs/RETEST_REPORT_zh.md`; experiment table: `analysis/out/retest_experiments.csv`.

## 5. Contributions

| Member | Contribution |
|---|---|
| Jerry (lead) | Built the shared pipeline the whole team used: repository layout, stratified 5-fold split, ResNet50 linear-probe baseline, the fine-tuning script (mixed precision, gradient accumulation, warm-up + cosine schedule, flip TTA, probability saving), ensembling and submission scripts with format checks, and the team experiment log. Ran all local GPU experiments: ConvNeXt-L, ConvNeXt-B reproduction, ViT-B/16 (incl. learning-rate fix), Swin-B, 4-model and L+B ensembles. Designed and ran the 3-fold retest: paired sign tests, test-time view study (found the 3-crop E03 used in the final submission), EMA / weight-decay / layer-wise-lr ablations, error analysis, ConvNeXt V2-L comparison. Trained the final full-data models, produced and verified both Kaggle submissions, checked reproducibility, confirmed rule compliance with the TA, and wrote the reports and this document. |
| Kevin | head learning-rate experiments (ConvNeXt-B 22k) |
| Cheney | 384-px and label-smoothing experiments (ConvNeXt-B 22k) |
| Sylvia | partial fine-tuning, crop-scale and smoothing experiments (ConvNeXt-B 1k) |
| Lydia | |

## 6. Use of AI tools

We used Claude Code (Anthropic) and Codex (OpenAI) as programming assistants.
- **Claude Code** helped write and debug the training, ensembling and analysis scripts; ran the local training queues; computed the statistics; and drafted the reports.
- **Codex** reviewed our experiment plan and pointed out validation issues, which led to the 3-fold retest.

Team members chose the experiments and reviewed the code and results. All numbers in this document come from runs we executed and can reproduce with the commands above.
