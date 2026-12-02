# MIT Indoor67 场景分类：实验报告与微调讲解

> 作者：Jerry 与团队（Kevin、Cheney、Sylvia、Lydia）· 代码与部分实验在 AI 编程助手 Claude Code 协助下完成（按比赛要求声明）
> 最后更新：2026-11-30（2026-12-01 勘误见下）

> **勘误（2026-12-01 复测，详见 [RETEST_REPORT_zh.md](RETEST_REPORT_zh.md)）**
> - 本文的 fold-0 数字含有选择偏差。在 fold 0–2 上：4 模型融合 0.9134，ConvNeXt L+B 0.9143，两者无差别。
> - "换 GPU 差 0.75 = GPU 非确定性"不成立：本机同配置重跑，逐张预测完全相同；差异来自跨环境。
> - "oracle / 天花板"只是"至少一个成员 top-1 正确"的比例，不是融合的上限。
> - "单模型调参到顶"不成立：ViT 加 LLRD 在三折上 +1.16。
> - 全量模型的成绩都没有实测；与 FOSNet 的比较和"可达上限 0.92–0.93"的说法撤回。
> - 新的推荐提交：全量 L+B + 三裁剪推理（E03）。

---

## 0. 一句话结论

**最终方案是 4 个不同架构模型的等权概率平均（ConvNeXt-Large + ViT-Base + Swin-Base + ConvNeXt-Base，全部 21k/22k 预训练、全量数据训练、翻转 TTA），fold 0 估计 0.9212；最好的单模型是 ConvNeXt-Large，0.9146。** 从基线 0.771 到 0.921，提升主要来自四件事，按贡献从大到小：

1. **预训练数据更接近任务**：ImageNet-1k → ImageNet-22k，+4.7 个点
2. **解冻整个网络微调**（而不是只训练最后一层）：+3.2 个点
3. **模型更大**：ConvNeXt-Base → Large，+1.3 个点
4. **跨架构融合**：Large 单模型 0.9137 → 4 模型融合 0.9212，+0.75 个点

分辨率 224→288 带来 +1.1，翻转 TTA 带来 0 到 +0.9（模型越强越小）。调学习率、label smoothing、384 分辨率等都在噪声范围内。

---

## 1. 任务与规则（为什么这样设计实验）

| 项目 | 内容 | 对实验的影响 |
|---|---|---|
| 数据 | 5327 张有标签训练图，1340 张测试图，67 个室内场景类 | 数据少 → 必须用预训练模型 + 数据增强 |
| 指标 | 准确率 | 直接用 `argmax` 比较即可 |
| 允许 | ImageNet 预训练的编码器 | 我们用 timm 里 ImageNet 预训练的权重 |
| 禁止 | Places / SUN / Indoor67 训练过的模型；外部带标签场景数据 | 不能用 Places365 模型（它恰好最擅长场景） |
| 排行榜 | 公开榜 30%（约 400 张），私有榜 70% | **用本地验证选模型，不要盯公开榜** |

> ⚠️ **待确认**：ImageNet-22k（= ImageNet 完整版）预训练是否算 "ImageNet-pretrained"。我们认为大概率合规，但需要助教或讨论区一句话确认，最终提交前必须落实。

### 1.1 验证集：为什么所有人必须用同一个划分

`src/split.py` 用**分层 5 折**（`StratifiedKFold`，seed 42）把训练集切成 5 份，每份 1065 或 1066 张，每类比例相同。我们固定用 **fold 0 当验证集**，其余 4 折训练。

```python
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for k, (_, va) in enumerate(skf.split(df, df["label"])):
    df.loc[va, "fold"] = k
```

**为什么重要**：如果每个人自己随机切，分数里混着"切得好不好"的运气，彼此就没法比。共享 `splits/folds.csv` 之后，任何两个实验的差别只来自你改的那个变量。

### 1.2 噪声有多大（判断"真提升"的标尺）

- 验证集 1066 张，一张图 ≈ 0.094 个点。
- 准确率 0.90 附近的统计标准差 ≈ √(0.9×0.1/1066) ≈ **0.9 个点**，95% 区间约 ±1.8。
- 我们还**实测**了"同一份代码、同一配置、换一块 GPU"的差异：Cheney 在 Colab 上 0.9071，本地复现 0.8996，**差 0.75 个点**。~~这就是 GPU 非确定性带来的纯噪声。~~ **【勘误】** 本机同配置重跑，逐张结果完全相同，所以这 0.75 来自跨环境差异（Colab 和本地），不是同一环境下的重跑噪声。

**所以本报告的判断规则**：比较**第 6–10 个 epoch 的平均值**（而不是只看最好那一个 epoch，那是"挑最幸运的一次"），差距小于约 1 个点就视为"没有区别"。

---

## 2. 实验历程与结果

### 2.1 总表（fold 0 验证准确率）

| # | 实验 | 改了什么 | 模型 | val_acc | 结论 |
|---|---|---|---|---|---|
| 1 | baseline | 冻结特征 + 逻辑回归 C=1 | ResNet50 1k | 0.7711 | 起点 |
| 2 | C=0.01 | 正则更强 | ResNet50 1k | 0.7805 | +0.9，小幅 |
| 3 | 换 backbone | ResNet → ConvNeXt | ConvNeXt-B 1k | 0.8124 | +3.2 |
| 4 | ft_convnext | **解冻全网微调**，224 | ConvNeXt-B 1k | 0.8443 | +3.2 |
| 5 | ft_convnext_288 | 分辨率 224→288 | ConvNeXt-B 1k | 0.8555 | 平台均值 +1.3 |
| 6 | ev_288_tta | + 翻转 TTA | ConvNeXt-B 1k | 0.8649 | +0.9 |
| 7 | ft_convnext22k_288 | **预训练 1k → 22k** | ConvNeXt-B 22k | 0.9015 | 平台均值 **+4.7** |
| 8 | ev_22k_288_tta | + TTA | ConvNeXt-B 22k | 0.9081 | +0.7 |
| 9 | Kevin head_lr 2e-3 / 5e-4 | 分类头学习率 | ConvNeXt-B 22k | 0.9052 / 0.8987 | 噪声内 |
| 10 | Cheney 384 | 分辨率 288→384 | ConvNeXt-B 22k | 0.8996 | 无提升且慢 50% |
| 11 | Cheney smoothing 0.05 | label smoothing 0.1→0.05 | ConvNeXt-B 22k | 0.9071 | 噪声内 |
| 12 | Sylvia 系列 | 只训最后一层 / 裁剪 75% / smoothing | ConvNeXt-B 1k | 0.830–0.868 | 只训最后阶段 -1.4 |
| 13 | loc_b22k_sm005（本地） | 复现 #11 | ConvNeXt-B 22k | 0.8996（TTA 0.9043） | 与 #11 差 0.75 = 噪声 |
| 14 | **loc_l22k（本地）** | **Base → Large** | **ConvNeXt-L 22k** | **0.9146**（TTA 0.9137） | 平台均值 **+1.3** |
| 15 | loc_vitb21k | 换架构：ViT，lr 1e-4 | ViT-B/16 in21k @288 | 0.8518（TTA 0.8424） | 学习率太大，特征被破坏 |
| 16 | loc_vitb21k_lr3e5 | 只改 backbone lr 1e-4 → 3e-5 | ViT-B/16 in21k @288 | 0.8912（TTA 0.8921） | **+3.9**，同一模型只改学习率 |
| 17 | loc_swinb22k | 换架构：Swin | Swin-B 22k @224 | 0.8809（TTA 0.8902） | 比 ConvNeXt-B 低约 1 点 |
| 18 | 融合：L + B（ConvNeXt 两个） | 等权平均 | — | 0.9146 | 与 L 单独一样，**无提升** |
| 19 | **融合：L + ViT + Swin + B（全 TTA）** | **等权平均** | — | **0.9212** | **+0.75 vs L 单独** |
| 20 | 全量版（fold -1） | 以上 4 个用全部数据重训 | — | 无验证 | 与各自 fold-0 版在测试集上一致率 92–95% |

### 2.2 每一步"为什么有效"

**(a) 冻结 → 解冻（+3.2）**
冻结时，网络只是一个"固定的描述器"，把每张图变成一串数字（ResNet50 是 2048 维，ConvNeXt-B 是 1024 维），我们只在上面训练一个线性分类器。这些特征是为 ImageNet 的 1000 个物体类学的，不是为"厨房 vs 餐厅"学的。
解冻后，所有层都跟着 Indoor67 的标签一起调整，特征本身变得"更懂室内场景"。

**(b) 1k → 22k 预训练（+4.7，最大的一步）**
ImageNet-1k 的类别以动物、单个物体为主；ImageNet-22k 有约 1400 万张图、2 万多类，包含大量家具、器物、材质、建筑元素。**识别场景本质上是识别"房间里有什么"**，22k 模型在开始微调之前就已经认识这些东西了（第 1 个 epoch 就到了 0.825，比 1k 模型训练 10 个 epoch 还接近）。
**教训：预训练数据和目标任务的相似度，比调任何超参数都重要。**

**(c) Base → Large（+1.3）**
参数量 87.6M → 196.3M（用 timm 实际统计）。更大的模型能记住更细的区别（比如 deli vs bakery）。从第 2 个 epoch 起 Large 每个 epoch 都比 Base 高，说明不是偶然。代价：每 epoch 时间 ×1.5，显存不够需要梯度累积（见 3.6）。

**(d) 分辨率 224 → 288（+1.1），288 → 384（无效）**
ConvNeXt 把图缩小 32 倍：224 → 7×7 特征图，288 → 9×9。场景图里很多线索（货架上的商品、墙上的东西）很小，分辨率高一点能看清。
但数据集里图片短边中位数只有约 320 像素（分位数 5/25/50/75/95% 为 225/256/319/375/384），**384 对一半的图是在"放大"已有像素，没有新信息**，所以 Cheney 的 384 实验无提升、反而慢 50%。

**(e) TTA：模型越强，帮助越小**
1k 模型 +0.94，22k Base +0.66 / +0.47，22k Large −0.09，Cheney 一次 −0.28。翻转 TTA 相当于"让模型再看一次镜像图取平均"，能纠正"没把握"的预测。强模型本来就很有把握，可纠正的空间小。它几乎不花成本，对最终提交影响在噪声内。

**(f) 学习率、label smoothing：在 ConvNeXt 上都在噪声内**
这说明在 22k ConvNeXt 上，默认配置已经在一个"平坦的最优区"里。~~单模型调参到顶了~~ **【勘误】** 这只说明我们调过的 head_lr 和 smoothing 在 ConvNeXt 上没有收益；复测中 ViT 加分层学习率衰减（LLRD）在三折上 +1.16，所以单模型仍有调参空间。

**(g) 但同样的学习率放到 ViT 上就不行（+3.9 的教训）**
ViT 用 ConvNeXt 的 backbone 学习率 1e-4 只有 0.852；降到 3e-5 后 0.891，**只改一个数字涨了将近 4 个点**。原因：卷积网络自带"相邻像素相关"的结构假设，预训练特征比较"结实"；ViT 没有这种假设，所有空间关系都靠注意力权重学出来，更脆弱，步子大了容易把预训练学到的东西冲掉。
**教训：超参数不能跨架构照搬。** 换一种模型时，学习率是第一个要重新试的参数。（ConvNeXt 上我们调了 head_lr 和 smoothing 没收获，说明"调哪个参数"同样要因模型而异。）

---

## 3. 微调是怎么做的：逐段讲解 `src/finetune.py`

整个脚本按 6 段组织。下面每段先给代码，再讲"它在做什么、为什么这样做"。

### 3.1 超参数（第 1 段）

```python
ap.add_argument("--model", default="convnext_base.fb_in1k")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--bs", type=int, default=32)          # batch size
ap.add_argument("--lr", type=float, default=1e-4)      # backbone 学习率
ap.add_argument("--head_lr", type=float, default=1e-3) # 新分类头学习率
ap.add_argument("--wd", type=float, default=0.05)      # weight decay
ap.add_argument("--smoothing", type=float, default=0.1)
ap.add_argument("--img", type=int, default=224)
ap.add_argument("--fold", type=int, default=0)         # -1 = 用全部数据训练并写提交
ap.add_argument("--accum", type=int, default=1)        # 梯度累积
ap.add_argument("--tta", action="store_true")
ap.add_argument("--eval_ckpt", default="")             # 只评估已有权重，不训练
ap.add_argument("--save_probs", action="store_true")   # 保存概率给融合用
```

所有"旋钮"都是命令行参数，所以**每次实验只改一个参数**，对比才干净。每次运行会把所有参数写进 `results/runs/*.json`，事后可追溯。

### 3.2 数据：标签变成数字 + 共享划分（第 2 段）

```python
classes = pd.read_csv(root / "classes.csv")["label"].tolist()
cls2idx = {c: i for i, c in enumerate(classes)}          # "bedroom" -> 7
df = pd.read_csv(root / "train.csv").merge(pd.read_csv("splits/folds.csv"), on="id")
df["y"] = df["label"].map(cls2idx)
tr_df = df[df["fold"] != a.fold]                          # 训练：其他 4 折
va_df = df[df["fold"] == a.fold]                          # 验证：fold 0
```

神经网络输出的是 67 个数字，所以要把文字标签映射成 0–66 的整数。`--fold -1` 时没有任何一行的 fold 等于 -1，验证集为空，于是"全部数据都拿来训练"。

### 3.3 模型：预训练骨干 + 新的 67 类输出层（第 3 段）

```python
model = timm.create_model(a.model, pretrained=True, num_classes=len(classes))
```

这一行做了两件事：
- `pretrained=True`：下载 ImageNet 上训练好的权重（"已经会看图"的部分）。
- `num_classes=67`：把原来 1000 类（或 2 万类）的最后一层**扔掉，换成一个随机初始化的 67 类线性层**。对 ConvNeXt-Base 它是 `Linear(1024, 67)`，68,675 个参数。

**"解冻"体现在哪？** 体现在：后面优化器拿到了**所有**参数（3.5），训练循环没有 `torch.no_grad()`，并且调用了 `model.train()`。冻结的基线则相反：特征提取在 `no_grad` 下进行，只训练逻辑回归。

### 3.4 预处理与数据增强

```python
cfg = timm.data.resolve_data_config({}, model=model)
norm = T.Normalize(cfg["mean"], cfg["std"])               # 和预训练时同样的归一化
train_tf = T.Compose([
    T.RandomResizedCrop(a.img, scale=(0.5, 1.0)),         # 随机裁剪 50%–100% 面积再缩放
    T.RandomHorizontalFlip(),                             # 左右镜像
    T.ColorJitter(0.2, 0.2, 0.2),                         # 亮度/对比度/饱和度 ±20%
    T.ToTensor(), norm,
])
eval_tf = T.Compose([T.Resize(int(a.img / 0.875)), T.CenterCrop(a.img), T.ToTensor(), norm])
```

- **为什么要增强**：只有约 4260 张训练图，网络很容易"背答案"。每个 epoch 给它看同一张图的**不同版本**（不同裁剪、镜像、色调），它只能去学"真正决定场景的东西"。镜像的厨房还是厨房，所以翻转是安全的。
- **为什么归一化要用 `cfg` 里的值**：预训练时输入是按某个均值/方差归一化的，微调时必须一致，否则网络看到的"颜色分布"和它学过的不一样。不同模型不同（ConvNeXt 用 ImageNet 均值，ViT augreg 用 0.5），所以从模型配置里读，而不是写死。
- **评估时没有随机性**：先缩放到 `img/0.875`（288 → 329），再中心裁剪 288。保证每次评估结果一样。

### 3.5 优化器：两个学习率 + weight decay（第 4 段）

```python
head = list(model.get_classifier().parameters())
head_ids = {id(p) for p in head}
body = [p for p in model.parameters() if id(p) not in head_ids]
opt = torch.optim.AdamW([{"params": body, "lr": a.lr},          # 1e-4：慢慢调
                         {"params": head, "lr": a.head_lr}],    # 1e-3 或 2e-3：快速学
                        weight_decay=a.wd)
```

- **为什么两个学习率**：骨干已经是"好的"，大步走会把学到的东西冲掉（灾难性遗忘）；分类头是随机初始化的，小步走太慢。所以 backbone 1e-4，head 是它的 10–20 倍。
- **AdamW**：Adam 优化器 + "解耦的" weight decay。weight decay 每一步把权重往 0 拉一点点，防止过拟合——它扮演的角色和逻辑回归里 `1/C` 一样。

### 3.6 学习率曲线：warmup + cosine

```python
per_ep = len(train_loader) // a.accum
steps, warm = a.epochs * per_ep, per_ep
def lr_factor(s):
    if s < warm:
        return (s + 1) / warm                                        # 第 1 个 epoch：从 ~0 线性升到 1
    return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))  # 之后余弦降到 0
```

- **warmup**：一开始分类头是随机的，算出的梯度很"乱"。如果马上用全学习率，这些乱梯度会传回骨干、破坏预训练特征。先用很小的学习率走一个 epoch，等分类头稳定了再加速。
- **cosine 衰减**：前期大步探索，后期小步精修。这也解释了为什么 val_acc 在第 5 个 epoch 后就进入平台——学习率已经很小，参数基本不再大动。

### 3.7 损失函数：label smoothing + 混合精度

```python
loss_fn = nn.CrossEntropyLoss(label_smoothing=a.smoothing)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
```

- **Label smoothing 0.1**：正确答案的目标不是 100%，而是 90% + 其余 10% 均分给 67 类。作用是让模型"别太自信"，对易混类（auditorium vs concert_hall）更友好。副作用：训练 loss 的最低值不是 0，而是约 0.73（smoothing 0.05 时约 0.4），所以日志里 train_loss 停在 0.75 附近是**正常的**。
- **混合精度（AMP）**：前向计算用 16 位浮点，速度快约 2 倍、显存省一半；`GradScaler` 把 loss 先放大再反传，防止 16 位下的小梯度变成 0。

### 3.8 训练循环（第 5 段）：每一步发生了什么

```python
for ep in range(1, a.epochs + 1):
    model.train()
    opt.zero_grad(set_to_none=True)
    for i, (x, y) in enumerate(train_loader):
        with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_amp):
            loss = loss_fn(model(x), y)                   # ① 前向：预测有多错？
        scaler.scale(loss / a.accum).backward()           # ② 反向：每个参数该往哪动？梯度累加
        if (i + 1) % a.accum == 0:
            scaler.step(opt)                              # ③ 更新：所有参数沿梯度走一小步
            scaler.update()
            sched.step()                                  # ④ 学习率按曲线前进一格
            opt.zero_grad(set_to_none=True)               # ⑤ 清空梯度，准备下一批
    acc = (predict(val_loader).argmax(1) == va_df["y"].values).mean()
    if acc > best_acc:                                    # ⑥ 只保存验证最好的那个 epoch
        torch.save(model.state_dict(), ckpt)
```

一个 batch（16 张图）的旅程：图片进网络 → 得到 67 个分数 → 和正确答案比较算出 loss → 反向传播算出**每一个参数**（Large 有 1.96 亿个）对 loss 的影响 → AdamW 让每个参数往"loss 变小"的方向挪一点。重复约 266 次就是一个 epoch。

**梯度累积（`--accum`）**：Large 在 8GB 显存上放不下 16 张 288 图。于是每次只放 8 张，算完梯度先**不更新**，再算 8 张，梯度**相加**（这就是为什么 loss 要除以 `accum`），两次之后才走一步。数学上等价于 batch 16，所以和 Base 的比较是公平的。

**为什么保存"最好的 epoch"**：验证准确率会有 ±0.5 的波动，保存最好那次是常见做法。但注意这带来轻微的乐观偏差（我们是在验证集上挑的），这就是为什么比较时用平台均值。

### 3.9 预测与 TTA

```python
@torch.no_grad()
def predict(dl):
    model.eval()
    for x, _ in dl:
        prob = model(x).float().softmax(1)                               # 67 类概率
        if a.tta:
            prob = (prob + model(torch.flip(x, dims=[3])).float().softmax(1)) / 2  # 镜像图再看一次
        out.append(prob.cpu())
    return torch.cat(out).numpy()                                        # (图片数, 67)
```

- `model.eval()`：切换到评估模式，关闭训练时才有的行为（dropout、stochastic depth 等，若模型启用了的话），保证结果确定。
- `torch.no_grad()`：预测不需要梯度，省显存、提速。
- `softmax`：把 67 个任意分数变成加起来为 1 的概率。
- `torch.flip(x, dims=[3])`：张量形状是 (批, 通道, 高, 宽)，第 3 维是"宽"，翻转它就是左右镜像。

### 3.10 输出（第 6 段）

- `--fold 0`：打印最好的 val_acc，写 `results/runs/*.json`。
- `--fold -1`：用全部 5327 张训练，预测测试集，写 `submissions/*.csv`（带格式检查：行数一致、id 唯一）。没有验证集，所以 val_acc 为空；它的质量用相同配置的 fold 0 结果来估计。
- `--save_probs`：重新加载**最好 epoch** 的权重，把验证集和测试集的概率存成 `results/probs/{name}_{val,test}.npz`，id 一起存，供融合时对齐检查。

---

## 4. 融合（ensemble）：`src/ensemble.py`

### 4.1 思路

把几个模型对同一张图的 67 类概率**取平均**，再取最大的那类。

```python
ens_val = sum(wi * P[m] for wi, m in zip(w, a.members))   # 加权平均（默认等权）
ens_acc = (ens_val.argmax(1) == y).mean()
```

### 4.2 什么时候有用：看"错误是否互补"

```python
both, either = (~right[m1] & ~right[m2]).sum(), (~right[m1] | ~right[m2]).sum()
print(f"{both} / {either} = {both / either:.2f}")       # 越低越互补
oracle = np.any(np.stack(list(right.values())), axis=0).mean()   # 至少一个对的比例 = 天花板
```

**直觉**：如果两个模型总在同一批图上犯错，平均之后还是错；只有一个模型"有把握地对"而另一个"没把握地错"时，平均才能救回来。

**实测**（ConvNeXt-Large + ConvNeXt-Base）：
- 两者都错 / 任一错 = **0.53**：一半的错误是共同的。
- 天花板 0.938，但等权平均 = **0.9146，和 Large 单独一样**。
- 原因：两个都是 ConvNeXt、都是 22k 预训练，"想法"太像；而且 Base 弱一个点，平均时更多是在拖后腿。
- 同一个模型加不加 TTA：比值 0.90–0.93，几乎是同一个模型，融合毫无意义。

**加入不同架构之后**（ViT-Base in21k、Swin-Base in22k，它们是 Transformer，"看图方式"和卷积网络不同）：

| 组合（全部 TTA、等权） | 和 Large 的"都错/任一错" | 天花板 | 融合准确率 |
|---|---|---|---|
| Large 单独 | — | — | 0.9137 |
| Large + Base（同架构） | 0.54 | 0.938 | 0.9146 |
| Large + ViT(lr 1e-4，弱) + Swin + Base | 0.37（ViT） | 0.955 | 0.9118 ↓ |
| **Large + ViT(lr 3e-5) + Swin + Base** | 0.42（ViT）/ 0.49（Swin） | 0.955 | **0.9212** |

读这张表的三个要点：
1. **不同架构的错误更互补**：Large 和 ViT 的共同错误比例 0.42，明显低于 Large 和 Base 的 0.54。
2. **但成员太弱会拖后腿**：ViT 只有 0.852 时，即使最互补，融合反而降到 0.9118。只有把 ViT 训练好（0.891），融合才超过单模型。
3. **融合的收益是 +0.75（8 张图）**，单看在噪声边缘；但它来自"预先定好成员、等权平均"，没有在验证集上调权重，所以比贪心选权重（会偏乐观）可信。融合还有一个不体现在均值上的好处：**结果的波动更小**，对 70% 的私有榜更稳。

### 4.3 两个容易踩的坑

1. **在验证集上调权重会过拟合**。`--greedy` 会在验证集上挑成员和权重，结果（0.918）偏乐观，因为它就是在这 1066 张图上调出来的。默认用等权。
2. **fold-0 模型只见过 80% 的数据**。最终可以用 `--test_members` 把"在 fold 0 上选出的组合"套到全量训练版本上。

---

## 5. 复现命令

```bash
# 本地环境（Windows，RTX 5070 Laptop 8GB）
# PyTorch 2.11 + CUDA 12.8，timm 1.0.31，虚拟环境在 C:\Users\17534\.venvs\daml
export DATA_ROOT=$PWD/data

# 22k Base（Cheney 的最佳配置），并保存概率
python src/finetune.py --model convnext_base.fb_in22k_ft_in1k --img 288 --bs 16 \
  --head_lr 2e-3 --smoothing 0.05 --workers 0 --save_probs --name loc_b22k_sm005

# 22k Large：batch 8 × 累积 2 = 等效 16
python src/finetune.py --model convnext_large.fb_in22k_ft_in1k --img 288 --bs 8 --accum 2 \
  --head_lr 2e-3 --smoothing 0.05 --workers 0 --save_probs --name loc_l22k

# 对已有权重做 TTA 评估（不训练）
python src/finetune.py --model convnext_large.fb_in22k_ft_in1k --img 288 --bs 8 --tta \
  --save_probs --eval_ckpt data/checkpoints/loc_l22k.pt --name loc_l22k_tta

# ViT：注意 --set_img_size 和更小的 backbone 学习率
python src/finetune.py --model vit_base_patch16_224.augreg2_in21k_ft_in1k --img 288 --bs 16 \
  --set_img_size --lr 3e-5 --head_lr 2e-3 --smoothing 0.05 --workers 0 --save_probs --name loc_vitb21k_lr3e5

# 全量训练（每个成员一次，--fold -1；测试集概率保存下来供融合）
python src/finetune.py <同上的模型参数> --fold -1 --tta --save_probs --name <成员>_full

# 最终融合：在 fold 0 上评估 4 个成员，测试集用它们的全量版本
python src/ensemble.py \
  --members      loc_l22k_tta  loc_vitb21k_lr3e5_tta  loc_swinb22k_tta  loc_b22k_sm005_tta \
  --test_members loc_l22k_full loc_vitb21k_lr3e5_full loc_swinb22k_full loc_b22k_sm005_full \
  --name ens4_full_tta
```

> Windows 上 `--workers 0`：脚本没有 `if __name__ == "__main__"` 保护，Windows 的多进程会重新执行整个脚本。单线程读图时 GPU 利用率约 70%，可以接受。

**本地速度**：Base 288 约 90 秒/epoch（Colab GPU 约 119 秒），Large 288 约 130 秒/epoch。

---

## 6. 提交记录与待办

| 文件 | 内容 | fold 0 val | 状态 |
|---|---|---|---|
| `20261123-0241_ft_convnext_288_full.csv` | 1k Base 288 全量 + TTA | ~0.865（估计） | 分数未回填 |
| `20261130-2147_convnext_large22k_fold0_tta.csv` | 22k Large fold-0 模型 + TTA | 0.9137 | 待提交 |
| `20261130-2226_ens4_fold0_tta.csv` | 4 模型融合，fold-0 模型 | 0.9212 | 待提交 |
| **`20261130-2338_ens4_full_tta.csv`** | **最终候选 1：4 模型融合，全部全量训练** | 0.9212（估计） | 待提交 |
| **`20261130-2252_loc_l22k_full.csv`** | **最终候选 2：ConvNeXt-Large 全量 + TTA** | 0.914（估计） | 待提交 |

**最终 2 个提交的建议**：选上面两个"最终候选"。一个是融合（期望值最高），一个是最强单模型（作为对照和保险）。两者都按本地验证选出，不依赖公开榜。

**待办**
1. 确认 22k / 21k 预训练合规（所有 0.89+ 的模型都依赖它）。
2. 把公开榜分数回填到 experiment_log。
3. Gradescope：最终权重（4 个 `*_full.pt`，在 `data/checkpoints/`）、本报告、运行说明（第 5 节）。

**最终 4 个成员的完整配置**（全部 10 epoch、head_lr 2e-3、smoothing 0.05、weight decay 0.05、warmup 1 epoch + cosine、翻转 TTA）：

| 成员 | timm 名称 | 分辨率 | batch | backbone lr | fold-0 val（TTA） |
|---|---|---|---|---|---|
| ConvNeXt-Large | `convnext_large.fb_in22k_ft_in1k` | 288 | 8 × 累积 2 | 1e-4 | 0.9137 |
| ConvNeXt-Base | `convnext_base.fb_in22k_ft_in1k` | 288 | 16 | 1e-4 | 0.9043 |
| ViT-Base/16 | `vit_base_patch16_224.augreg2_in21k_ft_in1k`（`--set_img_size`） | 288 | 16 | 3e-5 | 0.8921 |
| Swin-Base | `swin_base_patch4_window7_224.ms_in22k_ft_in1k` | 224 | 16 | 1e-4 | 0.8902 |

**【勘误：本段的文献比较和上限估计已撤回。FOSNet 用的是官方划分，与我们的随机 fold 不可直接比较；我们也无法给出可达上限。】**
**关于 0.95 的目标**：公开文献中 Indoor67 的最好结果在 90% 左右（如 [FOSNet, 2019](https://arxiv.org/pdf/1907.07570)，90.37%，首次超过 90%）。我们已在这个水平之上。部分类别本身就有歧义（concert_hall / auditorium、deli / bakery），实际可达范围估计在 0.92–0.93。

---

## 7. AI 使用声明

本项目使用 Claude Code（Anthropic）作为编程助手，参与了：仓库脚手架、`finetune.py` / `ensemble.py` 编写、本地实验运行与分析、本报告初稿。所有实验设计由团队讨论决定，代码经成员阅读与运行验证。
