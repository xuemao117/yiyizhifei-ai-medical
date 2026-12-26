# -*- coding: utf-8 -*-
"""
一叶知肺 · ConvNeXt-V2 端到端真实微调（纯卷积网络）
=================================================================
backbone 与分类头同时反向传播，全部参数真实更新。

用法（PowerShell）：
    # 快速验证流程（200 张、1 轮，3-5 分钟）
    $env:FAST_TEST="1"; python train_convnext.py

    # 正式训练（约 1.5-2.5 小时）
    $env:FAST_TEST="0"; python train_convnext.py

    # 强制从头训练（忽略 last.pth）
    $env:RESUME="0"; python train_convnext.py

产物：best.pth / last.pth / train_log.csv / curves.png
"""
import os, csv, time, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoModel
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==================== 配置 ====================
DATA_DIR = r"C:\Users\29393\Desktop\肺炎ai\work"
OUT_DIR  = r"C:\Users\29393\Desktop\肺炎ai\MedAI\backend"

MODEL_NAME  = "facebook/convnextv2-tiny-1k-224"
IMG_SIZE    = 224
BATCH       = 16
EPOCHS      = 10
LR_BACKBONE = 2e-5        # 主干小学习率，保住 ImageNet 预训练特征
LR_HEAD     = 1e-3        # 新分类头大学习率
WD          = 0.05
PATIENCE    = 3
SEED        = 42
VAL_RATIO   = 0.2

FAST_TEST = os.environ.get("FAST_TEST", "0") == "1"
if FAST_TEST:
    EPOCHS = 1

os.makedirs(OUT_DIR, exist_ok=True)
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[环境] {DEVICE} | torch {torch.__version__}" + ("  【快速测试模式】" if FAST_TEST else ""))

# ==================== 数据 ====================
def collect(folder, label):
    """读取图片并剔除损坏 / 0 字节文件（避免训练中途崩溃）"""
    p = os.path.join(DATA_DIR, folder)
    fs = sorted(f for f in os.listdir(p)
                if f.lower().endswith((".png", ".jpg", ".jpeg")))
    good, broken = [], []
    for f in fs:
        fp = os.path.join(p, f)
        try:
            with Image.open(fp) as im:
                im.verify()
            with Image.open(fp) as im:
                im.load()
            good.append((fp, label))
        except Exception:
            broken.append(f)
    if broken:
        print(f"[清洗] {folder} 跳过 {len(broken)} 个损坏文件：")
        for b in broken:
            print(f"        {b}")
    return good

normal = collect("NORMAL", 0)
pneu   = collect("PNEUMONIA", 1)
print(f"[数据] 正常 {len(normal)} 张 | 肺炎 {len(pneu)} 张")

def split(items, ratio, seed):
    items = items[:]
    random.Random(seed).shuffle(items)
    cut = int(len(items) * (1 - ratio))
    return items[:cut], items[cut:]

n_tr, n_va = split(normal, VAL_RATIO, SEED)
p_tr, p_va = split(pneu,   VAL_RATIO, SEED)

# 先划分后过采样，确保验证集中不含训练样本的副本
def oversample(items, target):
    if not items:
        return items
    out = items * (target // len(items))
    return out + items[:target % len(items)]

target = max(len(n_tr), len(p_tr))
train_items = oversample(n_tr, target) + p_tr
val_items   = n_va + p_va
random.Random(SEED).shuffle(train_items)
random.Random(SEED).shuffle(val_items)

if FAST_TEST:
    train_items = train_items[:200]
    val_items   = val_items[:80]

print(f"[划分] 训练 {len(train_items)} 张 | 验证 {len(val_items)} 张"
      f"（验证集原有：正常 {len(n_va)} / 肺炎 {len(p_va)}）")

class ChestDS(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as im:
            img = im.convert("RGB")
            img = self.tf(img)
        return img, torch.tensor(label, dtype=torch.long)

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

tf_train = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
    transforms.RandomRotation(7),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
tf_val = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

train_loader = DataLoader(ChestDS(train_items, tf_train), batch_size=BATCH,
                          shuffle=True, num_workers=0)
val_loader   = DataLoader(ChestDS(val_items, tf_val), batch_size=BATCH,
                          shuffle=False, num_workers=0)

# ==================== 模型 ====================
class ConvNeXtNet(nn.Module):
    """
    ConvNeXt-V2 主干 + 线性分类头（端到端微调，主干不冻结）

    结构：ConvNeXt-V2-Tiny = 4 个 stage，depths [3,3,9,3]，通道 [96,192,384,768]
          输入 224×224 → 输出特征图 (768, 7, 7) → 全局平均池化 → (768,) → Linear
    """

    def __init__(self, name, num_classes=2, p=0.2):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(name)
        self.dropout  = nn.Dropout(p)
        self.head     = nn.Linear(self.backbone.config.hidden_sizes[-1], num_classes)

    def forward(self, x):
        out = self.backbone(pixel_values=x)
        return self.head(self.dropout(out.pooler_output))   # 全局平均池化后的向量


print(f"[模型] 加载 {MODEL_NAME} ...")
model = ConvNeXtNet(MODEL_NAME).to(DEVICE)

n_all = sum(p.numel() for p in model.parameters())
n_bb  = sum(p.numel() for p in model.backbone.parameters())
n_tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"[模型] 总参数 {n_all/1e6:.1f}M | backbone {n_bb/1e6:.1f}M | "
      f"可训练 {n_tr_p/1e6:.1f}M（100%，端到端微调）")

optimizer = torch.optim.AdamW([
    {"params": model.backbone.parameters(), "lr": LR_BACKBONE},
    {"params": model.head.parameters(),     "lr": LR_HEAD},
], weight_decay=WD)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# ==================== 评估 ====================
@torch.no_grad()
def evaluate(loader):
    model.eval()
    tn = fp = fn = tp = 0
    s = 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        s += criterion(logits, y).item() * y.size(0)
        for p, t in zip(logits.argmax(1).cpu().tolist(), y.cpu().tolist()):
            if   t == 0 and p == 0: tn += 1
            elif t == 0 and p == 1: fp += 1
            elif t == 1 and p == 0: fn += 1
            else:                   tp += 1
    n = tn + fp + fn + tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec  = tp / (tp + fn) if tp + fn else 0.0
    return dict(
        loss=s / n, acc=(tn + tp) / n, prec=prec, rec=rec,
        f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        spec=tn / (tn + fp) if tn + fp else 0.0,
        tn=tn, fp=fp, fn=fn, tp=tp,
    )

# ==================== 断点续训 ====================
log, best_f1, bad, t0 = [], -1.0, 0, time.time()

LAST_CKPT = os.path.join(OUT_DIR, "last.pth")
start_ep = 1

if (not FAST_TEST) and os.environ.get("RESUME", "1") == "1" and os.path.exists(LAST_CKPT):
    try:
        ck = torch.load(LAST_CKPT, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optim"])
        scheduler.load_state_dict(ck["sched"])
        start_ep = ck["epoch"] + 1
        best_f1 = ck["best_f1"]
        log = ck["log"]
        bad = ck.get("bad", 0)
        if start_ep > EPOCHS:
            print(f"[续训] last.pth 已完成 {EPOCHS} 轮，无需继续")
        else:
            print(f"[续训] 检测到 last.pth，从第 {start_ep} 轮继续"
                  f"（历史最佳 F1 {best_f1*100:.2f}%）")
    except Exception as e:
        print(f"[续训] last.pth 不可用（{e}），从头开始")
        start_ep = 1

# ==================== 训练 ====================
for ep in range(start_ep, EPOCHS + 1):
    model.train()
    run, cnt = 0.0, 0

    for i, (x, y) in enumerate(train_loader, 1):
        x, y = x.to(DEVICE), y.to(DEVICE)
        loss = criterion(model(x), y)

        optimizer.zero_grad()
        loss.backward()                                            # ← 主干 + 分类头一起反传
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        run += loss.item() * y.size(0)
        cnt += y.size(0)
        if i % 20 == 0:
            print(f"  ep{ep} {i}/{len(train_loader)}  loss {run/cnt:.4f}  {time.time()-t0:.0f}s")

    scheduler.step()
    m = evaluate(val_loader)

    print(f"Epoch {ep}/{EPOCHS} | train {run/cnt:.4f} | val {m['loss']:.4f} | "
          f"acc {m['acc']*100:.2f}% | P {m['prec']*100:.2f}% | R {m['rec']*100:.2f}% | "
          f"F1 {m['f1']*100:.2f}% | 用时 {time.time()-t0:.0f}s")
    print(f"         混淆矩阵 TN{m['tn']} FP{m['fp']} FN{m['fn']} TP{m['tp']}")

    log.append([ep, run/cnt, m['loss'], m['acc'], m['prec'], m['rec'],
                m['f1'], m['spec'], m['tn'], m['fp'], m['fn'], m['tp']])

    if m['f1'] > best_f1:
        best_f1, bad = m['f1'], 0
        torch.save({
            "state_dict":  model.state_dict(),
            "model_name":  MODEL_NAME,
            "arch":        "convnextv2",
            "img_size":    IMG_SIZE,
            "num_classes": 2,
            "epoch":       ep,
            "metrics":     m,
        }, os.path.join(OUT_DIR, "best.pth"))
        print(f"         → 已保存 best.pth（F1 {best_f1*100:.2f}%）")
    else:
        bad += 1

    # 每轮结束存一份完整状态，崩溃可续训
    torch.save({"model": model.state_dict(), "optim": optimizer.state_dict(),
                "sched": scheduler.state_dict(), "epoch": ep,
                "best_f1": best_f1, "log": log, "bad": bad}, LAST_CKPT)

    if bad >= PATIENCE:
        print(f"[早停] 连续 {PATIENCE} 轮验证集 F1 无提升")
        break

# ==================== 产物 ====================
with open(os.path.join(OUT_DIR, "train_log.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["epoch", "train_loss", "val_loss", "acc", "precision",
                "recall", "f1", "specificity", "tn", "fp", "fn", "tp"])
    w.writerows(log)

a = list(zip(*log))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(a[0], a[1], "o-", label="train")
ax[0].plot(a[0], a[2], "s-", label="val")
ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(a[0], [v * 100 for v in a[3]], "o-", label="Acc")
ax[1].plot(a[0], [v * 100 for v in a[6]], "s-", label="F1")
ax[1].set_title("Metrics (%)"); ax[1].set_xlabel("Epoch"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "curves.png"), dpi=130)

print("=" * 62)
print(f"训练完成 | 最佳验证集 F1 = {best_f1*100:.2f}%")
print(f"总耗时 {time.time()-t0:.0f}s")
print(f"产物：{OUT_DIR}\\best.pth / train_log.csv / curves.png")
print("=" * 62)
