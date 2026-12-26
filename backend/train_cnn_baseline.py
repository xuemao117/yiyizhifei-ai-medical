# -*- coding: utf-8 -*-
"""
自建 CNN 基线（干净划分版）—— 用于与 ConvNeXt-V2 做公平对比
=================================================================
与旧版 work/train.py 的唯一区别：**先划分数据集，再对训练集过采样**，
保证验证集里的图在训练时一次都没出现过。

用法：python train_cnn_baseline.py
产物：cnn_baseline_clean.pdparams + 控制台指标
"""
import os, random

# Paddle 3.x 的 CPU 线程数只能通过环境变量控制，且必须在 import paddle 之前设置
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numpy as np
import paddle
import paddle.nn as nn
from PIL import Image

DATA_DIR = r"C:\Users\29393\Desktop\肺炎ai\work"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cnn_baseline_clean.pdparams")

SEED, VAL_RATIO, EPOCHS, BATCH = 42, 0.2, 10, 32


def collect(folder, label):
    p = os.path.join(DATA_DIR, folder)
    fs = sorted(f for f in os.listdir(p) if f.lower().endswith((".jpeg", ".jpg", ".png")))
    good = []
    for f in fs:
        fp = os.path.join(p, f)
        try:
            with Image.open(fp) as im:
                im.verify()
            with Image.open(fp) as im:
                im.load()
            good.append((fp, label))
        except Exception:
            pass
    return good


normal = collect("NORMAL", 0)
pneu   = collect("PNEUMONIA", 1)
print(f"[数据] 正常 {len(normal)} | 肺炎 {len(pneu)}", flush=True)


def split(items, ratio, seed):
    items = items[:]
    random.Random(seed).shuffle(items)
    cut = int(len(items) * (1 - ratio))
    return items[:cut], items[cut:]


n_tr, n_va = split(normal, VAL_RATIO, SEED)
p_tr, p_va = split(pneu,   VAL_RATIO, SEED)


def oversample(items, target):
    if not items:
        return items
    out = items * (target // len(items))
    return out + items[:target % len(items)]


target = max(len(n_tr), len(p_tr))
train_data = oversample(n_tr, target) + p_tr
val_data   = n_va + p_va
random.Random(SEED).shuffle(train_data)
random.Random(SEED).shuffle(val_data)
print(f"[划分] 训练 {len(train_data)} | 验证 {len(val_data)}"
      f"（正常 {len(n_va)} / 肺炎 {len(p_va)}）", flush=True)


print("[预处理] 预加载图片到内存（避免每轮重复读盘解码）...", flush=True)
_cache = {}
for _path, _ in train_data + val_data:
    if _path not in _cache:
        with Image.open(_path) as _im:
            _arr = np.array(_im.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
        _cache[_path] = _arr.transpose(2, 0, 1)
print(f"[预处理] 完成，唯一图片 {len(_cache)} 张，占用约 "
      f"{sum(a.nbytes for a in _cache.values())/1e6:.0f} MB", flush=True)


class ChestDataset(paddle.io.Dataset):
    def __init__(self, data, cache):
        self.data = data
        self.cache = cache

    def __getitem__(self, idx):
        path, label = self.data[idx]
        return self.cache[path], np.array(label, dtype="int64")

    def __len__(self):
        return len(self.data)


train_loader = paddle.io.DataLoader(ChestDataset(train_data, _cache), batch_size=BATCH, shuffle=True)
val_loader   = paddle.io.DataLoader(ChestDataset(val_data, _cache), batch_size=BATCH, shuffle=False)


class CNN(nn.Layer):
    """与 work/train.py 完全相同的结构，保证对比公平"""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2D(3, 32, 3, padding=1), nn.BatchNorm2D(32), nn.ReLU(), nn.MaxPool2D(2),
            nn.Conv2D(32, 64, 3, padding=1), nn.BatchNorm2D(64), nn.ReLU(), nn.MaxPool2D(2),
            nn.Conv2D(64, 128, 3, padding=1), nn.BatchNorm2D(128), nn.ReLU(), nn.MaxPool2D(2),
            nn.Conv2D(128, 128, 3, padding=1), nn.BatchNorm2D(128), nn.ReLU(), nn.MaxPool2D(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 8 * 8, 256), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(256, 2),
        )

    def forward(self, x):
        return self.fc(self.features(x))


model = CNN()
n_param = sum(np.prod(p.shape) for p in model.parameters())
print(f"[模型] 自建 4 层 CNN | 参数 {n_param/1e6:.2f}M | 输入 128×128", flush=True)

loss_fn = nn.CrossEntropyLoss()
opt = paddle.optimizer.Adam(parameters=model.parameters(), learning_rate=1e-3)

best_f1 = 0.0
for ep in range(1, EPOCHS + 1):
    model.train()
    total, cnt = 0.0, 0
    for img, label in train_loader:
        loss = loss_fn(model(img), label)
        loss.backward()
        opt.step()
        opt.clear_grad()
        total += float(loss)
        cnt += 1

    model.eval()
    tn = fp = fn = tp = 0
    for img, label in val_loader:
        pred = paddle.argmax(model(img), axis=1)
        for p, l in zip(pred.numpy().tolist(), label.numpy().tolist()):
            if   l == 0 and p == 0: tn += 1
            elif l == 0 and p == 1: fp += 1
            elif l == 1 and p == 0: fn += 1
            else:                   tp += 1

    n = tn + fp + fn + tp
    acc  = (tn + tp) / n
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec  = tp / (tp + fn) if tp + fn else 0.0
    f1   = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0

    print(f"Epoch {ep}/{EPOCHS} | loss {total/cnt:.4f} | acc {acc*100:.2f}% | "
          f"P {prec*100:.2f}% | R {rec*100:.2f}% | F1 {f1*100:.2f}% | "
          f"特异度 {spec*100:.2f}% | TN{tn} FP{fp} FN{fn} TP{tp}", flush=True)

    if f1 > best_f1:
        best_f1 = f1
        paddle.save(model.state_dict(), OUT)
        print(f"         → 已保存 best（F1 {best_f1*100:.2f}%）", flush=True)

print("=" * 64, flush=True)
print(f"自建 CNN 基线（干净划分）最佳 F1 = {best_f1*100:.2f}%", flush=True)
print(f"产物：{OUT}", flush=True)
print("=" * 64, flush=True)
