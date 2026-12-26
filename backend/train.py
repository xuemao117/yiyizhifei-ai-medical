import os, random
import numpy as np
import paddle
import paddle.nn as nn
from PIL import Image

# 1. 读取数据
normal_imgs = [os.path.join("NORMAL", f) for f in os.listdir("NORMAL") if f.lower().endswith(('.jpeg','.jpg','.png'))]
pneu_imgs   = [os.path.join("PNEUMONIA", f) for f in os.listdir("PNEUMONIA") if f.lower().endswith(('.jpeg','.jpg','.png'))]
print("原始 正常:", len(normal_imgs), "肺炎:", len(pneu_imgs))

# 2. 过采样：正常图复制到和肺炎一样多
n_repeat = len(pneu_imgs) // len(normal_imgs)
n_remain = len(pneu_imgs) % len(normal_imgs)
normal_balanced = normal_imgs * n_repeat + normal_imgs[:n_remain]
print("平衡后 正常:", len(normal_balanced), "肺炎:", len(pneu_imgs))

# 3. 划分 train/val
random.seed(42)
def split(imgs):
    random.shuffle(imgs)
    cut = int(len(imgs) * 0.8)
    return imgs[:cut], imgs[cut:]
n_train, n_val = split(normal_balanced)
p_train, p_val = split(pneu_imgs)
train_data = [(i, 0) for i in n_train] + [(i, 1) for i in p_train]
val_data   = [(i, 0) for i in n_val] + [(i, 1) for i in p_val]
random.shuffle(train_data); random.shuffle(val_data)
print("训练集:", len(train_data), "| 验证集:", len(val_data))

# 4. 数据集
class ChestDataset(paddle.io.Dataset):
    def __init__(self, data):
        self.data = data
    def __getitem__(self, idx):
        path, label = self.data[idx]
        img = np.array(Image.open(path).convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
        return img.transpose(2, 0, 1), np.array(label, dtype='int64')
    def __len__(self):
        return len(self.data)

train_loader = paddle.io.DataLoader(ChestDataset(train_data), batch_size=32, shuffle=True)
val_loader   = paddle.io.DataLoader(ChestDataset(val_data), batch_size=32, shuffle=False)

# 5. 模型
class CNN(nn.Layer):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2D(3, 32, 3, padding=1), nn.BatchNorm2D(32), nn.ReLU(), nn.MaxPool2D(2),
            nn.Conv2D(32, 64, 3, padding=1), nn.BatchNorm2D(64), nn.ReLU(), nn.MaxPool2D(2),
            nn.Conv2D(64, 128, 3, padding=1), nn.BatchNorm2D(128), nn.ReLU(), nn.MaxPool2D(2),
            nn.Conv2D(128, 128, 3, padding=1), nn.BatchNorm2D(128), nn.ReLU(), nn.MaxPool2D(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(), nn.Linear(128*8*8, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 2)
        )
    def forward(self, x):
        return self.fc(self.features(x))

model = CNN()
loss_fn = nn.CrossEntropyLoss()
opt = paddle.optimizer.Adam(parameters=model.parameters(), learning_rate=1e-3)

# 6. 训练
EPOCHS = 10
for epoch in range(EPOCHS):
    model.train()
    total_loss, cnt = 0.0, 0
    for img, label in train_loader:
        loss = loss_fn(model(img), label)
        loss.backward(); opt.step(); opt.clear_grad()
        total_loss += float(loss); cnt += 1
    model.eval()
    tn = fp = fn = tp = 0
    for img, label in val_loader:
        pred = paddle.argmax(model(img), axis=1)
        for p, l in zip(pred.numpy().tolist(), label.numpy().tolist()):
            if l == 0 and p == 0: tn += 1
            elif l == 0 and p == 1: fp += 1
            elif l == 1 and p == 0: fn += 1
            else: tp += 1
    acc = (tn + tp) / (tn + fp + fn + tp)
    print(f"Epoch {epoch+1}/{EPOCHS} | loss {total_loss/cnt:.4f} | 准确率 {acc:.4f} | 正常对{tn}错{fp} 肺炎对{tp}错{fn}")

paddle.save(model.state_dict(), "pneumonia_cnn.pdparams")
print("训练完成！")