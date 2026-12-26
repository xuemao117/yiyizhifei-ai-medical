# -*- coding: utf-8 -*-
"""
ConvNeXt-V2 推理封装 —— 给 server.py 使用
加载 train_convnext.py 产出的 best.pth
"""
import os

# 只用本地缓存，跳过每次启动时的联网检查（否则要等 HuggingFace 超时约 2 分钟）
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn as nn
from torchvision import transforms
from transformers import AutoModel
from PIL import Image

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class ConvNeXtNet(nn.Module):
    """
    结构与 train_convnext.py 中的 ConvNeXtNet 保持一致，
    否则 load_state_dict 会因 key 不匹配而失败
    """

    def __init__(self, name, num_classes=2, p=0.2):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(name)
        self.dropout = nn.Dropout(p)
        self.head = nn.Linear(self.backbone.config.hidden_sizes[-1], num_classes)

    def forward(self, x):
        out = self.backbone(pixel_values=x)
        return self.head(self.dropout(out.pooler_output))


class ConvNeXtClassifier:
    """ConvNeXt-V2 肺炎分类器"""

    def __init__(self, ckpt_path, device="cpu"):
        self.device = torch.device(device)

        # torch >= 2.6 的 weights_only 默认为 True，本检查点含字符串字段，需显式关闭
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)

        self.model_name = ckpt.get("model_name", "facebook/convnextv2-tiny-1k-224")
        self.img_size = ckpt.get("img_size", 224)
        self.num_classes = ckpt.get("num_classes", 2)
        self.metrics = ckpt.get("metrics", {})
        self.epoch = ckpt.get("epoch", None)

        self.model = ConvNeXtNet(self.model_name, self.num_classes).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.tf = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    def preprocess(self, img: Image.Image) -> torch.Tensor:
        """PIL -> (1,3,H,W) 张量（Grad-CAM 复用）"""
        return self.tf(img.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, img: Image.Image):
        """返回 (类别索引, [正常概率, 肺炎概率])"""
        p = torch.softmax(self.model(self.preprocess(img)), dim=1)[0]
        return int(p.argmax()), [float(p[0]), float(p[1])]

    def info(self) -> str:
        """给 /api/health 用的模型描述"""
        acc = self.metrics.get("acc", 0)
        f1 = self.metrics.get("f1", 0)
        return (f"ConvNeXt-V2-Tiny · 纯卷积 28M · "
                f"Acc {acc * 100:.2f}% · F1 {f1 * 100:.2f}%")
