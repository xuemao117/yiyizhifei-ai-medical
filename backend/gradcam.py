import io, base64
import numpy as np
import torch          # 须先于 paddle 导入，否则两者加载的 MKL 运行库冲突
import paddle
from PIL import Image, ImageFilter


def _jet(cam):
    """伪彩色：蓝 -> 青 -> 黄 -> 红"""
    r = np.clip(1.5 - np.abs(4.0 * cam - 3.0), 0, 1)
    g = np.clip(1.5 - np.abs(4.0 * cam - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(4.0 * cam - 1.0), 0, 1)
    return np.stack([r, g, b], axis=-1)


def _norm(cam):
    cam = cam.astype(np.float32)
    cam = cam - cam.min()
    hi = float(np.percentile(cam, 99))
    if hi > 1e-8:
        cam = cam / hi
    return np.clip(cam, 0, 1)


def grad_cam(model, arr, cls):
    """arr: (1,3,128,128) float32；cls: 目标类别索引 -> 8x8 的 CAM 矩阵"""
    prev = paddle.is_grad_enabled()
    was_training = model.training
    model.eval()
    paddle.set_grad_enabled(True)

    x = paddle.to_tensor(arr, dtype="float32")
    x.stop_gradient = False
    feat = model.features(x)          # 最后一层卷积特征图 1x128x8x8
    logits = model.fc(feat)
    score = logits[0, int(cls)]

    grads = paddle.grad(score, feat)[0]              # 反向求梯度
    w = grads.mean(axis=[2, 3], keepdim=True)        # 全局平均池化得到权重
    cam = paddle.nn.functional.relu((w * feat).sum(axis=1, keepdim=True))
    cam = cam.numpy()[0, 0]

    paddle.set_grad_enabled(prev)
    if was_training:
        model.train()
    return _norm(cam)


def heat_png(cam, size, max_side=720):
    """CAM -> 带透明通道的彩色热力图（base64 data URL，前端直接当 src）"""
    w, h = size
    if max(w, h) > max_side:
        k = max_side / float(max(w, h))
        w, h = max(1, int(w * k)), max(1, int(h * k))

    im = Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    im = im.filter(ImageFilter.GaussianBlur(radius=max(1.0, w / 260.0)))

    c = np.asarray(im, dtype=np.float32) / 255.0
    c = (np.clip((c - 0.18) / 0.82, 0, 1)) ** 1.15    # 压掉低响应区，只留热点
    rgb = (_jet(c) * 255).astype(np.uint8)
    alpha = (c * 215).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def grad_cam_convnext(net, tensor, cls):
    """
    ConvNeXt-V2 版 Grad-CAM（PyTorch 纯卷积实现）
    ----------------------------------------------------------
    net    : convnext_cls.ConvNeXtNet 实例
    tensor : (1,3,224,224) 已归一化张量
    cls    : 目标类别索引

    ConvNeXt 的输出本身就是卷积特征图 (C,H,W)，与原始 Grad-CAM 论文完全一致：
      1. 对最后一层特征图求梯度 → 全局平均池化得每个通道的权重
      2. 权重加权求和 → ReLU 只保留正贡献
    不需要 reshape_transform，也没有 CLS token 的梯度截断问题。
    """
    net.eval()

    with torch.enable_grad():
        out = net.backbone(pixel_values=tensor.detach())
        feat = out.last_hidden_state      # (1, C, H, W) 例：(1, 768, 7, 7)
        feat.retain_grad()                # 保留中间层梯度

        score = net.head(out.pooler_output)[0, int(cls)]
        net.zero_grad(set_to_none=True)
        score.backward()

        grads = feat.grad[0]                                   # (C, H, W)
        f = feat[0].detach()                                   # (C, H, W)
        weights = grads.mean(dim=(1, 2), keepdim=True)          # (C, 1, 1)
        cam = torch.relu((weights * f).sum(dim=0))              # (H, W)

    return _norm(cam.cpu().numpy())
