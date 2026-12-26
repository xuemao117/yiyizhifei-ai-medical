# 医询 AI · 肺炎 X 光智能诊疗平台

> 面向基层影像筛查的「端 — 云 — 智」三层 AI 诊疗应用：鸿蒙端采集、云端服务入库、模型侧推理与解释。

一个可以完整跑通业务的 AI 应用，而不是单点模型 Demo：上传胸片 → CNN 判读肺炎 → Grad-CAM 热力图定位病灶 → 大模型生成结构化报告 → RAG 知识问答 → 诊断记录与患者档案真实入库。

## 亮点

| 能力 | 实现 |
|---|---|
| 影像判读 | ConvNeXt / CNN 双模型，输出肺炎概率、置信度、良恶性判读 |
| 可解释性 | Grad-CAM 生成病灶热力图，叠加原图返回，避免「黑盒结论」 |
| 智能报告 | DeepSeek 多智能体链路生成结构化诊断报告，失败自动降级不阻断主流程 |
| 知识问答 | 本地知识库检索 + 大模型生成（RAG），回答影像与临床问题 |
| 业务闭环 | 患者建档、检查记录、问答历史、统计面板全部落 SQLite，不是内存假数据 |
| 多端 | Web 单页前端 + HarmonyOS 端（ArkTS），同一套 API |

## 架构

```
┌──────────────┐     ┌──────────────┐     ┌────────────────────┐
│  HarmonyOS   │     │   Web 前端    │     │   FastAPI 服务      │
│  (ArkTS)     │────▶│  (index.html)│────▶│   /api/*           │
└──────────────┘     └──────────────┘     └─────────┬──────────┘
                                                     │
                        ┌────────────────────────────┼───────────────────────────┐
                        ▼                            ▼                           ▼
              ┌──────────────────┐        ┌──────────────────┐        ┌──────────────────┐
              │  CNN / ConvNeXt  │        │  DeepSeek 大模型  │        │   SQLite 业务库   │
              │  + Grad-CAM      │        │  报告 / RAG 问答  │        │  患者/检查/记录   │
              └──────────────────┘        └──────────────────┘        └──────────────────┘
```

- **端**：HarmonyOS 应用负责拍摄/选择影像并展示结果
- **云**：FastAPI 提供 REST 接口，SQLite 持久化患者档案、检查记录、问答历史
- **智**：模型推理 + 解释 + 大模型报告与知识问答

## 技术栈

- 后端：Python 3、FastAPI、Uvicorn、SQLite
- 模型：PaddlePaddle（CNN 基线）、PyTorch + timm（ConvNeXt）、Grad-CAM
- 大模型：DeepSeek（OpenAI 兼容接口），多智能体报告生成 + RAG 问答
- 前端：原生 HTML/CSS/JS 单页
- 端侧：HarmonyOS ArkTS（`harmony/`）

## 目录结构

```
backend/
  server.py              # FastAPI 服务入口：路由、推理、RAG、报告、入库
  convnext_cls.py        # ConvNeXt 分类模型定义
  gradcam.py             # Grad-CAM 热力图
  train_convnext.py      # ConvNeXt 训练脚本
  train_cnn_baseline.py  # CNN 基线训练脚本
  train.py               # PaddlePaddle 训练脚本
frontend/
  index.html             # Web 单页应用（上传、判读、报告、问答、统计）
harmony/                 # HarmonyOS 端工程（ArkTS）
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r backend/requirements.txt

# 2. 配置大模型密钥（不写入代码）
#    Windows PowerShell:  $env:DEEPSEEK_KEY="sk-xxxx"
#    macOS / Linux:        export DEEPSEEK_KEY="sk-xxxx"

# 3. 准备模型权重（见下节）

# 4. 启动
python backend/server.py
# 打开 http://127.0.0.1:8000
```

支持的环境变量：

| 变量 | 说明 | 默认 |
|---|---|---|
| `DEEPSEEK_KEY` | DeepSeek API Key（必填，缺失时报告与问答降级为提示文本） | 空 |
| `DEEPSEEK_BASE` | 接口地址 | `https://api.deepseek.com` |
| `DEEPSEEK_MODEL` | 模型名 | `deepseek-chat` |
| `PORT` | 服务端口 | `8000` |

## 模型权重

仓库不包含训练权重（体积过大，且避免误提交大文件）。请用训练脚本自行产出，放到 `backend/` 下：

| 文件 | 来源脚本 |
|---|---|
| `pneumonia_cnn.pdparams` | `train_cnn_baseline.py` / `train.py` |
| `cnn_baseline_clean.pdparams` | `train_cnn_baseline.py` |
| `best.pth` | `train_convnext.py` |

权重缺失时服务仍可启动，`/api/health` 会返回模型加载状态。

## 主要接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 前端页面 |
| GET | `/api/health` | 健康检查、模型加载状态 |
| POST | `/api/predict` | 上传胸片，返回判读结果与热力图 |
| POST | `/api/quick` | 快速判读 |
| POST | `/api/chat` | 影像/临床知识问答（RAG） |
| GET | `/api/progress` | 患者诊断进度 |
| GET | `/api/exams` | 检查记录列表 |
| GET | `/api/records` | 问答/操作记录 |
| GET | `/api/stats` | 统计面板数据 |
| GET/POST | `/api/patients` | 患者列表 / 新建患者 |
| GET/POST/DELETE | `/api/patient/{id}` | 患者详情 / 更新 / 删除 |

## 关于作者

计算机科学与技术专业。在本项目中负责模型训练与后端开发，具体包括：

- 数据清洗与数据集划分；
- 基于 ConvNeXt-V2 的模型微调；
- FastAPI 后端接口开发；
- 数据库设计；
- 完成后端与网页端、鸿蒙端的接口对接。

## 声明

本项目仅用于教学、科研与竞赛演示，模型输出不构成任何医疗诊断依据，不可用于临床决策。示例数据均已脱敏，不含真实患者信息。
