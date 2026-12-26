# -*- coding: utf-8 -*-
"""
医询 AI · 肺炎 X 光智能诊疗平台 —— 后端服务
==========================================================
「端 - 云 - 智」三层架构中的【云】与【智】

  云：FastAPI + SQLite，诊断记录 / 患者档案 / 问答历史全部真实入库
  智：PaddlePaddle CNN（肺炎识别）+ DeepSeek（多智能体报告、RAG 问答）+ Grad-CAM（病灶热力图）

启动：python backend/server.py
访问：http://127.0.0.1:8000
"""

import os
import io
import base64
import sqlite3
import datetime

import numpy as np
import torch          # 须先于 paddle 导入，否则两者加载的 MKL 运行库冲突
import paddle
import paddle.nn as nn
from PIL import Image
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from openai import OpenAI

from gradcam import grad_cam, heat_png, grad_cam_convnext

# ------------------------------------------------------------------ 路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")
DB_PATH = os.path.join(BASE_DIR, "records.db")
MODEL_PATH = os.path.join(BASE_DIR, "pneumonia_cnn.pdparams")

# ------------------------------------------------------------------ 配置
DEEPSEEK_KEY = os.environ.get("DEEPSEEK_KEY", "")  # 运行前请设置环境变量 DEEPSEEK_KEY，勿硬编码
DEEPSEEK_BASE = os.environ.get("DEEPSEEK_BASE", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
PORT = int(os.environ.get("PORT", "8000"))

client = OpenAI(api_key=DEEPSEEK_KEY, base_url=DEEPSEEK_BASE)


def ask_llm(prompt, temperature=0.3):
    """统一的 DeepSeek 调用入口，失败时降级为提示文本，不中断业务流程"""
    try:
        r = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return r.choices[0].message.content
    except Exception as e:
        return f"（大模型调用失败：{e}）"


# ------------------------------------------------------------------ 模型
class CNN(nn.Layer):
    """4 层卷积 + 全连接，输入 128×128 RGB"""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2D(3, 32, 3, padding=1), nn.BatchNorm2D(32), nn.ReLU(), nn.MaxPool2D(2),
            nn.Conv2D(32, 64, 3, padding=1), nn.BatchNorm2D(64), nn.ReLU(), nn.MaxPool2D(2),
            nn.Conv2D(64, 128, 3, padding=1), nn.BatchNorm2D(128), nn.ReLU(), nn.MaxPool2D(2),
            nn.Conv2D(128, 128, 3, padding=1), nn.BatchNorm2D(128), nn.ReLU(), nn.MaxPool2D(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 8 * 8, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 2)
        )

    def forward(self, x):
        return self.fc(self.features(x))


# ------------------------------------------------------------------
# 主模型：ConvNeXt-V2 端到端微调（train_convnext.py 产出 best.pth）
# 备模型：自建 Paddle CNN（best.pth 不存在 / 加载失败时自动回退）
# ------------------------------------------------------------------
CONVNEXT_CKPT = os.path.join(BASE_DIR, "best.pth")
cnext = None

if os.path.exists(CONVNEXT_CKPT):
    try:
        from convnext_cls import ConvNeXtClassifier
        cnext = ConvNeXtClassifier(CONVNEXT_CKPT)
        print(f"[模型] ConvNeXt-V2 已加载 —— {cnext.info()}")
    except Exception as e:
        print(f"[模型] ConvNeXt-V2 加载失败（{e}），回退 Paddle CNN")
        cnext = None
else:
    print("[模型] 未找到 best.pth，使用 Paddle CNN 基线")

model = None
if os.path.exists(MODEL_PATH):
    model = CNN()
    model.set_state_dict(paddle.load(MODEL_PATH))
    model.eval()
    print("[模型] Paddle CNN 基线已就绪（对照用）")
elif cnext is None:
    raise SystemExit(
        f"找不到任何模型：\n  {CONVNEXT_CKPT}\n  {MODEL_PATH}\n"
        f"请先运行 train_convnext.py 或把 pneumonia_cnn.pdparams 放到 backend 目录。"
    )


# ------------------------------------------------------------------ 数据库
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("CREATE TABLE IF NOT EXISTS records (id INTEGER PRIMARY KEY AUTOINCREMENT, time TEXT, type TEXT, content TEXT, detail TEXT)")
    c.execute("CREATE TABLE IF NOT EXISTS patients (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, age TEXT, gender TEXT, note TEXT, time TEXT)")
    # 检查记录表：支撑「历史对比看病情进展」
    c.execute("""CREATE TABLE IF NOT EXISTS exams (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER,
        patient_name TEXT,
        time TEXT,
        result TEXT,
        confidence REAL,
        pneumonia_prob REAL,
        report TEXT
    )""")
    conn.commit()
    conn.close()


init_db()


def save(rec_type, content, detail=""):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO records (time,type,content,detail) VALUES (?,?,?,?)",
        (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), rec_type, content, detail),
    )
    conn.commit()
    conn.close()


def save_exam(patient_id, patient_name, result, conf, pneumonia_prob, report):
    """写入一次检查记录，返回 exam_id（供历史对比使用）"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO exams (patient_id,patient_name,time,result,confidence,pneumonia_prob,report)"
        " VALUES (?,?,?,?,?,?,?)",
        (patient_id, patient_name,
         datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
         result, round(float(conf), 4), round(float(pneumonia_prob), 4), report),
    )
    conn.commit()
    eid = c.lastrowid
    conn.close()
    return eid


# ------------------------------------------------------------------ 知识库 / RAG
KB = [
    "肺炎典型症状：发热、咳嗽、咳痰、胸痛、呼吸急促、乏力。",
    "肺炎治疗：细菌性肺炎用抗生素，配合退热止咳补液，重症需住院。",
    "肺炎预防：接种疫苗、勤洗手、戒烟、增强免疫力、保持通风。",
    "肺炎就医：高热不退、呼吸困难、胸痛加重时尽快到呼吸内科，查胸部CT、血常规。",
    "胸部X光：肺炎表现为片状阴影、实变影或模糊浸润影，需专业医生判断。",
    "儿童肺炎：常见咳嗽发热，注意呼吸频率，及时儿科就诊。",
    "老年人肺炎：症状不典型，可能仅乏力、食欲差，需高度警惕。",
]


def retrieve(q):
    """关键词召回的轻量 RAG（无需向量库，部署零依赖）"""
    scored = sorted([(sum(1 for w in q if w in kb), kb) for kb in KB], reverse=True)
    top = [kb for sc, kb in scored[:3] if sc > 0]
    return "\n".join(top) if top else "\n".join(KB[:2])


def rag(question):
    answer = ask_llm(
        "你是专业医疗助手。严格根据以下知识回答，不编造，末尾提醒仅供参考以医生诊断为准。\n"
        f"【知识】\n{retrieve(question)}\n【问题】\n{question}"
    )
    save("RAG问答", question, answer)
    return answer


def agent(result, conf):
    """DeepSeek 扮演三个角色：解读 / 导诊 / 风险提示"""
    report = ask_llm(
        f"患者胸部X光AI识别：{result}，置信度{conf * 100:.1f}%。"
        "扮演多智能体医疗团队：【解读Agent】通俗解释；【导诊Agent】推荐科室/检查/注意事项；"
        "【风险提示Agent】何时必须急诊。专业简洁分点，不编造药品剂量。"
    )
    save("AI诊断", f"{result}（{conf * 100:.1f}%）", report)
    return report


# ------------------------------------------------------------------ 推理
def infer(img_b64):
    """快速推理：只要结果和置信度（批量诊断用）"""
    img = Image.open(io.BytesIO(base64.b64decode(img_b64.split(",")[1]))).convert("RGB")

    # —— 主路径：DINOv2 ——
    if cnext is not None:
        cls, probs = cnext.predict(img)
        return ("正常", probs[0]) if cls == 0 else ("肺炎", probs[1])

    # —— 回退路径：Paddle CNN ——
    arr = (np.array(img.resize((128, 128)), dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    logits = model(paddle.to_tensor(arr))
    p = paddle.nn.functional.softmax(logits, axis=1).numpy()[0]
    cls = int(paddle.argmax(logits, axis=1).numpy()[0])
    return ("正常", float(p[0])) if cls == 0 else ("肺炎", float(p[1]))


def infer_ex(img_b64):
    """完整推理：额外返回类别索引、模型输入张量、原始 PIL 图（热力图需要）"""
    img = Image.open(io.BytesIO(base64.b64decode(img_b64.split(",")[1]))).convert("RGB")

    # —— 主路径：DINOv2 ——
    if cnext is not None:
        cls, probs = cnext.predict(img)
        result = ("正常", probs[0]) if cls == 0 else ("肺炎", probs[1])
        return result, cls, cnext.preprocess(img), img

    # —— 回退路径：Paddle CNN ——
    arr = (np.array(img.resize((128, 128)), dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    logits = model(paddle.to_tensor(arr))
    p = paddle.nn.functional.softmax(logits, axis=1).numpy()[0]
    cls = int(paddle.argmax(logits, axis=1).numpy()[0])
    result = ("正常", float(p[0])) if cls == 0 else ("肺炎", float(p[1]))
    return result, cls, arr, img


# ------------------------------------------------------------------ 应用
app = FastAPI(title="医询 AI · 肺炎 X 光智能诊疗平台", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/api/health")
def health():
    conn = sqlite3.connect(DB_PATH)
    n = conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
    conn.close()
    return {
        "ok": True,
        "model": cnext.info() if cnext is not None else "CNN · 98.84%",
        "records": n,
        "llm": "deepseek-chat",
    }


@app.post("/api/predict")
async def api_predict(req: Request):
    d = await req.json()
    (result, conf), cls, arr, img = infer_ex(d["image"])
    try:
        cam = grad_cam_convnext(cnext.model, arr, cls) if cnext is not None else grad_cam(model, arr, cls)
        heat = heat_png(cam, img.size)
    except Exception as e:
        print(f"[热力图] 生成失败：{e}")
        heat = ""  # 热力图失败不影响诊断结果

    report = agent(result, conf)

    # 统一换算成「肺炎概率」，用于历史趋势对比
    pneumonia_prob = float(conf) if result == "肺炎" else float(1.0 - conf)

    pid = d.get("patient_id")
    pname = (d.get("patient_name") or "").strip()
    exam_id = save_exam(pid if pid else None, pname, result, conf, pneumonia_prob, report)

    return {
        "result": result,
        "confidence": round(conf * 100, 1),
        "pneumonia_prob": round(pneumonia_prob * 100, 1),
        "report": report,
        "heat": heat,
        "exam_id": exam_id,
    }


@app.get("/api/progress")
def api_progress(patient_id: int = 0, patient_name: str = ""):
    """
    某患者的历史检查列表 + 肺炎概率趋势
    优先按 patient_id 查；没有 id 时按姓名查；都没有则返回全部
    """
    conn = sqlite3.connect(DB_PATH)
    base = "SELECT id,time,result,confidence,pneumonia_prob,report,patient_name FROM exams"
    if patient_id:
        rows = conn.execute(base + " WHERE patient_id=? ORDER BY id ASC", (patient_id,)).fetchall()
    elif patient_name:
        rows = conn.execute(base + " WHERE patient_name=? ORDER BY id ASC", (patient_name,)).fetchall()
    else:
        rows = conn.execute(base + " ORDER BY id ASC").fetchall()
    conn.close()

    items = [{
        "id": r[0], "time": r[1], "result": r[2],
        "confidence": round(float(r[3] or 0) * 100, 1),
        "pneumonia_prob": round(float(r[4] or 0) * 100, 1),
        "report": r[5],
        "patient_name": r[6] or "",
    } for r in rows]

    # 趋势判定：同时看首末变化与全程波动幅度
    # ------------------------------------------------------------------
    # 阈值依据（实测，非经验拍定）：
    #   验证集阴性样本（n=12）的 P(肺炎) 均值 6.54%，标准差 2.96 个百分点，
    #   3σ ≈ 8.87 点，视为模型判断的正常波动上限；阈值取 10 点略高于该上限。
    #   阴性组最大 14.21% 与阳性组（剔除 2 例漏判）最小 93.19% 相距 78.98 点，
    #   10 点仅占类间间隔的 12.7%，不会漏掉实质性变化。
    #   方法学参考：Bland J M, Altman D G. Lancet, 1986, 1(8476): 307-310.
    #   （以测量变异的 1.96σ/3σ 作为一致性界限）；分类结构参考 RECIST 1.1
    #   （Eisenhauer E A, et al. Eur J Cancer, 2009, 45(2): 228-247）的
    #   PR / PD / SD 三级划分，但数值未照搬其 30%/20%，因两者量纲不同。
    # ------------------------------------------------------------------
    trend, delta, span, advice = "暂无数据", 0.0, 0.0, ""
    if len(items) >= 2:
        probs = [it["pneumonia_prob"] for it in items]
        delta = probs[-1] - probs[0]
        span = max(probs) - min(probs)

        if span >= 20 and abs(delta) < 10:
            trend = "波动"
            advice = (f"肺炎概率在 {min(probs):.1f}% 至 {max(probs):.1f}% 之间反复，"
                      f"跨度 {span:.1f} 个百分点，首末仅变化 {delta:+.1f} 点。"
                      f"建议结合临床症状判断，必要时复查影像。")
        elif delta <= -10:
            trend = "好转"
            advice = f"肺炎概率较首次下降 {abs(delta):.1f} 个百分点，建议继续随访观察。"
        elif delta >= 10:
            trend = "加重"
            advice = f"肺炎概率较首次上升 {delta:.1f} 个百分点，建议尽快复查并就诊。"
        else:
            trend = "稳定"
            advice = (f"肺炎概率在 {min(probs):.1f}%–{max(probs):.1f}% 之间，"
                      f"波动 {span:.1f} 个百分点，整体平稳。")
    elif len(items) == 1:
        trend = "首次检查"
        advice = "仅有一次检查记录，建议 1-2 周后复查以评估变化。"

    pname_out = patient_name or (items[0]["patient_name"] if items else "")

    return {
        "patient_id": patient_id,
        "patient_name": pname_out,
        "count": len(items),
        "trend": trend,
        "delta": round(delta, 1),
        "span": round(span, 1),
        "advice": advice,
        "items": items,
    }


@app.get("/api/exams")
def api_exams():
    """全部检查记录（用于首页/患者列表展示）"""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id,patient_id,patient_name,time,result,confidence,pneumonia_prob "
        "FROM exams ORDER BY id DESC LIMIT 200").fetchall()
    conn.close()
    return {"exams": [{
        "id": r[0], "patient_id": r[1], "patient_name": r[2], "time": r[3],
        "result": r[4],
        "confidence": round(float(r[5] or 0) * 100, 1),
        "pneumonia_prob": round(float(r[6] or 0) * 100, 1),
    } for r in rows]}


@app.post("/api/quick")
async def api_quick(req: Request):
    d = await req.json()
    result, conf = infer(d["image"])
    save("快速诊断", f"{result}（{conf * 100:.1f}%）", "")
    return {"result": result, "confidence": round(conf * 100, 1)}


@app.post("/api/chat")
async def api_chat(req: Request):
    d = await req.json()
    return {"answer": rag(d["question"])}


@app.get("/api/records")
def api_records():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT id,time,type,content,detail FROM records ORDER BY id DESC LIMIT 100").fetchall()
    conn.close()
    return {"records": [{"id": r[0], "time": r[1], "type": r[2], "content": r[3], "detail": r[4]} for r in rows]}


@app.get("/api/stats")
def api_stats():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    total = c.execute("SELECT COUNT(*) FROM records WHERE type='AI诊断'").fetchone()[0]
    pneu = c.execute("SELECT COUNT(*) FROM records WHERE type='AI诊断' AND content LIKE '%肺炎%'").fetchone()[0]
    qa = c.execute("SELECT COUNT(*) FROM records WHERE type='RAG问答'").fetchone()[0]
    quick = c.execute("SELECT COUNT(*) FROM records WHERE type='快速诊断'").fetchone()[0]
    pat = c.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    conn.close()
    return {
        "total": total, "pneumonia": pneu, "qa": qa, "quick": quick, "patients": pat,
        "normal": total - pneu, "rate": round(pneu / total * 100, 1) if total else 0,
    }


@app.get("/api/patients")
def api_patients():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT id,name,age,gender,note,time FROM patients ORDER BY id DESC").fetchall()
    conn.close()
    return {"patients": [{"id": r[0], "name": r[1], "age": r[2], "gender": r[3], "note": r[4], "time": r[5]} for r in rows]}


@app.post("/api/patients")
async def api_add_patient(req: Request):
    d = await req.json()
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO patients (name,age,gender,note,time) VALUES (?,?,?,?,?)",
        (d.get("name", ""), d.get("age", ""), d.get("gender", ""), d.get("note", ""),
         datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()
    return {"ok": True}


@app.get("/api/patient/{pid}")
def api_patient_detail(pid: int):
    """患者详情：基本信息 + 历次检查 + 与上一次的对比说明"""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT id,name,age,gender,note,time FROM patients WHERE id=?", (pid,)
    ).fetchone()
    if not row:
        conn.close()
        return {"ok": False, "msg": "患者不存在"}

    rows = conn.execute(
        "SELECT id,time,result,confidence,pneumonia_prob,report FROM exams "
        "WHERE patient_id=? ORDER BY id ASC", (pid,)
    ).fetchall()
    conn.close()

    exams, prev = [], None
    for r in rows:
        prob = round(float(r[4] or 0) * 100, 1)
        if prev is None:
            compare, diff = "首次检查，无对比依据", None
        else:
            diff = round(prob - prev["pneumonia_prob"], 1)
            if abs(diff) < 5:
                compare = f"较上次基本持平（{diff:+.1f} 个百分点）"
            elif diff < 0:
                compare = f"较上次下降 {abs(diff):.1f} 个百分点"
            else:
                compare = f"较上次上升 {diff:.1f} 个百分点"
            if prev["result"] != r[2]:
                compare += f"；结论由「{prev['result']}」转为「{r[2]}」"

        item = {
            "id": r[0], "time": r[1], "result": r[2],
            "confidence": round(float(r[3] or 0) * 100, 1),
            "pneumonia_prob": prob,
            "report": r[5] or "",
            "compare": compare,
            "diff": diff,
        }
        exams.append(item)
        prev = item

    return {
        "ok": True,
        "patient": {"id": row[0], "name": row[1], "age": row[2],
                    "gender": row[3], "note": row[4], "time": row[5]},
        "count": len(exams),
        "exams": exams,
    }


@app.put("/api/patient/{pid}")
async def api_update_patient(pid: int, req: Request):
    """编辑患者档案，并同步其名下检查记录中的姓名"""
    d = await req.json()
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "UPDATE patients SET name=?, age=?, gender=?, note=? WHERE id=?",
        (d.get("name", ""), d.get("age", ""), d.get("gender", ""), d.get("note", ""), pid),
    )
    conn.execute("UPDATE exams SET patient_name=? WHERE patient_id=?", (d.get("name", ""), pid))
    conn.commit()
    conn.close()
    save("患者档案", f"编辑患者：{d.get('name', '')}")
    return {"ok": True}


@app.delete("/api/patient/{pid}")
def api_delete_patient(pid: int):
    """删除患者及其名下全部检查记录"""
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT name FROM patients WHERE id=?", (pid,)).fetchone()
    if not row:
        conn.close()
        return {"ok": False, "msg": "患者不存在"}
    name = row[0]
    n_exam = conn.execute("SELECT COUNT(*) FROM exams WHERE patient_id=?", (pid,)).fetchone()[0]
    conn.execute("DELETE FROM exams WHERE patient_id=?", (pid,))
    conn.execute("DELETE FROM patients WHERE id=?", (pid,))
    conn.commit()
    conn.close()
    save("患者档案", f"删除患者：{name}", f"同时清除 {n_exam} 条检查记录")
    return {"ok": True, "deleted_exams": n_exam}


# 静态资源（CSS / JS）
app.mount("/assets", StaticFiles(directory=os.path.join(FRONTEND_DIR, "assets")), name="assets")


if __name__ == "__main__":
    print("=" * 56)
    print("  医询 AI · 肺炎 X 光智能诊疗平台")
    print(f"  本机访问：http://127.0.0.1:{PORT}")
    print(f"  局域网访问：http://<本机IP>:{PORT}  （鸿蒙端填这个）")
    print("=" * 56)
    uvicorn.run(app, host="0.0.0.0", port=PORT)
