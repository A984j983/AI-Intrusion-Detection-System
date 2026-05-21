from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import joblib
import io
import psycopg2
import asyncio
import shap
from pydantic import BaseModel
from openai import OpenAI

from feature_pipeline import build_features

app = FastAPI(title="APT FINAL PRO")

# ================= CORS =================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= DATABASE =================

def get_db_connection():
    return psycopg2.connect(
        dbname="apt_threat_db",
        user="postgres",
        password="1234",
        host="localhost",
        port="5432"
    )

def save_to_db(probabilities):
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        for p in probabilities[:20]:
            severity = (
                "CRITICAL" if p > 0.8 else
                "HIGH" if p > 0.5 else
                "MEDIUM" if p > 0.2 else
                "LOW"
            )

            cur.execute("""
                INSERT INTO attacks (attack_type, probability, severity, mitre_id, src_ip)
                VALUES (%s, %s, %s, %s, %s)
            """, ("APT", float(p), severity, "T1498", "unknown"))

        conn.commit()
        cur.close()
        conn.close()

    except Exception as e:
        print("DB ERROR:", e)

async def async_save(probs):
    await asyncio.to_thread(save_to_db, probs)

# ================= MODEL =================

pipeline = joblib.load("pipeline.pkl")
model = pipeline["model"]
feature_list = pipeline["features"]
threshold = pipeline.get("threshold", 0.3)

explainer = shap.TreeExplainer(model)

print("✅ Model loaded")

# ================= LLM (GPT) =================

client = OpenAI()

SYSTEM_PROMPT = """
Ты SOC аналитик по кибербезопасности (APT, сетевые атаки).

Объясняй результат анализа ПРОСТО и ПОНЯТНО.

Правила:
- 2-3 предложения максимум
- без воды
- четко: есть угроза или нет
- укажи уровень риска (LOW/MEDIUM/HIGH/CRITICAL)
- коротко объясни причину

Не пиши теорию.
"""

async def fast_llm(prompt):
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            max_tokens=120,
            temperature=0.2
        )

        return response.choices[0].message.content

    except Exception as e:
        print("LLM ERROR:", e)
        return "Анализ выполнить не удалось."

# ================= FRONT =================

@app.get("/")
def front():
    return FileResponse("frontend.html")

# ================= HISTORY =================

@app.get("/history_db")
def history_db():
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute("""
            SELECT timestamp, attack_type, probability, severity, mitre_id, src_ip
            FROM attacks
            ORDER BY timestamp DESC
            LIMIT 50
        """)

        rows = cur.fetchall()

        return [{
            "timestamp": str(r[0]),
            "attack_type": str(r[1]),
            "probability": float(r[2]) if r[2] else 0.0,
            "severity": str(r[3]),
            "mitre": str(r[4]),
            "ip": str(r[5])
        } for r in rows]

    except Exception as e:
        return {"error": str(e)}

# ================= PREDICT =================

@app.post("/predict_csv")
async def predict(file: UploadFile = File(...)):

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents), encoding="latin1")

        if df.empty:
            return {"error": "Empty CSV"}

        df = df.head(2000)

        features = build_features(df)
        features = features.replace([np.inf, -np.inf], 0).fillna(0)
        features = features.reindex(columns=feature_list, fill_value=0)

        probs = model.predict_proba(features)[:, 1]

        asyncio.create_task(async_save(probs))

        attack_ratio = float(np.mean(probs > threshold))
        max_threat = float(np.max(probs))
        avg_threat = float(np.mean(probs))

        if attack_ratio > 0.25:
            alert_level = "CRITICAL"
        elif attack_ratio > 0.1:
            alert_level = "HIGH"
        elif attack_ratio > 0.03:
            alert_level = "MEDIUM"
        else:
            alert_level = "LOW"

        top_idx = np.argsort(probs)[-15:][::-1]

        top_windows = [
            {"window": int(i), "probability": float(probs[i])}
            for i in top_idx
        ]

        # ================= SHAP =================
        shap_data = []
        try:
            sample = features[:30]
            shap_values = explainer.shap_values(sample)

            if isinstance(shap_values, list):
                shap_values = shap_values[1]

            mean_shap = np.mean(shap_values, axis=0)

            shap_data = [
                {"feature": f, "impact": float(v)}
                for f, v in zip(feature_list, mean_shap)
            ]
        except:
            pass

        risk_factors = sorted(
            shap_data,
            key=lambda x: abs(x["impact"]),
            reverse=True
        )[:5]

        stats = {
            "avg_probability": avg_threat,
            "max_probability": max_threat,
            "std_probability": float(np.std(probs))
        }

        history = [
            {"window": int(i), "probability": float(probs[i])}
            for i in top_idx
        ]

        # ================= УМНЫЙ PROMPT =================

        prompt = f"""
Анализ сетевого трафика:

Средняя вероятность атаки: {avg_threat:.2f}
Максимальная вероятность: {max_threat:.2f}
Доля подозрительного трафика: {attack_ratio:.2f}
Уровень тревоги системы: {alert_level}

Топ факторы риска:
{risk_factors[:3]}

Сделай вывод.
"""

        llm_text = await fast_llm(prompt)

        return {
            "attack_ratio": attack_ratio,
            "alert_level": alert_level,
            "threshold_used": float(threshold),
            "max_threat": max_threat,
            "avg_threat": avg_threat,
            "timeline": probs.tolist(),
            "top_risk_windows": top_windows,
            "risk_factors": risk_factors,
            "shap_explain": shap_data,
            "traffic_stats": stats,
            "ai_summary": llm_text,
            "history": history
        }

    except Exception as e:
        return {"error": str(e)}

# ================= LLM SUMMARY =================

@app.post("/llm_summary")
async def llm_summary(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents), encoding="latin1")

        df = df.head(1000)

        result = await fast_llm("Дай краткий анализ сетевого трафика и выяви аномалии")

        return {"llm_summary": result}

    except Exception as e:
        return {"error": str(e)}

# ================= CHAT =================

class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
async def chat(req: ChatRequest):
    prompt = f"""
Пользователь спрашивает: {req.message}

Ответь как SOC аналитик кратко и по делу.
"""
    result = await fast_llm(prompt)
    return {"answer": result}