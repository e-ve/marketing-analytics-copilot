import os, time, logging
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
logging.basicConfig(filename="app.log", level=logging.INFO, format="%(asctime)s %(message)s")

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)
app = FastAPI(title="Marketing Analytics Copilot API")

class AskRequest(BaseModel):
    question: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(req: AskRequest):
    start = time.time()
    df = pd.read_csv("sample_data_day_3.csv")
    df["cac"] = df["spend"] / df["subscriptions"]
    df["conversion"] = df["subscriptions"] / df["installs"] * 100
    summary = df.groupby("market").agg(
        total_spend=("spend", "sum"), total_subs=("subscriptions", "sum"),
        avg_cac=("cac", "mean"), avg_conversion=("conversion", "mean")
    ).round(2)

    response = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        messages=[
            {"role": "system", "content": "You are a marketing analyst. Answer in 3 lines using only given numbers."},
            {"role": "user", "content": f"Data:\n{summary.to_string()}\n\nQuestion: {req.question}"}
        ],
        temperature=0
    )
    latency = round(time.time() - start, 2)
    logging.info(f"question={req.question} latency={latency}")
    return {
        "question": req.question,
        "answer": response.choices[0].message.content,
        "latency_seconds": latency
    }