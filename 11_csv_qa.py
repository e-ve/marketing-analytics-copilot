import os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

df = pd.read_csv("sample_data_day_3.csv")
df["cac"] = df["spend"] / df["subscriptions"]
df["conversion"] = df["subscriptions"] / df["installs"] * 100

# Pandas does maths: summary by market
summary = df.groupby("market").agg(
    total_spend=("spend", "sum"),
    total_subs=("subscriptions", "sum"),
    avg_cac=("cac", "mean"),
    avg_conversion=("conversion", "mean")
).round(2)
print(summary)

#question = "Which market has highest CAC and what should we do?"
question = input("Ask your question: ")
response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {"role": "system", "content": "You are a marketing analyst. Answer in 3 lines using only given numbers."},
        {"role": "user", "content": f"Data summary:\n{summary.to_string()}\n\nQuestion: {question}"}
    ],
    temperature=0
)
print("\nAnswer:", response.choices[0].message.content)