import os

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

df = pd.read_csv("sample_data.csv")
df["cac"] = df["spend"] / df["subscriptions"]
df["conversion"] = df["subscriptions"] / df["installs"] * 100
print(df)

summary = df.to_string(index=False)
print(summary)
print("*****")
response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {
            "role": "system",
            "content": "You are a marketing analyst. Give 3-line insight: what changed, why it matters, next action. Use only given numbers.",
        },
        {"role": "user", "content": f"Campaign data:\n{summary}"},
    ],
    temperature=0,
)
print("\nInsight:\n", response.choices[0].message.content)
