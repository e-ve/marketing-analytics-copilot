import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

question = "Why is CAC high?"
candidates = [
    "CTR fell due to creative fatigue",
    "CAC increased because Meta CPM rose in India",
    "Retention improved after onboarding change"
]

for doc in candidates:
    r = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        messages=[{"role": "user", "content": f"Rate relevance 0-10, reply only number.\nQuestion: {question}\nDocument: {doc}"}],
        temperature=0
    )
    print(r.choices[0].message.content.strip(), doc)