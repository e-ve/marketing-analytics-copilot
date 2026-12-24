import math
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

docs = [
    "CAC increased because Meta CPM rose in India",
    "Retention improved after onboarding change",
    "CTR fell due to creative fatigue",
    "Subscription conversion dropped in UAE",
    "Football match was exciting",
]
question = "Why is acquisition cost high?"


def embed(texts):
    r = client.embeddings.create(model="gemini-embedding-001", input=texts)
    return [x.embedding for x in r.data]


def similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb)


doc_vectors = embed(docs)
q_vector = embed([question])[0]

scores = [(similarity(q_vector, v), doc) for v, doc in zip(doc_vectors, docs)]
scores.sort(reverse=True)

print("Question:", question)
for score, doc in scores:
    print(round(score, 3), doc)

# Take the top 2 documents based on similarity scores i.e top-k=2
top_docs = [doc for score, doc in scores[:2]]

context = "\n".join(top_docs)


response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {
            "role": "system",
            "content": "Answer only from given context. If not in context, say I don't know.",
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ],
    temperature=0,
)

print("\nRAG Answer:", response.choices[0].message.content)
