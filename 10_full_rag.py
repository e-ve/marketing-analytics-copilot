import os, math
from dotenv import load_dotenv
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

text = """
CAC increased in India because Meta CPM rose 30 percent in December.
Creative fatigue also reduced CTR from 1.2 percent to 0.8 percent.
Retention improved after new onboarding flow launched in November.
Subscription conversion dropped in UAE due to payment failures.
Experiment results showed new paywall increased conversion by 12 percent.
"""

splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=20)
chunks = splitter.split_text(text)

def embed(texts):
    r = client.embeddings.create(model="gemini-embedding-001", input=texts)
    return [x.embedding for x in r.data]

def similarity(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(y*y for y in b)))

#question = "What did paywall experiment show?"
question = "What happened to CTR and why?"
chunk_vectors = embed(chunks)
q_vector = embed([question])[0]
scores = sorted([(similarity(q_vector, v), c) for v, c in zip(chunk_vectors, chunks)], reverse=True)

context = "\n".join([c for s, c in scores[:2]])
print("Top chunks:\n", context)

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {"role": "system", "content": "Answer only from context. If not in context, say I don't know."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
    ],
    temperature=0
)
print("\nAnswer:", response.choices[0].message.content)