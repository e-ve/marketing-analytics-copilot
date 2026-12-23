#docs = [
#    "CAC increased because Meta CPM rose in India",
#    "Acquisition cost went up due to competition",
#    "Retention improved after onboarding change",
#    "CTR fell due to creative fatigue"
#]
#question = "CAC high why"
#q_words = set(question.lower().split())
#
#for doc in docs:
#    doc_words = set(doc.lower().split())
#    keyword_score = len(q_words & doc_words) / len(q_words)
#    print(round(keyword_score, 2), doc)


import os, math
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

docs = [
    "CAC increased because Meta CPM rose in India",
    "Acquisition cost went up due to competition",
    "Retention improved after onboarding change",
    "CTR fell due to creative fatigue"
]
question = "CAC high why"
q_words = set(question.lower().split())

def embed(texts):
    r = client.embeddings.create(model="gemini-embedding-001", input=texts)
    return [x.embedding for x in r.data]

def similarity(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(y*y for y in b)))

doc_vectors = embed(docs)
q_vector = embed([question])[0]

results = []
for doc, vec in zip(docs, doc_vectors):
    keyword = len(q_words & set(doc.lower().split())) / len(q_words)
    semantic = similarity(q_vector, vec)
    hybrid = 0.5 * keyword + 0.5 * semantic
    results.append((hybrid, keyword, semantic, doc))

for hybrid, keyword, semantic, doc in sorted(results, reverse=True):
    print(f"hybrid={hybrid:.2f} keyword={keyword:.2f} semantic={semantic:.2f} | {doc}")