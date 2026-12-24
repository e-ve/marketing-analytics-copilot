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

#to calculate the similarity of the two vectors, we can use the cosine similarity formula. The cosine similarity is calculated as the dot product of the two vectors divided by the product of their magnitudes. This gives us a measure of how similar the two vectors are, with a value between -1 and 1, where 1 means they are identical, 0 means they are orthogonal (no similarity), and -1 means they are diametrically opposed.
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
