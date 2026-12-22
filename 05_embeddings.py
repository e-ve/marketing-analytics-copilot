import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

texts = [
    "CAC increased in India",
    "Acquisition cost went up",
    "User retention improved",
    "Football match was exciting"
]

response = client.embeddings.create(
    model="gemini-embedding-001",
    input=texts
)

for text, item in zip(texts, response.data):
    print(text)
    print("Numbers count:", len(item.embedding))
    print("First 5 numbers:", item.embedding[:5])
    print()