import os, time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

cache = {}

def ask(question):
    if question in cache:
        print("Cache hit - no API call, cost 0")
        return cache[question]
    start = time.time()
    r = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        messages=[{"role": "user", "content": question}],
        temperature=0
    )
    answer = r.choices[0].message.content
    cache[question] = answer
    print(f"API call done in {round(time.time()-start,2)}s, tokens={r.usage.total_tokens if r.usage else 'n/a'}")
    return answer

print(ask("Explain CAC in 1 line"))
print(ask("Explain CAC in 1 line"))