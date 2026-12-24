import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {
            "role": "system",
            "content": "You are a marketing analyst. Answer in 2 lines.",
        },
        {"role": "user", "content": "Explain CAC."},
    ],
    temperature=0,
)
print(response)
print("************************")

for choice in response.choices:
    print(choice.message.content)

print(response.choices[0].message.content)
