import json
import os

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)


class Query(BaseModel):
    metric: str
    market: str
    date_range: str
    chart_type: str


question = "Show conversion rate trend for India last 30 days in a line chart."

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {
            "role": "system",
            "content": "Extract analytics query fields. Reply only JSON with metric, market, date_range, chart_type.",
        },
        {"role": "user", "content": question},
    ],
    temperature=0,
    response_format={"type": "json_object"},
)

data = Query(**json.loads(response.choices[0].message.content))

print(data)
print("Metric:", data.metric)
print("Market:", data.market)
