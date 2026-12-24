import json
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)


def get_campaign_metrics(market, days):
    return {
        "market": market,
        "days": days,
        "spend": 10000,
        "installs": 2000,
        "subscriptions": 200,
        "cac": 50,
    }


def get_funnel(market, days):
    return {
        "market": market,
        "days": days,
        "visits": 5000,
        "signups": 1000,
        "paid": 200,
    }


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_campaign_metrics",
            "description": "Get spend, installs, subscriptions, CAC for a market",
            "parameters": {
                "type": "object",
                "properties": {
                    "market": {"type": "string"},
                    "days": {"type": "integer"},
                },
                "required": ["market", "days"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_funnel",
            "description": "Get visits, signups, paid users funnel for a market",
            "parameters": {
                "type": "object",
                "properties": {
                    "market": {"type": "string"},
                    "days": {"type": "integer"},
                },
                "required": ["market", "days"],
            },
        },
    },
]

messages = [
    {"role": "user", "content": "How is funnel performing in India last 7 days?"}
]

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite", messages=messages, tools=tools, temperature=0
)

tool_call = response.choices[0].message.tool_calls[0]
print("Model chose:", tool_call.function.name)
print("Arguments:", tool_call.function.arguments)

args = json.loads(tool_call.function.arguments)
result = (
    get_funnel(**args)
    if tool_call.function.name == "get_funnel"
    else get_campaign_metrics(**args)
)
print("Function result:", result)

messages.append(response.choices[0].message)
messages.append(
    {"role": "tool", "tool_call_id": tool_call.id, "content": json.dumps(result)}
)

final = client.chat.completions.create(
    model="gemini-3.5-flash-lite", messages=messages, temperature=0
)
print("\nInsight:", final.choices[0].message.content)
