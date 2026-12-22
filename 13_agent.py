import os, json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

def get_metrics(market):
    data = {
        "India": {"cac": 65.5, "conversion": 9.08},
        "UAE": {"cac": 53.13, "conversion": 15.23},
        "Saudi": {"cac": 76.42, "conversion": 10.0}
    }
    return data.get(market, {"error": "market not found"})

tools = [{"type": "function", "function": {
    "name": "get_metrics",
    "description": "Get CAC and conversion for a market",
    "parameters": {"type": "object", "properties": {"market": {"type": "string"}}, "required": ["market"]}
}}]

messages = [{"role": "user", "content": "Compare CAC of India and UAE. Which is better for scaling?"}]

for step in range(5):
    response = client.chat.completions.create(
        model="gemini-3.5-flash-lite", messages=messages, tools=tools, temperature=0)
    msg = response.choices[0].message
    if not msg.tool_calls:
        print("\nFinal answer:", msg.content)
        break
    messages.append(msg)
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        result = get_metrics(**args)
        print(f"Step {step+1}: called get_metrics({args}) -> {result}")
        messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})