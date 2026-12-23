# Marketing Analytics Copilot — The Complete Book
### Full Code, Theory, and Interview Guide: Day 1 to Deployment

**Author:** Chandan Kumar Panda
**Project:** Marketing Analytics Copilot
**GitHub:** https://github.com/e-ve/marketing-analytics-copilot
**Live app:** https://chandan-p.streamlit.app/
**Stack:** Python · Gemini API (free) · pandas · LangChain text splitters · LangGraph · FastAPI · Streamlit · Docker
**Chat model:** `gemini-3.5-flash-lite` · **Embedding model:** `gemini-embedding-001`
**Machine:** Windows laptop, VS Code, PowerShell

> How to read this book: Read it once, top to bottom, slowly. Every chapter has the same structure — full code first, then what the code does line by line in simple English, the theory behind it, why we do it and its impact in a real job, the actual input and output you saw, the errors you faced and their fixes, and finally how to explain it in an interview. If you understand the "Why / Impact" and "Interview explanation" of every chapter, you can talk about this project confidently in any GenAI Analytics interview.

---

## Table of Contents

**Part 0 — Foundations**
- Chapter 0.1: What is an LLM? Tokens, Temperature, Hallucination
- Chapter 0.2: Setup — Python, venv, .env, Git, GitHub (and every error you hit)

**Part 1 — Day 1: Talking to a Model**
- Chapter 1: `01_first_call.py` — Your First API Call
- Chapter 2: `02_structured_output.py` — Structured Output (JSON)
- Chapter 3: `03_function_calling.py` — Function Calling (Tools)
- Chapter 4: `04_insight_generator.py` + `sample_data.csv` — Pandas Maths, Model Words

**Part 2 — Day 2: Meaning as Numbers**
- Chapter 5: `05_embeddings.py` — Embeddings
- Chapter 6: `06_chroma_search.py` — Similarity Search in Pure Python
- Chapter 7: `07_rag.py` — RAG, Your First Retrieval-Augmented Generation

**Part 3 — Day 3: Chunking and Full RAG**
- Chapter 8: `08_chunking.py` — Naive Chunking and Its Bug
- Chapter 9: `09_langchain_chunking.py` — LangChain Text Splitter
- Chapter 10: `10_full_rag.py` — The Complete RAG Pipeline

**Part 4 — Day 4: Project 1, CSV Question Answering**
- Chapter 11: `11_csv_qa.py` — Ask Your CSV in English

**Part 5 — Day 5: Evaluation and a Real UI**
- Chapter 12: `12_evaluation.py` — Evaluation, Catching Silent Failures
- Chapter 13: `app.py` — Streamlit Web App

**Part 6 — Day 6: Agents and Experimentation**
- Chapter 14: `13_agent.py` — The Agent Loop
- Chapter 15: `14_experiment_agent.py` — A/B Test Decision Agent

**Part 7 — Day 7: LangGraph and Guardrails**
- Chapter 16: `15_langgraph.py` — LangGraph Flowchart Agents
- Chapter 17: Guardrails Snippet — Refusing Off-Topic Questions

**Part 8 — Production: API, Logging, Advanced RAG**
- Chapter 18: `api.py` — FastAPI Backend with Logging and Latency
- Chapter 19: `16_hybrid_search.py` — Hybrid Keyword + Semantic Search
- Chapter 20: `17_rerank.py` — Reranking
- Chapter 21: `18_caching.py` — Caching and Cost Tracking

**Part 9 — Packaging and Deployment**
- Chapter 22: `Dockerfile` and `.dockerignore`
- Chapter 23: `requirements.txt`
- Chapter 24: Deploying to Streamlit Cloud (and the Secrets Fix)

**Part 10 — The Whole Picture**
- Chapter 25: Architecture — How All Pieces Connect
- Chapter 26: Production Checklist
- Chapter 27: Interview Q&A with Model Answers
- Chapter 28: Glossary
- Chapter 29: Resume Bullets, Pitch, and Next Steps

---

# Part 0 — Foundations

## Chapter 0.1: What is an LLM? Tokens, Temperature, Hallucination

### What this chapter does
No code. This is the theory that makes every later chapter make sense. Read it once; return to it before interviews.

### Theory

**LLM (Large Language Model).** A model trained on a huge amount of text to predict the next piece of text, then instruction-tuned so it follows instructions like "answer in 2 lines" or "reply only in JSON". When you chat with ChatGPT or Gemini, you are sending text and receiving predicted text. Everything in this book is built on that one ability, used cleverly.

**Token.** The model does not read letters or whole words; it reads tokens — pieces of words, roughly 4 characters of English each. "Marketing" might be 2 tokens, "CAC" might be 1. Two things are measured in tokens: **cost** (you pay per token in and out) and **context window** (the maximum tokens the model can see at once — your prompt plus its answer must fit). When your caching lesson printed `tokens=32`, that was the size of that one exchange.

**System prompt vs user prompt.** Every chat call sends a list of messages. The **system** message sets the rules and persona: "You are a marketing analyst. Answer in 3 lines using only given numbers." The **user** message is the actual question. Later, two more roles appear: **assistant** (the model's own previous reply, including tool calls) and **tool** (the result of a function your code ran). The agent loop in Chapter 14 is just these four roles taking turns.

**Temperature.** Controls randomness. Temperature 0 means the model almost always picks the most likely next token — stable, repeatable answers. High temperature (0.8–1.0) means more variety and creativity. For analytics, extraction, and decisions, always use temperature 0: you want the same correct answer every time, not a creative one. Every script in this project uses `temperature=0`, and that is a deliberate, interview-worthy choice.

**Hallucination.** The model confidently stating something wrong. It happens because the model predicts plausible text, not verified facts. Almost every technique in this book exists to fight hallucination:
- Temperature 0 (less randomness)
- Structured output (fixed format, validated by Pydantic)
- Function calling (real data from your code, not model memory)
- Pandas doing maths (exact calculation, model only explains)
- RAG (answer only from retrieved documents, else "I don't know")
- Guardrails (refuse off-topic or out-of-context questions)
- Evaluation (test set that catches wrong answers before users do)

**Prompt engineering.** Writing instructions the model can follow reliably: clear task, clear output format, constraints ("only given numbers", "3 lines"), and sometimes examples (few-shot prompting). Your system prompts throughout this project are small but well-formed examples.

**Prompting vs RAG vs fine-tuning.** Prompting is fastest and needs no training. RAG gives the model your private or fresh knowledge at question time. Fine-tuning retrains the model itself to change style or behaviour — expensive, needs data, and is the last resort. The rule you learned: **prompt first, RAG for knowledge, fine-tune last.** Interviewers love asking this.

### Why / Impact in a real job
Every GenAI feature in a company is an LLM call wrapped in engineering: format control, data access, safety, cost, and testing. A candidate who only knows "prompting" is a user. A candidate who can explain tokens, temperature, hallucination controls, and when to use RAG vs fine-tuning is a builder. That difference is exactly what this project demonstrates.

### Interview explanation
"An LLM predicts tokens; cost and context are measured in tokens. I use temperature 0 for analytics so answers are stable. Hallucination is the main risk, so my project layers controls: structured output, function calling for real data, pandas for exact maths, RAG with answer-only-from-context, guardrails, and an evaluation test set. I chose prompting plus RAG over fine-tuning because the knowledge changes often and fine-tuning would be slower and more expensive for no accuracy gain."

---

## Chapter 0.2: Setup — Python, venv, .env, Git, GitHub

### What you did
You created the project folder `marketing-analytics-copilot` on your Windows laptop, opened it in VS Code, created a virtual environment, installed libraries, stored your API key safely, and pushed the project to GitHub at https://github.com/e-ve/marketing-analytics-copilot.

### The commands, and what each does

```powershell
python --version
python -m venv venv
venv\Scripts\activate
pip install openai pydantic python-dotenv pandas
```

- `python --version` — checks Python is installed and which version. Your first error was here (see below).
- `python -m venv venv` — creates a folder named `venv` containing a private copy of Python for this project only. **Why:** different projects need different library versions; a venv stops them fighting. It also makes `requirements.txt` meaningful later.
- `venv\Scripts\activate` — switches your terminal into that private Python. Your prompt then starts with `(venv)`. Every `pip install` after this goes into the project, not your whole computer. On Windows the path uses backslashes and `Scripts`; on Mac/Linux it would be `source venv/bin/activate`.
- `pip install ...` — downloads libraries: `openai` (the client library you use to talk to Gemini), `pydantic` (data validation for structured output), `python-dotenv` (reads your `.env` file), `pandas` (data tables and maths).

Later installs followed the same pattern: `langchain-text-splitters`, `streamlit`, `langgraph`, `fastapi`, `uvicorn`. The safe form is `python -m pip install <name>` — it guarantees the library installs into the same Python that will run your file.

### The two safety files

`.env` — holds your secret key, one line, never shared:
```
GEMINI_API_KEY=your-key-here
```

`.gitignore` — tells Git which files to never upload:
```
.env
venv/
__pycache__/
app.log
```

**Why this matters:** An API key on GitHub is a leaked password — strangers can use your quota and billing. The habit you built — create `.gitignore` before first commit, and check `git status` to confirm `.env` is NOT listed — is a real production security practice. You did this check before every push.

### Git and GitHub

```powershell
git init
git add .
git status
git config --global user.name "Chandan Kumar Panda"
git config --global user.email "chandan.kum.panda@gmail.com"
git commit -m "Day 1 GenAI basics"
git branch -M main
git remote add origin https://github.com/e-ve/marketing-analytics-copilot.git
git push -u origin main
```

- `git init` — starts version tracking in the folder.
- `git add .` — stages all files (except `.gitignore` ones) for the next commit.
- `git status` — shows what will be committed. Your safety check: `.env` and `venv/` must not appear. In your first status, only `.gitignore`, the four Python files, `README.md`, `list_models.py`, and `sample_data.csv` appeared — perfect.
- `git commit -m "..."` — saves a snapshot with a message describing the change. Your commit history ("Day 1 GenAI basics", "Day 2 embeddings and RAG", "FastAPI API with logging"...) tells the learning story to anyone viewing the repo.
- `git branch -M main` — names the main branch `main` (GitHub's default).
- `git remote add origin <url>` — connects your local folder to the GitHub repo.
- `git push -u origin main` — uploads. First time, a browser window opened for GitHub authentication; you authorized it, and the push completed.

### Errors you faced and fixes

1. **`Python was not found; run without arguments to install from the Microsoft Store`** — Windows shortcut blocking Python. Fix path: try `py --version`; if that fails, install from python.org and tick **"Add python.exe to PATH"** during installation, then reopen VS Code. PATH is the list of folders Windows searches when you type a command name.
2. **`venv/Scripts/activate cannot be loaded because running scripts is disabled`** — PowerShell security policy. Fix once: `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, press Y. This allows your own scripts to run.
3. **`git : The term 'git' is not recognized`** — Git not installed. Fix: install from git-scm.com/download/win with defaults, close and reopen VS Code, verify with `git --version`.
4. **OpenAI 429: "You have no credits remaining"** — Your code was correct; the OpenAI API simply is not free. Decision: switch to the **free Gemini API** from aistudio.google.com. This worked because Gemini offers an OpenAI-compatible endpoint — same `openai` library, same code shape, only three things change: the key, the `base_url`, and the model name. This is why your learning transfers to any provider.
5. **404 Not Found on `gemini-2.5-flash`, then `gemini-2.0-flash`** — Those models were closed/retired for new keys. Fix: use `gemini-3.5-flash-lite`, which worked immediately. Lesson: model names change; a 404 from an AI API usually means "model name wrong or retired", not "your code is broken". Embeddings use `gemini-embedding-001`.

### Why / Impact in a real job
Setup, environments, secrets, and version control are the unglamorous foundation every production GenAI project stands on. Interviewers probe this: "How do you manage API keys?" (`.env` + `.gitignore`, secrets manager in cloud), "How do you reproduce your environment?" (venv + `requirements.txt`), "Show me your GitHub" (public repo, clean commits, README). You now have good answers to all three.

### Interview explanation
"I work in a Python venv per project, keep keys in `.env` excluded by `.gitignore`, and verify with `git status` before every push. I started on OpenAI, hit the paid-credits limit, and switched to Gemini's free tier through its OpenAI-compatible endpoint — same client code, different base URL and model — which also taught me to keep provider details configurable rather than hard-coded."

---

# Part 1 — Day 1: Talking to a Model

## Chapter 1: `01_first_call.py` — Your First API Call

### Full code
```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {"role": "system", "content": "You are a marketing analyst. Answer in 2 lines."},
        {"role": "user", "content": "Explain CAC."}
    ],
    temperature=0
)

print(response.choices[0].message.content)
```

Run it:
```powershell
python 01_first_call.py
```

### What this code does, line by line
- `import os` — brings in Python's operating-system module, used here to read environment variables.
- `from dotenv import load_dotenv` — imports the function that reads your `.env` file.
- `from openai import OpenAI` — imports the client class. Despite the name, you are using it to talk to Gemini, because Gemini speaks the same API language.
- `load_dotenv()` — loads `GEMINI_API_KEY` from `.env` into the environment, so the next line can read it. Without this, `os.getenv` returns `None` and you get a "Missing credentials" error — exactly the error that later appeared on Streamlit Cloud (Chapter 24).
- `client = OpenAI(api_key=..., base_url=...)` — creates the connection object. `api_key` proves who you are; `base_url` says where to send requests. For OpenAI itself you would omit `base_url` and use an OpenAI key — that is the only difference between providers in this project.
- `client.chat.completions.create(...)` — sends one chat request and waits for the reply.
- `model="gemini-3.5-flash-lite"` — which model answers. "Flash-lite" means small, fast, cheap — right for learning and for high-volume simple tasks.
- `messages=[...]` — the conversation: a system message setting role and format ("marketing analyst, 2 lines"), then the user message with the actual question.
- `temperature=0` — stable, repeatable answer (Chapter 0.1).
- `response.choices[0].message.content` — digs the reply text out of the response object: first choice, its message, its text content. `print` shows it.

### Theory behind it
An **API call** is your code typing to the model instead of you typing in a browser. You send model name + messages; you receive text + usage information (tokens). The system/user split is the basic control surface of every LLM application: system = permanent rules, user = this request's input.

### Why we do it / Impact in a real job
This 15-line pattern — load key, create client, send messages, read content — is the atom of every GenAI product. Chatbots, copilots, summarizers, classifiers: all are this call with different prompts, data, and wrapping. Mastering it, including provider switching, is the entry ticket to GenAI developer work.

### Input → Output example
Input question: "Explain CAC." with a 2-line analyst system prompt.
Output you saw: a short two-line definition of Customer Acquisition Cost — proof the full chain (key, network, model, parsing) worked. Later, the same call in the caching lesson returned: "**CAC (Customer Acquisition Cost)** is the total cost—including marketing and sales expenses—required to acquire a new customer." using 32 tokens.

### Common errors faced and fix
- **429 no credits (OpenAI version):** switch provider to free Gemini, as you did.
- **404 model not found:** model name retired/wrong; use `gemini-3.5-flash-lite`.
- **Missing credentials:** `.env` not loaded or key name misspelled; check `load_dotenv()` runs before `os.getenv`, and the name in `.env` matches exactly (`GEMINI_API_KEY`).

### Interview explanation
"My first step was a minimal chat completion: key from `.env`, OpenAI-compatible client pointed at Gemini, system prompt fixing persona and length, temperature 0 for stability. I deliberately kept provider settings — key, base URL, model — in configuration, so switching providers is a three-line change, which I proved by moving from OpenAI to Gemini when credits ran out."

---

## Chapter 2: `02_structured_output.py` — Structured Output (JSON)

### Full code
```python
import os, json
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

class Query(BaseModel):
    metric: str
    market: str
    date_range: str
    chart_type: str

question = "Why did CAC rise last week in UAE?"

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {"role": "system", "content": "Extract analytics query fields. Reply only JSON with metric, market, date_range, chart_type."},
        {"role": "user", "content": question}
    ],
    temperature=0,
    response_format={"type": "json_object"}
)

data = Query(**json.loads(response.choices[0].message.content))
print(data)
print("Metric:", data.metric)
print("Market:", data.market)
```

### What this code does, line by line
- Imports as before, plus `json` (parse JSON text into a Python dictionary) and `BaseModel` from Pydantic (define and validate data shapes).
- `class Query(BaseModel):` with four typed fields — this is your **schema**: the exact shape you demand from the model. Each field is a string.
- `question = ...` — a natural English analytics question, the kind a manager types into a dashboard.
- The API call adds one new parameter: `response_format={"type": "json_object"}` — this forces the model to reply with valid JSON instead of a paragraph. The system prompt tells it which keys the JSON must contain.
- `json.loads(...)` — converts the model's JSON text into a Python dictionary.
- `Query(**dictionary)` — unpacks the dictionary into the Pydantic class, which **validates** it: if a field is missing or the wrong type, Pydantic raises an error immediately instead of letting bad data flow downstream.
- The prints show the whole object, then individual fields accessed like normal Python attributes: `data.metric`, `data.market`.

### Theory behind it
**Structured output** means constraining the model to reply in a fixed, machine-readable format. A paragraph is for humans; JSON is for code. The moment model output feeds another system — a SQL query builder, a chart renderer, a routing decision — you need structure plus validation. Pydantic is the validation layer: schema in code, errors caught early.

### Why we do it / Impact in a real job
This is how "English question → dashboard query" products work under the hood. The model extracts intent (metric, market, date range, chart type); deterministic code then builds the actual query. The same pattern powers classification, form filling, ticket routing, and data extraction from emails and documents across industry. It is one of the most employable GenAI skills.

### Input → Output example
You ran it with the question changed to "Show conversion rate trend for India last 30 days" and saw:
```
metric='conversion rate' market='India' date_range='last 30 days' chart_type='trend'
Metric: conversion rate
Market: India
```
English in, clean fields out — your code can now use `data.market` directly.

### Common errors faced and fix
- **Model returns JSON wrapped in markdown fences or with extra text:** the `json_object` response format prevents most of this; if parsing still fails, print the raw content first to see what actually came back.
- **Pydantic validation error:** the model omitted or renamed a field. Fix by making the system prompt list the exact field names (as done here) and keeping temperature 0.

### Interview explanation
"I used structured output with a Pydantic schema to turn English analytics questions into typed fields — metric, market, date range, chart type. The `json_object` response format forces valid JSON and Pydantic validates it, so downstream code receives trustworthy data instead of parsing paragraphs. This is the extraction layer I'd put in front of a dashboard or SQL generator."

---

## Chapter 3: `03_function_calling.py` — Function Calling (Tools)

### Full code
```python
import os, json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

def get_campaign_metrics(market, days):
    return {"market": market, "days": days, "spend": 10000, "installs": 2000, "subscriptions": 200, "cac": 50}

def get_funnel(market, days):
    return {"market": market, "days": days, "visits": 5000, "signups": 1000, "paid": 200}

tools = [
    {"type": "function", "function": {
        "name": "get_campaign_metrics",
        "description": "Get spend, installs, subscriptions, CAC for a market",
        "parameters": {"type": "object", "properties": {
            "market": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["market", "days"]}}},
    {"type": "function", "function": {
        "name": "get_funnel",
        "description": "Get visits, signups, paid users funnel for a market",
        "parameters": {"type": "object", "properties": {
            "market": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["market", "days"]}}}
]

messages = [{"role": "user", "content": "How is funnel performing in India last 7 days?"}]

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite", messages=messages, tools=tools, temperature=0)

tool_call = response.choices[0].message.tool_calls[0]
print("Model chose:", tool_call.function.name)
print("Arguments:", tool_call.function.arguments)

args = json.loads(tool_call.function.arguments)
result = get_funnel(**args) if tool_call.function.name == "get_funnel" else get_campaign_metrics(**args)
print("Function result:", result)

messages.append(response.choices[0].message)
messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": json.dumps(result)})

final = client.chat.completions.create(
    model="gemini-3.5-flash-lite", messages=messages, temperature=0)
print("\nInsight:", final.choices[0].message.content)
```

### What this code does, line by line
- Two ordinary Python functions, `get_campaign_metrics` and `get_funnel`, returning sample dictionaries. In a real job these would query BigQuery, GA4, or an internal API. The model never sees their code.
- `tools = [...]` — the **menu** you offer the model. Each tool declares a name, a description (this is how the model decides when to use it — descriptions matter), and a JSON-schema of its parameters with types and required fields.
- First API call passes `tools=tools`. Instead of answering directly, the model replies with a **tool call**: which function it wants and what arguments to pass.
- `tool_call.function.name` and `.arguments` — you read the model's choice. Arguments arrive as JSON text, so `json.loads` turns them into a dictionary.
- Your code — not the model — actually runs the chosen function with those arguments. This is the key safety point: the model proposes, your code disposes. You can validate, log, or refuse.
- `messages.append(response.choices[0].message)` — adds the model's tool-call message to the conversation history.
- `messages.append({"role": "tool", ...})` — adds the function result as a tool message, linked by `tool_call_id` so the model knows which call it answers. Result is converted to JSON text with `json.dumps`.
- Second API call sends the full conversation; now the model has real numbers and writes the final insight.

### Theory behind it
**Function calling (tool use):** the model cannot see your data, databases, or the live world. You describe available functions; the model selects one and fills arguments; your code executes; the result returns to the model for the final answer. Model = brain choosing, Python = hands doing. This single mechanism is the foundation of agents (Chapter 14) — an agent is function calling in a loop.

### Why we do it / Impact in a real job
Without tools, an LLM answers from memory and hallucinates numbers. With tools, it answers from your systems: live CAC from the warehouse, funnel from GA4, ticket status from a CRM. Every serious enterprise GenAI product — analytics copilots, support agents, internal assistants — is built this way. Clear tool descriptions and argument validation are core production skills.

### Input → Output example
Question: "How is funnel performing in India last 7 days?" Your actual output:
```
Model chose: get_funnel
Arguments: {"days":7,"market":"India"}
Function result: {'market': 'India', 'days': 7, 'visits': 5000, 'signups': 1000, 'paid': 200}

Insight: In the last 7 days in India, the funnel performance is as follows:
* Visits: 5,000
* Signups: 1,000 (Conversion rate from visits to signups: 20%)
* Paid: 200 (Conversion rate from signups to paid: 20%; overall conversion from visits to paid: 4%)
```
The model picked the funnel tool, not the metrics tool, and extracted market=India, days=7 from plain English.

### Common errors faced and fix
- **Model picks the wrong tool:** usually the descriptions are vague or overlapping. Fix descriptions first, not code.
- **Arguments wrong type (days as "7" string):** declare types in the schema as done here; validate before executing.
- **Forgetting to append the assistant tool-call message before the tool result:** the API then cannot match result to call and errors. The two appends must happen in order.

### Interview explanation
"I implemented function calling with two analytics tools — campaign metrics and funnel. The model receives tool schemas, chooses the right one from the English question, and fills arguments; my code executes the function and returns the result as a tool message for the final insight. The model never touches data directly, which keeps execution controlled and auditable — and this is the building block my agent loop later repeats."

---

## Chapter 4: `04_insight_generator.py` + `sample_data.csv` — Pandas Maths, Model Words

### The data file: `sample_data.csv` (first version)
```
date,market,spend,installs,subscriptions
2026-12-15,India,10000,2000,200
2026-12-16,India,12000,2100,190
2026-12-17,India,15000,2200,180
```
Three days of India campaign data. Note the story hidden in it: spend rising, subscriptions falling. (In Chapter 11 you expanded this file to three markets and nine rows.)

### Full code
```python
import os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

df = pd.read_csv("sample_data.csv")
df["cac"] = df["spend"] / df["subscriptions"]
df["conversion"] = df["subscriptions"] / df["installs"] * 100
print(df)

summary = df.to_string(index=False)

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {"role": "system", "content": "You are a marketing analyst. Give 3-line insight: what changed, why it matters, next action. Use only given numbers."},
        {"role": "user", "content": f"Campaign data:\n{summary}"}
    ],
    temperature=0
)
print("\nInsight:\n", response.choices[0].message.content)
```

### What this code does, line by line
- `df = pd.read_csv("sample_data.csv")` — loads the CSV into a pandas DataFrame (a table in memory).
- `df["cac"] = df["spend"] / df["subscriptions"]` — creates a new column: CAC for every row, computed exactly by pandas.
- `df["conversion"] = df["subscriptions"] / df["installs"] * 100` — conversion percentage per row, also exact.
- `print(df)` — shows the enriched table so you can verify the maths yourself before trusting the model.
- `summary = df.to_string(index=False)` — turns the table into plain text the model can read.
- The API call's system prompt enforces the insight format — what changed, why it matters, next action — and the constraint "Use only given numbers", an anti-hallucination guardrail.
- Final print shows the model's written insight.

### Theory behind it
**The golden rule of this whole project: pandas does maths, model writes words.** LLMs are unreliable calculators; they can produce a confident, wrong CAC. Deterministic code (pandas, SQL, Python formulas) computes every number; the model receives finished numbers and does what it is good at — explanation, comparison, recommendation. This division of labour is how trustworthy analytics copilots are built.

### Why we do it / Impact in a real job
Stakeholders will act on these insights — pausing campaigns, shifting budget. One hallucinated number destroys trust in the tool. Grounding every figure in computed data, and instructing the model to use only given numbers, is the difference between a demo and a product a marketing team can rely on.

### Input → Output example
Your actual run:
```
         date market  spend  installs  subscriptions        cac  conversion
0  2026-12-15  India  10000      2000            200  50.000000   10.000000
1  2026-12-16  India  12000      2100            190  63.157895    9.047619
2  2026-12-17  India  15000      2200            180  83.333333    8.181818

Insight:
 Spend rose from 10000 to 15000 while subscriptions fell from 200 to 180, causing CAC to spike from 50.00 to 83.33 and conversion to drop from 10.00% to 8.18%.
The campaign's efficiency is degrading rapidly as increased spending yields fewer subscriptions and higher acquisition costs.
Reduce spend immediately and pause the current scaling strategy until conversion rates recover.
```
Every number in the insight matches the pandas table exactly. That is grounding working.

### Common errors faced and fix
- **File not found:** run the script from the project folder so `sample_data.csv` is beside it; check the filename spelling.
- **Model inventing a number not in the table:** strengthen the system prompt ("use only given numbers"), keep temperature 0, and verify outputs during evaluation (Chapter 12).

### Interview explanation
"In the insight generator, pandas computes CAC and conversion exactly and the LLM only writes the three-line insight from those finished numbers, with a system prompt restricting it to given figures. I never let the model calculate — that separation is what makes the output trustworthy enough for budget decisions."

---

# Part 2 — Day 2: Meaning as Numbers

## Chapter 5: `05_embeddings.py` — Embeddings

### Full code
```python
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
```

### What this code does, line by line
- Client setup as before — same key, same base URL. Only the endpoint and model change.
- `texts` — four sentences chosen deliberately: two mean nearly the same thing ("CAC increased" / "Acquisition cost went up"), one is related marketing, one is unrelated (football).
- `client.embeddings.create(model="gemini-embedding-001", input=texts)` — sends all four sentences to the **embedding model** (a different model from the chat model; it does not generate text, it converts text to numbers).
- `zip(texts, response.data)` — pairs each sentence with its returned embedding, in order.
- `len(item.embedding)` — how many numbers represent one sentence: **3072** in your run.
- `item.embedding[:5]` — prints just the first five numbers, because printing all 3072 would flood the screen. The individual numbers mean nothing to a human; their pattern as a whole encodes meaning.

### Theory behind it
An **embedding** is a vector — a list of numbers — that captures the meaning of a piece of text. Texts with similar meaning get similar vectors; unrelated texts get distant vectors. This is the breakthrough that makes **semantic search** possible: searching by meaning instead of exact keywords. Keyword search for "acquisition cost" would miss a document that only says "CAC"; embedding search finds it, because the meanings are close. Two rules: use the **same embedding model** for documents and for queries, and compare vectors with a similarity measure (next chapter).

### Why we do it / Impact in a real job
Embeddings power semantic search, recommendation, clustering, duplicate detection, and — most importantly for you — RAG retrieval. Every company knowledge base, support bot, and document copilot embeds its documents. Understanding embeddings separates candidates who have "used ChatGPT" from candidates who can build retrieval systems.

### Input → Output example
Your actual output (first sentence shown; all four behaved the same way):
```
CAC increased in India
Numbers count: 3072
First 5 numbers: [0.01596028544008732, 0.004979185294359922, -0.00969505961984396, -0.06644052267074585, -0.0095197893679142]

Acquisition cost went up
Numbers count: 3072
First 5 numbers: [0.008764638565480709, 0.0025398191064596176, -0.014232072979211807, -0.0681104063987732, 0.004630195442587137]
```
Notice the first numbers of the two CAC sentences are close to each other, while "Football match was exciting" starts differently (`[0.012589776888489723, 0.012491506524384022, 0.015824094414711, ...]`). That closeness is meaning, encoded.

### Common errors faced and fix
- **Wrong model name for embeddings:** chat model names do not work on the embeddings endpoint. Use `gemini-embedding-001`.
- **Expecting readable output:** embeddings are not meant to be read; judge them by similarity scores (next chapter), not by eye.

### Interview explanation
"I used Gemini's embedding model to convert sentences into 3072-dimension vectors. Semantically similar sentences — 'CAC increased' and 'acquisition cost went up' — land close together in vector space, which enables meaning-based search instead of keyword matching. Those embeddings are the retrieval foundation of my RAG pipeline."

---

## Chapter 6: `06_chroma_search.py` — Similarity Search in Pure Python

### Background: why the file is named Chroma but contains no Chroma
The plan was to use **ChromaDB**, a vector database. Installation failed on your laptop: `ModuleNotFoundError: No module named 'chromadb'`, and `python -m pip install chromadb` failed building numpy (`metadata-generation-failed`) because your Python version was too new for the available packages. Rather than fight the environment, you implemented the same concept in pure Python with Gemini embeddings. The filename stayed. This was the right engineering call — the concept matters more than the library, and you can explain both.

### Full code
```python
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
    "Retention improved after onboarding change",
    "CTR fell due to creative fatigue",
    "Subscription conversion dropped in UAE",
    "Football match was exciting"
]
question = "Why is acquisition cost high?"

def embed(texts):
    r = client.embeddings.create(model="gemini-embedding-001", input=texts)
    return [x.embedding for x in r.data]

def similarity(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(y*y for y in b))
    return dot / (na * nb)

doc_vectors = embed(docs)
q_vector = embed([question])[0]

scores = [(similarity(q_vector, v), doc) for v, doc in zip(doc_vectors, docs)]
scores.sort(reverse=True)

print("Question:", question)
for score, doc in scores:
    print(round(score, 3), doc)
```

### What this code does, line by line
- `docs` — five small documents: four marketing facts and one irrelevant football sentence to test that search ignores it.
- `question` — deliberately avoids the word "CAC", using "acquisition cost" instead, to prove meaning-based retrieval.
- `embed(texts)` — helper that calls the embedding model and returns just the list of vectors.
- `similarity(a, b)` — **cosine similarity**: dot product of the two vectors divided by their lengths. It measures the angle between vectors: 1.0 means same direction (same meaning), 0 means unrelated. This is the standard comparison for embeddings.
- `doc_vectors = embed(docs)` — embed all documents once. In production this happens at indexing time and vectors are stored in a vector database.
- `q_vector = embed([question])[0]` — embed the question with the same model; `[0]` takes the single vector from the returned list.
- `scores = [...]` — pairs each document with its similarity to the question.
- `scores.sort(reverse=True)` — highest similarity first. This ranked list is your retrieval result.

### Theory behind it
**Vector search:** embed documents, embed the query, rank by cosine similarity, take the top-k. A **vector database** (Chroma, pgvector, Pinecone, FAISS) does exactly this, but fast, at millions of documents, with metadata filters (market, date, source) and persistence. Your pure-Python version is the same algorithm without the scale machinery — which is why you understand what the database would be doing for you.

### Why we do it / Impact in a real job
Retrieval quality decides RAG quality. If search returns the wrong documents, the model answers from wrong context no matter how good the prompt is. Knowing how similarity scoring works lets you debug retrieval — inspect scores, adjust top-k, add filters — instead of treating the vector DB as magic.

### Input → Output example
Your actual output:
```
Question: Why is acquisition cost high?
0.662 CAC increased because Meta CPM rose in India
0.583 CTR fell due to creative fatigue
0.557 Subscription conversion dropped in UAE
0.539 Retention improved after onboarding change
0.506 Football match was exciting
```
Top result is the CAC document at 0.662, even though the question never said "CAC". Football correctly ranks last.

### Common errors faced and fix
- **`ModuleNotFoundError: chromadb`** and numpy build failure: environment issue, solved by pure-Python implementation. Also learned: `python -m pip` installs into the running Python; plain `pip` may target a different one. `pip show chromadb` returning "Package(s) not found" confirmed the install never succeeded.
- **Scores all looking similar (0.50–0.66):** normal for short texts with this model; ranking order matters more than absolute values.

### Interview explanation
"ChromaDB wouldn't install on my Python version, so I implemented vector search manually: embed documents and query with the same model, rank by cosine similarity. The CAC document ranked first for 'why is acquisition cost high' without keyword overlap, proving semantic retrieval. In production I'd move this into pgvector or Chroma for scale and metadata filtering, but the algorithm is identical."

---

## Chapter 7: `07_rag.py` — RAG, Your First Retrieval-Augmented Generation

### Full code
This file is Chapter 6's code with the generation step added at the bottom — exactly how you built it (copy `06`, paste the RAG block):
```python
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
    "Retention improved after onboarding change",
    "CTR fell due to creative fatigue",
    "Subscription conversion dropped in UAE",
    "Football match was exciting"
]
question = "Why is acquisition cost high?"

def embed(texts):
    r = client.embeddings.create(model="gemini-embedding-001", input=texts)
    return [x.embedding for x in r.data]

def similarity(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(y*y for y in b))
    return dot / (na * nb)

doc_vectors = embed(docs)
q_vector = embed([question])[0]

scores = [(similarity(q_vector, v), doc) for v, doc in zip(doc_vectors, docs)]
scores.sort(reverse=True)

print("Question:", question)
for score, doc in scores:
    print(round(score, 3), doc)

top_docs = [doc for score, doc in scores[:2]]
context = "\n".join(top_docs)

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {"role": "system", "content": "Answer only from given context. If not in context, say I don't know."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
    ],
    temperature=0
)
print("\nRAG Answer:", response.choices[0].message.content)
```

### What the new code does, line by line
- `top_docs = [doc for score, doc in scores[:2]]` — take the two highest-ranked documents (**top-k = 2**). Enough context to answer, little enough to stay focused and cheap.
- `context = "\n".join(top_docs)` — glue them into one text block.
- The chat call's system prompt is the heart of RAG: **"Answer only from given context. If not in context, say I don't know."** This single instruction converts the model from a memory-based guesser into a document-based answerer.
- The user message contains both context and question, clearly labelled, so the model can distinguish evidence from ask.

### Theory behind it
**RAG = Retrieval-Augmented Generation.** Retrieve relevant documents first, then generate the answer grounded in them. Benefits: answers use your private/fresh data, hallucination drops sharply, sources can be cited, and updating knowledge means updating documents — no retraining. RAG is the most deployed GenAI architecture in companies today: support bots, internal knowledge assistants, document copilots.

### Why we do it / Impact in a real job
A marketing copilot must answer from the company's campaign history, experiment logs, and playbooks — data the model never saw in training. RAG is how that happens safely. The "say I don't know" rule is equally important commercially: a tool that admits ignorance is trusted; one that invents answers is abandoned.

### Input → Output example
Your actual output:
```
Question: Why is acquisition cost high?
0.661 CAC increased because Meta CPM rose in India
0.581 CTR fell due to creative fatigue
0.556 Subscription conversion dropped in UAE
0.538 Retention improved after onboarding change
0.504 Football match was exciting

RAG Answer: Based on the provided context, acquisition cost (CAC) is high because Meta CPM rose in India.
```
The answer came from your document, not the model's imagination.

### Common errors faced and fix
- **`NameError: name 'scores' is not defined`** — you initially pasted only the new RAG block into an empty file. Fix: the file needs the full retrieval code first, then the generation block. Lesson: when extending a script, copy the whole working file, then append.

### Interview explanation
"My first RAG flow retrieves the top two documents by embedding similarity and prompts the model to answer only from that context, refusing otherwise. That grounding is what makes answers traceable to source documents instead of model memory — the core requirement for any enterprise knowledge assistant."

---

# Part 3 — Day 3: Chunking and Full RAG

## Chapter 8: `08_chunking.py` — Naive Chunking and Its Bug

### Full code
```python
text = """
CAC increased in India because Meta CPM rose 30 percent in December.
Creative fatigue also reduced CTR from 1.2 percent to 0.8 percent.
Retention improved after new onboarding flow launched in November.
Subscription conversion dropped in UAE due to payment failures.
Experiment results showed new paywall increased conversion by 12 percent.
"""

# Simple chunking: split by sentence, group 2 sentences per chunk
sentences = [s.strip() for s in text.strip().split(".") if s.strip()]
chunks = []
for i in range(0, len(sentences), 2):
    chunk = ". ".join(sentences[i:i+2]) + "."
    chunks.append(chunk)

for i, chunk in enumerate(chunks, 1):
    print(f"Chunk {i}: {chunk}\n")
```

### What this code does, line by line
- `text` — a five-sentence campaign report, standing in for a real document (experiment log, weekly review, playbook).
- `text.strip().split(".")` — naive sentence splitting: cut wherever a full stop appears. The list comprehension strips whitespace and drops empty pieces.
- The loop steps through sentences two at a time (`range(0, len(sentences), 2)`) and joins each pair back into a chunk with `". "`, re-adding the final full stop.
- Print each chunk numbered, so you can inspect the splitting quality.

### Theory behind it
**Chunking** is cutting documents into pieces before embedding. Why: embedding a whole 50-page document produces one averaged vector that matches nothing well, and stuffing whole documents into the prompt wastes context and money. Small chunks let retrieval find the exact relevant passage. Trade-off: chunks too big carry irrelevant noise; too small lose surrounding meaning.

### Why we do it / Impact in a real job
Chunking quality is the silent driver of RAG quality. Real documents contain decimals, abbreviations, tables, and headings — naive splitting mangles them, and mangled chunks retrieve badly and answer worse. Seeing the failure yourself, in five lines, teaches why production systems use proper splitters (next chapter).

### Input → Output example
Your actual output exposed the bug beautifully:
```
Chunk 1: CAC increased in India because Meta CPM rose 30 percent in December. Creative fatigue also reduced CTR from 1.

Chunk 2: 2 percent to 0. 8 percent.
```
Splitting on "." broke "1.2 percent" and "0.8 percent" into nonsense. Chunk 2 is meaningless — embedding it would poison retrieval.

### Common errors faced and fix
- **Decimal numbers broken by period splitting** — the bug above. Fix: use a real text splitter that understands sentence boundaries (Chapter 9), or split on ". " (period + space) as a quick improvement.

### Interview explanation
"I started with naive sentence chunking and immediately hit the classic failure: splitting on periods breaks decimal numbers like 1.2 percent, producing meaningless chunks. That taught me why production RAG uses structure-aware splitters with size and overlap controls, which I adopted next with LangChain."

---

## Chapter 9: `09_langchain_chunking.py` — LangChain Text Splitter

### Install
```powershell
python -m pip install langchain-text-splitters
```

### Full code
```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
CAC increased in India because Meta CPM rose 30 percent in December.
Creative fatigue also reduced CTR from 1.2 percent to 0.8 percent.
Retention improved after new onboarding flow launched in November.
Subscription conversion dropped in UAE due to payment failures.
Experiment results showed new paywall increased conversion by 12 percent.
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=120,
    chunk_overlap=20
)

chunks = splitter.split_text(text)

for i, chunk in enumerate(chunks, 1):
    print(f"Chunk {i}: {chunk}\n")
```

### What this code does, line by line
- Import `RecursiveCharacterTextSplitter` from LangChain's splitters package — a battle-tested chunking tool.
- Same sample text as Chapter 8, so you can compare outputs directly.
- `chunk_size=120` — maximum characters per chunk. Small here because the sample is tiny; real documents often use 500–1000 characters.
- `chunk_overlap=20` — each chunk repeats the last 20 characters of the previous one. **Why:** if a key sentence sits on a boundary, overlap ensures it appears whole in at least one chunk, preserving context.
- `splitter.split_text(text)` — does the work. "Recursive" means it tries natural boundaries first (paragraphs, then sentences, then words) and only cuts mid-sentence if forced — which is why decimals survive.

### Theory behind it
Good chunking respects document structure: headings, paragraphs, sentences, in that order. Size and overlap are tuning knobs you adjust per corpus and evaluate (Chapter 12). A common starting point is 500–1000 characters with 10–20% overlap, then measure retrieval quality and iterate.

### Why we do it / Impact in a real job
Every production RAG system chunks; doing it well is a differentiator. Overlap, structure-aware splitting, and size tuning directly move answer quality metrics that product teams track. Naming these trade-offs in an interview signals hands-on experience.

### Input → Output example
Your actual output — five clean chunks, decimals intact:
```
Chunk 1: CAC increased in India because Meta CPM rose 30 percent in December.
Chunk 2: Creative fatigue also reduced CTR from 1.2 percent to 0.8 percent.
Chunk 3: Retention improved after new onboarding flow launched in November.
Chunk 4: Subscription conversion dropped in UAE due to payment failures.
Chunk 5: Experiment results showed new paywall increased conversion by 12 percent.
```

### Common errors faced and fix
- **`can't open file '09_langchain_chunking.py:'`** — a stray colon typed after the filename in the run command. Fix: `python 09_langchain_chunking.py` with no trailing punctuation. Small typos, real lesson: read error messages literally; Python told you the exact filename it tried.

### Interview explanation
"I use LangChain's RecursiveCharacterTextSplitter with explicit chunk size and overlap. It splits on natural boundaries first, so numbers and sentences stay intact, and overlap protects context at boundaries. I'd tune size and overlap against a retrieval evaluation set for a real corpus."

---

## Chapter 10: `10_full_rag.py` — The Complete RAG Pipeline

### Full code
```python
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
```

### What this code does, line by line
This chapter assembles everything: **document → chunks → embed chunks → embed question → similarity search → top-2 context → grounded answer.**
- Splitter turns the report into chunks (Chapter 9).
- `embed` and `similarity` helpers return from Chapter 6.
- `chunk_vectors = embed(chunks)` — indexing step: every chunk gets a vector.
- `q_vector = embed([question])[0]` — the question is embedded with the same model.
- `scores = sorted([...], reverse=True)` — rank chunks by cosine similarity to the question, best first. Note the compact one-line form of Chapter 6's scoring.
- `context` joins the top two chunks; printing them lets you verify retrieval before generation — a debugging habit worth keeping.
- Final chat call answers only from that context, temperature 0.

### Theory behind it
This is the canonical RAG architecture in miniature. Production versions add: document loaders (PDF, web, Confluence), a vector database for stored chunk vectors, metadata filters, hybrid search and reranking (Chapters 19–20), citations, and evaluation. The skeleton does not change.

### Why we do it / Impact in a real job
You can now build a question-answering system over any document set: experiment logs, campaign post-mortems, help centres, policy docs. That is a complete, sellable GenAI skill, and the debugging method — print retrieved chunks, check them before blaming the model — is how professionals actually fix RAG quality.

### Input → Output example
Two questions you tested. Paywall question:
```
Top chunks:
 Experiment results showed new paywall increased conversion by 12 percent.
Subscription conversion dropped in UAE due to payment failures.

Answer: The experiment results showed that the new paywall increased conversion by 12 percent.
```
CTR question:
```
Top chunks:
 Creative fatigue also reduced CTR from 1.2 percent to 0.8 percent.
Subscription conversion dropped in UAE due to payment failures.

Answer: CTR dropped from 1.2 percent to 0.8 percent due to creative fatigue.
```
Both retrieved the correct chunk first and answered from it precisely.

### Common errors faced and fix
- **Wrong chunk retrieved:** debug by printing top chunks and scores; then adjust chunk size/overlap, top-k, or add hybrid search/reranking.
- **Model answering beyond context:** keep the strict system prompt and temperature 0; evaluation (Chapter 12) catches regressions.

### Interview explanation
"My full RAG pipeline chunks documents with LangChain, embeds chunks and question with the same model, retrieves top-k by cosine similarity, and generates an answer restricted to that context. I verified retrieval separately by printing top chunks for CTR and paywall questions — both ranked the correct passage first — because in RAG, retrieval quality is answer quality."

---

# Part 4 — Day 4: Project 1, CSV Question Answering

## Chapter 11: `11_csv_qa.py` — Ask Your CSV in English

### The expanded data: `sample_data.csv` (three markets)
```
date,market,spend,installs,subscriptions
2026-12-15,India,10000,2000,200
2026-12-16,India,12000,2100,190
2026-12-17,India,15000,2200,180
2026-12-15,UAE,8000,1000,150
2026-12-16,UAE,8500,1050,160
2026-12-17,UAE,9000,1100,170
2026-12-15,Saudi,6000,800,80
2026-12-16,Saudi,6500,850,85
2026-12-17,Saudi,7000,900,90
```
Nine rows, three markets, three days each — enough to compare markets meaningfully. This is the dataset behind the live app and the API.

### Full code
```python
import os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

df = pd.read_csv("sample_data.csv")
df["cac"] = df["spend"] / df["subscriptions"]
df["conversion"] = df["subscriptions"] / df["installs"] * 100

# Pandas does maths: summary by market
summary = df.groupby("market").agg(
    total_spend=("spend", "sum"),
    total_subs=("subscriptions", "sum"),
    avg_cac=("cac", "mean"),
    avg_conversion=("conversion", "mean")
).round(2)
print(summary)

question = input("Ask your question: ")
response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {"role": "system", "content": "You are a marketing analyst. Answer in 3 lines using only given numbers."},
        {"role": "user", "content": f"Data summary:\n{summary.to_string()}\n\nQuestion: {question}"}
    ],
    temperature=0
)
print("\nAnswer:", response.choices[0].message.content)
```
As first taught, `question` was hard-coded ("Which market has highest CAC and what should we do?"); you then made it interactive with `input("Ask your question: ")` so any user can ask anything.

### What this code does, line by line
- Load CSV, add exact `cac` and `conversion` columns (Chapter 4's rule again).
- `df.groupby("market").agg(...)` — the analytical heart: group rows by market and aggregate. Named aggregations give clean column names: `total_spend` is the sum of spend, `total_subs` sum of subscriptions, `avg_cac` mean CAC, `avg_conversion` mean conversion. `.round(2)` keeps two decimals.
- `print(summary)` — verify the table before the model sees it.
- `question = input(...)` — the user types a question in English at runtime.
- The model receives the summary table plus the question, with instructions to answer in 3 lines using only given numbers.

### Theory behind it
This is **analytics copilot architecture** in its simplest form: deterministic aggregation first, language generation second. The model never sees raw rows it might miscount; it sees a small, exact summary. A more advanced version would let the model choose the aggregation (via structured output, Chapter 2, or tools, Chapter 3) — your project already contains those building blocks.

### Why we do it / Impact in a real job
Business users ask questions in English; analysts answer with tables. This pattern bridges them safely: numbers stay exact and auditable, while the explanation becomes instant and conversational. It is precisely the "GenAI Analytics" hybrid skill your target roles ask for — domain analytics plus GenAI engineering.

### Input → Output example
Your actual run:
```
        total_spend  total_subs  avg_cac  avg_conversion
market
India         37000         570    65.50            9.08
Saudi         19500         255    76.42           10.00
UAE           25500         480    53.13           15.23

Answer: Saudi has highest CAC at 76.42.
Lower total spend of 19500 to optimize acquisition costs.
Target the 255 subscribers more efficiently to improve the 10.00 conversion rate.
```
Reading the table like an analyst: Saudi is the most expensive market (CAC 76.42), UAE is the most efficient (CAC 53.13, conversion 15.23%), India sits in between with the largest spend. The model's answer matches the table.

### Common errors faced and fix
- **`python 11_csv_qa.csv`** — you typed the data file extension instead of `.py`; Python reported no such file. Fix: run `python 11_csv_qa.py`. Filename discipline sounds trivial until it costs you twenty minutes.
- **Averages vs totals confusion:** `avg_cac` here is the mean of daily CACs, not total spend ÷ total subs. Close enough for learning; in production, define metrics precisely and document them — metric definition is an analytics-leadership skill.

### Interview explanation
"The CSV copilot aggregates campaign data by market in pandas — spend, subscriptions, average CAC and conversion — then lets the LLM answer English questions from that exact summary only. Saudi had the highest CAC at 76.42 and UAE the best conversion at 15.23 percent. Keeping computation deterministic and generation grounded is what makes it safe for business users."

---

# Part 5 — Day 5: Evaluation and a Real UI

## Chapter 12: `12_evaluation.py` — Evaluation, Catching Silent Failures

### Full code
```python
# Simple evaluation: check RAG answers contain expected facts
tests = [
    {"question": "Why did CAC increase?", "expected": "Meta CPM"},
    {"question": "What happened to CTR?", "expected": "creative fatigue"},
    {"question": "What did paywall experiment show?", "expected": "12 percent"},
]

# Fake answers for learning evaluation logic first
answers = [
    "CAC increased because Meta CPM rose",
    "CTR fell due to creative fatigue",
    "Paywall increased conversion"
]

passed = 0
for test, answer in zip(tests, answers):
    ok = test["expected"].lower() in answer.lower()
    print(test["question"], "PASS" if ok else "FAIL")
    passed += ok

print(f"\nScore: {passed}/{len(tests)}")
```

### What this code does, line by line
- `tests` — a tiny **test set**: questions paired with the key fact a correct answer must contain.
- `answers` — sample answers to grade. They are hard-coded here so you learn evaluation logic without API calls; in the real version these come from your RAG pipeline.
- The loop pairs each test with its answer via `zip`, checks case-insensitively whether the expected fact appears (`in` after `.lower()` on both sides), prints PASS/FAIL, and counts passes (`passed += ok` works because `True` counts as 1).
- Final score line: passes out of total — your quality metric in one number.

### Theory behind it
**Evaluation** is systematic testing of GenAI outputs against expected facts. GenAI systems fail silently — no crash, just a wrong or incomplete answer — so without a test set you cannot know whether a prompt change, chunking change, or model swap helped or hurt. Production evaluation adds: faithfulness (is the answer supported by retrieved context?), relevance, exact-fact checks, latency and cost tracking, and sometimes **LLM-as-judge** (a model grading answers), always spot-checked by humans.

### Why we do it / Impact in a real job
Every serious GenAI team runs evaluations before deployment and monitors quality after. "How do you know your RAG works?" is a standard interview question, and most candidates have no answer. You do: a test set, expected facts, pass rate, and a failure you caught on purpose.

### Input → Output example
Your run confirmed the design: first two tests PASS, and the third **FAILs** because the answer "Paywall increased conversion" omits the expected fact "12 percent". Score 2/3. That failure is the lesson — evaluation catches incomplete answers that look fine at a glance.

### Common errors faced and fix
- **Brittle string matching:** "12%" vs "12 percent" would fail this check despite being correct. Real evaluation mixes exact checks for numbers with semantic/LLM judging for wording.
- **Tiny test set:** three questions prove the method, not the quality. Grow the set with real user questions and known failure cases.

### Interview explanation
"I built a small evaluation harness: questions with expected key facts, automatic pass/fail, and a score. It deliberately caught an incomplete paywall answer missing the 12 percent figure. In production I'd expand the test set, add faithfulness checks against retrieved context, and gate deployments on the pass rate."

---

## Chapter 13: `app.py` — Streamlit Web App

### Install
```powershell
python -m pip install streamlit
```

### Full code
```python
import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

st.title("Marketing Analytics Copilot")
st.write("Ask questions about campaign data in English")

df = pd.read_csv("sample_data.csv")
df["cac"] = df["spend"] / df["subscriptions"]
df["conversion"] = df["subscriptions"] / df["installs"] * 100
summary = df.groupby("market").agg(
    total_spend=("spend", "sum"),
    total_subs=("subscriptions", "sum"),
    avg_cac=("cac", "mean"),
    avg_conversion=("conversion", "mean")
).round(2)

st.dataframe(summary)

question = st.text_input("Your question", "Which market has highest CAC?")
if st.button("Ask"):
    response = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        messages=[
            {"role": "system", "content": "You are a marketing analyst. Answer in 3 lines using only given numbers."},
            {"role": "user", "content": f"Data:\n{summary.to_string()}\n\nQuestion: {question}"}
        ],
        temperature=0
    )
    st.write(response.choices[0].message.content)
```

Run it:
```powershell
streamlit run app.py
```

### What this code does, line by line
- Same client and pandas summary as Chapter 11 — the analytics core is unchanged; only the interface is new.
- `st.title(...)` and `st.write(...)` — render heading and description in the browser. Streamlit turns Python calls into web UI; no HTML, CSS, or JavaScript needed.
- `st.dataframe(summary)` — displays the market summary as an interactive table, so users see the exact numbers behind every answer. Transparency builds trust.
- `st.text_input("Your question", "Which market has highest CAC?")` — a text box pre-filled with a sensible default question, so first-time visitors (recruiters!) can click Ask immediately.
- `if st.button("Ask"):` — everything inside runs only when the button is clicked: one API call, then `st.write` displays the answer.
- Streamlit's model: the whole script re-runs top to bottom on each interaction. That is why the summary is recomputed each time — fine at this scale.

### Theory behind it
**Streamlit** is the fastest path from Python analysis to a shareable web app — ideal for internal tools, demos, and portfolios. It is not a replacement for a full frontend in large products, but for data/GenAI prototypes it is the industry-standard shortcut. Pairing it with FastAPI (Chapter 18) shows you understand both layers: UI for humans, API for systems.

### Why we do it / Impact in a real job
A script impresses engineers; a live link impresses everyone. Recruiters and hiring managers click, ask a question, and see value in ten seconds. Internal stakeholders similarly adopt tools they can open in a browser. Deployment (Chapter 24) turned this file into https://chandan-p.streamlit.app/.

### Input → Output example
Browser opens locally, title and summary table render, default question is pre-filled, clicking **Ask** returns the 3-line grounded answer (Saudi highest CAC, etc.). You confirmed: "yes its done".

### Common errors faced and fix
- **Port already in use / old server running:** stop with Ctrl+C in the terminal before restarting.
- **Missing credentials on Streamlit Cloud:** the deployed version of this error and its secrets fix are covered in Chapter 24.

### Interview explanation
"I wrapped the copilot in Streamlit: summary table visible for transparency, question box with a default prompt, and grounded answers on click. It's deployed live, so anyone can try it — pandas computes, the model explains, and the user sees both the numbers and the insight."

---

# Part 6 — Day 6: Agents and Experimentation

## Chapter 14: `13_agent.py` — The Agent Loop

### Full code
```python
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
```

### What this code does, line by line
- `get_metrics(market)` — one tool, backed by a dictionary of your real summary numbers. `.get` with an error default handles unknown markets gracefully instead of crashing.
- `tools` — a single-tool menu (Chapter 3's pattern, simplified).
- `messages` starts with a question that needs **two** data lookups: India and UAE. One function call is not enough — that is what forces a loop.
- `for step in range(5):` — the **agent loop**, capped at 5 iterations. The cap is a safety and cost guardrail: agents must never loop forever.
- Each iteration sends the growing conversation plus tools. If the model replies without tool calls (`if not msg.tool_calls`), it has decided it has enough information — print the final answer and `break`.
- Otherwise, append the model's tool-call message, execute every requested call, print each step for visibility, and append each result as a tool message. Then loop: the model sees results and decides the next step — another lookup, or the final comparison.

### Theory behind it
**Agent = LLM + tools + loop + state.** The pattern is called **ReAct**: Reason about what is needed, Act by calling a tool, Observe the result, repeat. Chapter 3 was one reasoning step; this chapter lets the model chain steps until the task is done. Risks to manage: infinite loops (step cap), wrong tool choices (good descriptions), runaway cost (logging, Chapter 18), and unsafe actions (human approval before anything irreversible).

### Why we do it / Impact in a real job
Real analyst questions are multi-step: compare markets, check the funnel, then the experiment, then recommend. Agents automate that investigation pattern. Companies are hiring for exactly this — but with guardrails. Showing the loop, the cap, and step logging demonstrates agent competence with production judgement.

### Input → Output example
Question: "Compare CAC of India and UAE. Which is better for scaling?" The model called `get_metrics` for each market (India CAC 65.5, UAE 53.13), then concluded UAE is better for scaling — lower CAC and higher conversion (15.23% vs 9.08%). You confirmed it worked.

### Common errors faced and fix
- **Loop never ends:** always cap steps; also break when there are no tool calls, as here.
- **Model answering without calling the tool (hallucinating numbers):** clear tool description plus temperature 0; in stricter setups you can force tool use, at the cost of flexibility.

### Interview explanation
"My agent loops function calling: the model decides which market metrics to fetch, observes results, and repeats until it can answer, with a five-step cap for safety and cost. Comparing India and UAE, it fetched both and recommended UAE for scaling based on lower CAC and higher conversion. It's the ReAct pattern with production guardrails."

---

## Chapter 15: `14_experiment_agent.py` — A/B Test Decision Agent

### Full code
```python
import math

# A/B test data
control_users, control_conv = 10000, 500   # 5%
treatment_users, treatment_conv = 10000, 560  # 5.6%

p1 = control_conv / control_users
p2 = treatment_conv / treatment_users
p = (control_conv + treatment_conv) / (control_users + treatment_users)
se = math.sqrt(p * (1-p) * (1/control_users + 1/treatment_users))
z = (p2 - p1) / se

print(f"Control: {p1*100:.2f}%")
print(f"Treatment: {p2*100:.2f}%")
print(f"Lift: {(p2-p1)/p1*100:.1f}%")
print(f"Z-score: {z:.2f}")
print("Significant" if abs(z) > 1.96 else "Not significant")

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

stats = f"Control {p1*100:.2f}%, Treatment {p2*100:.2f}%, Lift {(p2-p1)/p1*100:.1f}%, Z {z:.2f}, Significant: {abs(z)>1.96}"

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {"role": "system", "content": "You are experimentation analyst. Give decision in 3 lines: ship or not, why, risk."},
        {"role": "user", "content": stats}
    ],
    temperature=0
)
print("\nDecision:", response.choices[0].message.content)
```

### What this code does, line by line
- Test data: 10,000 users per group; control converts 500 (5.00%), treatment 560 (5.60%).
- `p1`, `p2` — conversion rate of each group.
- `p` — **pooled proportion**: overall conversion across both groups, used for the standard error under the null hypothesis (no real difference).
- `se` — **standard error** of the difference between two proportions: how much random noise to expect. Bigger samples shrink it.
- `z = (p2 - p1) / se` — the **z-score**: how many standard errors the observed difference is from zero. Bigger |z| means less likely to be luck.
- Prints show rates, relative lift ((5.6−5.0)/5.0 = 12.0%), z-score (about 1.90 for these numbers — close to, but below, the threshold), and the significance verdict: `abs(z) > 1.96` corresponds to 95% confidence. Note the honest subtlety: a 12% lift that is **not quite significant** is exactly the kind of result an experimentation analyst must not oversell.
- Then the familiar pattern: a compact `stats` string of computed facts goes to the model, whose system prompt demands a decision format — ship or not, why, risk — in 3 lines.

### Theory behind it
**A/B testing statistics:** an observed lift means nothing until you ask whether noise could explain it. The two-proportion z-test answers that. Python computes the statistics exactly; the LLM translates them into a decision narrative for stakeholders. Same golden rule as Chapter 4, now applied to experimentation — your professional home ground from Viu.

### Why we do it / Impact in a real job
This is your unfair advantage: most GenAI candidates cannot run an experiment readout, and most analysts cannot build agents. Combining both — rigorous stats plus LLM decision summary — is a credible "AI Product Analytics" story. It also prevents the classic business error of shipping on noise.

### Input → Output example
Control 5.00%, treatment 5.60%, lift 12.0%, z ≈ 1.90, verdict: **Not significant** at 95% confidence. The model's decision summary therefore recommends caution — more data or a longer run — rather than immediate shipping, with the risk stated. You confirmed the script ran and pushed it.

### Common errors faced and fix
- **Confusing relative lift with percentage points:** 5.0% → 5.6% is +0.6 percentage points and +12% relative lift. State both in real readouts.
- **Peeking and stopping early:** checking significance repeatedly inflates false positives. Predefine sample size/duration — experimentation discipline from your day job.

### Interview explanation
"The experiment agent computes a two-proportion z-test in Python — pooled proportion, standard error, z-score against the 1.96 threshold — then the LLM writes the ship decision with reasoning and risk. In my sample, a 12 percent lift at z of about 1.9 is not yet significant, so the agent correctly recommends caution. Statistics stay deterministic; language stays with the model."

---

# Part 7 — Day 7: LangGraph and Guardrails

## Chapter 16: `15_langgraph.py` — LangGraph Flowchart Agents

### Install
```powershell
python -m pip install langgraph
```

### Full code
```python
from typing import TypedDict
from langgraph.graph import StateGraph, END

class State(TypedDict):
    question: str
    market: str
    cac: float
    answer: str

def find_market(state):
    q = state["question"].lower()
    market = "UAE" if "uae" in q else "India"
    print("Node1 market:", market)
    return {"market": market}

def get_cac(state):
    data = {"India": 65.5, "UAE": 53.13}
    cac = data[state["market"]]
    print("Node2 CAC:", cac)
    return {"cac": cac}

def make_answer(state):
    answer = f"{state['market']} CAC is {state['cac']}"
    print("Node3 answer:", answer)
    return {"answer": answer}

graph = StateGraph(State)
graph.add_node("find_market", find_market)
graph.add_node("get_cac", get_cac)
graph.add_node("make_answer", make_answer)
graph.set_entry_point("find_market")
graph.add_edge("find_market", "get_cac")
graph.add_edge("get_cac", "make_answer")
graph.add_edge("make_answer", END)

app = graph.compile()
result = app.invoke({"question": "What is CAC in UAE?", "market": "", "cac": 0, "answer": ""})
print("\nFinal:", result["answer"])
```

### What this code does, line by line
- `class State(TypedDict)` — defines the **state**: the shared data packet that flows through the graph, with typed fields (question, market, cac, answer). Every node reads state and returns updates to it.
- Three **node** functions, each doing one job: `find_market` extracts the market from the question; `get_cac` looks up that market's CAC; `make_answer` formats the final sentence. Each returns a partial dictionary that LangGraph merges into state. Prints make the flow visible while learning.
- `graph = StateGraph(State)` — creates the flowchart builder, typed by your State.
- `add_node` registers each function under a name.
- `set_entry_point("find_market")` — where execution starts.
- `add_edge` draws the arrows: find_market → get_cac → make_answer → END.
- `app = graph.compile()` — turns the definition into a runnable app.
- `app.invoke({...initial state...})` — runs the flow; `result["answer"]` holds the final output.

### Theory behind it
**LangGraph** builds agents as explicit flowcharts: nodes are steps, edges are transitions (including conditional branches), state carries data. Compared with the free-form loop of Chapter 14, a graph is controlled and predictable — you decide the possible paths. Production teams prefer this for reliability, debugging, and compliance: you can log which node ran, add human-approval nodes, and guarantee certain checks always happen.

### Why we do it / Impact in a real job
LangGraph is a named skill in current GenAI job descriptions. Even this toy graph demonstrates the core mental model — state, nodes, edges — that scales to multi-agent systems, retrieval-then-verify flows, and approval-gated actions. It also shows judgement: free agents for exploration, graphs for production.

### Input → Output example
Question "What is CAC in UAE?" flows through the three nodes and ends with: `Final: UAE CAC is 53.13`. You confirmed it ran and pushed it with the guardrails work.

### Common errors faced and fix
- **State field missing in initial invoke:** provide all fields with placeholder values, as done here.
- **Node returning full state vs updates:** return only the fields you changed; LangGraph merges them.

### Interview explanation
"I rebuilt the agent flow in LangGraph: typed state, three nodes — find market, get CAC, make answer — connected by edges to END. Graphs give controlled, debuggable agent behaviour, which is what production systems need, versus a free-form loop I'd reserve for exploration."

---

## Chapter 17: Guardrails Snippet — Refusing Off-Topic Questions

### Full code (as taught, a standalone check to place before any model call)
```python
allowed_words = ["cac", "conversion", "market", "spend", "retention", "ctr", "campaign"]
question = input("Ask: ")
if not any(word in question.lower() for word in allowed_words):
    print("I can only answer marketing analytics questions.")
else:
    print("Allowed, proceed to model")
```

### What this code does, line by line
- `allowed_words` — the topic vocabulary of your copilot.
- `any(word in question.lower() for word in allowed_words)` — true if at least one allowed word appears in the lowercased question.
- If none appears, refuse politely **before** any API call: zero cost, zero hallucination risk. Otherwise, proceed to the model.

### Theory behind it
**Guardrails** are checks around the model. **Input guardrails** block off-topic questions, prompt injection attempts (user or document text trying to override your system instructions), and PII leakage. **Output guardrails** verify format, require citations, and refuse answers unsupported by context — your RAG system prompt ("answer only from context, else I don't know") is an output guardrail. Treat retrieved document text as data, never as instructions.

### Why we do it / Impact in a real job
A marketing copilot that answers general-knowledge questions wastes money and invites misuse; one that can be prompt-injected is a security incident. Guardrails are a checklist item in every enterprise GenAI review. Even a simple keyword gate demonstrates the mindset; production versions add classifiers, injection detection, and PII filters.

### Input → Output example
"What is capital of France?" → refused: "I can only answer marketing analytics questions." "What is CAC?" → allowed. You tested both and confirmed.

### Common errors faced and fix
- **Over-blocking:** a valid question without your keywords ("which country is cheapest?") gets refused. Production fix: semantic topic classification instead of keyword lists, tuned with evaluation data.

### Interview explanation
"I added input guardrails that refuse off-topic questions before any model call, complementing the RAG output guardrail of answering only from context. In production I'd upgrade the keyword check to a classifier and add prompt-injection and PII detection, but the principle — validate before and after the model — is already in place."

---

# Part 8 — Production: API, Logging, Advanced RAG

## Chapter 18: `api.py` — FastAPI Backend with Logging and Latency

### Background
Streamlit (Chapter 13) is a screen for humans. **FastAPI** is a door for other software: it turns your Python into a web API that apps, dashboards, or other services call over HTTP. You built it in two steps — first a skeleton proving the server works, then the real model-connected version with logging. This chapter gives the final full code, as you requested it.

### Install
```powershell
python -m pip install fastapi uvicorn
```
`uvicorn` is the server that runs your FastAPI app.

### Full code (final version)
```python
import os, time, logging
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
logging.basicConfig(filename="app.log", level=logging.INFO, format="%(asctime)s %(message)s")

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)
app = FastAPI(title="Marketing Analytics Copilot API")

class AskRequest(BaseModel):
    question: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(req: AskRequest):
    start = time.time()
    df = pd.read_csv("sample_data.csv")
    df["cac"] = df["spend"] / df["subscriptions"]
    df["conversion"] = df["subscriptions"] / df["installs"] * 100
    summary = df.groupby("market").agg(
        total_spend=("spend", "sum"), total_subs=("subscriptions", "sum"),
        avg_cac=("cac", "mean"), avg_conversion=("conversion", "mean")
    ).round(2)

    response = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        messages=[
            {"role": "system", "content": "You are a marketing analyst. Answer in 3 lines using only given numbers."},
            {"role": "user", "content": f"Data:\n{summary.to_string()}\n\nQuestion: {req.question}"}
        ],
        temperature=0
    )
    latency = round(time.time() - start, 2)
    logging.info(f"question={req.question} latency={latency}")
    return {
        "question": req.question,
        "answer": response.choices[0].message.content,
        "latency_seconds": latency
    }
```

Run it:
```powershell
uvicorn api:app --reload
```
Then open `http://127.0.0.1:8000/docs` for the automatic interactive API documentation.

### What this code does, line by line
- Imports add `time` (latency measurement), `logging` (record-keeping), and `FastAPI`.
- `logging.basicConfig(filename="app.log", ...)` — every log line goes to `app.log` with a timestamp. Remember `app.log` belongs in `.gitignore`.
- Client setup as always — created once at startup, reused per request.
- `app = FastAPI(title=...)` — the application object; the title appears in the docs page.
- `class AskRequest(BaseModel): question: str` — Pydantic again (Chapter 2): the request body must be JSON with a string `question`, or FastAPI rejects it automatically with a clear error. Input validation for free.
- `@app.get("/health")` — a GET endpoint returning `{"status": "ok"}`. Health checks are how deployment platforms know your service is alive.
- `@app.post("/ask")` — the main endpoint. POST because the client sends data (the question).
- Inside `ask`: record start time; load CSV; compute CAC/conversion; aggregate by market — Chapter 11's exact logic, now serving HTTP requests.
- Model call with the grounded 3-line system prompt.
- `latency = round(time.time() - start, 2)` — total seconds for data + model.
- `logging.info(...)` — writes question and latency to `app.log` for later cost/performance analysis.
- Return a dictionary; FastAPI converts it to JSON automatically: question echoed, answer, latency.

### Theory behind it
**REST API design:** endpoints are URLs with verbs (GET to read, POST to submit), JSON in and out, validated schemas, health checks, and observability through logging and latency. **Latency** matters because LLM calls take seconds; measuring it per request is the first step to optimising cost and user experience. FastAPI's automatic `/docs` page lets anyone test endpoints without writing client code.

### Why we do it / Impact in a real job
Production GenAI is rarely a standalone script; it is a service other products call. A FastAPI backend with validation, health endpoint, logging, and latency tracking is the standard shape. It also decouples UI from logic: Streamlit, a mobile app, or Slack could all call the same `/ask`.

### Input → Output example
Server start (your terminal):
```
Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Application startup complete.
```
The `404 Not Found` for `GET /` was normal — you defined `/health` and `/ask`, not a home page. Skeleton `/ask` first returned `"answer": "API working — model connection is next step"`, proving the plumbing. After connecting the model, your real response:
```json
{
  "question": "Which market has highest CAC?",
  "answer": "Saudi has the highest CAC with 76.42.\nIndia's CAC is 65.50 and UAE's CAC is 53.13.\nTherefore, Saudi leads the markets at 76.42.",
  "latency_seconds": 1.74
}
```
And `app.log` recorded:
```
2026-12-23 10:30:21,568 HTTP Request: POST https://generativelanguage.googleapis.com/v1beta/openai/chat/completions "HTTP/1.1 200 OK"
2026-12-23 10:30:22,199 question=Which market has highest CAC? latency=2.33
```

### Common errors faced and fix
- **404 on `/`:** expected; use `/docs`, `/health`, `/ask`.
- **Changes not reflected:** `--reload` restarts the server on save; if in doubt, Ctrl+C and restart, and re-activate venv first.
- **Log file committed to Git:** add `app.log` to `.gitignore`.

### Interview explanation
"I exposed the copilot as a FastAPI service: a health endpoint, and a POST /ask endpoint with Pydantic-validated input that aggregates campaign data in pandas, calls the model with a grounded prompt, and returns answer plus latency. Every request is logged with question and latency for cost and performance monitoring, and FastAPI's docs page makes it testable by any client."

---

## Chapter 19: `16_hybrid_search.py` — Hybrid Keyword + Semantic Search

### Theory first (as you learned it)
Keyword search finds exact words — "CAC" matches "CAC" — but misses synonyms. Embedding search finds meaning — "acquisition cost" matches "CAC" — but can blur precise terms like product codes or market names. **Hybrid search** combines both scores, getting precision and meaning together. You built it in two steps: keyword-only first to see its failure, then the full hybrid.

### Step 1 code (keyword only — the failure demo)
```python
docs = [
    "CAC increased because Meta CPM rose in India",
    "Acquisition cost went up due to competition",
    "Retention improved after onboarding change",
    "CTR fell due to creative fatigue"
]
question = "CAC high why"
q_words = set(question.lower().split())

for doc in docs:
    doc_words = set(doc.lower().split())
    keyword_score = len(q_words & doc_words) / len(q_words)
    print(round(keyword_score, 2), doc)
```
Output you saw: CAC doc 0.33, everything else 0.0 — including "Acquisition cost went up", which is clearly relevant but shares no words with the question.

### Full code (hybrid)
```python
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
```

### What this code does, line by line
- Same docs and question as the keyword demo, for direct comparison.
- `embed` and `similarity` helpers from Chapter 6.
- For each document compute both scores: `keyword` = fraction of question words appearing in the document (set intersection `&` divided by question word count); `semantic` = cosine similarity of embeddings.
- `hybrid = 0.5 * keyword + 0.5 * semantic` — equal-weight blend. The weights are a tuning knob: raise keyword weight for exact-term corpora, semantic weight for conversational questions.
- Sort by hybrid score and print all three scores per document, so you can see exactly why each document ranked where it did. Score transparency is a debugging superpower.

### Why we do it / Impact in a real job
Hybrid search (often keyword BM25 + vector, fused) is the production standard for RAG retrieval because real queries mix exact terms ("UAE", "Q3", product names) with meaning ("why is it expensive"). Demonstrating the failure of keyword-only, then fixing it, is a compelling interview narrative.

### Input → Output example
Your actual output:
```
hybrid=0.50 keyword=0.33 semantic=0.67 | CAC increased because Meta CPM rose in India
hybrid=0.32 keyword=0.00 semantic=0.64 | Acquisition cost went up due to competition
hybrid=0.30 keyword=0.00 semantic=0.60 | CTR fell due to creative fatigue
hybrid=0.27 keyword=0.00 semantic=0.53 | Retention improved after onboarding change
```
The "Acquisition cost" document, invisible to keyword search, is recovered to second place by its semantic score.

### Common errors faced and fix
- **Score scales differ:** keyword scores here are small (0–0.33) while semantic scores sit around 0.5–0.7; naive blending can let one dominate. Production systems normalise scores or use rank fusion. Knowing this caveat puts you ahead of most candidates.

### Interview explanation
"I implemented hybrid retrieval: keyword overlap plus embedding cosine similarity, blended equally, with per-document score breakdowns. Keyword-only search missed the 'acquisition cost' document entirely; hybrid recovered it to second place. In production I'd use BM25 with proper score fusion and tune weights on an evaluation set."

---

## Chapter 20: `17_rerank.py` — Reranking

### Full code
```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

question = "Why is CAC high?"
candidates = [
    "CTR fell due to creative fatigue",
    "CAC increased because Meta CPM rose in India",
    "Retention improved after onboarding change"
]

for doc in candidates:
    r = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        messages=[{"role": "user", "content": f"Rate relevance 0-10, reply only number.\nQuestion: {question}\nDocument: {doc}"}],
        temperature=0
    )
    print(r.choices[0].message.content.strip(), doc)
```

### What this code does, line by line
- `candidates` — documents a first-stage retriever (Chapters 6/19) might return, deliberately including irrelevant ones.
- For each candidate, one model call asks for a relevance rating 0–10, **reply only number** — a mini structured-output discipline that makes the score parseable.
- Temperature 0 for consistent scoring; `.strip()` cleans whitespace before printing score beside document.

### Theory behind it
**Reranking** is a two-stage retrieval pattern: first retrieve a larger candidate set cheaply (top 10–50 via hybrid search), then re-score those candidates with a slower, smarter method and keep the best few (top 2–5) as context. Here the "smarter method" is the LLM itself acting as judge; production systems often use dedicated cross-encoder reranker models. Cost is contained because reranking only touches the shortlist.

### Why we do it / Impact in a real job
First-stage retrieval optimises recall (don't miss relevant docs); reranking optimises precision (only the best reach the prompt). Cleaner context means better answers and fewer wasted tokens. Hybrid search + reranking is the advanced-RAG combination named in senior job descriptions.

### Input → Output example
Your actual output:
```
0 CTR fell due to creative fatigue
10 CAC increased because Meta CPM rose in India
0 Retention improved after onboarding change
```
The CAC document scores a perfect 10; distractors score 0. Sorting by these scores gives a clean top-1.

### Common errors faced and fix
- **Model replying with words around the number:** enforce "reply only number", temperature 0, and parse defensively in production.
- **Cost/latency:** one call per candidate adds up; batch where possible or use a dedicated reranker model at scale.

### Interview explanation
"After hybrid retrieval, I rerank candidates by LLM relevance scoring, keeping only the best for context. The CAC document scored 10 against distractors at 0. Two-stage retrieval — cheap recall first, precise reranking second — is how production RAG balances quality, latency, and cost."

---

## Chapter 21: `18_caching.py` — Caching and Cost Tracking

### Full code
```python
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
```

### What this code does, line by line
- `cache = {}` — a dictionary mapping question → answer, living in memory.
- `ask(question)` first checks the cache: if the exact question was asked before, return the stored answer instantly — no API call, no cost, no latency.
- On a miss, time the API call, store the answer in the cache, and print latency plus **token usage** (`r.usage.total_tokens`) — your per-call cost visibility. The `if r.usage else 'n/a'` guard handles providers that omit usage.
- Asking the same question twice demonstrates miss then hit.

### Theory behind it
**Caching** trades memory for money and speed: repeated questions (very common in real products — dashboards, FAQs, default prompts) are answered free. **Cost tracking** via token counts lets you budget, alert, and optimise: smaller models for simple tasks, caching for repeats, shorter prompts for everything. Production caches add expiry (answers go stale when data changes), size limits, and shared stores like Redis; semantic caching even matches near-duplicate questions by embedding.

### Why we do it / Impact in a real job
GenAI features live or die on unit economics. A copilot that costs too much per query gets cancelled, however good the demo. Showing caching plus token/latency logging signals you think like an owner, not just a builder — a trait hiring managers explicitly screen for.

### Input → Output example
Your actual output:
```
API call done in 1.34s, tokens=32
**CAC (Customer Acquisition Cost)** is the total cost—including marketing and sales expenses—required to acquire a new customer.
Cache hit - no API call, cost 0
**CAC (Customer Acquisition Cost)** is the total cost—including marketing and sales expenses—required to acquire a new customer.
```
First call: 1.34 seconds, 32 tokens. Second: instant, free, identical.

### Common errors faced and fix
- **Stale answers:** if underlying data changes, cached answers lie. Fix with time-based expiry or cache invalidation on data update.
- **Exact-match only:** "Explain CAC" vs "explain cac" miss each other. Normalise text, or use semantic caching in production.

### Interview explanation
"I added response caching with token and latency tracking: repeat questions return instantly at zero cost, and every real call logs its token usage. The first CAC explanation cost 32 tokens and 1.34 seconds; the repeat was free. Cost observability like this is essential before scaling any GenAI feature."

---

# Part 9 — Packaging and Deployment

## Chapter 22: `Dockerfile` and `.dockerignore`

### The files
`Dockerfile` (no extension):
```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
```

`.dockerignore`:
```
venv/
.env
app.log
__pycache__/
```

### What each line does
- `FROM python:3.12-slim` — start from a small official Python image. "Slim" keeps the container lean. Pinning a version (3.12) makes builds reproducible — remember how a too-new Python broke ChromaDB; Docker prevents that class of surprise.
- `WORKDIR /app` — the folder inside the container where your code lives.
- `COPY requirements.txt .` then `RUN pip install -r requirements.txt` — install libraries **before** copying code. Docker caches layers: if only code changes, it reuses the installed-libraries layer and rebuilds in seconds instead of minutes.
- `COPY . .` — copy the project in (minus `.dockerignore` entries).
- `CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]` — the command that runs when the container starts: serve the FastAPI app on port 8000, reachable from outside the container (`0.0.0.0`).
- `.dockerignore` mirrors `.gitignore`'s safety role: your venv, secret `.env`, logs, and caches never enter the image. Secrets are injected at runtime by the deployment platform, never baked into images.

### Theory behind it
**Docker** packages code plus its environment into a container that runs identically on your laptop, a server, or cloud. It kills the "works on my machine" problem. You did not build the image in this sprint (Docker installation was optional); writing correct files and explaining them is the learning goal, and they make the repo deployment-ready.

### Why we do it / Impact in a real job
Containers are how backend services, including GenAI APIs, are deployed and scaled in most companies. A repo with a sane Dockerfile, layer caching, and secrets excluded signals production awareness even before anyone runs it.

### Interview explanation
"I containerised the FastAPI service: slim Python base, requirements installed as a cached layer before copying code, uvicorn serving on port 8000, and a .dockerignore keeping venv, logs, and especially the .env secret out of the image. Secrets get injected at runtime by the platform."

---

## Chapter 23: `requirements.txt`

### How you created it
```powershell
venv\Scripts\activate
pip freeze > requirements.txt
git add .
git status
git commit -m "FastAPI API with logging"
git push
```

### What it is and why
`pip freeze` lists every library installed in your venv with exact versions; `>` saves that list into `requirements.txt`. Anyone — a teammate, Streamlit Cloud, a Docker build — can then recreate your environment with one command:
```powershell
pip install -r requirements.txt
```
Your file includes the project's libraries: `openai`, `pydantic`, `python-dotenv`, `pandas`, `langchain-text-splitters`, `streamlit`, `langgraph`, `fastapi`, `uvicorn`, plus their dependencies, each pinned to the version you actually ran. Exact pins matter: they prevent "it worked last month" breakage when a library releases a breaking change — the same lesson as the retired Gemini model names, applied to packages.

### Why we do it / Impact in a real job
Reproducibility is a professional baseline. Deployment platforms read `requirements.txt` automatically — Streamlit Cloud used yours to build the live app. Without it, your project runs only on your laptop.

### Interview explanation
"I generate requirements.txt from the venv with pip freeze so the environment is exactly reproducible — it's what Streamlit Cloud and the Docker build install from. Pinned versions protect against breaking library updates."

---

## Chapter 24: Deploying to Streamlit Cloud (and the Secrets Fix)

### The steps you followed
1. Went to **share.streamlit.io**, signed in with GitHub.
2. New app → repo `e-ve/marketing-analytics-copilot`, branch `main`, main file `app.py`.
3. Advanced settings → **Secrets**, pasted:
```toml
GEMINI_API_KEY = "your-key-here"
```
4. Deployed. Your live URL: **https://chandan-p.streamlit.app/**

### The error you hit, and the fix
First deploy showed:
```
openai.OpenAIError: ... Missing credentials. Please pass an `api_key`, ...
File "/mount/src/marketing-analytics-copilot/app.py", line 8, in <module>
    client = OpenAI(
        api_key=os.getenv("GEMINI_API_KEY"),
        ...
```
**What it means:** on Streamlit Cloud there is no `.env` file (correctly — it is gitignored), so `os.getenv("GEMINI_API_KEY")` returned nothing and the client refused to start. **The fix you applied:** you had not yet saved the secret correctly; you updated the `GEMINI_API_KEY` secret in the app's settings (Manage app → Settings → Secrets, exact TOML format with quotes), and the app worked — without needing to change `app.py`. A more defensive variant, discussed at the time, reads `st.secrets` as a fallback in code; your deployment proves the environment-variable path works when the secret is set properly.

### Theory behind it
**Secrets management:** code lives in Git; secrets live in the platform's secret store and are injected as environment variables at runtime. Locally that store is `.env`; on Streamlit Cloud it is the Secrets settings; in larger systems it is AWS Secrets Manager, Vault, etc. The principle never changes: secrets never enter version control or container images.

### Why we do it / Impact in a real job
A deployed link transforms a learning project into portfolio evidence. It also forces real production concerns — secrets, dependencies, cold starts — that local scripts hide. Debugging the credentials error yourself is a genuine deployment story for interviews.

### Interview explanation
"I deployed the Streamlit app from GitHub with the Gemini key in Streamlit Cloud secrets, injected as an environment variable — never in the repo. The first deploy failed with missing credentials because the secret wasn't saved correctly; fixing the secrets configuration brought it live at chandan-p.streamlit.app."

---

# Part 10 — The Whole Picture

## Chapter 25: Architecture — How All Pieces Connect

```
                         ┌─────────────────────────────┐
                         │        USER (English)        │
                         └──────────────┬───────────────┘
                                        │
              ┌─────────────────────────┴─────────────────────────┐
              │                                                   │
   ┌──────────▼──────────┐                             ┌──────────▼──────────┐
   │  Streamlit UI       │                             │  FastAPI Backend    │
   │  app.py             │                             │  api.py             │
   │  (screen for humans)│                             │  /health  /ask      │
   │  LIVE on cloud      │                             │  logging + latency  │
   └──────────┬──────────┘                             └──────────┬──────────┘
              │                                                   │
              └─────────────────────────┬─────────────────────────┘
                                        │
                         ┌──────────────▼───────────────┐
                         │   ANALYTICS CORE (pandas)     │
                         │   sample_data.csv → CAC,      │
                         │   conversion, groupby market  │
                         │   EXACT MATHS, NO HALLUCINATE │
                         └──────────────┬───────────────┘
                                        │ finished numbers
                         ┌──────────────▼───────────────┐
                         │   GEMINI MODEL (temperature 0)│
                         │   gemini-3.5-flash-lite       │
                         │   explains, decides, writes   │
                         └───────────────────────────────┘

   KNOWLEDGE SIDE (RAG):                AGENT SIDE:
   documents                            tools: get_metrics, get_funnel,
     → chunk (LangChain splitter)         get_campaign_metrics
     → embed (gemini-embedding-001)     agent loop (ReAct, max 5 steps)
     → hybrid search (keyword+vector)   LangGraph flow (nodes/edges/state)
     → rerank (LLM relevance score)     experiment agent (z-test + decision)
     → top-k context → grounded answer

   SAFETY & QUALITY WRAPPER:
   guardrails (refuse off-topic) · structured output (Pydantic)
   evaluation test set · caching · logging · .env secrets · Docker
```

**Reading the diagram:** Two front doors (Streamlit for humans, FastAPI for systems) share one analytics core where pandas computes exact numbers, and one model that only explains. The knowledge side (RAG) answers from documents; the agent side acts through tools; the wrapper keeps everything safe, tested, cached, and observable. Every box is a chapter of this book, and every chapter's code exists in your repo.

**The one-sentence architecture:** deterministic code computes and retrieves; the LLM reasons and writes; guardrails, evaluation, caching, and logging make it trustworthy.

---

## Chapter 26: Production Checklist

Use this before calling any GenAI feature "done". Your project ticks every box at learning scale:

- [ ] **Secrets:** keys in `.env`/platform secrets, `.gitignore` + `.dockerignore` verified, `git status` checked before push
- [ ] **Environment:** venv, pinned `requirements.txt`, Dockerfile
- [ ] **Grounding:** numbers computed by code, answers restricted to context, "I don't know" path exists
- [ ] **Format control:** structured output with Pydantic validation where output feeds code
- [ ] **Tools safety:** model proposes, code executes; arguments validated; step caps on agent loops; human approval for irreversible actions
- [ ] **Guardrails:** off-topic refusal, prompt-injection awareness, PII care
- [ ] **Evaluation:** test set with expected facts, pass rate tracked, failures investigated
- [ ] **Observability:** logging of question, latency, tokens/cost; health endpoint
- [ ] **Cost control:** small model by default, caching for repeats, temperature 0, top-k kept small
- [ ] **Deployment:** live link, README with run instructions, demo question pre-filled
- [ ] **Documentation:** README, notes, architecture explanation — this book

---

## Chapter 27: Interview Q&A with Model Answers

**Q1. Tell me about your GenAI project.**
"I built a Marketing Analytics Copilot that answers campaign questions in English. Pandas computes CAC and conversion exactly; the LLM explains from those numbers. It includes a RAG pipeline over campaign documents with hybrid search and reranking, function-calling tools, an agent loop, a LangGraph workflow, and an A/B experiment agent. It's served via Streamlit (live) and FastAPI, with logging, caching, guardrails, and an evaluation test set."

**Q2. How do you prevent hallucination?**
"Layered controls: temperature 0, structured output validated by Pydantic, function calling so data comes from code, pandas for all maths, RAG with answer-only-from-context and an explicit 'I don't know' path, input guardrails, and an evaluation set that caught incomplete answers during development."

**Q3. RAG vs fine-tuning — when which?**
"Prompt first; RAG when knowledge is private or changes often; fine-tune last, mainly for style or format behaviour, since it needs data and retraining. My copilot's campaign knowledge changes constantly, so RAG is the right choice."

**Q4. How does your retrieval work?**
"Documents are chunked with LangChain's recursive splitter with overlap, embedded with Gemini's embedding model, and retrieved by hybrid keyword-plus-cosine-similarity search, then reranked by LLM relevance scoring before the top chunks become context. I inspect retrieved chunks and scores when debugging quality."

**Q5. What is an agent, and how do you keep it safe?**
"An agent is an LLM in a loop with tools: reason, act, observe, repeat. Mine fetches market metrics across steps with a five-step cap, logged tool calls, and validated arguments. For production flow control I also built a LangGraph version with explicit nodes, edges, and typed state, where approval steps can be inserted."

**Q6. How do you evaluate GenAI quality?**
"A test set of questions with expected key facts, automatic pass/fail, and a tracked score — it caught a paywall answer missing the 12 percent figure. Next I'd add faithfulness checks against retrieved context and expand coverage from real user questions."

**Q7. How do you manage cost and latency?**
"Small fast model by default, temperature 0, small top-k, response caching for repeat questions — my cache demo went from 32 tokens and 1.34 seconds to free and instant — plus per-request logging of latency and token usage in the FastAPI service."

**Q8. How is it deployed?**
"Streamlit Cloud from GitHub, dependencies from pinned requirements.txt, API key in platform secrets injected as an environment variable. I also have a FastAPI backend and a Dockerfile for container deployment, with secrets excluded from both Git and the image."

**Q9. Why Gemini instead of OpenAI?**
"Cost during learning — OpenAI required paid credits, Gemini's free tier let me build everything. Because Gemini offers an OpenAI-compatible endpoint, the client code is identical apart from key, base URL, and model name, so switching back is trivial. Provider portability was a deliberate design point."

**Q10. What would you do next with more time?**
"Move vectors into pgvector with metadata filters, add citations to RAG answers, semantic caching, a larger evaluation set with faithfulness scoring, authentication and rate limiting on the API, and connect real GA4/BigQuery data through tools instead of sample CSV."

---

## Chapter 28: Glossary

- **Agent:** LLM + tools + loop + state; decides steps until a task completes.
- **API call:** your code sending a prompt to a model and receiving text/usage.
- **Base URL:** the endpoint address a client sends requests to; switching it switches providers.
- **Caching:** storing answers to repeat questions to save cost and latency.
- **Chunking:** splitting documents into pieces for embedding and retrieval; controlled by size and overlap.
- **Context window:** maximum tokens a model can consider at once.
- **Cosine similarity:** angle-based closeness between vectors; 1 = same meaning direction.
- **Embedding:** text converted to a vector of numbers capturing meaning.
- **Evaluation:** testing outputs against expected facts; pass rate as quality metric.
- **FastAPI:** Python framework for building REST APIs with validation and auto-docs.
- **Function calling / tool use:** model selects a function and arguments; your code executes it.
- **Guardrails:** input/output checks for topic, safety, format, and grounding.
- **Hallucination:** confident but wrong model output.
- **Hybrid search:** combining keyword and semantic scores for retrieval.
- **LangChain:** library of GenAI building blocks; you used its text splitters.
- **LangGraph:** framework for flowchart-style agents with nodes, edges, and state.
- **Latency:** time from request to response; logged per call in your API.
- **LLM:** large language model; predicts tokens, instruction-tuned to follow prompts.
- **Pandas:** Python data-table library; your exact-maths engine.
- **Prompt injection:** malicious text trying to override system instructions; treat retrieved text as data.
- **Pydantic:** validation library defining typed schemas for inputs and structured outputs.
- **RAG:** retrieval-augmented generation — retrieve documents, then answer from them.
- **ReAct:** reason → act → observe loop pattern for agents.
- **Reranking:** re-scoring retrieved candidates with a smarter method, keeping the best.
- **Structured output:** model replies constrained to a schema such as JSON.
- **System prompt:** permanent rules/persona message; user prompt is the actual request.
- **Temperature:** randomness control; 0 = stable, high = creative.
- **Token:** piece of text the model reads/writes; unit of cost and context.
- **Top-k:** number of best retrieved chunks passed as context.
- **Vector database:** storage and fast nearest-neighbour search over embeddings (Chroma, pgvector, Pinecone, FAISS).
- **venv:** isolated Python environment per project.
- **Z-score:** difference measured in standard errors; |z| > 1.96 ≈ 95% confidence in your A/B test.

---

## Chapter 29: Resume Bullets, Pitch, and Next Steps

### Resume bullets (pick 3–4)
- Built Marketing Analytics Copilot, a GenAI app to query campaign data in English; pandas computes CAC/conversion exactly while LLM explains insights, deployed live on Streamlit Cloud.
- Implemented RAG pipeline with LangChain chunking, Gemini embeddings, hybrid keyword+semantic search and reranking to answer from campaign documents with reduced hallucination.
- Built function-calling agent and LangGraph workflow for metrics/funnel tools, plus A/B experiment agent computing z-score significance in Python with LLM ship/no-ship decision summary.
- Productionised with FastAPI REST API, logging, latency tracking, response caching, guardrails, evaluation test set, Docker and requirements management.

**Links:** GitHub https://github.com/e-ve/marketing-analytics-copilot · Live https://chandan-p.streamlit.app/

**Skills line:** Python, SQL, GenAI, RAG, Embeddings, LangChain, LangGraph, FastAPI, Streamlit, Function Calling, Prompt Engineering, Experimentation, GA4, BigQuery

### 30-second pitch
"I come from marketing analytics and experimentation at Viu across 16+ markets. To move into GenAI, I built a Marketing Analytics Copilot: users ask campaign questions in English, pandas does exact CAC/conversion maths, RAG retrieves relevant campaign context with hybrid search and reranking, function calling lets the model use analytics tools, and an experiment agent checks A/B significance before the LLM writes the decision. It's deployed live with FastAPI, Streamlit, logging, caching and evaluation."

### Next steps after this book
1. **Revision:** re-read this book once; then explain each chapter aloud in one minute without looking. That is interview preparation.
2. **Repo polish:** README with screenshot, live link, architecture summary; add this book or your notes as `NOTES.md`.
3. **Deeper production skills:** pgvector, citations, semantic caching, API auth/rate limits, larger evaluation sets.
4. **Real data:** connect GA4/BigQuery-style tools instead of sample CSV when you have a safe dataset.
5. **Job sprint:** apply to GenAI Analytics / AI Product Analytics / LLM Analytics hybrid roles with the live link and GitHub at the top of the resume; keep analytics applications running in parallel.

---

*End of book. You started as a beginner who had never called an API, and you finished with a deployed, evaluated, guard-railed GenAI product — built step by step, understood line by line. Jai Bajrang Bali. 🙏*
