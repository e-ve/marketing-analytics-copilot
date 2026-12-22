# Marketing Analytics Copilot

GenAI project by Chandan Kumar Panda — marketing analytics + GenAI.

## What it does
- Ask campaign questions in English, get insight from CSV data
- RAG: answer from documents using embeddings + similarity search
- Function calling: model chooses analytics tools
- Experiment agent: A/B test significance + ship decision
- Streamlit UI

## Tech
Python, Gemini API, pandas, LangChain text splitters, LangGraph, Streamlit

## Run
pip install openai pydantic python-dotenv pandas langchain-text-splitters langgraph streamlit
Add GEMINI_API_KEY in .env
streamlit run app.py

## What I learned
Structured output = fixed JSON. Function calling = model chooses tool.
Embedding = text as numbers. RAG = chunk, embed, search, answer from context.
Pandas does maths, model explains. Agent = decide, use tool, repeat.