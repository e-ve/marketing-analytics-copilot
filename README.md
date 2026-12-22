# Marketing Analytics Copilot
GenAI learning project: API calls, structured output, function calling, insight generation.
Run: pip install openai pydantic python-dotenv pandas, add GEMINI_API_KEY in .env, run python 01_first_call.py



1. Structured output: model replies in fixed JSON format. Function calling: model chooses my Python function, code runs it, result goes back to model.
2. Embedding: text converted to numbers, similar meaning = similar numbers.
3. RAG flow: chunk document → embed chunks → search closest chunk for question → model answers only from that chunk.
4. Pandas maths: model can hallucinate calculation, pandas is exact. Model only explains.
5. Agent loop: model decides step, uses tool, sees result, decides next step, repeats till final answer.