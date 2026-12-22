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