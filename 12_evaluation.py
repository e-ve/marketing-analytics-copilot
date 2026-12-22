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