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