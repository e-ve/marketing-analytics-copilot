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