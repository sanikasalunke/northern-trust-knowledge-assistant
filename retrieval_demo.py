from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).resolve().parent
INDEX_DIR = BASE_DIR / "faiss_index"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.load_local(
    str(INDEX_DIR),
    embeddings,
    allow_dangerous_deserialization=True
)

query = "What services are included in Asset Servicing?"

# Retrieve the three closest chunks.
results = vectorstore.similarity_search_with_score(query, k=3)

print(f"Question: {query}\n")
for number, (document, score) in enumerate(results, start=1):
    print(f"Result {number} (FAISS distance: {score:.4f})")
    print(document.page_content)
    print("-" * 60)
