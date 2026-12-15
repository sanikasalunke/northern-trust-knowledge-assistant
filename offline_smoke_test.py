"""Offline smoke test: stdlib-only check of source text, chunking and keyword retrieval.

This is intentionally not an embedding model or FAISS. It lets us run a small
sanity check without installing packages or using an API key.
"""
from pathlib import Path
import re

BASE_DIR = Path(__file__).resolve().parent
source = BASE_DIR / "data" / "northern_trust_knowledge.txt"
text = source.read_text(encoding="utf-8")

def split_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return [chunk for chunk in chunks if chunk]

chunks = split_text(text)

def retrieve(query, k=3):
    terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for chunk in chunks:
        words = set(re.findall(r"[a-z0-9]+", chunk.lower()))
        score = len(terms & words)
        if score:
            scored.append((score, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:k]

print("NORTHERN TRUST PROJECT — OFFLINE SMOKE TEST")
print(f"Source file exists: {source.exists()}")
print(f"Source characters: {len(text)}")
print(f"Chunks created with size=500, overlap=100: {len(chunks)}")
print("\nQuestion: What services are included in Asset Servicing?")
for i, (score, chunk) in enumerate(retrieve("Asset Servicing services trust custody treasury banking analytical reporting", 2), 1):
    print(f"\nRetrieved preview {i} (keyword overlap={score}):")
    print(chunk[:350].replace("\n", " "))

print("\nPASS: source loading, chunking and offline keyword retrieval completed.")
print("NOTE: this smoke test is not the LangChain embedding + FAISS pipeline.")
