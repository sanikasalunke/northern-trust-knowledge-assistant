from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).resolve().parent
SOURCE_FILE = BASE_DIR / "data" / "northern_trust_knowledge.txt"
INDEX_DIR = BASE_DIR / "faiss_index"

# 1. Load the knowledge document.
documents = TextLoader(str(SOURCE_FILE), encoding="utf-8").load()

# 2. Split the document into smaller, overlapping chunks.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = splitter.split_documents(documents)

print(f"Loaded documents: {len(documents)}")
print(f"Created chunks: {len(chunks)}")
print("\nFirst chunk preview:")
print(chunks[0].page_content[:350])

# 3. Convert chunks into 384-dimensional vectors.
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Store vectors and their source documents in FAISS.
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local(str(INDEX_DIR))

print(f"\nFAISS index saved to: {INDEX_DIR}")
print("Embedding model: sentence-transformers/all-MiniLM-L6-v2")
