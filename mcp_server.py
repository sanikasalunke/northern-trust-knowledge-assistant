from pathlib import Path

from mcp.server.fastmcp import FastMCP
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).resolve().parent
INDEX_DIR = BASE_DIR / "faiss_index"

# Load the local vector database when the MCP server starts.
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = FAISS.load_local(
    str(INDEX_DIR),
    embeddings,
    allow_dangerous_deserialization=True
)

mcp = FastMCP("Northern Trust Knowledge Server")

@mcp.tool()
def search_northern_trust(query: str) -> str:
    """Search the Northern Trust knowledge base and return relevant text."""
    results = vectorstore.similarity_search(query, k=3)

    if not results:
        return "No relevant information was found in the knowledge base."

    return "\n\n".join(document.page_content for document in results)

if __name__ == "__main__":
    # STDIO is used because LangChain launches this server as a local process.
    mcp.run(transport="stdio")
