import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError(
        "OPENAI_API_KEY is missing. Copy .env.example to .env and add your key."
    )

@tool
def calculator(a: float, b: float, operation: str) -> str:
    """Calculate add, subtract, multiply or divide for two numbers."""
    if operation == "add":
        return str(a + b)
    if operation == "subtract":
        return str(a - b)
    if operation == "multiply":
        return str(a * b)
    if operation == "divide":
        if b == 0:
            return "Cannot divide by zero."
        return str(a / b)
    return "Unsupported operation. Use add, subtract, multiply or divide."

async def main():
    # The MCP client starts our local MCP server using STDIO.
    client = MultiServerMCPClient({
        "northern_trust": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(BASE_DIR / "mcp_server.py")]
        }
    })

    # Discover tools exposed by the MCP server.
    mcp_tools = await client.get_tools()
    print("Discovered MCP tools:")
    for item in mcp_tools:
        print(f"- {item.name}: {item.description}")

    # Give the discovered MCP tool and our regular Python calculator to the agent.
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    agent = create_agent(
        model=llm,
        tools=mcp_tools + [calculator],
        system_prompt=(
            "You are a Northern Trust information assistant. "
            "Use search_northern_trust for questions about Northern Trust. "
            "Answer using the retrieved information. If the knowledge base "
            "does not contain the answer, say so. Use calculator for arithmetic. "
            "Do not provide investment advice."
        )
    )

    print("\nAsk a question (type 'exit' to stop).")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        result = await agent.ainvoke({
            "messages": [{"role": "user", "content": question}]
        })
        print("\nAssistant:", result["messages"][-1].content)

if __name__ == "__main__":
    asyncio.run(main())
