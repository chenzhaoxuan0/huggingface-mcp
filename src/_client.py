import asyncio
import os

from dotenv import load_dotenv
from dedalus_mcp.client import BearerAuth, open_connection

load_dotenv()


async def main() -> None:
    api_key = os.getenv("DEDALUS_API_KEY", "")
    auth = BearerAuth(access_token=api_key) if api_key else None

    async with open_connection("http://localhost:8080/mcp", auth=auth) as client:
        tools = await client.list_tools()
        print("Available tools:")
        for t in tools:
            print(f"  - {t.name}: {t.description[:80]}...")
        print()

        print("--- hub_search_models ---")
        result = await client.call_tool("hub_search_models", {"query": "bert", "limit": 3})
        print(result)
        print()

        print("--- model_info ---")
        result = await client.call_tool("model_info", {"model_id": "bert-base-uncased"})
        print(result)
        print()

        print("--- hub_search_datasets ---")
        result = await client.call_tool("hub_search_datasets", {"query": "imdb", "limit": 3})
        print(result)
        print()

        print("--- hub_search_spaces ---")
        result = await client.call_tool("hub_search_spaces", {"query": "chatbot", "limit": 3})
        print(result)
        print()

        print("--- search_papers ---")
        result = await client.call_tool("search_papers", {"query": "transformer attention", "limit": 3})
        print(result)
        print()

        print("--- doc_search ---")
        result = await client.call_tool("doc_search", {"query": "how to use pipelines", "limit": 3})
        print(result)
        print()

        print("--- space_run ---")
        result = await client.call_tool("space_run", {
            "space_id": "gradio/hello_world",
            "tool_name": "/predict",
            "arguments": {"data": "Hello from MCP!"},
        })
        print(result)


if __name__ == "__main__":
    asyncio.run(main())
