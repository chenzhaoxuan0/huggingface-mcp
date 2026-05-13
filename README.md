# huggingface-mcp

A Hugging Face Hub MCP server powered by [Dedalus](https://dedaluslabs.ai), providing model search, dataset exploration, paper discovery, and Gradio Space tool execution.

## Tools

| Tool | Description | Read/Write |
|------|-------------|-----------|
| `hub_search_models` | Search ML models on Hugging Face Hub | Read |
| `model_info` | Get detailed metadata for a specific model | Read |
| `hub_search_datasets` | Search datasets on Hugging Face Hub | Read |
| `hub_search_spaces` | Search Spaces on Hugging Face Hub | Read |
| `search_papers` | Search research papers on Hugging Face | Read |
| `doc_search` | Search Hugging Face documentation | Read |
| `space_run` | Run a tool on a Gradio Space and return results | Write |

## Running a Space Tool

`space_run` lets you invoke any Gradio Space as a tool:

```
space_run(
    space_id="user/my-space",
    tool_name="/predict",
    arguments={"prompt": "Hello, world!"}
)
```

The tool discovers the Space host, submits the job, and polls until completion.

**ADR-001:** Space API calls use `httpx` directly because `ctx.dispatch()` does not support SSE streaming responses. The HF token is read from the `HF_TOKEN` environment variable for the httpx Authorization header. This follows the same SDK-direct pattern used by `kernel-mcp` for transports that DAuth cannot wrap.

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `HF_TOKEN` | Yes | Hugging Face token with read permissions (`hf_...`) |
| `DEDALUS_API_KEY` | Yes | Dedalus platform API key |
| `DEDALUS_API_URL` | No | Dedalus API base URL |
| `DEDALUS_AS_URL` | No | Dedalus auth server URL (default: `https://as.dedaluslabs.ai`) |

## Quick Start

```bash
# Install dependencies
uv sync

# Set environment variables
cp .env.example .env
# Edit .env with your keys

# Run the server
uv run python src/main.py
```

## Testing

```bash
# Unit tests (no API key needed)
uv run pytest tests/test_tools.py

# Live connection tests (requires HF_TOKEN)
uv run pytest tests/test_connection_live.py
```

## Source Decision

**Decision: Build native (Python)**

The official `huggingface/hf-mcp-server` was evaluated but its tool semantics are closely tied to its own MCP server implementation. We build natively using `dedalus-mcp` to cover the full HF Hub API with DAuth integration, including `space_run` via Gradio Space API discovery.

## License

MIT
