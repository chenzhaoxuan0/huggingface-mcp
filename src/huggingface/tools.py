from __future__ import annotations

import asyncio
import json
import os
from typing import Any
from urllib.parse import urlencode

import httpx
from dedalus_mcp import HttpMethod, HttpRequest, get_context, tool
from dedalus_mcp.auth import Connection, SecretKeys
from dedalus_mcp.types import ToolAnnotations

from huggingface.types import (
    DatasetSummary,
    DocSearchResult,
    HubSearchDatasetsResult,
    HubSearchModelsResult,
    HubSearchSpacesResult,
    ModelDetail,
    ModelInfoResult,
    ModelSummary,
    PaperInfo,
    SearchPapersResult,
    SpaceRunResult,
    SpaceSummary,
)

_CONN_NAME = os.getenv("MCP_SERVER_SLUG", "Zx/huggingface-mcp").replace("/", "-")

hf_conn = Connection(
    name=_CONN_NAME,
    secrets=SecretKeys(token="HF_TOKEN"),
    base_url="https://huggingface.co",
    auth_header_format="Bearer {api_key}",
)

_SPACE_POLL_INTERVAL = 1.0
_SPACE_POLL_MAX = 60


async def _dispatch(path: str, *, method: HttpMethod = HttpMethod.GET, body: dict | None = None) -> tuple[Any, str | None]:
    ctx = get_context()
    resp = await ctx.dispatch(
        _CONN_NAME,
        HttpRequest(method=method, path=path, body=body),
    )
    if resp.success and resp.response is not None:
        raw = resp.response.body
        if resp.response.status >= 400:
            return {}, f"Hugging Face API error ({resp.response.status}): {raw}"
        return raw if raw is not None else {}, None
    return {}, resp.error.message if resp.error else "Hugging Face request failed"


def _build_path(base: str, **params: Any) -> str:
    parts = {k: v for k, v in params.items() if v}
    if not parts:
        return base
    return base + "?" + urlencode(parts)


async def _resolve_space_host(space_id: str) -> tuple[str, str | None]:
    body, err = await _dispatch(f"/api/spaces/{space_id}")
    if err:
        return "", err
    host = body.get("host", "")
    if not host:
        subdomain = body.get("subdomain", "")
        if subdomain:
            host = f"https://{subdomain}.hf.space"
    return host, None


async def _call_gradio_api(space_host: str, api_name: str, params: dict) -> tuple[Any, str | None]:
    """Submit a job to a Gradio Space and poll for the result via httpx."""
    # ADR-001: Space API calls require httpx (ctx.dispatch doesn't support SSE streams).
    # Wrapped in try/except to prevent token-bearing locals from appearing in tracebacks.
    # IMPORTANT: Do not re-raise or log the exception object — its traceback captures
    # the `headers` dict containing the bearer token from _call_gradio_api_inner.
    try:
        return await _call_gradio_api_inner(space_host, api_name, params)
    except (httpx.TimeoutException, httpx.NetworkError, httpx.HTTPStatusError, OSError) as exc:
        return None, f"Gradio API call failed: {type(exc).__name__}: {exc}"
    except Exception as exc:
        return None, f"Gradio API call failed (unexpected): {type(exc).__name__}"


async def _call_gradio_api_inner(space_host: str, api_name: str, params: dict) -> tuple[Any, str | None]:
    import os

    base = space_host.rstrip("/")
    token = os.getenv("HF_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    async with httpx.AsyncClient(timeout=120.0) as client:
        submit_url = f"{base}/gradio_api/call/{api_name}"
        resp = await client.post(submit_url, json=params, headers=headers)
        if resp.status_code >= 400:
            return None, f"Submit failed: {resp.status_code} {resp.text[:200]}"
        event_id = resp.json().get("event_id")
        if not event_id:
            return None, "No event_id returned from Gradio API"

        result_url = f"{base}/gradio_api/call/{api_name}/{event_id}"
        for _ in range(_SPACE_POLL_MAX):
            resp = await client.get(result_url, headers=headers)
            if resp.status_code >= 400:
                return None, f"Poll failed: {resp.status_code}"

            text = resp.text
            for line in text.split("\n"):
                if line.startswith("event: complete"):
                    idx = text.index("event: complete")
                    for dline in text[idx:].split("\n"):
                        if dline.startswith("data: "):
                            try:
                                return json.loads(dline[6:]), None
                            except json.JSONDecodeError:
                                return dline[6:], None
                    return None, "Could not parse SSE data"
                if line.startswith("event: error"):
                    idx = text.index("event: error")
                    for dline in text[idx:].split("\n"):
                        if dline.startswith("data: "):
                            return None, f"Space error: {dline[6:]}"
                    return None, "Space returned error event"

            await asyncio.sleep(_SPACE_POLL_INTERVAL)

        return None, f"Polling timed out after {_SPACE_POLL_MAX} attempts"


# --- Tools ---


@tool(
    description="Search for ML models on Hugging Face Hub",
    tags=["huggingface", "models", "search"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def hub_search_models(
    query: str = "",
    author: str = "",
    pipeline_tag: str = "",
    sort: str = "downloads",
    direction: int = -1,
    limit: int = 20,
) -> HubSearchModelsResult:
    path = _build_path(
        "/api/models",
        search=query,
        author=author,
        filter=pipeline_tag,
        sort=sort,
        direction=str(direction),
        limit=str(limit),
    )
    body, err = await _dispatch(path)
    if err:
        return HubSearchModelsResult(success=False, error=err)

    models = [ModelSummary.from_api(m) for m in body] if isinstance(body, list) else []
    return HubSearchModelsResult(success=True, models=models)


@tool(
    description="Get detailed metadata for a specific Hugging Face model",
    tags=["huggingface", "models", "read"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def model_info(model_id: str) -> ModelInfoResult:
    body, err = await _dispatch(f"/api/models/{model_id}")
    if err:
        return ModelInfoResult(success=False, error=err)
    return ModelInfoResult(success=True, model=ModelDetail.from_api(body))


@tool(
    description="Search for datasets on Hugging Face Hub",
    tags=["huggingface", "datasets", "search"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def hub_search_datasets(
    query: str = "",
    author: str = "",
    sort: str = "downloads",
    direction: int = -1,
    limit: int = 20,
) -> HubSearchDatasetsResult:
    path = _build_path(
        "/api/datasets",
        search=query,
        author=author,
        sort=sort,
        direction=str(direction),
        limit=str(limit),
    )
    body, err = await _dispatch(path)
    if err:
        return HubSearchDatasetsResult(success=False, error=err)

    datasets = [DatasetSummary.from_api(d) for d in body] if isinstance(body, list) else []
    return HubSearchDatasetsResult(success=True, datasets=datasets)


@tool(
    description="Search for Spaces on Hugging Face Hub",
    tags=["huggingface", "spaces", "search"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def hub_search_spaces(
    query: str = "",
    author: str = "",
    sdk: str = "",
    sort: str = "likes",
    direction: int = -1,
    limit: int = 20,
) -> HubSearchSpacesResult:
    path = _build_path(
        "/api/spaces",
        search=query,
        author=author,
        sdk=sdk,
        sort=sort,
        direction=str(direction),
        limit=str(limit),
    )
    body, err = await _dispatch(path)
    if err:
        return HubSearchSpacesResult(success=False, error=err)

    spaces = [SpaceSummary.from_api(s) for s in body] if isinstance(body, list) else []
    return HubSearchSpacesResult(success=True, spaces=spaces)


@tool(
    description="Search for research papers on Hugging Face",
    tags=["huggingface", "papers", "search"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def search_papers(query: str, limit: int = 10) -> SearchPapersResult:
    path = _build_path("/api/papers/search", q=query, limit=str(limit))
    body, err = await _dispatch(path)
    if err:
        return SearchPapersResult(success=False, error=err)

    papers = [PaperInfo.from_api(p) for p in body] if isinstance(body, list) else []
    return SearchPapersResult(success=True, papers=papers)


@tool(
    description="Search Hugging Face documentation and resources",
    tags=["huggingface", "docs", "search"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def doc_search(query: str, limit: int = 5) -> DocSearchResult:
    path = _build_path("/api/search", type="doc", q=query, limit=str(limit))
    body, err = await _dispatch(path)
    if err:
        return DocSearchResult(success=False, error=err)

    results = []
    if isinstance(body, list):
        results = body[:limit]
    elif isinstance(body, dict):
        for key in ("results", "hits", "items", "documents"):
            if key in body and isinstance(body[key], list):
                results = body[key][:limit]
                break
        if not results and body:
            results = [body]

    return DocSearchResult(success=True, results=results)


@tool(
    description="Run a tool on an MCP-enabled Hugging Face Space. Discovers the Space API and invokes it with provided arguments.",
    tags=["huggingface", "spaces", "run"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def space_run(
    space_id: str,
    tool_name: str = "/predict",
    arguments: dict | None = None,
) -> SpaceRunResult:
    if arguments is None:
        arguments = {}

    host, err = await _resolve_space_host(space_id)
    if err:
        return SpaceRunResult(success=False, error=f"Failed to resolve space: {err}")
    if not host:
        return SpaceRunResult(success=False, error="Space has no accessible host")

    result, err = await _call_gradio_api(host, tool_name, arguments)
    if err:
        return SpaceRunResult(success=False, error=err)

    return SpaceRunResult(success=True, output=result)
