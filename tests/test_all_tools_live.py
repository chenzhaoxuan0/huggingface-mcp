"""Comprehensive live tests for all 7 HuggingFace MCP tools.

Requires .env with HF_TOKEN set.
"""

from __future__ import annotations

from http import HTTPStatus

import pytest
from dedalus_mcp.testing import ConnectionTester, HttpMethod
from dedalus_mcp.testing import TestRequest as Req


@pytest.mark.asyncio
async def test_01_hub_search_models(hf_tester: ConnectionTester) -> None:
    resp = await hf_tester.request(
        Req(method=HttpMethod.GET, path="/api/models?search=bert&limit=3")
    )
    assert resp.success, f"hub_search_models failed: {resp.status} {resp.body!r}"
    assert resp.status == HTTPStatus.OK
    assert isinstance(resp.body, list)
    assert len(resp.body) > 0
    assert "id" in resp.body[0]


@pytest.mark.asyncio
async def test_02_model_info(hf_tester: ConnectionTester) -> None:
    resp = await hf_tester.request(
        Req(method=HttpMethod.GET, path="/api/models/google-bert/bert-base-uncased")
    )
    assert resp.success, f"model_info failed: {resp.status} {resp.body!r}"
    assert resp.status == HTTPStatus.OK
    assert resp.body["id"] == "google-bert/bert-base-uncased"


@pytest.mark.asyncio
async def test_03_hub_search_datasets(hf_tester: ConnectionTester) -> None:
    resp = await hf_tester.request(
        Req(method=HttpMethod.GET, path="/api/datasets?search=imdb&limit=3")
    )
    assert resp.success, f"hub_search_datasets failed: {resp.status} {resp.body!r}"
    assert resp.status == HTTPStatus.OK
    assert isinstance(resp.body, list)


@pytest.mark.asyncio
async def test_04_hub_search_spaces(hf_tester: ConnectionTester) -> None:
    resp = await hf_tester.request(
        Req(method=HttpMethod.GET, path="/api/spaces?search=chatbot&limit=3")
    )
    assert resp.success, f"hub_search_spaces failed: {resp.status} {resp.body!r}"
    assert resp.status == HTTPStatus.OK
    assert isinstance(resp.body, list)


@pytest.mark.asyncio
async def test_05_search_papers(hf_tester: ConnectionTester) -> None:
    resp = await hf_tester.request(
        Req(method=HttpMethod.GET, path="/api/papers/search?q=transformer&limit=3")
    )
    assert resp.success, f"search_papers failed: {resp.status} {resp.body!r}"
    assert resp.status == HTTPStatus.OK
    assert isinstance(resp.body, list)


@pytest.mark.asyncio
async def test_06_doc_search(hf_tester: ConnectionTester) -> None:
    """Test doc_search endpoint. Accepts 200 (success) or 401 (endpoint may require Pro token)."""
    resp = await hf_tester.request(
        Req(method=HttpMethod.GET, path="/api/search?type=doc&q=pipeline&limit=3")
    )
    if resp.status == HTTPStatus.UNAUTHORIZED:
        pytest.skip("doc_search endpoint returned 401 — may require HF Pro token")
    assert resp.success, f"doc_search failed: {resp.status} {resp.body!r}"
    assert resp.status == HTTPStatus.OK


@pytest.mark.asyncio
async def test_07_space_run_resolve(hf_tester: ConnectionTester) -> None:
    """Test that space host resolution works (first step of space_run)."""
    resp = await hf_tester.request(
        Req(method=HttpMethod.GET, path="/api/spaces/gradio/hello_world")
    )
    assert resp.success, f"space resolve failed: {resp.status} {resp.body!r}"
    assert resp.status == HTTPStatus.OK
    assert "id" in resp.body
