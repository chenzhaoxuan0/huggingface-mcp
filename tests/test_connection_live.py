from __future__ import annotations

from http import HTTPStatus

import pytest
from dedalus_mcp.testing import ConnectionTester, HttpMethod
from dedalus_mcp.testing import TestRequest as Req


@pytest.mark.asyncio
async def test_hub_search_models_live(hf_tester: ConnectionTester) -> None:
    """GET /api/models should return a list of models."""
    resp = await hf_tester.request(
        Req(method=HttpMethod.GET, path="/api/models?limit=3")
    )
    assert resp.success, f"List models failed: status={resp.status} body={resp.body!r}"
    assert resp.status == HTTPStatus.OK
    assert resp.body is not None
    assert isinstance(resp.body, list)


@pytest.mark.asyncio
async def test_search_papers_live(hf_tester: ConnectionTester) -> None:
    """GET /api/papers/search should return paper results."""
    resp = await hf_tester.request(
        Req(method=HttpMethod.GET, path="/api/papers/search?q=transformer&limit=3")
    )
    assert resp.success, f"Search papers failed: status={resp.status} body={resp.body!r}"
    assert resp.status == HTTPStatus.OK
    assert resp.body is not None
