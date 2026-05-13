from __future__ import annotations

from unittest.mock import patch, AsyncMock, MagicMock

import pytest

from huggingface import (
    doc_search,
    hub_search_datasets,
    hub_search_models,
    hub_search_spaces,
    model_info,
    search_papers,
    space_run,
)
from huggingface.types import (
    DocSearchResult,
    HubSearchDatasetsResult,
    HubSearchModelsResult,
    HubSearchSpacesResult,
    ModelInfoResult,
    SearchPapersResult,
    SpaceRunResult,
)


@pytest.fixture(autouse=True)
def _fake_dispatch():
    async def _noop(path, **kw):
        return {}, "not mocked"

    with patch("huggingface.tools._dispatch", side_effect=_noop):
        yield


# --- hub_search_models ---


@pytest.mark.asyncio
async def test_hub_search_models_success():
    async def fake_dispatch(path, **kw):
        assert "/api/models" in path
        return [
            {"id": "bert-base", "author": "google", "downloads": 1000000, "likes": 500},
            {"id": "gpt2", "author": "openai-community", "downloads": 800000},
        ], None

    with patch("huggingface.tools._dispatch", side_effect=fake_dispatch):
        result = await hub_search_models(query="bert", limit=10)

    assert isinstance(result, HubSearchModelsResult)
    assert result.success
    assert len(result.models) == 2
    assert result.models[0].id == "bert-base"


@pytest.mark.asyncio
async def test_hub_search_models_error():
    async def fake_dispatch(path, **kw):
        return {}, "unauthorized"

    with patch("huggingface.tools._dispatch", side_effect=fake_dispatch):
        result = await hub_search_models()

    assert not result.success


# --- model_info ---


@pytest.mark.asyncio
async def test_model_info():
    async def fake_dispatch(path, **kw):
        assert path == "/api/models/bert-base-uncased"
        return {
            "id": "bert-base-uncased",
            "author": "google",
            "downloads": 5000000,
            "pipeline_tag": "fill-mask",
            "tags": ["transformers", "pytorch"],
            "cardData": {"language": ["en"]},
        }, None

    with patch("huggingface.tools._dispatch", side_effect=fake_dispatch):
        result = await model_info(model_id="bert-base-uncased")

    assert isinstance(result, ModelInfoResult)
    assert result.success
    assert result.model is not None
    assert result.model.pipeline_tag == "fill-mask"
    assert result.model.card_data == {"language": ["en"]}


# --- hub_search_datasets ---


@pytest.mark.asyncio
async def test_hub_search_datasets():
    async def fake_dispatch(path, **kw):
        assert "/api/datasets" in path
        return [
            {"id": "imdb", "author": "stanford", "downloads": 500000},
            {"id": "squad", "downloads": 300000},
        ], None

    with patch("huggingface.tools._dispatch", side_effect=fake_dispatch):
        result = await hub_search_datasets(query="imdb")

    assert isinstance(result, HubSearchDatasetsResult)
    assert result.success
    assert len(result.datasets) == 2
    assert result.datasets[0].id == "imdb"


# --- hub_search_spaces ---


@pytest.mark.asyncio
async def test_hub_search_spaces():
    async def fake_dispatch(path, **kw):
        assert "/api/spaces" in path
        return [
            {
                "id": "user/chatbot",
                "sdk": "gradio",
                "likes": 100,
                "host": "https://user-chatbot.hf.space",
                "runtime": {"stage": "RUNNING"},
            },
        ], None

    with patch("huggingface.tools._dispatch", side_effect=fake_dispatch):
        result = await hub_search_spaces(query="chatbot")

    assert isinstance(result, HubSearchSpacesResult)
    assert result.success
    assert result.spaces[0].sdk == "gradio"
    assert result.spaces[0].runtime_stage == "RUNNING"


# --- search_papers ---


@pytest.mark.asyncio
async def test_search_papers():
    async def fake_dispatch(path, **kw):
        assert "/api/papers/search" in path
        return [
            {
                "paper": {
                    "id": "1706.03762",
                    "title": "Attention Is All You Need",
                    "upvotes": 500,
                    "authors": [{"name": "Ashish Vaswani"}],
                }
            },
        ], None

    with patch("huggingface.tools._dispatch", side_effect=fake_dispatch):
        result = await search_papers(query="transformer")

    assert isinstance(result, SearchPapersResult)
    assert result.success
    assert result.papers[0].title == "Attention Is All You Need"


@pytest.mark.asyncio
async def test_search_papers_uses_q_param():
    captured: dict = {}

    async def fake_dispatch(path, **kw):
        captured["path"] = path
        return [], None

    with patch("huggingface.tools._dispatch", side_effect=fake_dispatch):
        await search_papers(query="attention")

    assert "q=attention" in captured["path"]


# --- doc_search ---


@pytest.mark.asyncio
async def test_doc_search():
    async def fake_dispatch(path, **kw):
        return [
            {"title": "Pipelines", "url": "https://huggingface.co/docs/transformers/pipelines"},
        ], None

    with patch("huggingface.tools._dispatch", side_effect=fake_dispatch):
        result = await doc_search(query="how to use pipelines")

    assert isinstance(result, DocSearchResult)
    assert result.success
    assert len(result.results) == 1


@pytest.mark.asyncio
async def test_doc_search_dict_response():
    async def fake_dispatch(path, **kw):
        return {
            "results": [
                {"title": "Quickstart", "url": "https://huggingface.co/docs/quickstart"},
                {"title": "Tutorial", "url": "https://huggingface.co/docs/tutorial"},
            ]
        }, None

    with patch("huggingface.tools._dispatch", side_effect=fake_dispatch):
        result = await doc_search(query="getting started", limit=2)

    assert result.success
    assert len(result.results) == 2


# --- space_run ---


@pytest.mark.asyncio
async def test_space_run_no_host():
    async def fake_dispatch(path, **kw):
        return {"id": "test/space", "subdomain": ""}, None

    with patch("huggingface.tools._dispatch", side_effect=fake_dispatch):
        result = await space_run(space_id="test/space")

    assert isinstance(result, SpaceRunResult)
    assert not result.success
    assert "no accessible host" in result.error


@pytest.mark.asyncio
async def test_space_run_dispatch_error():
    async def fake_dispatch(path, **kw):
        return {}, "space not found"

    with patch("huggingface.tools._dispatch", side_effect=fake_dispatch):
        result = await space_run(space_id="nonexistent/space")

    assert not result.success
    assert "space not found" in result.error


@pytest.mark.asyncio
async def test_space_run_success():
    async def fake_dispatch(path, **kw):
        return {
            "id": "user/demo",
            "host": "https://user-demo.hf.space",
        }, None

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"event_id": "evt123"}
    mock_response.text = "event: complete\ndata: [\"Hello, World!\"]\n"

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("huggingface.tools._dispatch", side_effect=fake_dispatch):
        with patch("huggingface.tools.httpx.AsyncClient", return_value=mock_client):
            result = await space_run(
                space_id="user/demo",
                tool_name="/predict",
                arguments={"name": "World"},
            )

    assert isinstance(result, SpaceRunResult)
    assert result.success
    assert result.output == ["Hello, World!"]
