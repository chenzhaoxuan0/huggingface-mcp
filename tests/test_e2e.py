"""End-to-end integration test that exercises tool functions against real APIs.

Uses ConnectionTester for HTTP + manually patches _dispatch to route through it.
"""

from __future__ import annotations

import asyncio
import os
import sys
from unittest.mock import patch

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dedalus_mcp import HttpMethod
from dedalus_mcp.testing import ConnectionTester
from dedalus_mcp.testing import TestRequest as Req

from huggingface import hf_conn


async def make_real_dispatch(tester: ConnectionTester):
    """Create a _dispatch replacement that hits the real HF API."""

    async def _real_dispatch(path, *, method=HttpMethod.GET, body=None):
        resp = await tester.request(Req(method=method, path=path, body=body))
        if resp.success:
            return resp.body, None
        return {}, f"HTTP {resp.status}"

    return _real_dispatch


async def main():
    token = os.getenv("HF_TOKEN")
    if not token:
        print("HF_TOKEN not set, cannot run integration test")
        return False

    from huggingface.tools import (
        hub_search_models,
        model_info,
        hub_search_datasets,
        hub_search_spaces,
        search_papers,
        doc_search,
        space_run,
    )

    tester = ConnectionTester.from_env(hf_conn)
    real_dispatch = await make_real_dispatch(tester)

    print("=" * 60)
    print("HuggingFace MCP — End-to-End Integration Test")
    print("=" * 60)

    passed = 0
    failed = 0
    skipped = 0

    with patch("huggingface.tools._dispatch", side_effect=real_dispatch):

        # 1. hub_search_models
        print("\n--- hub_search_models ---")
        result = await hub_search_models(query="bert", limit=3)
        if result.success and len(result.models) > 0:
            print(f"  PASS — found {len(result.models)} models")
            print(f"  First: {result.models[0].id} ({result.models[0].downloads} downloads)")
            passed += 1
        else:
            print(f"  FAIL — {result.error}")
            failed += 1

        # 2. model_info
        print("\n--- model_info ---")
        result = await model_info(model_id="google-bert/bert-base-uncased")
        if result.success and result.model:
            print(f"  PASS — {result.model.id}")
            print(f"  Pipeline: {result.model.pipeline_tag}, Downloads: {result.model.downloads}")
            passed += 1
        else:
            print(f"  FAIL — {result.error}")
            failed += 1

        # 3. hub_search_datasets
        print("\n--- hub_search_datasets ---")
        result = await hub_search_datasets(query="imdb", limit=3)
        if result.success and len(result.datasets) > 0:
            print(f"  PASS — found {len(result.datasets)} datasets")
            print(f"  First: {result.datasets[0].id}")
            passed += 1
        else:
            print(f"  FAIL — {result.error}")
            failed += 1

        # 4. hub_search_spaces
        print("\n--- hub_search_spaces ---")
        result = await hub_search_spaces(query="chatbot", limit=3)
        if result.success and len(result.spaces) > 0:
            print(f"  PASS — found {len(result.spaces)} spaces")
            print(f"  First: {result.spaces[0].id} (sdk={result.spaces[0].sdk})")
            passed += 1
        else:
            print(f"  FAIL — {result.error}")
            failed += 1

        # 5. search_papers
        print("\n--- search_papers ---")
        result = await search_papers(query="transformer", limit=3)
        if result.success and len(result.papers) > 0:
            print(f"  PASS — found {len(result.papers)} papers")
            print(f"  First: {result.papers[0].title}")
            passed += 1
        else:
            print(f"  FAIL — {result.error}")
            failed += 1

        # 6. doc_search
        print("\n--- doc_search ---")
        result = await doc_search(query="pipeline", limit=3)
        if result.success:
            print(f"  PASS — got {len(result.results)} results")
            passed += 1
        elif "401" in str(result.error) or "403" in str(result.error):
            print(f"  SKIP — endpoint requires Pro token ({result.error})")
            skipped += 1
        else:
            print(f"  FAIL — {result.error}")
            failed += 1

    # 7. space_run (needs httpx, cannot mock both _dispatch and httpx easily)
    print("\n--- space_run ---")
    print("  SKIP — requires full Gradio SSE interaction (tested in unit tests)")

    skipped += 1

    print(f"\n{'=' * 60}")
    print(f"Results: {passed} passed, {failed} failed, {skipped} skipped")
    print("=" * 60)
    return failed == 0


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
