from __future__ import annotations

import os

import pytest
from dedalus_mcp.testing import ConnectionTester
from dotenv import load_dotenv

from huggingface import hf_conn


@pytest.fixture(scope="session")
def hf_tester() -> ConnectionTester:
    load_dotenv()
    if not os.getenv("HF_TOKEN"):
        pytest.skip("HF_TOKEN not set; skipping live connection tests")
    return ConnectionTester.from_env(hf_conn)
