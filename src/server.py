from __future__ import annotations

import os

from dedalus_mcp import MCPServer
from dedalus_mcp.server import TransportSecuritySettings

from huggingface import (
    doc_search,
    hf_conn,
    hub_search_datasets,
    hub_search_models,
    hub_search_spaces,
    model_info,
    search_papers,
    space_run,
)


def create_server() -> MCPServer:
    as_url = os.getenv("DEDALUS_AS_URL", "https://as.dedaluslabs.ai")
    return MCPServer(
        name="huggingface-mcp",
        connections=[hf_conn],
        http_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        streamable_http_stateless=True,
        authorization_server=as_url,
    )


async def main() -> None:
    server = create_server()
    server.collect(
        hub_search_models,
        model_info,
        hub_search_datasets,
        hub_search_spaces,
        search_papers,
        doc_search,
        space_run,
    )
    await server.serve(port=8080)
