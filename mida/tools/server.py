"""Serve scene-bound assessment tools over stdio MCP."""
import argparse
import asyncio
import json
from pathlib import Path
import sys
from contextlib import redirect_stdout
from importlib.metadata import version

from mida.tools.runtime import file_sha
from mida.tools.evaluation_session import runtime_session
from mida.tools.response_identity import TemporalResponseIdentity
from mida.tools.stable_evidence import StableEvidenceSession


def create_server(session):
    import mcp.types as types
    from mcp.server.lowlevel import Server
    if version("mcp") != "1.26.0":
        raise RuntimeError("Frozen MCP 1.26.0 required")
    server = Server("mida-evidence")

    @server.list_tools()
    async def list_tools():
        return [types.Tool(**tool) for tool in session.tools()]

    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        with redirect_stdout(sys.stderr):
            value = session.dispatch(name, arguments)
        return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(value, ensure_ascii=False, allow_nan=False))],
                                    structuredContent=value, isError=value.get("status") != "ok")
    return server


async def main(args):
    from mcp.server.stdio import stdio_server
    if file_sha(args.config) != args.sha:
        raise ValueError('config_hash_mismatch')
    config = json.loads(Path(args.config).read_text())
    original = runtime_session(config, args.output)
    session = TemporalResponseIdentity(original, config, args.output)
    if args.stable_evidence_ids:
        session = StableEvidenceSession(session, config['case_id'], Path(args.output))
    server = create_server(session)
    async with stdio_server() as (rd, wr):
        await server.run(rd, wr, server.create_initialization_options())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--sha', '--config-sha', dest='sha', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--stable-evidence-ids', action='store_true')
    asyncio.run(main(parser.parse_args()))
