import json
import sys

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def test_a_real_client_can_list_and_call(tmp_path):
    async def run():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-c", "from agentmap.surface.cli import main; main(['mcp'])"],
            env={"AGENTMAP_HOME": str(tmp_path)},
        )
        async with stdio_client(params) as (r, w), ClientSession(r, w) as session:
            await session.initialize()
            names = [t.name for t in (await session.list_tools()).tools]
            result = await session.call_tool("workspace_summary", {})
            return names, result

    names, result = anyio.run(run)
    assert "workspace_summary" in names
    assert not result.isError
    assert json.loads(result.content[0].text)["root"] == str(tmp_path)
