import base64
import io
import json
import sys
from pathlib import Path

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from PIL import Image

FAKE = str(Path(__file__).with_name("fake.py"))


def talk(home, conversation, wait="40", roots=None, cwd=None):
    """Run `conversation(session)` against a real server process."""

    async def list_roots(_):
        return types.ListRootsResult(roots=[types.Root(uri=Path(r).as_uri()) for r in roots])

    async def run():
        env = {"AGENTMAP_WAIT_S": wait} | ({"AGENTMAP_HOME": str(home)} if home else {})
        params = StdioServerParameters(command=sys.executable, args=[FAKE], env=env, cwd=cwd)
        with anyio.fail_after(30):
            async with (
                stdio_client(params) as (r, w),
                ClientSession(r, w, list_roots_callback=list_roots if roots else None) as session,
            ):
                await session.initialize()
                return await conversation(session)

    return anyio.run(run)


def body(result):
    assert not result.isError, result.content[0].text
    return json.loads(result.content[0].text)


def test_list_and_call(tmp_path):
    async def go(s):
        return await s.list_tools(), await s.call_tool("workspace", {})

    listed, result = talk(tmp_path, go)
    tools = {t.name: t for t in listed.tools}
    assert {"show", "workspace", "job"} <= set(tools)
    long = tools["long"].inputSchema["properties"]
    assert long["kind"] == {"default": "a", "enum": ["a", "b"], "type": "string"}
    assert long["names"] == {"items": {"type": "string"}, "type": "array"}
    assert body(result)["root"] == str(tmp_path)


def test_pictures_arrive_as_pictures(tmp_path):
    result = talk(tmp_path, lambda s: s.call_tool("picture", {}))
    assert Path(body(result)["preview"]).is_file()
    image = result.content[1]
    assert image.type == "image" and result.structuredContent is None
    assert max(Image.open(io.BytesIO(base64.b64decode(image.data))).size) <= 1568


def test_long_results_are_cut_and_kept_whole(tmp_path):
    (tmp_path / "files/slow").mkdir(parents=True)
    (tmp_path / "files/slow/0").write_text("x")
    data = body(talk(tmp_path, lambda s: s.call_tool("long", {})))
    assert data["_cut"]["items"] == f"{len(data['items'])} of 500"
    assert len(json.dumps(data)) < 9000
    whole = json.loads(Path(data["_full"]).read_text())
    assert len(whole["items"]) == 500
    assert whole["items"][0]["file"] == str(tmp_path / "files/slow/0")
    assert "unknown" not in data


def test_output_of_libraries_does_not_reach_the_protocol(tmp_path):
    assert body(talk(tmp_path, lambda s: s.call_tool("noisy", {})))["count"] == 1


@pytest.mark.parametrize(
    "name,args,said",
    [
        ("fails", {}, "the nearest is 2 km away"),
        ("fails", {"how": "crash"}, "fault in Agent Map: KeyError"),
        ("fails", {"how": "missing"}, "agentmap setup"),
        ("long", {"kidn": "a"}, "no parameter 'kidn' (similar: kind)"),
        ("long", {"kind": "c"}, "'a' or 'b'"),
        ("lnog", {}, "similar: long"),
        ("job", {"id": "nope"}, "no job 'nope'"),
        ("job", {"id": "../../x"}, "no job"),
        ("job", {"idd": "x"}, "parameters: id, cancel"),
        ("workspace", {"path": "../../../etc/passwd"}, "outside the workspace"),
        ("show", {"paths": ["/etc/*"]}, "outside the workspace"),
    ],
)
def test_errors_say_what_is_possible(tmp_path, name, args, said):
    result = talk(tmp_path, lambda s: s.call_tool(name, args))
    assert result.isError and said in result.content[0].text


def test_a_slow_call_becomes_a_job(tmp_path):
    seen = []

    async def on_progress(done, total, note):
        seen.append((done, total, note))

    async def go(s):
        first = await s.call_tool("slow", {"steps": 12}, progress_callback=on_progress)
        listed = await s.call_tool("job", {})
        id = body(first)["job"]
        result = first
        for _ in range(10):
            result = await s.call_tool("job", {"id": id})
            if "count" in body(result):
                break
        return first, listed, result

    first, listed, result = talk(tmp_path, go, wait="0.6")
    assert body(first)["state"] == "running"
    assert body(listed)["jobs"][0]["job"] == body(first)["job"]
    assert body(result)["count"] == 12
    assert seen and seen[0][1] == 12


def test_a_job_survives_its_process(tmp_path):
    async def begin(s):
        return await s.call_tool("slow", {"steps": 8})

    id = body(talk(tmp_path, begin, wait="0.5"))["job"]

    async def come_back(s):
        return await s.call_tool("job", {}), await s.call_tool("job", {"id": id})

    async def ask(s):
        return await s.call_tool("job", {"id": id})

    assert body(talk(tmp_path, ask, wait="0"))["restarts"] == 1
    again = body(talk(tmp_path, ask, wait="0"))
    assert again["state"] == "running" and again["restarts"] == 2
    listed, result = talk(tmp_path, come_back)
    assert body(listed)["jobs"][0]["state"] == "interrupted" and body(listed)["jobs"][0]["restarts"] == 2
    assert 0 < body(result)["count"] < 8  # only what was missing


def test_after_a_crash_the_next_server_says_what_was_lost(tmp_path):
    async def die(s):
        with anyio.move_on_after(10):
            await s.call_tool("dies", {})

    with pytest.raises(BaseException):  # noqa: B017  the client sees its server vanish
        talk(tmp_path, die)
        raise RuntimeError
    after = talk(tmp_path, lambda s: s.call_tool("slow", {"steps": 1}))
    answer, notice = (c.text for c in after.content)
    assert "ended during dies-" in notice and "1 in files/slow" in notice and json.loads(answer)["count"] == 0
    assert len(talk(tmp_path, lambda s: s.call_tool("slow", {"steps": 1})).content) == 1  # said once


def test_cancel(tmp_path):
    async def go(s):
        id = body(await s.call_tool("slow", {"steps": 100}))["job"]
        stopped = await s.call_tool("job", {"id": id, "cancel": True})
        return stopped, await s.call_tool("job", {"id": id})

    stopped, after = talk(tmp_path, go, wait="0.3")
    assert body(stopped)["state"] == "cancelled"
    assert after.isError and "was cancelled" in after.content[0].text


def test_the_workspace_is_the_clients_project(tmp_path):
    project = tmp_path / "my project"
    project.mkdir()
    result = talk(None, lambda s: s.call_tool("workspace", {}), roots=[project], cwd="/")
    assert body(result)["root"] == str(project / "agentmap")
    (project / ".git").mkdir()
    result = talk(None, lambda s: s.call_tool("workspace", {}), roots=[project], cwd="/")
    assert body(result)["root"] == str(project / ".agentmap")
