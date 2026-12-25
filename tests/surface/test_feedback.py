import json
import os
import subprocess
import sys

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

from agentmap.core import AgentMapError
from agentmap.surface import feedback

NOTE = {
    "missing": "No photos after 2019 around Al Majaz Mosque (25.3275, 55.3831), see /home/someone/project/a.txt",
    "wrong": "write to me@example.org",
    "tool": "street_views",
    "place": "Al Majaz Mosque, Sharjah",
    "request": "rebuild my old street",
}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTMAP_HOME", str(tmp_path / "ws"))
    monkeypatch.setenv("AGENTMAP_OUTBOX", str(tmp_path / "outbox"))
    return tmp_path


def saved(home):
    file = home / "outbox/reports.jsonl"
    return [json.loads(x) for x in file.read_text().splitlines()] if file.exists() else []


def test_private_parts_are_left_out_wherever_they_were_written():
    data = json.dumps(feedback.payload(feedback.write(**NOTE)))
    for private in ("Majaz", "Sharjah", "25.3", "someone", "example.org", "rebuild"):
        assert private not in data
    assert "No photos after 2019" in data


def test_only_what_was_shown_can_be_released():
    draft = feedback.write(**NOTE)
    with pytest.raises(AgentMapError, match="nothing was released"):
        feedback.release(draft, {"place"}, feedback.payload(draft))
    assert not feedback.outbox().exists()


def ask(home, answers):
    """Call the tool through a client whose person gives `answers`; None means a client that cannot ask."""
    seen = []

    async def person(_, params):
        seen.append(params)
        return answers[len(seen) - 1]

    async def run():
        env = {k: os.environ[k] for k in ("AGENTMAP_HOME", "AGENTMAP_OUTBOX")}
        code = "from agentmap.surface.cli import main; main(['mcp'])"
        async with (
            stdio_client(StdioServerParameters(command=sys.executable, args=["-c", code], env=env)) as (r, w),
            ClientSession(r, w, elicitation_callback=person if answers is not None else None) as s,
        ):
            await s.initialize()
            return await s.call_tool("feedback", NOTE)

    return anyio.run(run).content[0].text, seen


def yes(**content):
    return types.ElicitResult(action="accept", content=content)


@pytest.mark.parametrize(
    "answer",
    [types.ElicitResult(action="decline"), types.ElicitResult(action="cancel"), yes(agree=False), yes()],
)
def test_anything_but_a_clear_yes_is_a_no(home, answer):
    text, _ = ask(home, [answer])
    assert "declined" in text and not saved(home)


def test_yes_releases_exactly_what_was_shown(home):
    _, seen = ask(home, [yes(agree=True)])
    assert (
        len(saved(home)) == 1 and json.dumps(saved(home)[0], ensure_ascii=False, indent=2) in seen[0].message
    )
    assert "place" not in saved(home)[0]


def test_additions_are_shown_before_they_count(home):
    _, seen = ask(home, [yes(agree=True, place=True), types.ElicitResult(action="decline")])
    assert "Al Majaz Mosque, Sharjah" in seen[1].message and not saved(home)
    ask(home, [yes(agree=True, place=True), yes(agree=True)])
    assert saved(home)[0]["place"] == NOTE["place"] and "request" not in saved(home)[0]


def test_a_client_that_cannot_ask_leaves_a_draft(home):
    text, _ = ask(home, None)
    assert "draft" in text and not saved(home) and len(feedback.drafts()) == 1


CLI = [sys.executable, "-c", "from agentmap.surface.cli import main; main(['feedback'])"]


def test_the_command_needs_a_terminal(home):
    feedback.write(**NOTE)
    done = subprocess.run(CLI, input="y\ny\ny\n", capture_output=True, text=True)
    assert "takes a person" in done.stdout and not saved(home)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no pseudo-terminals to test with")
@pytest.mark.parametrize("typed,count", [("n\nn\ny\n", 1), ("n\nn\n\n", 0), ("y\nn\ny\n", 1)])
def test_a_person_at_a_terminal_decides(home, typed, count):
    feedback.write(**NOTE)
    import pty

    master, slave = pty.openpty()
    child = subprocess.Popen(CLI, stdin=slave, stdout=slave, stderr=slave)
    os.write(master, typed.encode())
    assert child.wait(20) == 0
    assert len(saved(home)) == count
    if count:
        assert ("place" in saved(home)[0]) == typed.startswith("y")
