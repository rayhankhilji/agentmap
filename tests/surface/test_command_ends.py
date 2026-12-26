"""The command ends when its answer is out, whatever a source still does in the background."""

import json
import os
import subprocess
import sys

import pytest

# The real command with one more tool. A thread that is no daemon keeps an ordinary Python program alive for ever.
PROGRAM = """
import atexit, sys, threading, time
from pydantic import BaseModel
from agentmap.core import AgentMapError
from agentmap.surface import catalog, cli

class Out(BaseModel):
    count: int = 7

def asks(fail: str = "") -> Out:
    threading.Thread(target=threading.Event().wait, daemon=False).start()
    if fail == "known":
        raise AgentMapError("no such place")
    if fail:
        raise ValueError("a mistake of ours")
    return Out()

catalog.tools()["asks"] = catalog.Tool("asks", "Test.", asks, "street", True, 60)
if sys.argv.pop(1) == "stuck":
    cli.END_S = 1
    atexit.register(threading.Event().wait)
else:
    atexit.register(lambda: print("saved", file=sys.stderr))
cli.main()
"""


def run(tmp_path, *args):
    return subprocess.run(
        [sys.executable, "-c", PROGRAM, *args],
        capture_output=True,
        text=True,
        timeout=50,
        env={**os.environ, "AGENTMAP_HOME": str(tmp_path)},
    )


def test_a_source_that_never_answers_does_not_hold_the_command(tmp_path):
    done = run(tmp_path, "free", "asks")
    assert done.returncode == 0 and json.loads(done.stdout)["count"] == 7
    assert "saved" in done.stderr  # what has to be saved at the end still is


def test_nor_does_something_that_hangs_while_it_saves(tmp_path):
    done = run(tmp_path, "stuck", "asks")
    assert done.returncode == 0 and json.loads(done.stdout)["count"] == 7


@pytest.mark.parametrize(
    ("args", "code", "said"),
    [
        (["asks", "--fail", "known"], 1, "error: no such place"),
        (["asks", "--fail", "other"], 1, "ValueError: a mistake of ours"),
        (["no_such_tool"], 1, "error: "),
    ],
)
def test_an_error_keeps_its_exit_code(tmp_path, args, code, said):
    done = run(tmp_path, "free", *args)
    assert done.returncode == code and said in done.stderr and done.stdout == ""
