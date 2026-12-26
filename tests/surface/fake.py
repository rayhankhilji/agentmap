"""An MCP server with a few tools that misbehave in the ways real ones do."""

import os
import subprocess
import sys
import time
from typing import Literal

from PIL import Image
from pydantic import BaseModel

from agentmap.core import AgentMapError, Tool, Workspace
from agentmap.surface import catalog, jobs, pictures


class Out(BaseModel):
    count: int = 0
    unknown: str | None = None
    preview: str | None = None
    items: list[dict] = []


def slow(steps: int = 4, step_s: float = 0.2) -> Out:
    """Works in steps and skips the ones already done."""
    ws, new = Workspace(), 0
    for i in range(steps):
        if not ws.path(f"files/slow/{i}").exists():
            time.sleep(step_s)
            ws.write("slow", str(i), b"x")
            new += 1
        jobs.progress(i + 1, steps, f"step {i}")
    return Out(count=new)


def noisy() -> Out:
    """Prints, starts a child that prints and reads."""
    print("noise from python")
    os.write(1, b"noise from a library\n")
    child = "import sys; sys.stdin.read(); print('noise from a child')"
    subprocess.run([sys.executable, "-c", child], timeout=5)
    return Out(count=1)


def picture() -> Out:
    """Has a picture."""
    ims = [(Image.new("RGB", (900, 600), c), c) for c in ("red", "green", "blue")]
    return Out(preview=pictures.sheet(ims, "colours"))


def long(kind: Literal["a", "b"] = "a", names: list[str] | None = None) -> Out:
    """Returns more than fits."""
    return Out(items=[{"id": f"{kind}{i}", "note": "x" * 60, "file": "files/slow/0"} for i in range(500)])


def fails(how: str = "expected") -> Out:
    """Fails."""
    if how == "expected":
        raise AgentMapError("nothing within 150 m; the nearest is 2 km away")
    if how == "missing":
        import torch_that_is_not_there  # noqa: F401
    raise KeyError("oops")


def dies() -> Out:
    """Is killed after its first step, as for lack of memory."""
    Workspace().write("slow", "0", b"x")
    os._exit(9)


def install() -> None:
    known = catalog.tools()
    for fn in (slow, noisy, picture, long, fails, dies):
        known[fn.__name__] = Tool(fn.__name__, fn.__doc__, fn, "recon", False)


if __name__ == "__main__":
    from agentmap.surface.server import serve

    install()
    serve()
