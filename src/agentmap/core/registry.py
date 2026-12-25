"""How an area offers a tool to agents.

Put functions in `agentmap/<area>/tools.py` and mark them with `@tool`. The MCP server, the CLI and the HTTP
API all read this registry, so a tool is written once. The docstring is what the agent sees: state what the
tool does, returns and cannot do. Never tell the agent how to think, plan or behave.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from collections.abc import Callable
from dataclasses import dataclass

AREAS = ("atlas", "street", "finds", "ground", "recon", "forge", "atmosphere", "surface", "overhead")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    fn: Callable
    area: str
    read_only: bool
    within_s: float = 120


_tools: dict[str, Tool] = {}


def tool(name: str, *, read_only: bool = False, within_s: float = 120) -> Callable[[Callable], Callable]:
    """Register a function. `read_only` means it changes nothing outside the workspace.

    After `within_s` seconds nothing more is fetched for a call: it returns what it has, with a gap for the rest,
    and the same call again continues. See `deadline`.
    """

    def register(fn: Callable) -> Callable:
        doc = inspect.getdoc(fn)
        if not doc:
            raise ValueError(f"tool {name!r} needs a docstring")
        known = _tools.get(name)
        if known and (known.fn.__module__, known.fn.__qualname__) != (fn.__module__, fn.__qualname__):
            raise ValueError(f"tool {name!r} is already defined in {known.fn.__module__}")
        parts = fn.__module__.split(".")
        area = parts[1] if parts[0] == "agentmap" and len(parts) > 1 else "custom"
        _tools[name] = Tool(name, doc, fn, area, read_only, within_s)
        return fn

    return register


# Areas whose tools could not be loaded, with the reason. A missing extra in one must not hide the others.
broken: dict[str, str] = {}


def discover() -> list[Tool]:
    """Import every area's tools module and return all tools, sorted by name. Failures land in `broken`."""
    for area in AREAS:
        module = f"agentmap.{area}.tools"
        try:
            if importlib.util.find_spec(module):
                importlib.import_module(module)
            broken.pop(area, None)
        except Exception as e:
            broken[area] = f"{type(e).__name__}: {e}"
    return sorted(_tools.values(), key=lambda t: t.name)
