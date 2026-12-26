"""The real world, usable by agents.

Every tool is a function here: `agentmap.show(paths=["files/street/**/*.jpg"])`. `dir(agentmap)` lists them
and `help(agentmap.show)` describes one. Results are complete pydantic objects. Paths in them are relative
to the workspace: `agentmap.Workspace().path(p)` is the file.

`agentmap.forge` is a kit for building 3D models of real buildings from these pictures: `help(agentmap.forge)`.
"""

from __future__ import annotations

import importlib
from typing import Any

from .core import Workspace

__version__ = "0.0.1"


def _tools() -> dict[str, Any]:
    from .surface.catalog import tools

    return tools()


def __getattr__(name: str) -> Any:
    if name.startswith("_"):
        raise AttributeError(name)
    if name == "forge":
        return importlib.import_module("agentmap.forge")
    known = _tools()
    if name in known:
        return known[name].fn
    raise AttributeError(f"agentmap has no {name!r}; its tools are {', '.join(known)}")


def __dir__() -> list[str]:
    return sorted({*_tools(), "Workspace", "forge", "__version__"})


__all__ = ["Workspace", "__version__"]
