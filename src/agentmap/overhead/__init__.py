"""The view from above: open aerial and satellite pictures, worldwide."""

from __future__ import annotations

import importlib

# Loaded on first use: listing the tools must not cost the import of everything behind them.
_WHERE = {
    "available": "api",
    "city_block": "api",
    "flight": "api",
    "look": "api",
    "picture": "api",
    "Window": "readers",
}
__all__ = ["Window", "available", "city_block", "flight", "look", "picture"]


def __getattr__(name: str):
    if name in _WHERE:
        return getattr(importlib.import_module(f"{__name__}.{_WHERE[name]}"), name)
    raise AttributeError(name)
