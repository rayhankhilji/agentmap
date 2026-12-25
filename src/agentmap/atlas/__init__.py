"""The planet index: every street-level picture we may use, found by place. Needs the extra `atlas`."""

from __future__ import annotations

__all__ = ["Atlas", "Pictures", "open"]


def __getattr__(name: str):
    if name in __all__:
        from . import index

        return getattr(index, name)
    raise AttributeError(name)
