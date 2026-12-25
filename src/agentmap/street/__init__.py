"""Street-level imagery: what exists, moving through it, and exact views out of it.

    from agentmap.street import look, walk, fronts, angles, around, coverage, nearby, index, fetch

Loaded on first use, so that listing the tools stays fast.
"""

__all__ = ["angles", "coverage", "fetch", "fronts", "index", "look", "streets", "nearby", "around", "walk"]


def __getattr__(name: str):
    if name in __all__:
        from . import api

        return getattr(api, name)
    raise AttributeError(name)
