from __future__ import annotations

from ..net import Net
from .base import Area, Found, Source
from .panoramax import Panoramax

__all__ = ["Area", "Found", "Source", "all_sources"]


def all_sources(net: Net) -> list[Source]:
    return [Panoramax(net)]
