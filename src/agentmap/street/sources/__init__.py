from __future__ import annotations

from ..net import Net
from .amsterdam import Amsterdam
from .base import Area, Found, Source
from .kartaview import KartaView
from .mapillary import Mapillary
from .panoramax import Panoramax

__all__ = ["Area", "Found", "Source", "all_sources"]


def all_sources(net: Net) -> list[Source]:
    return [Panoramax(net), KartaView(net), Mapillary(net), Amsterdam(net)]
