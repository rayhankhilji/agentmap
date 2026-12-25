"""New Zealand: the national 1 m surface and terrain models of LINZ, one file per Topo50 map sheet."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime

from agentmap.core import License

from ..grid import Bounds, Survey
from . import _raster as r

_ROOT = "https://nz-elevation.s3-ap-southeast-2.amazonaws.com/new-zealand/new-zealand"
_EPSG = 2193
_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # map sheets skip I and O

_LICENSE = License(
    id="CC-BY-4.0",
    url="https://creativecommons.org/licenses/by/4.0/",
    attribution="Sourced from the LINZ Data Service (Toitū Te Whenua Land Information New Zealand), CC BY 4.0",
    commercial=True,
    derivatives=True,
)


def _sheet(x: float, y: float) -> str:
    """Topo50 sheet: 24 km wide, 36 km high, AS21 with its corner at 1492000, 6234000."""
    column = int((x - 1492000) // 24000) + 21
    row = int((6234000 - y) // 36000) + _LETTERS.index("S")
    return f"{_LETTERS[row // 24]}{_LETTERS[row % 24]}{column:02d}"


def _surveys(item: dict) -> set[str]:
    """Names such as wellington-city_2019-2020 from which a sheet was made."""
    links = (link["href"] for link in item["links"] if link["rel"] == "derived_from")
    return {h.split("/")[4] for h in links}


class _Linz:
    id = "linz"
    rank = 10
    bounds = Bounds(-47.4, 166.3, -34.0, 178.7)

    def fetch(self, where: Bounds) -> Survey | None:
        box = r.project(where, _EPSG, 1)
        names = {_sheet(x, y) for x in (box[0], box[2] - 1) for y in (box[1] + 1, box[3])}
        items = {n: r.fetch_optional(f"{_ROOT}/dsm_1m/2193/{n}.json") for n in sorted(names)}
        names = [n for n, body in items.items() if body]
        if not names:
            return None
        urls = [f"{_ROOT}/{k}_1m/2193/{n}.tiff" for k in ("dsm", "dem") for n in names]
        parts = r.together(*(lambda u=u: r.cog_window(u, box, _EPSG) for u in urls))
        made_from = sorted(set().union(*(_surveys(json.loads(items[n])) for n in names)))
        year = re.search(r"_(\d{4})", made_from[0]) if len(made_from) == 1 else None
        return r.survey(
            r.paste(parts[: len(names)], box, 1, _EPSG),
            r.paste(parts[len(names) :], box, 1, _EPSG),
            source=self.id,
            source_id=f"{', '.join(names)} from {', '.join(made_from)}",
            url="https://registry.opendata.aws/nz-elevation/",
            license=_LICENSE,
            # A sheet joins several surveys without saying which cell is whose; known only if there is one.
            captured_at=datetime(int(year[1]), 1, 1, tzinfo=UTC) if year else None,
            # The national LiDAR specification asks for 20 cm at 95 percent confidence, which is 10 cm one sigma.
            error=0.10,
            vertical="EPSG:7839",
        )


SOURCE = _Linz()
