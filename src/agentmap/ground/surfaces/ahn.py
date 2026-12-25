"""Netherlands: AHN, 0.5 m, the newest generation published for each square kilometre.

The 1 km sheets of basisdata.nl (the download location that ahn.nl links to) give, for every generation, the
highest point per cell as surface and the mean ground point as terrain. PDOK's coverage service still holds
generation 4, averaged by inverse distance, which rounds roof edges; so it is not used here.
"""

from __future__ import annotations

from datetime import UTC, datetime

from agentmap.core import License

from .. import net
from ..grid import Bounds, Grid, Survey
from . import _raster as r

_ROOT = "https://basisdata.nl/hwh-ahn"
_EPSG = 28992

_ZERO = License(
    id="CC0-1.0",
    url="https://creativecommons.org/publicdomain/zero/1.0/",
    attribution="Actueel Hoogtebestand Nederland (AHN)",
    commercial=True,
    derivatives=True,
)
_BY = License(
    id="CC-BY-4.0",
    url="https://creativecommons.org/licenses/by/4.0/",
    attribution="Actueel Hoogtebestand Nederland (AHN), CC BY 4.0",
    commercial=True,
    derivatives=True,
)


def _paths(x: int, y: int) -> list[tuple[int, int | None, str]]:
    """(generation, year if it is in the name, path with {} for the product) of one sheet, newest first."""
    sheet, short = f"{x:06d}_{y:06d}", f"{x}_{y:06d}"
    return [
        (6, 2026, f"AHN6/{{}}_50cm/AHN6_2026_{{}}_{short}.TIF"),
        (6, 2025, f"AHN6/{{}}_50cm/AHN6_2025_{{}}_{sheet}.TIF"),
        (5, None, f"AHN5_KM/{{}}_50cm/AHN5_{{}}_{sheet}.TIF"),
        (4, None, f"AHN4_KM/{{}}_50cm/AHN4_{{}}_{sheet}.TIF"),
    ]


def _sheet(x: int, y: int) -> tuple[int, int | None, str, Grid, Grid | None] | None:
    for generation, year, path in _paths(x, y):
        # The store answers 403 for files that do not exist.
        dsm = r.fetch_optional(f"{_ROOT}/{path.format('03a_DSM', 'R')}", missing=(403, 404))
        if dsm:
            dtm = r.fetch_optional(f"{_ROOT}/{path.format('02a_DTM', 'M')}", missing=(403, 404))
            return (
                generation,
                year,
                f"AHN{generation} {x:06d}_{y:06d}",
                r.read_tiff(dsm, _EPSG),
                r.read_tiff(dtm, _EPSG) if dtm else None,
            )
    return None


class _Ahn:
    id = "ahn"
    rank = 10
    bounds = Bounds(50.75, 3.3, 53.6, 7.25)

    def fetch(self, where: Bounds) -> Survey | None:
        box = r.project(where, _EPSG, 0.5)
        left, bottom, right, top = (int(v // 1000) * 1000 for v in box)
        sheets = [(x, y) for x in range(left, right + 1, 1000) for y in range(bottom, top + 1, 1000)]
        found = [s for s in r.together(*(lambda s=s: _sheet(*s) for s in sheets)) if s]
        if not found:
            # A store that turned us away would look the same, so make sure that it still answers.
            net.fetch(f"{_ROOT}/AUX/bladwijzer/index.html", max_age_days=0)
            return None
        generations = sorted({s[0] for s in found}, reverse=True)
        years = {s[1] for s in found}
        return r.survey(
            r.paste((s[3] for s in found), box, 0.5, _EPSG),
            r.paste((s[4] for s in found), box, 0.5, _EPSG),
            source=self.id,
            source_id=", ".join(s[2] for s in found),
            url="https://www.ahn.nl/dataroom",
            license=_BY if generations[0] >= 5 else _ZERO,
            # Generation 6 sheets name their year; 5 was flown in 2023 and 2024, 4 in 2020-2022, not per sheet.
            captured_at=datetime(min(years), 1, 1, tzinfo=UTC)
            if len(years) == 1 and None not in years
            else None,
            # ahn.nl states at most 5 cm systematic and 5 cm random for a point on hard flat ground;
            # both together are 7 cm.
            error=0.07,
            vertical="EPSG:5709",
        )


SOURCE = _Ahn()
