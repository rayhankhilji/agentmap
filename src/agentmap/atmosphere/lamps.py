"""Real street lamps, from city registers and OpenStreetMap.

Paris publishes every luminaire with its flux and colour temperature. Elsewhere OpenStreetMap often knows
where the lamps stand, rarely what they emit; what is missing stays None.
"""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field

from agentmap.core import Evidence, LatLon, License, Provenance, distance, http

ODBL = "https://opendatacommons.org/licenses/odbl/1-0/"
PARIS = "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/eclairage-public/records"
OVERPASS = "https://overpass-api.de/api/interpreter"


class StreetLamp(BaseModel):
    id: str
    position: LatLon
    height_m: float | None = None
    lumens: float | None = Field(default=None, description="Luminous flux of the lamp")
    kelvin: float | None = Field(default=None, description="Colour temperature")
    mounting: str | None = Field(
        default=None, description="Post, wall bracket and so on, in the source's words"
    )
    model: str | None = None
    evidence: Evidence = Evidence.OBSERVED
    provenance: Provenance


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _paris(place: LatLon, radius: float) -> list[StreetLamp]:
    where = f"within_distance(geo_point_2d, geom'POINT({place.lon:.6f} {place.lat:.6f})', {radius:.0f}m)"
    found: dict[tuple, StreetLamp] = {}
    start, total = 0, 1
    while start < min(total, 1000):
        page = http.get_json(PARIS, {"where": where, "limit": 100, "offset": start})
        total = page["total_count"]
        start += 100
        for row in page["results"]:
            at = row.get("geo_point_2d") or {}
            if "lat" not in at:
                continue
            lamp = StreetLamp(
                id=f"paris-lamp-{row['cod_ouvrag']}-{row['foyer']}",
                position=LatLon(lat=at["lat"], lon=at["lon"]),
                height_m=_number(row.get("support_hauteur")),
                lumens=_number(row.get("lampe_flux")),
                kelvin=_number(row.get("lampe_temperature_couleur")),
                mounting=row.get("lib_ouvrag"),
                model=row.get("luminaire_libelle"),
                provenance=Provenance(
                    source="paris-eclairage-public",
                    source_id=str(row["foyer"]),
                    url="https://opendata.paris.fr/explore/dataset/eclairage-public/",
                    license=License(
                        id="ODbL-1.0",
                        url=ODBL,
                        attribution="Ville de Paris",
                        share_alike=True,
                        commercial=True,
                        derivatives=True,
                    ),
                    retrieved_at=datetime.now(UTC),
                ),
            )  # fmt: skip
            # The register lists a lantern again for its bracket; keep the row that says more.
            key = (row["foyer"], round(at["lat"], 6), round(at["lon"], 6))
            old = found.get(key)
            if old is None or (old.height_m is None and lamp.height_m is not None):
                found[key] = lamp
    return list(found.values())


def _osm(place: LatLon, radius: float) -> list[StreetLamp]:
    around = f"{radius:.0f},{place.lat:.6f},{place.lon:.6f}"
    query = f"[out:json][timeout:25];node[highway=street_lamp](around:{around});out;"
    data = http.get_json(OVERPASS, {"data": query})
    return [
        StreetLamp(
            id=f"osm-node-{n['id']}",
            position=LatLon(lat=n["lat"], lon=n["lon"]),
            height_m=_number(n.get("tags", {}).get("height")),
            lumens=_number(n.get("tags", {}).get("light:lumens") or n.get("tags", {}).get("light:flux")),
            kelvin=_number(n.get("tags", {}).get("light:colour_temperature")),
            mounting=n.get("tags", {}).get("lamp_mount") or n.get("tags", {}).get("support"),
            provenance=Provenance(
                source="openstreetmap",
                source_id=str(n["id"]),
                url=f"https://www.openstreetmap.org/node/{n['id']}",
                license=License(
                    id="ODbL-1.0",
                    url=ODBL,
                    attribution="© OpenStreetMap contributors",
                    share_alike=True,
                    commercial=True,
                    derivatives=True,
                ),
                retrieved_at=datetime.now(UTC),
            ),
        )  # fmt: skip
        for n in data["elements"]
    ]


def street_lamps(place: LatLon, radius: float = 120) -> list[StreetLamp]:
    """Recorded street lamps within `radius` metres, nearest first. An empty list means none are recorded
    there."""
    inside_paris = 48.80 < place.lat < 48.91 and 2.22 < place.lon < 2.47
    lamps = _paris(place, radius) if inside_paris else []
    lamps = lamps or _osm(place, radius)
    return sorted(lamps, key=lambda lamp: distance(place, lamp.position))
