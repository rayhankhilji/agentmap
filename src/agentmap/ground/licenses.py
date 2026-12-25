"""Licences of the sources used here, as checked at each source."""

from __future__ import annotations

from datetime import UTC, datetime

from agentmap.core import License, Provenance

ODBL_OSM = License(
    id="ODbL-1.0",
    url="https://www.openstreetmap.org/copyright",
    attribution="© OpenStreetMap contributors",
    share_alike=True,
    commercial=True,
    derivatives=True,
)
ODBL_PARIS = License(
    id="ODbL-1.0",
    url="https://opendata.paris.fr/page/lalicence/",
    attribution="Ville de Paris, opendata.paris.fr",
    share_alike=True,
    commercial=True,
    derivatives=True,
)
ETALAB_IGN = License(
    id="etalab-2.0",
    url="https://www.etalab.gouv.fr/licence-ouverte-open-licence/",
    attribution="IGN",
    commercial=True,
    derivatives=True,
)
COPERNICUS_DEM = License(
    id="Copernicus-DEM-GLO-30",
    url="https://spacedata.copernicus.eu/documents/20123/121286/CSCDA_ESA_Mission-specific+Annex_31_Oct_22.pdf",
    attribution=(
        "Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH "
        "2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved"
    ),
    commercial=True,
    derivatives=True,
)
AGENTMAP_RULE = License(id="none", attribution=None, commercial=True, derivatives=True)


def now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


def rule(name: str, parents: list[str] | None = None) -> Provenance:
    """Provenance of something this library computed; the parents carry the real sources."""
    return Provenance(source=f"agentmap:{name}", license=AGENTMAP_RULE, parents=parents or [])


def merged(parents: list[Provenance], name: str) -> Provenance:
    """Provenance for a value made from several sources: share-alike if any of them is."""
    ids, seen = [], []
    for p in parents:
        tag = f"{p.source}:{p.source_id}" if p.source_id else p.source
        if tag not in ids:
            ids.append(tag)
        if p.license.id != "none" and p.license not in seen:
            seen.append(p.license)

    def every(field: str) -> bool | None:
        values = [getattr(x, field) for x in seen]
        return False if False in values else None if None in values else True

    if len(seen) == 1:
        lic = seen[0]
    elif not seen:
        lic = AGENTMAP_RULE
    else:
        lic = License(
            id=" AND ".join(sorted({x.id for x in seen})),
            attribution="; ".join(dict.fromkeys(x.attribution for x in seen if x.attribution)) or None,
            share_alike=any(x.share_alike for x in seen),
            commercial=every("commercial"),
            derivatives=every("derivatives"),
        )
    return Provenance(source=f"agentmap:{name}", license=lic, parents=ids)
