"""Where people live: every populated 30 arc-second cell of the world, with its country and its city.

    uv run --all-extras python -m agentmap.atlas.people OUT_DIR

writes cells.parquet, countries.parquet, cities.parquet and stats.json to OUT_DIR, and keeps downloads in OUT_DIR/raw.

Sources (downloaded 25 December 2026; SHA256 below pins the exact files)
- Population: GHS-POP R2023A V1.0, epoch 2025 (a projection), 30 arc-seconds, EPSG:4326, from the JRC's own bucket in
  the Registry of Open Data on AWS (https://registry.opendata.aws/ghs-pop/). CC BY 4.0.
  Attribution: "Schiavina M., Freire S., Carioli A., MacManus K. (2023): GHS-POP R2023A - GHS population grid
  multitemporal (1975-2030). European Commission, Joint Research Centre. doi:10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE"
- Urban centres: GHS-UCDB R2024A V1.2 (epoch 2025). European Commission reuse notice: reuse authorised, provided the
  source is acknowledged. Official place: https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_UCDB_GLOBE_R2024A/ .
  The JRC's services were down until 4 January 2027, so the file comes from a Zenodo record that says it includes it
  unchanged under its own terms (the CC BY-NC of that record covers its authors' tables, not this file).
  Attribution: "Mari Rivero I. et al. (2024): GHS-UCDB R2024A - GHS Urban Centre Database 2025. European Commission,
  Joint Research Centre. doi:10.2905/1A338BE6-7EAF-480C-9664-3A8ADE88CBCD. (c) European Union, 1995-2025"
- Countries: geoBoundaries CGAZ ADM0, main branch. CC BY 4.0.
  Attribution: "geoBoundaries, William & Mary geoLab, www.geoboundaries.org (Runfola et al. 2020,
  doi:10.1371/journal.pone.0231866)"
- Territories with an ISO code of their own, which CGAZ counts to their sovereign state (Hong Kong, Puerto Rico,
  Réunion, ...): Natural Earth 1:10m admin 0 map subunits v5.1.2. Public domain. "Made with Natural Earth."
- Check only: UN World Population Prospects 2024, medium variant, 1 July 2025. CC BY 3.0 IGO.
  Attribution: "United Nations, DESA, Population Division (2024). World Population Prospects 2024."

The grid
key = row * 43200 + col, row 0 at latitude +90, col 0 at longitude -180. The file's pixels are 1/120 degree, but its
origin is 0.05 cell (1.5 arc-seconds) south and east of the whole-degree grid: raster row r is grid row r + 108 and
raster column c is grid column c - 1, and the cell's true north-west corner is (90 - (row + 0.05) / 120,
-180 + (col + 0.05) / 120). Population is not resampled; lon and lat are the true centres. Use `key_of()` to put a
point into its cell: flooring on the whole-degree grid puts about one point in ten into a neighbour.
The file has 43202 columns; the outer ones repeat cells across the antimeridian, and the larger value is kept.

Countries
A cell belongs to the CGAZ polygon that contains its centre, otherwise (coast, small islands) to the nearest one.
CGAZ's disputed zones get the code in DISPUTED: ISO's own code where there is one (PSE, ESH, FLK), otherwise the
state that administers it, or most of it. This is a convention for counting people, not a statement about status.
Crimea is in Ukraine in CGAZ. Kosovo is XKX, which is user-assigned and not in ISO 3166-1.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sqlite3
import sys
import zipfile
from pathlib import Path

import numpy as np

from agentmap.core.http import download

_S3 = "https://jrc-ghsl.s3.amazonaws.com"
SOURCES = {
    "pop.tif": f"{_S3}/ghs-pop/r2023a/4326/30asec/2025/GHS_POP_E2025_GLOBE_R2023A_4326_30ss_V1_0.tif",
    "ucdb.zip": "https://zenodo.org/api/records/25417423/files/GHS_UCDB_GLOBE_R2024A_V1_2.zip/content",
    "cgaz.gpkg": "https://media.githubusercontent.com/media/wmgeolab/geoBoundaries/main/releaseData/CGAZ/geoBoundariesCGAZ_ADM0.gpkg",
    "ne.geojson": "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_admin_0_map_subunits.geojson",
    "wpp.csv.gz": "https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)/CSV_FILES/WPP2024_TotalPopulationBySex.csv.gz",
}
SHA256: dict[str, str] = {
    "pop.tif": "359478369859170f73d1ab37fbcd646938ad4cf461f5fea126e02832500899ec",
    "cgaz.gpkg": "6bdeb27072cf3759edfe9d31e037ebaf2481d9e0fa5ad18c1036346e42b4c41a",
    "ne.geojson": "76896018b9265072d8063e118e46df765be0ceb54a803b1a2571ebe25b36a071",
    "wpp.csv.gz": "66b84489fd7875b62de9b40d960b803b8c8439367c98deab89c2f770970925b9",
    "GHS_UCDB_GLOBE_R2024A.gpkg": "56e60b7cbfc776b23493d5684aa5d0d7d6940fc3dd9a3881fa52599f20fd80fc",
}
UCDB_FILE = "GHS_UCDB_GLOBE_R2024A.gpkg"
UCDB_LAYER = "GHSL_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"

COLS = 43200
MAXN = 512  # more than there are countries, territories and disputed zones
OFFSET = 0.05  # of a cell; see "The grid"
ROW0, COL0 = 108, -1  # grid row and column of the raster's first pixel
BAND = 512  # raster rows read at a time
# CGAZ code of a disputed zone -> code used here
DISPUTED = {
    "111": "SDN",  # Abyei
    "112": "CHN",  # Aksai Chin
    "113": "CHN",  # small zones on the border of China and India
    "114": "CHN",  # Demchok
    "115": "HRV",  # Dragonja
    "116": "BFA",  # Dramana-Shakatoe
    "117": "FLK",  # Falkland Islands
    "118": "PSE",  # Gaza Strip
    "119": "IND",  # Kalapani
    "120": "BRA",  # Isla Brasilera
    "121": "IND",  # Siachen-Saltoro
    "122": "BEN",  # Koualou
    "123": "KOR",  # Liancourt Rocks
    "124": "ISR",  # No Man's Land
    "125": "CHN",  # Paracel Islands
    "126": "SAU",  # Sanafir and Tiran
    "127": "JPN",  # Senkaku
    "128": "PHL",  # Spratly Islands
    "129": "PSE",  # West Bank
    "ESH": "ESH",  # Western Sahara
}
# Natural Earth subunits whose ISO code is missing there
_SUBUNIT_ISO = {
    "SHS": "SHN",
    "SHT": "SHN",
    "BAC": "SHN",
    "IOD": "IOT",
    "GGA": "GGY",
    "GGS": "GGY",
    "GGH": "GGY",
}
_SOVEREIGN = {
    "China": "CHN", "France": "FRA", "United States of America": "USA", "United Kingdom": "GBR",
    "Netherlands": "NLD", "Denmark": "DNK", "Norway": "NOR", "Finland": "FIN", "Australia": "AUS",
    "New Zealand": "NZL",
}  # fmt: skip


def key_of(lon, lat):
    """Cell key of points in WGS84 degrees, on the true cell edges. Takes numbers or arrays."""
    row = np.floor((90 - np.asarray(lat, float)) * 120 - OFFSET).astype(np.int64)
    col = np.floor((np.asarray(lon, float) + 180) * 120 - OFFSET).astype(np.int64) % COLS
    return row * COLS + col


def fetch(raw: Path) -> None:
    """Download what is missing and check that every file is the one this script was written for."""
    for name, url in SOURCES.items():
        if not (raw / (UCDB_FILE if name == "ucdb.zip" else name)).exists():
            download(url, raw / name)
    if (raw / "ucdb.zip").exists():
        with zipfile.ZipFile(raw / "ucdb.zip") as z:
            z.extract(UCDB_FILE, raw)
        (raw / "ucdb.zip").unlink()
    for name, expected in SHA256.items():
        with (raw / name).open("rb") as f:
            found = hashlib.file_digest(f, "sha256").hexdigest()
        if found != expected:
            raise SystemExit(f"{name} is not the file this script was written for: sha256 {found}")


def _gpkg_rows(path: Path, table: str, columns: list[str]):
    """(shapely geometry, *columns) of each row of a GeoPackage layer."""
    import shapely

    envelope = [0, 32, 48, 48, 64]
    with sqlite3.connect(path) as db:
        for blob, *rest in db.execute(f'select geom, {", ".join(columns)} from "{table}"'):
            yield shapely.from_wkb(blob[8 + envelope[blob[3] >> 1 & 7] :]), *rest


def _unit(lon, lat) -> np.ndarray:
    lon, lat = np.radians(lon), np.radians(lat)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def _bands(pop):
    """(first raster row, population of the raster's 43200 distinct columns), from north to south."""
    from rasterio.windows import Window

    for r in range(0, pop.height, BAND):
        a = pop.read(1, window=Window(0, r, pop.width, min(BAND, pop.height - r)))
        a[:, 43200] = np.maximum(a[:, 43200], a[:, 0])
        a[:, 1] = np.maximum(a[:, 1], a[:, 43201])
        yield r, a[:, 1:43201]


def _burn(grid: np.ndarray, geometry, value: int, t) -> None:
    """Write `value` into the still empty cells whose centre is inside. Part by part, to need little memory."""
    import shapely
    from rasterio import Affine
    from rasterio.features import rasterize

    for part in shapely.get_parts(geometry):
        w, s, e, n = part.bounds
        c0, c1 = max(0, int((w - t.c) / t.a)), min(grid.shape[1], int((e - t.c) / t.a) + 1)
        r0, r1 = max(0, int((n - t.f) / t.e)), min(grid.shape[0], int((s - t.f) / t.e) + 1)
        if c1 > c0 and r1 > r0:
            here = t * Affine.translation(c0, r0)
            mask = rasterize([(part, 1)], (r1 - r0, c1 - c0), transform=here, dtype="uint8")
            view = grid[r0:r1, c0:c1]
            view[(mask == 1) & (view == 0)] = value


def _territories(path: Path, known: set[str]) -> tuple[dict[str, tuple], list[tuple]]:
    """{iso3: (name, sovereign, geometry)} of what CGAZ does not separate, and (sovereign, iso3, geometry) of all."""
    import shapely

    found, everything = {}, []
    for f in json.loads(path.read_text(encoding="utf-8"))["features"]:
        p, g = f["properties"], shapely.geometry.shape(f["geometry"])
        sovereign = _SOVEREIGN.get(p["SOVEREIGNT"], p["SOVEREIGNT"])
        iso = _SUBUNIT_ISO.get(p["SU_A3"], p["ISO_A3_EH"])
        everything.append((sovereign, iso, g))
        if iso not in known and iso != "-99" and sovereign in known:
            name, _, before = found.get(
                iso, (p["ADMIN"] if iso == p["ADM0_A3"] else p["NAME_LONG"], "", None)
            )
            found[iso] = (name, sovereign, g if before is None else shapely.union_all([before, g]))
    return found, everything


def assign_countries(raw: Path, pop):
    """A grid of country numbers for the 43200 distinct raster columns, the list of codes, names, and what was done."""
    import shapely
    from rasterio import Affine
    from scipy.spatial import cKDTree

    t = pop.transform * Affine.translation(1, 0)
    codes, names, zones = ["none"], {}, {}
    grid = np.zeros((pop.height, COLS), np.uint16)
    disputed = np.zeros(MAXN, bool)
    points, owner = [], []
    for g, code, kind, name in _gpkg_rows(
        raw / "cgaz.gpkg", "globalADM0", ["shapeGroup", "shapeType", "shapeName"]
    ):
        number = len(codes)
        codes.append(DISPUTED[code] if kind == "DISP" else code)
        disputed[number] = kind == "DISP"
        zones[number] = name
        if kind != "DISP":
            names[code] = name
        _burn(grid, g, number, t)
        xy = shapely.get_coordinates(g)
        points.append(_unit(*xy.T).astype(np.float32))
        owner.append(np.full(len(xy), number, np.uint16))
    territories, everything = _territories(raw / "ne.geojson", {c for c in codes if c.isalpha()})
    numbers = {}
    for iso, (name, *_) in territories.items():
        numbers[iso] = len(codes)
        codes.append(iso)
        names[iso] = name
    assert len(codes) < MAXN

    # Populated cells near a territory that CGAZ gives to its sovereign state, or to nobody
    rows, cols, people = [], [], []  # populated cells outside every CGAZ polygon
    near = {iso: ([], []) for iso in territories}
    boxes = {
        iso: [(w - 0.3, s - 0.3, e + 0.3, n + 0.3) for w, s, e, n in shapely.bounds(shapely.get_parts(g))]
        for iso, (_, _, g) in territories.items()
    }
    sovereigns = {iso: [i for i, c in enumerate(codes) if c == s] for iso, (_, s, _) in territories.items()}
    for r0, a in _bands(pop):
        view = grid[r0 : r0 + len(a)]
        populated = a > 0
        r, c = np.nonzero(populated & (view == 0))
        rows.append(r + r0), cols.append(c), people.append(a[r, c])
        top, bottom = t.f + r0 * t.e, t.f + (r0 + len(a)) * t.e
        for iso in territories:
            mask = np.zeros(a.shape, bool)
            for w, s, e, n in boxes[iso]:
                if s < top and n > bottom:
                    i0, i1 = max(0, int((n - top) / t.e)), max(0, int((s - top) / t.e) + 1)
                    j0, j1 = max(0, int((w - t.c) / t.a)), max(0, int((e - t.c) / t.a) + 1)
                    mask[i0:i1, j0:j1] = True
            if mask.any():
                r, c = np.nonzero(mask & populated & np.isin(view, [0, *sovereigns[iso]]))
                near[iso][0].append(r + r0), near[iso][1].append(c)
    for iso, (_, sovereign, g) in territories.items():
        if not near[iso][0]:
            continue
        r, c = np.concatenate(near[iso][0]), np.concatenate(near[iso][1])
        if not len(r):
            continue
        x, y = t.c + (c + 0.5) * t.a, t.f + (r + 0.5) * t.e
        p = shapely.points(x, y)
        extent = shapely.box(x.min() - 1, y.min() - 1, x.max() + 1, y.max() + 1)
        shapely.prepare(g)
        own = shapely.distance(p, g)
        free = grid[r, c] == 0
        # Against the rest of the same state where CGAZ knows the state, against everybody where it knows nothing
        rival = np.full(len(p), np.inf)
        for mine, chosen in ((True, ~free), (False, free)):
            others = [
                h for s, i, h in everything
                if i != iso and (s == sovereign or not mine) and shapely.intersects(h, extent)
            ]  # fmt: skip
            if others and chosen.any():
                rival[chosen] = shapely.distance(
                    p[chosen], shapely.intersection(shapely.union_all(others), extent)
                )
        # Farther out than half a degree the nearest CGAZ polygon decides
        take = (own < 0.5) & (own < rival)
        grid[r[take], c[take]] = numbers[iso]

    r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(people)
    lon, lat = t.c + (c + 0.5) * t.a, t.f + (r + 0.5) * t.e
    tree = cKDTree(np.concatenate(points), balanced_tree=False, compact_nodes=False)
    owner = np.concatenate(owner)
    left = grid[r, c] == 0
    chord, nearest = tree.query(_unit(lon[left], lat[left]))
    grid[r[left], c[left]] = owner[nearest]
    km = np.zeros(len(r))
    km[left] = 2 * 6371.0 * np.arcsin(chord / 2)
    final = grid[r, c]
    outside = {
        "cells_outside_every_cgaz_polygon": len(r),
        "people_outside_every_cgaz_polygon": float(v.sum()),
        "people_of_those_put_in_a_natural_earth_territory": float(v[~left].sum()),
        "people_by_nearest_cgaz_polygon": float(v[left].sum()),
        "of_those_farther_than_km": {str(d): float(v[km > d].sum()) for d in (1, 2, 5, 10, 50, 200)},
        "farthest": [
            [
                round(float(km[i])),
                codes[final[i]],
                round(float(lon[i]), 2),
                round(float(lat[i]), 2),
                float(v[i]),
            ]
            for i in np.argsort(-km)[:15]
        ],
    }
    outside_people = np.bincount(final, v, minlength=MAXN)
    return grid, codes, names, disputed, zones, outside, outside_people


def cities(raw: Path):
    columns = ["ID_UC_G0", "GC_UCN_MAI_2025", "GC_UCA_KM2_2025", "GC_POP_TOT_2025", "GC_CNT_GAD_2025"]
    return list(zip(*_gpkg_rows(raw / UCDB_FILE, UCDB_LAYER, columns), strict=True))


def wpp(raw: Path) -> dict[str, tuple[str, float]]:
    """{iso3: (name, people on 1 July 2025)}, and the world under 'WLD'."""
    out = {}
    with gzip.open(raw / "wpp.csv.gz", "rt", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["Time"] == "2025" and row["Variant"] == "Medium":
                code = "WLD" if row["LocID"] == "900" else row["ISO3_code"]
                if code:
                    out[code] = (row["Location"], float(row["PopTotal"]) * 1000)
    return out


def build(out: Path) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import rasterio
    import shapely
    from pyproj import Transformer

    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    fetch(raw)
    with rasterio.open(raw / "pop.tif") as pop:
        t = pop.transform
        # The whole key scheme rests on this
        assert abs((90 - t.f) * 120 - ROW0 - OFFSET) < 1e-3 and abs((t.c + 180) * 120 - COL0 - OFFSET) < 1e-3
        assert abs(t.a * 120 - 1) < 1e-8 and abs(t.e * 120 + 1) < 1e-8 and pop.width == COLS + 2
        grid, codes, names, disputed, zones, outside, outside_people = assign_countries(raw, pop)
        geometry, city_id, city_name, city_km2, city_people, city_country = cities(raw)
        city_id = np.array(city_id, np.int32)
        tree = shapely.STRtree(geometry)
        mollweide = Transformer.from_crs(4326, "ESRI:54009", always_xy=True)
        iso = sorted(set(codes[1:]))
        to_iso = np.array([0] + [iso.index(c) for c in codes[1:]], np.int16)
        zone_people, zone_cells = np.zeros(MAXN), np.zeros(MAXN, np.int64)
        by_city = np.zeros((len(city_id), len(iso)))
        city_cells = np.zeros(len(city_id), np.int64)
        schema = pa.schema({
            "key": pa.int64(), "lon": pa.float64(), "lat": pa.float64(), "population": pa.float64(),
            "country": pa.dictionary(pa.int16(), pa.string()), "city_id": pa.int32(),
        })  # fmt: skip
        with pq.ParquetWriter(out / "cells.parquet", schema, compression="zstd") as writer:
            for r0, a in _bands(pop):
                r, c = np.nonzero(a > 0)
                if not len(r):
                    continue
                v, number = a[r, c], grid[r + r0, c]
                assert number.all()  # nobody is dropped
                lon, lat = t.c + (c + 1.5) * t.a, t.f + (r + r0 + 0.5) * t.e
                key = (r + r0 + ROW0) * COLS + c
                assert (key_of(lon, lat) == key).all()
                hit, city = tree.query(shapely.points(*mollweide.transform(lon, lat)), predicate="intersects")
                index = np.full(len(r), -1)
                index[hit] = city
                index_iso = to_iso[number]
                inside = index >= 0
                np.add.at(by_city, (index[inside], index_iso[inside]), v[inside])
                city_cells += np.bincount(index[inside], minlength=len(city_id))
                zone_people += np.bincount(number, v, minlength=MAXN)
                zone_cells += np.bincount(number, minlength=MAXN)
                country = pa.DictionaryArray.from_arrays(pa.array(index_iso, pa.int16()), pa.array(iso))
                ids = pa.array(np.where(inside, city_id[index], 0), pa.int32(), mask=~inside)
                writer.write_table(pa.table([key, lon, lat, v, country, ids], schema=schema))

    un = wpp(raw)
    group = np.array([-1] + [iso.index(c) for c in codes[1:]] + [-1] * (MAXN - len(codes)))

    def per_iso(values):
        return np.bincount(group[group >= 0], values[group >= 0], minlength=len(iso))

    people = per_iso(zone_people)
    un_people = [un[c][1] if c in un else None for c in iso]
    countries = pa.table({
        "iso3": iso,
        "name": [un[c][0] if c in un else names.get(c, c) for c in iso],
        "population": people,
        "cells": per_iso(zone_cells).astype(np.int64),
        "population_centre_outside_polygon": per_iso(outside_people),
        "population_in_disputed_zones": per_iso(zone_people * disputed),
        "wpp2024_population_2025": pa.array(un_people, pa.float64()),
    })  # fmt: skip
    pq.write_table(countries.sort_by([("population", "descending")]), out / "countries.parquet")
    in_cells = by_city.sum(1)
    pq.write_table(
        pa.table({
            "city_id": city_id,
            "name": [n if n and n not in ("nan", "N/A") else None for n in city_name],
            "country": [iso[i] if n else None for i, n in zip(by_city.argmax(1), in_cells, strict=True)],
            "population": np.array(city_people, float),
            "population_cells": in_cells,
            "cells": city_cells,
            "area_km2": np.array(city_km2, float),
            "share_in_country": by_city.max(1) / np.maximum(in_cells, 1e-9),
            "ucdb_country": [_repair(c) for c in city_country],
        }),
        out / "cities.parquet",
    )  # fmt: skip
    top = sorted(zip(people, iso, un_people, strict=True), reverse=True)[:20]
    stats = {
        "world": zone_people.sum(),
        "cells": int(zone_cells.sum()),
        "wpp_world": un["WLD"][1],
        "top20": [[c, p, u, 100 * (p / u - 1)] for p, c, u in top],
        "disputed": {f"{zones[i]} -> {codes[i]}": zone_people[i] for i in np.nonzero(disputed)[0]},
        "outside": outside,
        "cities": len(city_id),
        "cities_without_cells": int((city_cells == 0).sum()),
        "people_in_cities": in_cells.sum(),
        "people_in_cities_ucdb": float(np.sum(city_people)),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def _repair(text: str | None) -> str | None:
    """UCDB stores some country names as UTF-8 read as Latin-1."""
    try:
        return text and text.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return text


if __name__ == "__main__":
    print(json.dumps(build(Path(sys.argv[1])), indent=1))
