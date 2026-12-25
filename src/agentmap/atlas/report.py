"""From metres of street to the numbers: world, countries, cities, and where one more kilometre is worth most.

python -m agentmap.atlas.report <atlas folder> <people folder> [--coverage other.parquet] [--out folder]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .layout import layers_in
from .left_out import LEFT_OUT, country_of_square
from .streets import WALK

SHARES = ("walk", "sharp", "photo", "walk_recent", "any_walk", "any_photo")
FEW_STREETS_KM = 100
# Plain names where the United Nations' list has a long one.
PLAIN = {"TWN": "Taiwan", "KOR": "South Korea", "PRK": "North Korea", "COD": "DR Congo", "VNM": "Vietnam"}
PLAIN |= {"RUS": "Russia", "USA": "United States", "GBR": "United Kingdom", "IRN": "Iran", "TZA": "Tanzania"}


class World:
    """People, streets and coverage, one entry per populated square."""

    def __init__(self, atlas: Path, people: Path, coverage: Path | None = None, public: bool = False):
        """`public`: without the countries of `left_out`: their people, streets and pictures.
        `elsewhere`: an older coverage file, used for these countries where the atlas no longer holds their pictures."""
        cells = pq.read_table(people / "cells.parquet", columns=["key", "population", "country", "city_id"])
        cells = cells.combine_chunks()
        square = cells["key"].to_numpy()
        order = np.argsort(square)
        self.square = square[order]
        self.people = cells["population"].to_numpy()[order]
        country = cells["country"].combine_chunks()
        country = country.chunk(0) if isinstance(country, pa.ChunkedArray) else country
        self.countries = country.dictionary.to_pylist()
        self.country = country.indices.to_numpy(zero_copy_only=False)[order]
        self.city = cells["city_id"].fill_null(-1).to_numpy()[order]
        if public:
            kept = country_of_square(self.square) < 0
            for name in ("square", "people", "country", "city"):
                setattr(self, name, getattr(self, name)[kept])
        lengths = pq.read_table(atlas / "streets" / "lengths.parquet")
        walk = lengths["class"].to_numpy() < len(WALK)
        if public:
            walk &= country_of_square(lengths["square"].to_numpy()) < 0
        at, metres = lengths["square"].to_numpy()[walk], lengths["metres"].to_numpy()[walk].astype(float)
        self.mapped_km = metres.sum() / 1000
        self.street = self._put(at, metres)
        t = pq.read_table(coverage or atlas / "coverage.parquet")
        if public:
            t = t.filter(pa.array(country_of_square(t["square"].to_numpy()) < 0))
        at, street = t["square"].to_numpy(), t["street"].to_numpy().astype(float)
        self.walk_km = {n: float(t[n].to_numpy().astype(float).sum()) / 1000 for n in SHARES}
        self.share = {
            n: self._put(at, np.divide(t[n].to_numpy(), street, out=np.zeros(len(at)), where=street > 0))
            for n in SHARES
        }
        self.pictures = self._put(at, t["pictures"].to_numpy())

    def _put(self, square: np.ndarray, value: np.ndarray) -> np.ndarray:
        i = np.clip(np.searchsorted(self.square, square), 0, len(self.square) - 1)
        there = self.square[i] == square
        return np.bincount(i[there], value[there], len(self.square))

    def average(self, group: np.ndarray, size: int) -> dict[str, np.ndarray]:
        """Averages over the people of each group; groups below 0 are left out."""
        ok = group >= 0
        g, p = group[ok], self.people[ok]
        people = np.bincount(g, p, size)
        out = {"people": people}
        for n, share in self.share.items():
            total = np.bincount(g, p * share[ok], size)
            out[n] = np.divide(total, people, out=np.zeros(size), where=people > 0)
        street, walk = self.street[ok], self.share["walk"][ok]
        missing = street * (1 - walk)
        gain = np.bincount(g, np.where(street > 0, p * (1 - walk), 0), size)
        out["street_km"] = np.bincount(g, street, size) / 1000
        out["missing_km"] = np.bincount(g, missing, size) / 1000
        out["worth"] = np.divide(gain, out["missing_km"], out=np.zeros(size), where=out["missing_km"] > 0)
        none = self.pictures[ok] == 0
        out["people_without_picture"] = np.bincount(g, np.where(none, p, 0), size)
        out["unmapped_people"] = np.bincount(g, np.where(street > 0, 0, p), size)
        return out


def summarise(w: World, people: Path) -> dict:
    world = w.average(np.zeros(len(w.square), np.int64), 1)
    everyone = float(world["people"][0])
    names = pq.read_table(people / "countries.parquet").to_pydict()
    names = dict(zip(names["iso3"], names["name"], strict=True)) | PLAIN
    by_country = w.average(w.country, len(w.countries))
    cities = pq.read_table(people / "cities.parquet").to_pylist()
    size = max(c["city_id"] for c in cities) + 1
    by_city = w.average(w.city, size)

    def rows(table: dict[str, np.ndarray], label) -> list[dict]:
        out = []
        for i in np.flatnonzero(table["people"] > 0).tolist():
            out.append(label(i) | {n: float(v[i]) for n, v in table.items()})
        return out

    city = {c["city_id"]: c for c in cities}
    return {
        "world": {n: float(v[0]) for n, v in world.items()}
        | {"mapped_km": w.mapped_km, "covered_km": w.walk_km},
        "countries": sorted(
            rows(
                by_country,
                lambda i: {"iso3": w.countries[i], "name": names.get(w.countries[i], w.countries[i])},
            ),
            key=lambda r: -r["walk"],
        ),
        "cities": sorted(
            rows(by_city, lambda i: {"id": i, "name": city[i]["name"], "country": city[i]["country"]}),
            key=lambda r: -r["walk"],
        ),
        "everyone": everyone,
    }


def everywhere(people: Path, coverage: Path, elsewhere: Path | None = None) -> dict[str, float]:
    """Shares for all people on Earth. Where the atlas holds nothing any more because the country is left out, the
    older file `elsewhere` tells what was there; without it those people count as having nothing."""
    t = pq.read_table(coverage, columns=["square", "street", *SHARES])
    if elsewhere:
        old = pq.read_table(elsewhere, columns=t.column_names)
        t = pa.concat_tables(
            f.filter(pa.array((country_of_square(f["square"].to_numpy()) >= 0) == listed))
            for f, listed in ((t, False), (old, True))
        )
    cells = pq.read_table(people / "cells.parquet", columns=["key", "population"])
    total = float(pc.sum(cells["population"]).as_py())
    cells = cells.filter(pc.is_in(cells["key"], t["square"].combine_chunks()))
    order = np.argsort(t["square"].to_numpy())
    at = order[np.searchsorted(t["square"].to_numpy(), cells["key"].to_numpy(), sorter=order)]
    street, home = t["street"].to_numpy()[at].astype(float), cells["population"].to_numpy()
    part = np.divide(home, street, out=np.zeros(len(at)), where=street > 0)
    return {n: float(part @ t[n].to_numpy()[at].astype(float)) / total for n in SHARES}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("atlas", type=Path)
    p.add_argument("people", type=Path)
    p.add_argument("--coverage", type=Path)
    p.add_argument("--layers", nargs="+", help="the sources in --coverage, if not all")
    p.add_argument("--out", type=Path)
    p.add_argument("--elsewhere", type=Path, help="older coverage file for the countries left out")
    p.add_argument("--public", action="store_true", help="without the countries of left_out.py")
    a = p.parse_args()
    s = summarise(World(a.atlas, a.people, a.coverage, a.public), a.people) | {
        "left_out": [LEFT_OUT[c][0] for c in LEFT_OUT] if a.public else [],
        "layers": a.layers or [p.name for p in layers_in(a.atlas)],
    }
    s["everywhere"] = everywhere(a.people, a.coverage or a.atlas / "coverage.parquet", a.elsewhere)
    (a.out or a.atlas / "report.json").write_text(json.dumps(s))
    r = s["world"]
    print(
        "world",
        {n: f"{100 * r[n]:.3f} %" for n in SHARES},
        f"{r['mapped_km']:,.0f} km mapped",
        r["covered_km"],
    )
    print(
        "people without a mapped street in their square", f"{100 * r['unmapped_people'] / r['people']:.2f} %"
    )

    def show(title: str, rows: list[dict]) -> None:
        print(f"\n{title}")
        for c in rows:
            name = f"{c['name']}{', ' + c['country'] if 'country' in c else ''}"
            print(
                f"{name[:34]:34} {c['people'] / 1e6:8.2f} M  walk {100 * c['walk']:6.2f} %  sharp {100 * c['sharp']:6.2f} %"
                f"  photo {100 * c['photo']:6.2f} %  missing {c['missing_km']:9,.0f} km  worth {c['worth']:7.0f}"
                f"  no picture {c['people_without_picture'] / 1e6:6.2f} M"
            )

    show("countries, best covered (over 1 M people)", [c for c in s["countries"] if c["people"] > 1e6][:25])
    big = [c for c in s["cities"] if c["people"] > 5e5]
    show("cities, best covered (over 0.5 M people)", big[:25])
    show(
        "largest cities under 1 % walkable",
        sorted((c for c in big if c["walk"] < 0.01), key=lambda c: -c["people"])[:20],
    )
    show(
        "cities with most people in squares without any picture",
        sorted(big, key=lambda c: -c["people_without_picture"])[:20],
    )
    known = [c for c in big if c["street_km"] >= FEW_STREETS_KM]
    show("cities where a kilometre is worth most", sorted(known, key=lambda c: -c["worth"])[:25])


if __name__ == "__main__":
    main()
