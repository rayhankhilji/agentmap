"""Names to coordinates from GeoNames, an open file per country (CC BY 4.0) that is fetched once and then local.

It knows cities, districts and many landmarks with their names in several languages. A landmark is looked for
around its city, so a query needs one: "Louvre, Paris", "Sharjah Fort". Without a known city there is no answer.
"""

from __future__ import annotations

import gzip
import hashlib
import lzma
import math
import re
import shutil
import time
import uuid
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from agentmap.core import LatLon, License, Provenance, distance
from agentmap.core import http as net

from .names import agree, fold, words

_FILES = "https://download.geonames.org/export/dump"
_MONTH = 30 * 86400
KINDS = {  # GeoNames feature codes that a name most often means; https://www.geonames.org/export/codes.html
    "AIRP": "airport", "AMTH": "amphitheatre", "ANS": "ancient site", "ARCH": "arch", "BDG": "bridge",
    "BLDG": "building", "CH": "church", "CSTL": "castle", "CTRR": "religious centre", "FT": "fort",
    "GATE": "gate", "GDN": "garden", "HSTS": "historic site", "HTL": "hotel", "LIBR": "library", "MALL": "mall",
    "MKT": "market", "MNMT": "monument", "MSQE": "mosque", "MUS": "museum", "OPRA": "opera house",
    "PAL": "palace", "PRK": "park", "RDJCT": "road junction", "RSTN": "railway station", "RUIN": "ruin",
    "SQR": "square", "ST": "street", "STDM": "stadium", "THTR": "theatre", "TMPL": "temple", "TOWR": "tower",
    "UNIV": "university", "ZOO": "zoo",
}  # fmt: skip
_SAID_OF_CHURCHES = set(
    "s st saint sankt san santa santo sao sint church cathedral basilica basilique cathedrale eglise chiesa duomo dom".split()
)
_REACH = 25000  # metres from the middle of a city in which its landmarks are looked for
_HOTELS = {"HTL", "RESV", "GHSE"}
_SETTLED = re.compile(r"PPL")


@dataclass(frozen=True)
class Entry:
    id: str
    name: str
    names: tuple[str, ...]
    at: LatLon
    kind: str
    country: str
    people: int
    where: str = ""  # state and country

    def provenance(self) -> Provenance:
        license = License(
            id="CC-BY-4.0",
            url="https://creativecommons.org/licenses/by/4.0/",
            attribution="GeoNames",
            commercial=True,
            derivatives=True,
        )
        url = f"https://www.geonames.org/{self.id}"
        now = datetime.now(UTC)
        return Provenance(source="geonames", source_id=self.id, url=url, license=license, retrieved_at=now)


def _file(name: str) -> Path:
    path = net.cache_dir() / "geonames" / f"{name}.zip"
    if path.exists() and time.time() - path.stat().st_mtime > _MONTH:
        path.unlink()
    return path if path.exists() else net.download(f"{_FILES}/{name}.zip", path)


def _text(name: str) -> str:
    with zipfile.ZipFile(_file(name)) as z:
        return z.read(f"{name}.txt").decode()


def _cells(country: str) -> Path:
    """The folder with a country's lines, one file for each degree of latitude and longitude.

    Reading all of a large country for every question takes many seconds; this is done once.
    """
    folder = net.cache_dir() / "geonames" / country
    if folder.exists() and time.time() - folder.stat().st_mtime < _MONTH:
        return folder
    cells: dict[tuple[int, int], list[str]] = {}
    with zipfile.ZipFile(_file(country)) as z:
        for line in z.read(f"{country}.txt").decode().split("\n"):
            c = line.split("\t", 8)
            # Streams, wells, sea floors and forests are half of some countries and never asked for.
            if len(c) == 9 and c[6] not in "UV" and not c[7].startswith(("STM", "WLL", "RSV", "MN")):
                cells.setdefault((math.floor(float(c[4])), math.floor(float(c[5]))), []).append(line)
    part = folder.with_name(f"{country}.{uuid.uuid4().hex}")
    part.mkdir(parents=True)
    for (lat, lon), lines in cells.items():
        (part / f"{lat}_{lon}.gz").write_bytes(gzip.compress("\n".join(lines).encode(), 1))
    shutil.rmtree(folder, ignore_errors=True)
    try:
        part.replace(folder)
    except OSError:  # another process was quicker
        shutil.rmtree(part, ignore_errors=True)
    (net.cache_dir() / "geonames" / f"{country}.zip").unlink(missing_ok=True)
    return folder


def _around(country: str, at: LatLon, radius_m: float) -> str:
    """The lines of everything within the radius and somewhat beyond."""
    folder, up = _cells(country), radius_m / 111000
    side = up / max(0.01, math.cos(math.radians(at.lat)))
    text = []
    for lat in range(math.floor(at.lat - up), math.floor(at.lat + up) + 1):
        for lon in range(math.floor(at.lon - side), math.floor(at.lon + side) + 1):
            file = folder / f"{lat}_{lon}.gz"
            if file.exists():
                text.append(gzip.decompress(file.read_bytes()).decode())
    return "\n".join(text)


def _entry(line: str) -> Entry:
    c = line.split("\t")
    names = tuple(dict.fromkeys(n for n in (c[1], c[2], *c[3].split(",")) if n))
    at = LatLon(lat=float(c[4]), lon=float(c[5]))
    # Only the USA have regions that people know by their code here: MA for Massachusetts.
    where = f"{c[10]}, US" if c[8] == "US" and c[10] else c[8]
    return Entry(c[0], c[1], names, at, c[7], c[8], int(c[14] or 0), where)


class _Cities:
    """Cities of more than 15,000 people by any folded name. As objects they would take 170 MB."""

    def __init__(self, text: str) -> None:
        self.lines = [line.encode() for line in text.splitlines()]
        named = [
            (_key(name), i)
            for i, line in enumerate(self.lines)
            for name in {fold(n) for n in _entry(line.decode()).names}
        ]
        named.sort()
        self.lat = np.array([float(line.split(b"\t")[4]) for line in self.lines], np.float32)
        self.keys = np.array([k for k, _ in named], np.uint64)
        self.at = np.array([i for _, i in named], np.uint32)

    def at_latitude(self, lat: float) -> list[Entry]:
        return [_entry(self.lines[i].decode()) for i in np.flatnonzero(abs(self.lat - lat) < 0.5)]

    def get(self, name: str, default: list[Entry] | None = None) -> list[Entry]:
        """The largest first."""
        key = np.uint64(_key(name))
        first, last = (int(np.searchsorted(self.keys, key, side)) for side in ("left", "right"))
        cities = [_entry(self.lines[i].decode()) for i in self.at[first:last]]
        cities = [c for c in cities if any(fold(n) == name for n in c.names)]
        return sorted(cities, key=lambda c: -c.people) or default or []


def _key(name: str) -> int:
    return int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "big")


@lru_cache(maxsize=1)
def _cities() -> _Cities:
    return _Cities(_text("cities15000"))


@lru_cache(maxsize=1)
def _famous() -> dict[str, list[Entry]]:
    """5000 landmarks of the world by every folded name, those written in most languages first.

    They come with the package, so the best known places need no service and no download. The file has the lines
    of GeoNames (CC BY 4.0, 24 December 2026) for buildings and sights with eight or more spellings.
    """
    found: dict[str, list[Entry]] = {}
    with lzma.open(Path(__file__).with_name("famous.xz"), "rt", encoding="utf-8") as f:
        for line in f:
            entry = _entry(line.rstrip("\n"))
            for name in {fold(n) for n in entry.names}:
                found.setdefault(name, []).append(entry)
    return found


def core(name: str) -> set[str]:
    """What is left of a church's name without the words that many of them share."""
    return {w for w in words(name) if w not in _SAID_OF_CHURCHES}


def quarter(asked: str) -> Entry | None:
    """The part of a city with more than 15,000 people that is itself called so: St. Pauli, not the 6th of Paris."""
    head, near = asked.split(",")[0], cities(asked)
    known = [t for t in _cities().get(fold(head), []) if t.kind == "PPLX" and core(t.name) == core(head)]
    return next((t for t in known if any(distance(t.at, c.at) < _REACH for c in near)), None)


def town(asked: str) -> Entry | None:
    """The town of its own that is meant: Saint-Denis for "Saint-Denis, Paris"."""
    head, near = asked.split(",")[0], cities(asked)
    known = [t for t in _cities().get(fold(head), []) if t.kind != "PPLX" and core(t.name) == core(head)]
    return next((t for t in known if any(0 < distance(t.at, c.at) < _REACH for c in near)), None)


def best_known(asked: str, kind: str) -> Entry | None:
    """The landmark of a kind (GeoNames' code) that "St Stephen, Vienna" means, if it is one of the famous ones."""

    wanted, near = core(asked.split(",")[0]), cities(asked)
    fits = {
        e.id: e
        for entries in _famous().values()
        for e in entries
        if e.kind == kind
        and any(distance(e.at, c.at) < _REACH for c in near)
        and any(core(n) == wanted for n in e.names)
    }
    return max(fits.values(), key=lambda e: len(e.names), default=None)


def cities(asked: str) -> list[Entry]:
    """The cities that "Louvre, Paris" may name after its commas."""
    return [c for part in asked.split(",")[1:] for c in _cities().get(fold(part), [])[:3]]


def _split(asked: str) -> list[tuple[str, Entry]]:
    """Ways to read a query as something in a city: (what is looked for, city), likeliest first."""
    known, readings = _cities(), []
    head, comma, tail = asked.partition(",")
    if comma:
        for part in tail.split(","):
            readings += [(head, c) for c in known.get(fold(part), [])[:2]]
        if readings:  # the city is said, so no other word names one; there is a town called Of
            return readings
        if any(c.people > 100_000 for c in known.get(fold(head), [])):
            return []  # "San Francisco, California" is a city and its state, no landmark called California
    tokens = fold(asked).split()
    for size in (3, 2, 1):
        for i in range(len(tokens) - size + 1):
            rest = " ".join(tokens[:i] + tokens[i + size :])
            if rest:
                readings += [(rest, c) for c in known.get(" ".join(tokens[i : i + size]), [])[:1]]
    if comma:
        return readings
    # A small town that happens to be called like a word of the landmark is an unlikely reading.
    return sorted(readings, key=lambda r: -r[1].people)[:2]


def search(asked: str) -> list[tuple[float, Entry]]:
    """What a name may mean and how well it agrees, 0 to 1, best first."""
    found: dict[str, tuple[float, Entry]] = {}
    for city in _cities().get(fold(asked), [])[:3]:
        found[city.id] = (1.0, city)
    known = _famous().get(fold(asked.split(",")[0]), [])
    if "," in asked:
        known = [e for e in known if any(distance(e.at, c.at) < _REACH for c in cities(asked))]
    for i, entry in enumerate(known[:4]):
        found[entry.id] = (0.99 - 0.02 * i, entry)
    if known:
        return sorted(found.values(), key=lambda hit: -hit[0])
    for rest, city in _split(asked):
        keys = sorted(words(rest), key=len)
        if not keys:
            continue
        # Lines that hold the longest word in any of their names; parsing all lines of a country is slow.
        # Typed without accents it should still meet Kölner and Koelner, so a letter that takes them is loose.
        key = re.sub(r"[aceinosuyz]", r"\\w{1,2}", re.escape(keys[-1]))
        for m in re.finditer(
            rf"^[^\n]*(?:{key})[^\n]*$", _around(city.country, city.at, _REACH), re.I | re.M
        ):
            entry = _entry(m.group())
            away = distance(entry.at, city.at)
            if away > _REACH or (_SETTLED.match(entry.kind) and entry.id == city.id):
                continue
            score = max(max(agree(rest, n), agree(asked, n), agree(rest, n, city.names)) for n in entry.names)
            if entry.kind in _HOTELS and "hotel" not in fold(asked):
                score *= 0.8
            if _SETTLED.match(entry.kind) or entry.kind.startswith("ADM"):
                score -= 0.03  # the museum before the district named after it
            score -= away / 1_000_000
            if score > found.get(entry.id, (0, None))[0]:
                found[entry.id] = (score, entry)
        # A good match in the largest city of this name saves the file of another country.
        if any(score > (0.74 if "," in asked else 0.95) for score, _ in found.values()):
            break
    return sorted(found.values(), key=lambda hit: -hit[0])


def near(at: LatLon, radius_m: float) -> tuple[Entry | None, list[Entry]]:
    """The city a point belongs to, and the things one can see within the radius, nearest first."""
    around = [c for c in _cities().at_latitude(at.lat) if c.kind != "PPLX"]  # a district
    # A big city reaches further than the small one next to it.
    city = min(around, key=lambda c: distance(c.at, at) / (c.people or 1) ** 0.5, default=None)
    if city is None or distance(city.at, at) > 50000:
        return None, []
    span = radius_m / 111000
    degrees = range(int((at.lat - span) * 100), int((at.lat + span) * 100) + 1)
    starts = "|".join(
        re.escape(f"{'-' if at.lat < 0 and not d else ''}{int(d / 100)}.{abs(d) % 100:02}") for d in degrees
    )
    seen = []
    for m in re.finditer(
        rf"^(?:[^\t\n]*\t){{4}}(?:{starts})[^\n]*$", _around(city.country, at, radius_m), re.M
    ):
        entry = _entry(m.group())
        if "(historical" in entry.name:  # gone
            continue
        if entry.kind in KINDS and entry.kind not in _HOTELS and distance(entry.at, at) <= radius_m:
            seen.append(entry)
    return city, sorted(seen, key=lambda e: distance(e.at, at))
