"""Open 3D cities: a block of streets as textured triangles, in metres.

`cities3d.json` lists who published what under which terms. Every list entry is a tree of ever finer tiles, in
3D Tiles or Esri's i3s; `block` opens only what touches the place, down to the detail asked for.
"""

from __future__ import annotations

import functools
import gzip
import io
import json
import math
import zipfile
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from importlib.resources import files
from threading import Lock, Semaphore
from urllib.parse import urljoin, urlparse

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from agentmap.core import AgentMapError, Frame, LatLon, License

from . import gltf
from .model import Terms
from .net import get, ranged, tail
from .sources import covers

Need = Callable[[float, float, float], float | None]

# Viewers swap a tile for finer ones once its error covers this many pixels, and publishers tune it for that.
PIXELS = 16
_A, _E2 = 6378137.0, 6.69437999014e-3


class City(BaseModel):
    """One published 3D city."""

    model_config = ConfigDict(extra="ignore")

    id: str
    name: str
    publisher: str
    area: dict | list[str]
    kind: str = Field(description="mesh: everything seen from the air; lod2: modelled buildings; points")
    textured: bool = False
    texture_cm: float | None = None
    captured: str | None = None
    license: License
    terms: Terms
    format: str
    access: dict
    heights: str = Field(default="ellipsoid", description="what heights count from: ellipsoid or sea")
    tests: list[tuple[float, float]] = Field(default_factory=list)
    block_access: bool = True
    most: int = Field(default=400, description="tiles for one view; fewer where the server is slow")
    reach_m: float = Field(default=1200, description="how far around a place a view fetches it")
    notes: str | None = None


@dataclass
class Block:
    """Triangles around a place, x east, y north, z up in metres of `frame`."""

    city: City
    frame: Frame
    half_m: float
    parts: list[gltf.Part]
    detail_m: float  # of the coarsest tile used, in metres per pixel of a view it was made for
    problems: list[str] = field(default_factory=list)

    @property
    def triangles(self) -> int:
        return sum(len(p.faces) for p in self.parts)

    def glb(self) -> bytes:
        """As .glb: y up and -z north, as that format wants it, with the licence named in the file."""
        from agentmap.core import Provenance
        from agentmap.forge.glb import glb
        from agentmap.forge.load import from_meshes

        c = self.city
        source = Provenance(source=c.id, url=c.terms.url, license=c.license)
        return glb(from_meshes(c.name, self.parts, self.frame, source))


@functools.cache
def catalog() -> tuple[City, ...]:
    raw = json.loads((files(__package__) / "cities3d.json").read_text())
    return tuple(City.model_validate(c) for c in raw)


def names() -> set[str]:
    return {c.id for c in catalog()}


def covering(at: LatLon) -> list[City]:
    """Published 3D cities that may hold this place, best first: seen with pictures, then modelled."""
    found = [c for c in catalog() if c.block_access and c.format in _TREES and covers(c.area, at)]
    return sorted(found, key=lambda c: (not c.textured, c.kind != "mesh"))


def block(
    at: LatLon,
    half_m: float = 75,
    *,
    detail_m: float = 0.05,
    source: str | None = None,
    most: int = 400,
    even_m: float | None = None,
    need: Need | None = None,
) -> Block:
    """The published 3D city `half_m` metres around a place.

    `detail_m`: metres per pixel of the view it is wanted for; finer takes more tiles. `most`: number of tiles
    at which it stops getting finer. `even_m`: beyond this distance tiles may be coarser in proportion. `need`
    replaces both: metres per pixel wanted inside a circle of the map (x, y, radius), None where nothing is.
    """
    problems: list[str] = []
    wanted = [c for c in covering(at) if source in (None, c.id)]
    if not wanted:
        named = f" by the name of {source}" if source else ""
        raise AgentMapError(f"no open 3D city here{named}; the nearest: {', '.join(_nearest(at))}")
    for city in wanted:
        try:
            got = _block(city, _Place(at, half_m, detail_m, even_m or half_m, need), most)
        except AgentMapError as e:
            problems.append(f"{city.name}: {e}")
            continue
        got.problems[:0] = problems
        return got
    raise AgentMapError("; ".join(problems))


def _nearest(at: LatLon, count: int = 4) -> list[str]:
    """The closest places known to have a model, as 'name (lat,lon), distance'."""
    found = {}
    for c in catalog():
        if c.block_access and c.format in _TREES:
            for lat, lon in c.tests:
                x, y = (
                    np.radians(lon - at.lon) * np.cos(np.radians((lat + at.lat) / 2)),
                    np.radians(lat - at.lat),
                )
                far = float(np.hypot((x + np.pi) % (2 * np.pi) - np.pi if abs(x) > np.pi else x, y)) * 6371
                if far < found.get(c.id, (1e9,))[0]:
                    found[c.id] = (far, f"{c.id} ({lat:g},{lon:g}), {far:.0f} km")
    return [text for _, text in sorted(found.values())[:count]]


# ---- the tree ---------------------------------------------------------------------------------------------------


@dataclass
class _Node:
    detail: float  # metres per pixel for which it is good enough
    parts: Callable[[], list[tuple[np.ndarray, gltf.Part]]] | None  # triangles with earth-centred corners
    kids: Callable[[], list[_Node]] | None
    adds: bool = False  # finer tiles come on top of it, not in its place
    limit: float = 0.0  # metres per pixel that will do there
    here: bool = False  # the place itself lies in it


@dataclass
class _Place:
    at: LatLon
    half: float
    detail: float
    even: float
    need: Need | None = None

    def __post_init__(self):
        frame = Frame(origin=LatLon(lat=self.at.lat, lon=self.at.lon, alt=0))
        self.turn, self.base = frame._rotation(), ecef(self.at.lat, self.at.lon, 0.0)

    def local(self, xyz: np.ndarray) -> np.ndarray:
        return (np.asarray(xyz, float) - self.base) @ self.turn.T

    def wish(self, corners: np.ndarray, extra: float = 0) -> dict | None:
        """How fine a tile with these corners has to be, None if it is not wanted at all."""
        p = self.local(corners)[:, :2]
        low, high = p.min(0) - extra, p.max(0) + extra
        away = float(max(low.max(), (-high).max(), 0.0))
        if away > self.half:
            return None
        if self.need is None:
            return {"limit": self.detail * max(1.0, away / self.even), "here": away == 0}
        limit = self.need(*((low + high) / 2), float(np.hypot(*(high - low))) / 2)
        return None if limit is None else {"limit": limit, "here": away == 0}


def ecef(lat, lon, alt) -> np.ndarray:
    p, q = np.radians(lat), np.radians(lon)
    n = _A / np.sqrt(1 - _E2 * np.sin(p) ** 2)
    return np.stack(
        [(n + alt) * np.cos(p) * np.cos(q), (n + alt) * np.cos(p) * np.sin(q), (n * (1 - _E2) + alt) * np.sin(p)],
        -1,
    )  # fmt: skip


def _block(city: City, place: _Place, most: int) -> Block:
    at, half, problems = place.at, place.half, []

    def coarse(n: _Node) -> bool:
        return bool(n.kids) and (not n.parts or n.detail > n.limit)

    with ThreadPoolExecutor(12) as pool:
        front, done = _TREES[city.format](city, place), []
        while front:
            deeper = [n for n in front if coarse(n)]
            done += [n for n in front if not coarse(n)]
            # What is farthest from fine enough goes first; each step down makes about three of one.
            deeper.sort(key=lambda n: bool(n.parts) and -n.detail / n.limit)
            free = max((most - len(done) - len(deeper)) // 2, sum(not n.parts for n in deeper))
            done, deeper = done + deeper[free:], deeper[:free]
            done += [n for n in deeper if n.adds and n.parts]
            front = []
            for node, kids in zip(deeper, pool.map(_try, [n.kids for n in deeper]), strict=True):
                if isinstance(kids, str):
                    problems.append(kids)
                    done += [node] if node.parts and not node.adds else []
                else:
                    front += kids
        done = [n for n in done if n.parts]
    with ThreadPoolExecutor(5) as pool:  # each holds a tile with its pictures
        got = list(pool.map(_try, [partial(_unpacked, n, place, city.kind == "mesh") for n in done]))
    pieces, lift = [], _lift(city, at)
    for one in got:
        if isinstance(one, str):
            problems.append(one)
            continue
        for part in one:
            part.xyz[:, 2] += lift
            pieces.append(part)
    if not pieces:
        raise AgentMapError(f"nothing of it at this place{'; ' + problems[0] if problems else ''}")
    floor = float(np.percentile(np.concatenate([p.xyz[:: max(len(p.xyz) // 5000, 1), 2] for p in pieces]), 2))
    pieces = _without_strays(pieces, floor) if city.kind == "mesh" else pieces
    for p in pieces:
        p.xyz[:, 2] -= floor
        p.xyz = p.xyz.astype(np.float32)
    frame = Frame(origin=LatLon(lat=at.lat, lon=at.lon, alt=round(floor, 3)))
    fine = [n.detail for n in done if n.here] or [n.detail for n in done]
    return Block(city, frame, half, pieces, max(fine), sorted(set(problems)))


_DECODING, _LARGE = Semaphore(4), Semaphore(1)  # one of 4096 pixels takes 200 MB on its way to a smaller one


def _inside(part: gltf.Part, half: float, cut: bool) -> np.ndarray:
    """Which triangles lie in the square; without `cut`, whole buildings, which would lose their walls."""
    if cut or part.feature is None:
        return np.abs(part.xyz[part.faces][..., :2].mean(1)).max(-1) < half
    back = np.unique(part.feature, return_inverse=True)[1]
    size = np.bincount(back)
    mid = np.stack([np.bincount(back, part.xyz[:, k]) / size for k in (0, 1)], -1)
    return (np.abs(mid).max(-1) < half)[back][part.faces[:, 0]]


def _trim(part: gltf.Part) -> None:
    """Leave out the margins of a picture that no triangle of the part uses."""
    h, w = part.image.shape[:2]
    low, high = part.uv.min(0), part.uv.max(0)
    if low.min() < 0 or high.max() > 1:  # it repeats
        return
    x0, y0 = (max(int(v) - 2, 0) for v in low * (w, h))
    x1, y1 = (min(int(v) + 3, n) for v, n in zip(high * (w, h), (w, h), strict=True))
    if (x1 - x0) * (y1 - y0) < 0.7 * w * h:
        part.image = part.image[y0:y1, x0:x1].copy()
        part.uv = ((part.uv * (w, h) - (x0, y0)) / (x1 - x0, y1 - y0)).astype(np.float32)


def _unpacked(node: _Node, place: _Place, cut: bool) -> list[gltf.Part]:
    """What a tile holds of the place, in local metres, its pictures no finer than the camera can show."""
    out, shrink = [], {}
    for xyz, part in node.parts():
        part.xyz = place.local(xyz)
        inside = _inside(part, place.half, cut)
        if not inside.any():
            continue
        part, k = _only(part, inside), 1
        if place.need:
            p = part.xyz[:, :2]
            low, high = p.min(0), p.max(0)
            limit = place.need(*((low + high) / 2), float(np.hypot(*(high - low))) / 2)
            if limit is None:
                continue
            k = int(limit / 1.6 / _texel(part)) if part.image is not None and part.uv is not None else 1
        shrink[id(part.image)] = min(shrink.get(id(part.image), 1 << 12), max(k, 1))
        out.append(part)
    pixels = {}
    for part in out:
        one = id(part.image)
        if part.image is not None and one not in pixels:
            with _LARGE if part.image.size[0] > 2048 else _DECODING:
                pixels[one] = part.image.pixels(shrink[one])
    for part in out:
        part.image = pixels.get(id(part.image)) if part.image is not None else None
    if len(pixels) == len(out):  # shared by several parts, it is better kept whole
        for part in out:
            if part.image is not None and part.uv is not None:
                _trim(part)
    return out


def _texel(part: gltf.Part) -> float:
    """Metres on the surface for one pixel of its picture."""
    a, b, c = (part.xyz[part.faces[:, i]] for i in range(3))
    d, e, f = (part.uv[part.faces[:, i]] * part.image.size for i in range(3))
    ground = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    p, q = e - d, f - d
    pixels = np.abs(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])
    ok = pixels > 1e-6
    return max(float(np.median(np.sqrt(ground[ok] / pixels[ok]))), 1e-4) if ok.any() else 1e6


def _try(job):
    try:
        return job()
    except AgentMapError as e:
        return str(e)
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as e:
        return f"a tile could not be read ({type(e).__name__})"


def _lift(city: City, at: LatLon) -> float:
    if city.heights == "ellipsoid":
        return 0.0
    from agentmap.ground.geoid import undulation

    return undulation("EPSG:3855", at.lat, at.lon)[0]


def _without_strays(pieces: list[gltf.Part], floor: float) -> list[gltf.Part]:
    """Without the few triangles that hang apart, over 20 m of nothing below everything else. A cliff has no gap."""
    tops = [p.xyz[p.faces][..., 2].max(1) for p in pieces]
    z = np.sort(np.concatenate(tops))
    low = z[: max(len(z) // 1000, 1) + 1]
    gaps = np.flatnonzero((np.diff(low) > 20) & (low[:-1] < floor - 20))
    if not len(gaps):
        return pieces
    cut = low[gaps[-1]]
    return [_only(p, top > cut) for p, top in zip(pieces, tops, strict=True) if (top > cut).any()]


def _only(part: gltf.Part, keep: np.ndarray) -> gltf.Part:
    used, faces = np.unique(part.faces[keep], return_inverse=True)
    uv = None if part.uv is None else part.uv[used].astype(np.float32)
    return gltf.Part(part.xyz[used], faces.reshape(-1, 3).astype(np.int32), uv, part.image, part.color)


# ---- 3D Tiles ---------------------------------------------------------------------------------------------------


def _corners(volume: dict, m: np.ndarray) -> np.ndarray | None:
    if "region" in volume:
        w, s, e, n, low, high = volume["region"]
        lat, lon, alt = np.meshgrid(np.linspace(s, n, 3), np.linspace(w, e, 3), (low, high))
        return ecef(np.degrees(lat.ravel()), np.degrees(lon.ravel()), alt.ravel())
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    if "box" in volume:
        b = np.array(volume["box"], float).reshape(4, 3)
        return (b[0] + signs @ b[1:]) @ m[:3, :3].T + m[:3, 3]
    if "sphere" in volume:
        *c, r = volume["sphere"]
        return m[:3, :3] @ c + m[:3, 3] + signs * r * np.linalg.norm(m[:3, 0])
    return None


def _tileset(
    url: str,
    place: _Place,
    m: np.ndarray,
    fetch: Callable[[str], bytes] = get,
    twin: Callable[[str], str | None] = lambda url: None,
) -> list[_Node]:
    """The tree under one tileset file; `m` leads from its coordinates to earth-centred ones."""
    query = urlparse(url).query

    def link(base: str, to: str) -> str:
        out = urljoin(base, to)
        return out + ("&" if "?" in out else "?") + query if query and query not in out else out

    def open_file(url: str, m: np.ndarray, adds: bool) -> list[_Node]:
        js = json.loads(fetch(url))
        up = js.get("asset", {}).get("gltfUpAxis", "Y").upper()
        return tile(js["root"], url, m, up, adds)

    def triangles(url: str, m: np.ndarray, up: str):
        out = []
        for raw, centre in gltf.unwrap(fetch(url)):
            parts, own = gltf.decode(raw, lambda to: fetch(link(url, to)))
            shift = np.array(centre or own or (0, 0, 0), float)
            for p in parts:
                xyz = p.xyz @ gltf.Y_UP[:3, :3].T if up == "Y" else p.xyz
                out.append(((xyz + shift) @ m[:3, :3].T + m[:3, 3], p))
        return out

    def tile(t: dict, base: str, m: np.ndarray, up: str, adds: bool) -> list[_Node]:
        if "transform" in t:
            m = m @ np.array(t["transform"], float).reshape(4, 4).T
        corners = _corners(t.get("boundingVolume", {}), m)
        wish = {"limit": place.detail} if corners is None else place.wish(corners)
        if wish is None:
            return []
        adds = t["refine"].upper() == "ADD" if "refine" in t else adds
        inside = t.get("contents") or ([t["content"]] if t.get("content") else [])
        urls = [link(base, c.get("uri") or c["url"]) for c in inside]
        more = [u for u in urls if urlparse(u).path.lower().endswith(".json")]
        own = [u for u in urls if u not in more]
        kids = t.get("children", [])

        beside = twin(more[0]) if len(more) == 1 and not own and not kids else None
        if beside:  # the file only repeats this tile and lists the finer ones: opened when these are wanted
            url = more[0]

            def finer() -> list[_Node]:
                return [n for node in open_file(url, m, adds) if node.kids for n in node.kids()]

            return [
                _Node(
                    t.get("geometricError", 0) / PIXELS,
                    lambda: triangles(beside, m, up),
                    finer,
                    adds,
                    **wish,
                )
            ]

        def deeper() -> list[_Node]:
            return [n for u in more for n in open_file(u, m, adds)] + [
                n for k in kids for n in tile(k, base, m, up, adds)
            ]

        return [
            _Node(
                t.get("geometricError", 0) / PIXELS,
                (lambda: [x for u in own for x in triangles(u, m, up)]) if own else None,
                deeper if more or kids else None,
                adds,
                **wish,
            )
        ]

    return open_file(url, m, False)


def _plain(city: City, place: _Place) -> list[_Node]:
    return _tileset(city.access["url"], place, np.eye(4))


def _plateau(city: City, place: _Place) -> list[_Node]:
    """Japan: one tileset for each town, listed in an index of ten megabytes."""
    from agentmap.ground.grid import Bounds

    d = place.half / 111_000
    box = Bounds(place.at.lat - d, place.at.lon - 1.3 * d, place.at.lat + d, place.at.lon + 1.3 * d)
    where = f"r:{box.west:.6f},{box.south:.6f},{box.east:.6f},{box.north:.6f}"
    towns = json.loads(get(f"https://api.plateauview.mlit.go.jp/datacatalog/citygml/{where}"))["cities"]
    codes = {c["cityCode"] for c in towns}
    index = json.loads(get(city.access["index"], max_age_s=30 * 86400))["latest_datasets"]
    found = [
        x for x in index
        if x.get("type_en") == "bldg" and x.get("texture") and str(x.get("lod")) >= "2"
        and {x.get("city_code"), x.get("ward_code")} & codes
    ]  # fmt: skip
    if not found:
        raise AgentMapError("this town has no textured buildings")
    return [n for url in _finest(found) for n in _tileset(url, place, np.eye(4))]


def _finest(sets: list[dict]) -> list[str]:
    """One set for each town. A town with some buildings in more detail repeats all the others in that set too."""
    best = {}
    for x in sorted(sets, key=lambda x: float(x["lod"])):
        best[x.get("ward_code") or x.get("city_code")] = x["url"]
    return list(best.values())


class _Far(io.RawIOBase):
    """A file on a server, or a stretch of it, in pieces of 256 KB that all threads share.

    What lies side by side in a zip is mostly wanted together, and every request costs half a second."""

    PIECE, KEPT = 1 << 18, 32

    def __init__(self, url: str, start: int = 0, size: int | None = None):
        self.url, self.start, self.at = url, start, 0
        self.lock, self.pieces, self.end = Lock(), {}, b""
        if size is None:
            self.end, size = tail(url, 1 << 16)
        self.size = size

    def part(self, start: int, size: int) -> bytes:
        stop = min(start + size, self.size)
        if start >= self.size - len(self.end):
            skip = start - (self.size - len(self.end))
            return self.end[skip : skip + stop - start]
        first, last = start // self.PIECE, (stop - 1) // self.PIECE
        with self.lock:
            mine = [i for i in range(first, last + 1) if i not in self.pieces]
            self.pieces.update((i, Future()) for i in mine)
            got = {i: self.pieces[i] for i in range(first, last + 1)}
        runs: list[list[int]] = []
        for i in mine:
            if runs and runs[-1][-1] == i - 1:
                runs[-1].append(i)
            else:
                runs.append([i])
        for run in runs:
            self._load(run, got)
        data = b"".join(got[i].result() for i in range(first, last + 1))
        with self.lock:
            for i in [i for i, f in self.pieces.items() if f.done()][: -self.KEPT]:
                del self.pieces[i]
        return data[start - first * self.PIECE : stop - first * self.PIECE]

    def _load(self, run: list[int], got: dict[int, Future]) -> None:
        begin = run[0] * self.PIECE
        try:
            data = ranged(self.url, self.start + begin, min(len(run) * self.PIECE, self.size - begin))
        except BaseException as e:
            with self.lock:  # the next one to ask tries again
                for i in run:
                    self.pieces.pop(i, None)
            for i in run:
                got[i].set_exception(e)
            return
        for k, i in enumerate(run):
            got[i].set_result(data[k * self.PIECE : (k + 1) * self.PIECE])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, b):
        n = max(min(len(b), self.size - self.at), 0)
        if n:
            b[:n] = self.part(self.at, n)
            self.at += n
        return n


def _reader(far: _Far) -> Callable[[str], bytes]:
    """Files by name out of a zip on a server, each with a request of its own, so that many can come at once."""
    import zlib

    names = {i.filename: i for i in zipfile.ZipFile(far).infolist()}

    def read(name: str) -> bytes:
        if name not in names:
            raise AgentMapError("the publisher's zip lacks a tile that it lists")
        i = names[name]
        # The name and the extra field are repeated in front of the data, the latter with a length of its own.
        size = min(30 + len(name.encode()) + 256 + i.compress_size, far.size - i.header_offset)
        raw = far.part(i.header_offset, size)
        begin = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")
        body = raw[begin : begin + i.compress_size]
        if i.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise zipfile.BadZipFile("packed in a way this cannot read")
        out = zlib.decompress(body, -15) if i.compress_type == zipfile.ZIP_DEFLATED else body
        if len(out) != i.file_size:
            raise zipfile.BadZipFile("cut short")
        return out

    read.names = names
    return read


def _hamburg(city: City, place: _Place) -> list[_Node]:
    """Zips, stored as they are, inside one zip of 13 GB."""
    url, top = city.access["url"], "3Dtiles_reduziert-aufgeloest/"
    read = _hamburg_directory(url)
    names = read.names

    @functools.cache
    def inner(name: str):
        i = names[name]
        head = ranged(url, i.header_offset, 30)
        skip = 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
        return _reader(_Far(url, i.header_offset + skip, i.file_size))

    def fetch(u: str) -> bytes:
        path = urlparse(u).path.lstrip("/")
        if top + path in names:
            return read(top + path)
        district, tile, rest = path.split("/", 2)
        if f"{top}{district}/{tile}.zip" in names:
            return inner(f"{top}{district}/{tile}.zip")(f"{tile}/{rest}")
        return read(f"{top}{district}/{tile}/{tile}/{rest}")

    return _tileset("http://zip/tileset_reduziert-aufgeloest.json", place, np.eye(4), fetch)


@functools.cache
def _hamburg_directory(url: str) -> Callable[[str], bytes]:
    return _reader(_Far(url))


def _hong_kong(city: City, place: _Place) -> list[_Node]:
    """One zip for each square of 250 m, two districts with different habits."""
    import csv

    from pyproj import Transformer

    there = Transformer.from_crs(4326, 2326, always_xy=True)
    e, n = there.transform(place.at.lon, place.at.lat)
    text = get(city.access["index"]).decode("utf-16")
    urls = []
    for r in csv.DictReader(io.StringIO(text), delimiter="\t"):
        try:
            x0, y0, x1, y1 = (float(r[k]) for k in ("MIN_X", "MIN_Y", "MAX_X", "MAX_Y"))
        except (KeyError, TypeError, ValueError):
            continue
        h = place.half
        if x0 < e + h and x1 > e - h and y0 < n + h and y1 > n - h:
            # The list spells a folder in a way that the server does not know.
            urls.append(r["FILE_URL"].replace("/Cesium/", "/CESIUM/").replace("_Cesium.zip", "_CESIUM.zip"))

    def square(url: str) -> list[_Node]:
        read = _reader(_Far(url))
        root = min((i for i in read.names if i.endswith("tileset.json")), key=len)[: -len("tileset.json")]
        m = np.eye(4)
        if "transform" not in json.loads(read(root + "tileset.json"))["root"]:
            # Kowloon: metres from a corner that is written down nowhere, found by comparing with the list.
            lon, lat = Transformer.from_crs(2326, 4326, always_xy=True).transform(835786, 820849)
            m[:3, :3] = Frame(origin=LatLon(lat=lat, lon=lon))._rotation().T
            m[:3, 3] = ecef(lat, lon, 0.0)
        fetch = lambda u: read(root + urlparse(u).path.lstrip("/"))  # noqa: E731

        def twin(u: str) -> str | None:
            beside = u.removesuffix(".json") + ".b3dm"
            return beside if root + urlparse(beside).path.lstrip("/") in read.names else None

        return _tileset("http://zip/tileset.json", place, m, fetch, twin)

    with ThreadPoolExecutor(9) as pool:
        return [node for nodes in pool.map(square, urls) for node in nodes]


# ---- i3s --------------------------------------------------------------------------------------------------------

_I3S = {"Float32": "f4", "Float64": "f8", "UInt8": "u1", "UInt16": "u2", "UInt32": "u4", "UInt64": "u8", "Int16": "i2"}  # fmt: skip


def _i3s(city: City, place: _Place) -> list[_Node]:
    out = []
    for part in city.access["parts"]:
        w, s, e, n = part["box"]
        d = place.half / 111_000
        if w - 2 * d < place.at.lon < e + 2 * d and s - d < place.at.lat < n + d:
            out += _scene(part["url"] + "/layers/0", place)
    return out


def _bytes(url: str) -> bytes:
    raw = get(url)
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


def _scene(layer: str, place: _Place) -> list[_Node]:
    from pyproj import Transformer

    js = json.loads(_bytes(layer + "?f=json"))
    crs = js["spatialReference"]
    epsg, schema = crs.get("latestWkid", crs.get("wkid")), js["store"].get("defaultGeometrySchema")
    if not schema:
        raise AgentMapError("the layer does not say how its corners are stored")
    degrees = Transformer.from_crs(epsg, 4326, always_xy=True)

    def world(x, y, z):
        lon, lat = degrees.transform(x, y)
        return ecef(np.asarray(lat), np.asarray(lon), np.asarray(z, float))

    def wish(c, r) -> dict | None:
        return place.wish(world(np.array([c[0]]), np.array([c[1]]), np.array([0.0])), r)

    def triangles(where: str, picture: str | None, c) -> list:
        raw, o, count = _bytes(where), 0, 0
        for h in schema["header"]:
            size = 8 if h["type"] == "UInt64" else 4
            if h["property"] == "vertexCount":
                count = int.from_bytes(raw[o : o + size], "little")
            o += size
        have = {}
        for key in schema["ordering"]:
            a = schema["vertexAttributes"][key]
            dtype, k = np.dtype("<" + _I3S[a["valueType"]]), a["valuesPerElement"]
            if o + count * k * dtype.itemsize > len(raw):
                break
            have[key] = np.frombuffer(raw, dtype, count * k, o).reshape(count, k)
            o += count * k * dtype.itemsize
        xyz = have["position"].astype(float) + np.array(c[:3], float)
        uv = have["uv0"].astype(float) if "uv0" in have else None
        if uv is not None and "region" in have:  # repeats inside its own corner of the picture
            r = have["region"] / 65535.0
            uv = r[:, :2] + (uv - np.floor(uv)) * (r[:, 2:] - r[:, :2])
        image = gltf.Packed(_bytes(picture)) if picture and uv is not None else None
        part = gltf.Part(xyz, np.arange(count).reshape(-1, 3), uv, image)
        return [(world(*xyz.T), part)]

    if "nodePages" not in js:
        root = js["store"].get("rootNode", "./nodes/root").rsplit("/", 1)[-1]

        def document(i: str) -> _Node:
            n = json.loads(_bytes(f"{layer}/nodes/{i}?f=json"))
            c, r = n["mbs"][:3], n["mbs"][3]
            kids = [k["id"] for k in n.get("children") or [] if wish(k["mbs"], k["mbs"][3])]
            seen = {s["metricType"]: s["maxError"] for s in n.get("lodSelection") or []}
            across = seen.get("maxScreenThreshold") or math.sqrt(
                seen.get("maxScreenThresholdSQ", 0) * 4 / math.pi
            )
            shape = f"{layer}/nodes/{i}/geometries/0" if n.get("geometryData") else None
            picture = f"{layer}/nodes/{i}/textures/0_0" if n.get("textureData") else None
            return _Node(
                2 * r / across if across else math.inf,
                (lambda: triangles(shape, picture, c)) if shape else None,
                (lambda: [document(k) for k in kids]) if n.get("children") else None,
                **(wish(c, r) or {"limit": math.inf}),
            )

        return [document(root)]

    per = js["nodePages"]["nodesPerPage"]
    square = js["nodePages"].get("lodSelectionMetricType", "").endswith("SQ")

    @functools.cache
    def page(k: int) -> list[dict]:
        return json.loads(_bytes(f"{layer}/nodepages/{k}"))["nodes"]

    def shape_of(mesh: dict) -> str:
        buffers = js["geometryDefinitions"][mesh["geometry"]["definition"]]["geometryBuffers"]
        plain = [i for i, b in enumerate(buffers) if "compressedAttributes" not in b]
        return f"{layer}/nodes/{mesh['geometry']['resource']}/geometries/{plain[0] if plain else 0}"

    def picture_of(mesh: dict) -> str | None:
        m = mesh.get("material")
        found = m and js["materialDefinitions"][m["definition"]].get("pbrMetallicRoughness", {}).get(
            "baseColorTexture"
        )
        if not found:
            return None
        formats = js["textureSetDefinitions"][found["textureSetDefinitionId"]]["formats"]
        best = next((f for f in formats if f["format"] in ("jpg", "png")), formats[0])
        return f"{layer}/nodes/{m['resource']}/textures/{best['name']}"

    def paged(i: int) -> list[_Node]:
        n = page(i // per)[i % per]
        c, r = n["obb"]["center"], math.hypot(*n["obb"]["halfSize"])
        if i and not wish(c, r):
            return []
        limit, mesh, kids = n.get("lodThreshold") or 0, n.get("mesh"), n.get("children") or []
        across = math.sqrt(limit * 4 / math.pi) if square else limit
        return [
            _Node(
                2 * r / across if across else math.inf,
                (lambda: triangles(shape_of(mesh), picture_of(mesh), c)) if mesh else None,
                (lambda: [x for k in kids for x in paged(k)]) if kids else None,
                **(wish(c, r) or {"limit": math.inf}),
            )
        ]

    return paged(0)


def _zipped(city: City, place: _Place) -> list[_Node]:
    return (_hamburg if city.id.startswith("de-hamburg") else _hong_kong)(city, place)


def _tiles(city: City, place: _Place) -> list[_Node]:
    return (_plateau if city.id.startswith("jp-plateau") else _plain)(city, place)


_TREES = {"3dtiles": _tiles, "3dtiles-zip": _zipped, "i3s": _i3s}
