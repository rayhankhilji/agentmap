"""Ask the index: what was photographed here, and what can see this point.

    from agentmap import atlas
    a = atlas.open()                                  # the whole index if this machine has it, else see below
    found = a.near(48.8606, 2.3376, 100)              # Pictures: columns as numpy arrays, nearest first
    found = a.seeing(48.8606, 2.3376, reach_m=80)     # those with the point in their field of view, best first
    found.views(20)                                   # as agentmap.core.View, with addresses

Without a full index, `open()` gives one that fetches the pieces it needs from the sources' own bulk exports and
keeps them: a few seconds for the first question about a city, milliseconds after that. No server of ours is involved.
Nothing here knows about walls: a picture "seeing" a point means direction and distance fit.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import threading
from collections import OrderedDict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from agentmap.core import AgentMapError, Camera, LatLon, License, Projection, Provenance, View
from agentmap.core.http import cache_dir

from .layout import NO_ACCURACY, NO_HEADING, NO_TIME, SCALE, bytes_of, layers_in, unpack
from .remote import RemoteFile, at_work, each
from .sources.panoramax import LOOK_UP

METRE = 1 / 111_320  # degrees of latitude
ASSUMED_HFOV = 70.0  # an ordinary camera, where the source does not state the field of view
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
LICENSES = {
    "etalab-2.0": License(
        id="etalab-2.0",
        url="https://www.etalab.gouv.fr/licence-ouverte-open-licence/",
        commercial=True,
        derivatives=True,
    ),
    "CC-BY-4.0": License(
        id="CC-BY-4.0",
        url="https://creativecommons.org/licenses/by/4.0/",
        commercial=True,
        derivatives=True,
    ),
    "NLOD-2.0": License(
        id="NLOD-2.0", url="https://data.norge.no/nlod/en/2.0", commercial=True, derivatives=True
    ),
    "CC-BY-SA-4.0": License(
        id="CC-BY-SA-4.0",
        url="https://creativecommons.org/licenses/by-sa/4.0/",
        share_alike=True,
        commercial=True,
        derivatives=True,
    ),
}


class Pictures:
    """Many pictures as columns: lat, lon, t, heading (NaN unknown), accuracy_m (NaN unknown), width, height, hfov
    (NaN unknown), pano, px_per_degree, mb, copy, distance_m, bearing (from the camera to the point asked for)."""

    def __init__(
        self, columns: dict[str, np.ndarray], layers: list[Layer], sources: list[dict] | None = None
    ):
        self.columns, self.layers = columns, layers
        self.sources = (
            sources or []
        )  # who was asked: source, as_of (date of its export), complete for this area

    def __getattr__(self, name: str) -> np.ndarray:
        try:
            return self.__dict__["columns"][name]
        except KeyError:
            raise AttributeError(name) from None

    def __len__(self) -> int:
        return len(self.columns["lat"])

    def __getitem__(self, which) -> Pictures:
        """A boolean mask, positions or a slice."""
        return Pictures({n: c[which] for n, c in self.columns.items()}, self.layers, self.sources)

    def kinds(self) -> list[dict]:
        """Per picture: instance, license, producer, make, model and address patterns."""
        pairs, back = np.unique(np.column_stack([self.layer, self.kind]), axis=0, return_inverse=True)
        found = [self.layers[a].kind(b) for a, b in pairs.tolist()]
        return [found[i] for i in back.ravel().tolist()]

    @property
    def score(self) -> np.ndarray:
        """0 to 1, the same formula for every source, from metadata alone (nobody has looked at the picture):
        detail (30 px per degree gives half) x position (5 m error gives half; unknown counts as 5 m)
        x age (10 years gives half) x share of the horizon (a panorama 1, a 70 degree picture 0.44)."""
        ppd = np.nan_to_num(self.px_per_degree)
        error = np.where(np.isnan(self.accuracy_m), 5, self.accuracy_m)
        now = (datetime.now(UTC) - EPOCH).total_seconds() * 1000
        years = np.where(self.t == NO_TIME, 10, np.clip((now - self.t) / 31_557_600_000, 0, None))
        horizon = np.sqrt(np.where(np.isnan(self.hfov), ASSUMED_HFOV, self.hfov) / 360)
        return ppd / (ppd + 30) * 5 / (5 + error) * 0.5 ** (years / 10) * np.clip(horizon, 0, 1)

    def views(self, limit: int | None = None) -> list[View]:
        n = len(self) if limit is None else min(limit, len(self))
        return [self._view(i) for i in range(n)]

    def _view(self, i: int) -> View:
        c = self.columns
        layer = self.layers[c["layer"][i]]
        kind = layer.kind(int(c["kind"][i]))
        name = unpack(bytes(c["id"][i]), layer.names[0])
        # Panoramax cuts its UUIDs into folders.
        split = "/".join((name[:2], name[2:4], name[4:6], name[6:8], name[9:]))
        full, medium, small = (
            kind[f] and kind[f].replace("{split}", split).replace("{id}", name)
            for f in ("full", "medium", "small")
        )
        width, height, pano = kind["width"], kind["height"], bool(c["pano"][i])

        def known(field: str) -> float | None:
            value = float(c[field][i])
            return None if math.isnan(value) else round(value, 3)

        renditions = [
            {"width": 500, "url": small},
            {"width": 2048, "url": medium},
            {"width": width, "url": full},
        ]
        ppd = known("px_per_degree")
        license = LICENSES.get(kind["license"]) or License(id=kind["license"] or "unknown")
        return View(
            id=f"{layer.source}:{name}",
            camera=Camera(
                position=LatLon(lat=c["lat"][i], lon=c["lon"][i]),
                position_error_m=known("accuracy_m"),
                heading=known("heading"),
                projection=Projection.EQUIRECTANGULAR if pano else Projection.PERSPECTIVE,
                hfov=known("hfov"),
            ),
            provenance=Provenance(
                source=layer.source,
                source_id=name,
                url=full,
                license=license.model_copy(update={"attribution": kind["producer"]}),
                captured_at=None if c["t"][i] == NO_TIME else EPOCH + timedelta(milliseconds=int(c["t"][i])),
            ),
            width=width,
            height=height,
            remote_url=full,
            extra={
                k: v
                for k, v in {
                    "sequence": unpack(bytes(c["seq"][i]), layer.names[1]) or None,
                    "density": ppd,
                    "camera_model": " ".join(x for x in (kind["make"], kind["model"]) if x) or None,
                    "producer": kind["producer"],
                    "instance": kind["instance"],
                    "bytes": round(float(c["mb"][i]) * 1e6),
                    "renditions": [r for r in renditions if r["width"] and r["url"]] or None,
                    "look_up": None if full else layer.look_up(name),
                    "hfov_unknown": True if known("hfov") is None else None,
                }.items()
                if v is not None
            },
        )


class Layer:
    """One source, opened from a folder or from a plain web address holding the same files."""

    keep = 96  # leaves kept decoded, about 1 MB each

    def __init__(self, root: str | Path):
        self.root, self.remote = str(root).rstrip("/"), str(root).startswith(("http://", "https://"))
        self.manifest = json.loads(self._read("manifest.json"))
        if self.manifest["format"] != 1:
            raise AgentMapError(f"{self.root} was made for another version of agentmap; make it again")
        self.source: str = self.manifest["source"]
        self.names: list[str] = self.manifest.get("names", ["uuid", "uuid"])  # of pictures and of sequences
        leaves = pq.read_table(pa.BufferReader(self._read("leaves.parquet")))
        self.leaves = {n: leaves[n].to_numpy() for n in leaves.column_names}
        kinds = pq.read_table(pa.BufferReader(self._read("kinds.parquet")))
        self.kinds = kinds
        width, height = (kinds[n].cast(pa.float64()).to_numpy() for n in ("width", "height"))
        hfov = kinds["hfov"].cast(pa.float64()).to_numpy().copy()
        hfov[(hfov <= 0) | (hfov > 360)] = np.nan
        self.by_kind = {
            "width": width,
            "height": height,
            "hfov": hfov,
            "pano": hfov == 360,
            "px_per_degree": width / hfov,
        }
        self._files: dict[int, tuple[pq.ParquetFile, threading.Lock]] = {}
        self._decoded: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()
        self._lock = threading.Lock()

    def _read(self, name: str) -> bytes:
        if not self.remote:
            return Path(self.root, name).read_bytes()
        from agentmap.core import http as web

        response = web.client().get(f"{self.root}/{name}")
        if response.status_code != 200:
            raise AgentMapError(f"no index at {self.root} ({name}: status {response.status_code})")
        return response.content

    def look_up(self, name: str) -> str | None:
        """The call that gives the address of a picture whose address follows no pattern."""
        call = LOOK_UP if self.source == "panoramax" else self.manifest.get("look_up")
        return call and call.replace("{layer}", name.split(".")[0]).replace("{id}", name)

    def kind(self, i: int) -> dict:
        return {n: self.kinds[n][i].as_py() for n in self.kinds.column_names}

    def _file(self, i: int) -> tuple[pq.ParquetFile, threading.Lock]:
        with self._lock:
            if i not in self._files:
                where = f"{self.root}/data/{self.manifest['files'][i]['name']}"
                if self.remote:
                    where = RemoteFile(where)
                self._files[i] = pq.ParquetFile(where, pre_buffer=self.remote), threading.Lock()
            return self._files[i]

    def _leaves(self, numbers: list[int]) -> list[dict[str, np.ndarray]]:
        """Decoded leaves. Those of one file are read in one go: fewer requests, and all cores decode."""
        out: dict[int, dict[str, np.ndarray]] = {}
        with self._lock:
            for i in numbers:
                if i in self._decoded:
                    self._decoded.move_to_end(i)
                    out[i] = self._decoded[i]
        missing: dict[int, list[int]] = {}
        for i in numbers:
            if i not in out:
                missing.setdefault(int(self.leaves["file"][i]), []).append(i)

        def read(job: tuple[int, list[int]]) -> None:
            file, lock = self._file(job[0])
            with lock:  # a ParquetFile is not made for several threads
                t = file.read_row_groups(self.leaves["group"][job[1]].tolist(), use_threads=len(job[1]) > 2)
            whole = {n: bytes_of(t[n]) if n in ("id", "seq") else t[n].to_numpy() for n in t.column_names}
            at = 0
            for i in job[1]:
                n = int(self.leaves["rows"][i])
                out[i] = {k: v[at : at + n] for k, v in whole.items()}
                at += n

        if len(missing) > 1:
            each(read, missing.items(), 4)
        else:
            for job in missing.items():
                read(job)
        with self._lock:
            for i in numbers[-self.keep :]:
                self._decoded[i] = out[i]
            while len(self._decoded) > self.keep:
                self._decoded.popitem(last=False)
        return [out[i] for i in numbers]

    def box(self, west: float, south: float, east: float, north: float) -> dict[str, np.ndarray] | None:
        """Raw columns of the pictures in a box that does not cross the date line."""
        w, s, e, n = (round(v * SCALE) for v in (west, south, east, north))
        at = self.leaves
        hit = (at["west"] <= e) & (at["east"] >= w) & (at["south"] <= n) & (at["north"] >= s)
        found = []
        for part in self._leaves(np.flatnonzero(hit).tolist()):
            inside = (part["lon"] >= w) & (part["lon"] <= e) & (part["lat"] >= s) & (part["lat"] <= n)
            if inside.any():
                found.append({k: v[inside] for k, v in part.items()})
        if not found:
            return None
        return {k: np.concatenate([f[k] for f in found]) for k in found[0]}


class Atlas:
    """Several layers asked as one."""

    def __init__(self, layers: list[Layer]):
        self.layers = layers

    def _for(self, west: float, south: float, east: float, north: float) -> list[Layer]:
        return self.layers

    def sources(self) -> list[dict]:
        """What this index knows. `complete` False: only part of the source, so nothing found proves nothing."""
        return [
            {
                "source": layer.source,
                "as_of": layer.manifest.get("upstream", {}).get("modified"),
                "complete": not layer.manifest.get("part", False),
            }
            for layer in self.layers
        ]

    def box(
        self,
        west: float,
        south: float,
        east: float,
        north: float,
        *,
        since: date | datetime | str | None = None,
        until: date | datetime | str | None = None,
        pano: bool | None = None,
        copies: bool = False,
    ) -> Pictures:
        """Every picture in a box; west > east crosses the date line. `until` is exclusive."""
        try:
            with at_work():
                return self._box(west, south, east, north, since, until, pano, copies)
        except MemoryError as e:  # pyarrow's own is one too
            raise AgentMapError(
                f"not enough memory for the pictures of this area; ask for a smaller one ({e})"
            ) from e

    def _box(self, west, south, east, north, since, until, pano, copies) -> Pictures:
        boxes = [(west, east)] if west <= east else [(west, 180.0), (-180.0, east)]
        parts, layers = [], []
        for w, e in boxes:
            for layer in self._for(w, south, e, north):
                raw = layer.box(w, south, e, north)
                if raw is None:
                    continue
                number = len(layers)
                layers.append(layer)
                kind = raw["kind"]
                part = {k: raw[k] for k in ("id", "seq", "kind", "t")}
                part |= {k: v[kind] for k, v in layer.by_kind.items()}
                part["lat"], part["lon"] = raw["lat"] / SCALE, raw["lon"] / SCALE
                part["heading"] = np.where(raw["heading"] == NO_HEADING, np.nan, raw["heading"] / 10)
                part["accuracy_m"] = np.where(raw["accuracy"] == NO_ACCURACY, np.nan, raw["accuracy"] / 100)
                part["mb"] = raw["size"] * 0.016384
                part["copy"] = raw["copy"].astype(bool)
                part["layer"] = np.full(len(kind), number, np.int32)
                want = np.ones(len(kind), bool)
                if since is not None:
                    want &= raw["t"] >= _ms(since)
                if until is not None:
                    want &= (raw["t"] < _ms(until)) & (raw["t"] != NO_TIME)
                if pano is not None:
                    want &= part["pano"] == pano
                if not copies:
                    want &= ~part["copy"]
                parts.append({k: v[want] for k, v in part.items()})
        if not parts:
            return Pictures(dict(_NOTHING), [], self.sources())
        joined = {}
        for k in parts[0]:
            each = [p[k] for p in parts]
            if (
                len({c.dtype for c in each if c.dtype.kind == "V"}) > 1
            ):  # sources with names of different widths
                each = [c.astype(object) for c in each]
            joined[k] = np.concatenate(each)
        return Pictures(joined, layers, self.sources())

    def near(self, lat: float, lon: float, radius_m: float, **filters) -> Pictures:
        """Pictures taken within a radius, nearest first, with distance_m and bearing to the point."""
        if not (-90 <= lat <= 90 and -180 <= lon <= 180 and radius_m > 0):
            raise AgentMapError(f"not a place on Earth: {lat}, {lon}, radius {radius_m} m")
        dlat = radius_m * METRE * 1.01
        dlon = min(dlat / max(math.cos(math.radians(min(abs(lat) + dlat, 90))), 1e-6), 180)
        west, east = lon - dlon, lon + dlon
        if dlon >= 180:
            west, east = -180.0, 180.0
        elif west < -180:
            west += 360
        elif east > 180:
            east -= 360
        found = self.box(west, max(lat - dlat, -90), east, min(lat + dlat, 90), **filters)
        north = (lat - found.lat) / METRE
        delta = (lon - found.lon + 180) % 360 - 180
        eastward = delta / METRE * np.cos(np.radians((lat + found.lat) / 2))
        found.columns["distance_m"] = np.hypot(north, eastward)
        found.columns["bearing"] = np.degrees(np.arctan2(eastward, north)) % 360
        found = found[found.distance_m <= radius_m]
        return found[np.argsort(found.distance_m, kind="stable")]

    def seeing(self, lat: float, lon: float, reach_m: float = 60, **filters) -> Pictures:
        """Pictures whose field of view holds the point, those that show it finest first (px_per_m).

        Where the source does not state the field of view, 70 degrees are assumed for the test and px_per_m is
        computed with it. Pictures of unknown heading are left out unless they are panoramas. Walls are not known here.
        """
        found = self.near(lat, lon, reach_m, **filters)
        hfov = np.where(np.isnan(found.hfov), ASSUMED_HFOV, found.hfov)
        off = np.abs((found.bearing - found.heading + 180) % 360 - 180)
        found.columns["off_axis"] = off
        # np.degrees(1) x distance is how many metres one degree spans, inverted.
        found.columns["px_per_m"] = np.nan_to_num(
            found.width / hfov * math.degrees(1) / np.maximum(found.distance_m, 1)
        )
        found = found[found.pano | (off <= hfov / 2)]
        return found[np.argsort(-found.px_per_m, kind="stable")]


_NOTHING = {
    **{n: np.empty(0) for n in ("lat", "lon", "heading", "accuracy_m", "width", "height", "hfov")},
    **{n: np.empty(0) for n in ("px_per_degree", "mb")},
    **{n: np.empty(0, "V16") for n in ("id", "seq")},
    **{n: np.empty(0, np.int32) for n in ("kind", "layer")},
    "t": np.empty(0, np.int64),
    "pano": np.empty(0, bool),
    "copy": np.empty(0, bool),
}


def _ms(when: date | datetime | str) -> int:
    if isinstance(when, str):
        when = datetime.fromisoformat(when)
    if not isinstance(when, datetime):
        when = datetime(when.year, when.month, when.day)
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return int((when - EPOCH).total_seconds() * 1000)


# In one process at most two pieces are read at the same time, as each takes some 250 MB, and no piece twice at once.
_READING = threading.Semaphore(2)
_TURNS: dict[tuple[str, int], threading.Lock] = {}


class OnDemand(Atlas):
    """Panoramax by the piece: what a question needs is read from the public export once and kept as small layers."""

    def __init__(self, root: Path, workers: int = 4):
        self.root, self.workers = root, workers
        self._local = threading.local()
        self._lock = threading.Lock()
        self._open: dict[int, Layer] = {}
        root.mkdir(parents=True, exist_ok=True)
        if not (root / "bounds.npy").exists():
            with at_work():
                self.refresh()
        self.bounds = np.load(root / "bounds.npy")

    def refresh(self) -> None:
        """Take the current weekly export as the basis and forget the pieces of the older one."""
        from .sources.panoramax import Export

        export = Export()
        stamp = self.root / "version.json"
        if (self.root / "bounds.npy").exists() and json.loads(stamp.read_text()) == export.version:
            return
        for old in self.root.glob("[0-9]*"):
            shutil.rmtree(old)
        export.footer.write_metadata_file(str(self.root / "footer.parquet"))
        stamp.write_text(json.dumps(export.version))
        # Last and in one step: it says that the other two are there.
        new = self.root / f".bounds-{os.getpid()}.npy"
        np.save(new, export.bounds())
        new.replace(self.root / "bounds.npy")
        self._open.clear()
        self._local = threading.local()

    def sources(self) -> list[dict]:
        # Complete although built in pieces: every piece that touches the area has been read, or it was an error.
        return [{"source": "panoramax", "as_of": self.version["modified"], "complete": True}]

    @property
    def version(self) -> dict:
        return json.loads((self.root / "version.json").read_text())

    def _fetch(self, group: int) -> Layer:
        final = self.root / f"{group:06d}"
        with _TURNS.setdefault((str(self.root), group), threading.Lock()):
            if not (final / "manifest.json").exists():
                with _READING:
                    self._read(group, final)
        return Layer(final)

    def _read(self, group: int, final: Path) -> None:
        from .build import join, spool
        from .sources.panoramax import Export

        export = getattr(self._local, "export", None)
        if export is None:
            export = Export(footer=pq.read_metadata(self.root / "footer.parquet"))
            if export.version["etag"] != self.version["etag"]:
                raise AgentMapError(
                    "Panoramax has published a newer export than the one this index began with; "
                    "refresh() takes it and forgets the older pieces"
                )
            self._local.export = export
        work = self.root / f".{group}-{os.getpid()}-{threading.get_ident()}"
        try:
            (work / "pieces").mkdir(parents=True, exist_ok=True)
            spool(*export.read(group), work / "pieces", "0")
            join(work / "pieces", work, {"source": "panoramax", "upstream": self.version, "part": True}, 0)
            shutil.rmtree(work / "pieces")
            with contextlib.suppress(OSError):  # another process was faster
                work.rename(final)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _for(self, west: float, south: float, east: float, north: float) -> list[Layer]:
        b = self.bounds
        hit = np.flatnonzero((b[:, 0] <= east) & (b[:, 2] >= west) & (b[:, 1] <= north) & (b[:, 3] >= south))
        with self._lock:
            missing = [g for g in hit.tolist() if g not in self._open]
            if len(missing) > 1:
                self._open |= zip(missing, each(self._fetch, missing, self.workers), strict=True)
            elif missing:
                self._open[missing[0]] = self._fetch(missing[0])
            return [self._open[g] for g in hit.tolist()]


def open(root: str | Path | None = None) -> Atlas:  # noqa: A001 - atlas.open() reads well
    """The index at `root` (a folder or a web address), at AGENTMAP_ATLAS, or else one that grows on demand."""
    root = root or os.environ.get("AGENTMAP_ATLAS")
    if root and str(root).startswith(("http://", "https://")):
        from agentmap.core import http as web

        root = str(root).rstrip("/")
        response = web.client().get(f"{root}/layers.json")
        if response.status_code != 200:
            raise AgentMapError(f"no index at {root} (layers.json: status {response.status_code})")
        return Atlas([Layer(f"{root}/{name}") for name in response.json()])
    if root:
        found = layers_in(Path(root))
        if not found:
            raise AgentMapError(f"no index in {root}")
        return Atlas([Layer(p) for p in found])
    # The 2: pieces of the first kind held wrong headings for some pictures and must not be used again.
    return OnDemand(cache_dir() / "atlas" / "panoramax-2")
