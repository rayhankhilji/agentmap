"""Read a window of a remote cloud-optimised GeoTIFF with range requests, numpy and Pillow only.

The header says where each tile lies; only the tiles under the window, at the overview that is fine enough, are
fetched. Handles classic and BigTIFF, tiles and strips, 8 and 16 bit and float samples, and the compressions
none, LZW, deflate, JPEG and WebP.
"""

from __future__ import annotations

import io
import math
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from agentmap.core import AgentMapError

from .net import ranged

HEAD = 2**16
_SIZE = {
    1: 1,
    2: 1,
    3: 2,
    4: 4,
    5: 8,
    6: 1,
    7: 1,
    8: 2,
    9: 4,
    10: 8,
    11: 4,
    12: 8,
    13: 4,
    16: 8,
    17: 8,
    18: 8,
}
_CODE = {1: "B", 3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 11: "f", 12: "d", 13: "I", 16: "Q", 17: "q", 18: "Q"}


class _Bytes:
    """The start of the file, grown when a tag points beyond it."""

    def __init__(self, url: str):
        self.url, self.blocks = url, {}

    def __call__(self, at: int, size: int) -> bytes:
        first, last = at // HEAD, (at + size - 1) // HEAD
        missing = [b for b in range(first, last + 1) if b not in self.blocks]
        if missing:
            data = ranged(self.url, missing[0] * HEAD, (missing[-1] - missing[0] + 1) * HEAD)
            for i, b in enumerate(range(missing[0], missing[-1] + 1)):
                self.blocks[b] = data[i * HEAD : (i + 1) * HEAD]
        whole = b"".join(self.blocks[b] for b in range(first, last + 1))
        return whole[at - first * HEAD : at - first * HEAD + size]


@dataclass
class Level:
    """One resolution of the picture."""

    width: int
    height: int
    tile_w: int
    tile_h: int
    tags: dict[int, tuple] = field(repr=False)

    def tag(self, id: int, default=None):
        v = self.tags.get(id)
        return default if v is None else v[0]


class Cog:
    def __init__(self, url: str):
        self.url = url
        self._read = _Bytes(url)
        head = self._read(0, 16)
        if head[:2] not in (b"II", b"MM"):
            raise AgentMapError(f"not a TIFF: {url}")
        self.end = "<" if head[:2] == b"II" else ">"
        self.big = struct.unpack(self.end + "H", head[2:4])[0] == 43
        at = struct.unpack(self.end + ("Q" if self.big else "I"), head[8:16] if self.big else head[4:8])[0]
        self.levels: list[Level] = []
        self.masks: list[Level] = []
        while at:
            tags, at = self._directory(at)
            w, h = tags[256][0], tags[257][0]
            tiled = 322 in tags
            tw = tags[322][0] if tiled else w
            th = tags[323][0] if tiled else tags.get(278, (h,))[0]
            level = Level(w, h, tw, min(th, 2**24), tags)
            kind = tags.get(254, (0,))[0]
            (self.masks if kind & 4 else self.levels).append(level)
        first = self.levels[0]
        self.levels = [
            v for v in self.levels if abs(v.width / v.height - first.width / first.height) < 0.02 * 1.5
        ]
        self.levels.sort(key=lambda v: -v.width)
        self.epsg = self._epsg(first)
        self.left, self.top, self.step_x, self.step_y = self._transform(first)

    def _directory(self, at: int) -> tuple[dict[int, tuple], int]:
        e, n_size, entry = self.end, 8 if self.big else 2, 20 if self.big else 12
        n = struct.unpack(e + ("Q" if self.big else "H"), self._read(at, n_size))[0]
        raw = self._read(at + n_size, n * entry + n_size)
        tags = {}
        for i in range(n):
            tag, type_ = struct.unpack(e + "HH", raw[i * entry : i * entry + 4])
            if self.big:
                count, inline = (
                    struct.unpack(e + "Q", raw[i * 20 + 4 : i * 20 + 12])[0],
                    raw[i * 20 + 12 :][:8],
                )
            else:
                count, inline = struct.unpack(e + "I", raw[i * 12 + 4 : i * 12 + 8])[0], raw[i * 12 + 8 :][:4]
            size = _SIZE.get(type_, 1) * count
            if size > len(inline):
                data = self._read(struct.unpack(e + ("Q" if self.big else "I"), inline)[0], size)
            else:
                data = inline[:size]
            if type_ in (2, 7):
                tags[tag] = (data,)
            elif type_ in _CODE:
                tags[tag] = struct.unpack(f"{e}{count}{_CODE[type_]}", data)
        tail = raw[n * entry :]
        size = 8 if self.big else 4
        if len(tail) < size:
            tail = self._read(at + n_size + n * entry, size)
        return tags, struct.unpack(e + ("Q" if self.big else "I"), tail[:size])[0]

    def _epsg(self, level: Level) -> int:
        keys = level.tags.get(34735, ())
        geo = {keys[i]: keys[i + 3] for i in range(4, len(keys) - 3, 4) if keys[i + 1] == 0}
        code = geo.get(3072) or (geo.get(2048) if geo.get(1024) == 2 else None)
        if code in (None, 32767) and geo.get(1024) == 2:
            code = 4326
        if code in (None, 32767):
            raise AgentMapError(f"the file does not name its projection: {self.url}")
        return code

    def _transform(self, level: Level) -> tuple[float, float, float, float]:
        if 33550 in level.tags and 33922 in level.tags:
            sx, sy = level.tags[33550][:2]
            i, j, _, x, y, _ = level.tags[33922][:6]
            return x - i * sx, y + j * sy, sx, sy
        m = level.tags.get(34264)
        if m and not m[1] and not m[4]:
            return m[3], m[7], m[0], -m[5]
        raise AgentMapError(f"the file is rotated or has no position: {self.url}")

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """left, bottom, right, top in the file's projection."""
        v = self.levels[0]
        return self.left, self.top - v.height * self.step_y, self.left + v.width * self.step_x, self.top

    def window(
        self, left: float, bottom: float, right: float, top: float, step: float
    ) -> tuple[np.ndarray, np.ndarray, float, float, float, float] | None:
        """(pixels[h, w, bands], valid[h, w], left, top, step_x, step_y) at a level no coarser than `step`."""
        full = self.levels[0]
        fits = [v for v in self.levels if self.step_x * full.width / v.width <= step * 1.05]
        v = fits[-1] if fits else full
        sx, sy = self.step_x * full.width / v.width, self.step_y * full.height / v.height
        c0, c1 = math.floor((left - self.left) / sx), math.ceil((right - self.left) / sx)
        r0, r1 = math.floor((self.top - top) / sy), math.ceil((self.top - bottom) / sy)
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, v.width), min(r1, v.height)
        if c1 <= c0 or r1 <= r0:
            return None
        if (c1 - c0) * (r1 - r0) > 64e6:
            raise AgentMapError("the file has no overview for a picture this wide")
        out = self._pixels(v, c0, r0, c1, r1)
        mask = next((m for m in self.masks if (m.width, m.height) == (v.width, v.height)), None)
        if mask is not None:
            valid = self._pixels(mask, c0, r0, c1, r1)[..., 0] > 0
        else:
            valid = np.ones(out.shape[:2], bool)
        nodata = full.tag(42113)
        if nodata:
            try:
                value = float(nodata.split(b"\0")[0])
                valid &= ~(np.isnan(out).any(-1) if math.isnan(value) else (out == value).all(-1))
            except ValueError:
                pass
        if full.tag(338) in (1, 2) and out.shape[2] in (2, 4):
            valid &= out[..., -1] > 0
        return out, valid, self.left + c0 * sx, self.top - r0 * sy, sx, sy

    def _pixels(self, v: Level, c0: int, r0: int, c1: int, r1: int) -> np.ndarray:
        bands, planar = v.tag(277, 1), v.tag(284, 1)
        offsets = v.tags.get(324) or v.tags.get(273)
        counts = v.tags.get(325) or v.tags.get(279)
        across, down = math.ceil(v.width / v.tile_w), math.ceil(v.height / v.tile_h)
        wanted = [
            (r, c, p)
            for r in range(r0 // v.tile_h, (r1 - 1) // v.tile_h + 1)
            for c in range(c0 // v.tile_w, (c1 - 1) // v.tile_w + 1)
            for p in (range(bands) if planar == 2 else [0])
        ]
        out = None

        def load(job):
            r, c, p = job
            i = p * across * down + r * across + c
            if not counts[i]:
                return job, None
            return job, self._decode(v, ranged(self.url, offsets[i], counts[i]), r)

        with ThreadPoolExecutor(6) as pool:
            for (r, c, p), tile in pool.map(load, wanted):
                if tile is None:
                    continue
                if out is None:
                    depth = bands if planar == 2 else tile.shape[2]
                    out = np.zeros((r1 - r0, c1 - c0, depth), tile.dtype)
                y, x = r * v.tile_h - r0, c * v.tile_w - c0
                ty, tx = max(0, -y), max(0, -x)
                h, w = min(tile.shape[0], r1 - r0 - y), min(tile.shape[1], c1 - c0 - x)
                part = tile[ty:h, tx:w]
                where = (slice(y + ty, y + ty + part.shape[0]), slice(x + tx, x + tx + part.shape[1]))
                if planar == 2:
                    out[(*where, p)] = part[..., 0]
                else:
                    out[where] = part
        return np.zeros((r1 - r0, c1 - c0, bands), np.uint8) if out is None else out

    def _decode(self, v: Level, data: bytes, row: int) -> np.ndarray:
        how, bands = v.tag(259, 1), v.tag(277, 1) if v.tag(284, 1) == 1 else 1
        bits, form = v.tag(258, 1), v.tag(339, 1)
        height = v.tile_h if 324 in v.tags else min(v.tile_h, v.height - row * v.tile_h)
        if how == 7:
            tables = v.tag(347)
            if tables:  # shared tables go in after the start marker
                data = data[:2] + tables[2:-2] + data[2:]
            im = Image.open(io.BytesIO(data))
            if v.tag(262) == 2 and im.mode == "RGB":  # stored as RGB, but the file does not say so
                im = Image.open(io.BytesIO(data[:2] + _ADOBE_RGB + data[2:]))
            a = np.asarray(im)
            return a[..., None] if a.ndim == 2 else a
        if how == 50001:
            # WebP leaves the transparency out of tiles that have none: every tile gets what the file promises.
            im = Image.open(io.BytesIO(data)).convert("RGBA" if bands == 4 else "RGB")
            return np.asarray(im)
        if how in (8, 32946):
            data = zlib.decompress(data)
        elif how == 5:
            data = _lzw(data)
        elif how != 1:
            raise AgentMapError(f"TIFF compression {how} is not supported: {self.url}")
        if bits == 1:
            a = np.unpackbits(np.frombuffer(data, np.uint8)).reshape(height, -1)[:, : v.tile_w * bands]
            return a.reshape(height, v.tile_w, bands)
        predictor = v.tag(317, 1)
        kind = {1: "u", 2: "i", 3: "f"}[form]
        size, n = bits // 8, height * v.tile_w * bands
        if predictor == 3:  # bytes of all samples of a row by significance, then differences
            raw = np.frombuffer(data, np.uint8, n * size).reshape(height, -1).copy()
            step = raw.reshape(height, -1, bands)
            step = np.cumsum(step, axis=1, dtype=np.uint8).reshape(height, size, -1)
            return np.moveaxis(step, 1, 2).copy().view(f">f{size}").reshape(height, v.tile_w, bands)
        a = np.frombuffer(data, f"{self.end}{kind}{size}", n).reshape(height, v.tile_w, bands)
        if predictor == 2:
            a = np.cumsum(a, axis=1, dtype=a.dtype.newbyteorder("="))
        return a


_ADOBE_RGB = b"\xff\xee\x00\x0eAdobe\x00\x64\x00\x00\x00\x00\x00"


def _lzw(data: bytes) -> bytes:
    """The TIFF flavour of LZW: codes from the high bit down, widening one code early."""
    out, table, width = [], None, 9
    hold, have, last = 0, 0, b""
    base = [bytes([i]) for i in range(256)] + [b"", b""]
    for byte in data:
        hold, have = (hold << 8 | byte) & 0xFFFFFF, have + 8
        if have < width:
            continue
        have -= width
        code = (hold >> have) & ((1 << width) - 1)
        if code == 256:
            table, width, last = base.copy(), 9, b""
            continue
        if code == 257:
            break
        if not last:
            last = table[code]
            out.append(last)
            continue
        entry = table[code] if code < len(table) else last + last[:1]
        out.append(entry)
        table.append(last + entry[:1])
        last = entry
        if len(table) >= (1 << width) - 1 and width < 12:
            width += 1
    return b"".join(out)
