"""A small reader for Mapbox Vector Tiles, enough for the point and line layers of image catalogues.

Written by hand because it is eighty lines, and a protobuf dependency is not worth that.
Format: https://github.com/mapbox/vector-tile-spec/tree/master/2.1
"""

from __future__ import annotations

import gzip
import math
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Feature:
    layer: str
    id: int | None
    properties: dict[str, Any]
    lines: list[list[tuple[float, float]]]  # (lon, lat); a point feature has one-vertex lines


def tile_of(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    n = 2**zoom
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return min(max(x, 0), n - 1), min(max(y, 0), n - 1)


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        b = buf[i]
        i += 1
        value |= (b & 0x7F) << shift
        if b < 0x80:
            return value, i
        shift += 7


def _fields(buf: bytes) -> Iterator[tuple[int, Any]]:
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        kind = key & 7
        if kind == 0:
            value, i = _varint(buf, i)
        elif kind == 1:
            value, i = buf[i : i + 8], i + 8
        elif kind == 2:
            size, i = _varint(buf, i)
            value, i = buf[i : i + size], i + size
        elif kind == 5:
            value, i = buf[i : i + 4], i + 4
        else:
            raise ValueError(f"unsupported wire type {kind}")
        yield key >> 3, value


def _packed(buf: bytes) -> list[int]:
    out, i = [], 0
    while i < len(buf):
        v, i = _varint(buf, i)
        out.append(v)
    return out


def _zigzag(n: int) -> int:
    return (n >> 1) ^ -(n & 1)


def _value(buf: bytes) -> Any:
    for field, raw in _fields(buf):
        if field == 1:
            return raw.decode("utf-8")
        if field == 2:
            return struct.unpack("<f", raw)[0]
        if field == 3:
            return struct.unpack("<d", raw)[0]
        if field == 4:
            return raw - (1 << 64) if raw >> 63 else raw
        if field == 5:
            return raw
        if field == 6:
            return _zigzag(raw)
        if field == 7:
            return bool(raw)
    return None


def _paths(commands: list[int]) -> list[list[tuple[int, int]]]:
    paths: list[list[tuple[int, int]]] = []
    x = y = i = 0
    while i < len(commands):
        op, count = commands[i] & 7, commands[i] >> 3
        i += 1
        if op == 7:
            continue
        for _ in range(count):
            x += _zigzag(commands[i])
            y += _zigzag(commands[i + 1])
            i += 2
            if op == 1:
                paths.append([])
            paths[-1].append((x, y))
    return paths


def decode(
    data: bytes,
    z: int,
    x: int,
    y: int,
    layers: set[str] | None = None,
    bbox: tuple[float, float, float, float] | None = None,
) -> list[Feature]:
    """Features of the named layers with at least one vertex range touching `bbox` (west, south, east, north).

    A city tile holds twenty thousand pictures; skipping those outside before reading them saves most of the time.
    """
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    n = 2**z
    features: list[Feature] = []
    for field, layer in _fields(data):
        if field != 3 or (layers and _name(layer) not in layers):
            continue
        name, extent = "", 4096
        keys: list[str] = []
        values: list[Any] = []
        raw_features: list[bytes] = []
        for f, v in _fields(layer):
            if f == 1:
                name = v.decode("utf-8")
            elif f == 2:
                raw_features.append(v)
            elif f == 3:
                keys.append(v.decode("utf-8"))
            elif f == 4:
                values.append(_value(v))
            elif f == 5:
                extent = v

        def to_world(px: int, py: int, extent: int = extent) -> tuple[float, float]:
            lon = (x + px / extent) / n * 360 - 180
            lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + py / extent) / n))))
            return lon, lat

        left, top, right, bottom = -math.inf, -math.inf, math.inf, math.inf
        if bbox:
            west, south, east, north = bbox
            left, right = ((lon + 180) / 360 * n - x for lon in (west, east))
            top, bottom = (
                (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n - y for lat in (north, south)
            )
            left, top, right, bottom = (v * extent for v in (left, top, right, bottom))

        for raw in raw_features:
            fid, tags, geometry = None, b"", b""
            for f, v in _fields(raw):
                if f == 1:
                    fid = v
                elif f == 2:
                    tags = v
                elif f == 4:
                    geometry = v
            paths = [
                p
                for p in _paths(_packed(geometry))
                if min(q[0] for q in p) <= right
                and max(q[0] for q in p) >= left
                and min(q[1] for q in p) <= bottom
                and max(q[1] for q in p) >= top
            ]
            if not paths:
                continue
            pairs = _packed(tags)
            features.append(
                Feature(
                    layer=name,
                    id=fid,
                    properties={keys[a]: values[b] for a, b in zip(pairs[::2], pairs[1::2], strict=True)},
                    lines=[[to_world(*q) for q in p] for p in paths],
                )
            )
    return features


def _name(layer: bytes) -> str:
    return next((v.decode("utf-8") for f, v in _fields(layer) if f == 1), "")
