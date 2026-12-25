"""Offline: the tiles are encoded here, after the vector tile specification 2.1."""

import gzip
import struct

import httpx
import numpy as np
import pytest

from agentmap.atlas.layout import NO_HEADING, NO_TIME
from agentmap.atlas.sources import mapillary
from agentmap.core import AgentMapError

X, Y = 8298, 5636  # Paris


def varint(n: int) -> bytes:
    out = bytearray()
    while n > 0x7F:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    return bytes([*out, n])


def field(number: int, value: int | bytes) -> bytes:
    if isinstance(value, int):
        return varint(number << 3) + varint(value)
    return varint(number << 3 | 2) + varint(len(value)) + value


def value(v) -> bytes:
    if isinstance(v, bool):
        return field(7, int(v))
    if isinstance(v, int):
        return field(4, v)
    if isinstance(v, float):
        return varint(2 << 3 | 5) + struct.pack("<f", v)
    return field(1, v.encode())


def geometry(lines) -> bytes:
    out, at = [], (0, 0)
    for line in lines:
        for i, p in enumerate(line):
            if i == 0:
                out.append(1 | 1 << 3)
            elif i == 1:
                out.append(2 | (len(line) - 1) << 3)
            out += [(d << 1) ^ (d >> 31) for d in (p[0] - at[0], p[1] - at[1])]
            at = p
    return b"".join(map(varint, out))


def layer(name: str, features) -> bytes:
    keys, values, body = [], [], b""
    for lines, properties in features:
        tags = []
        for k, v in properties.items():
            if k not in keys:
                keys.append(k)
            values.append(value(v))
            tags += [keys.index(k), len(values) - 1]
        kind = 1 if len(lines[0]) == 1 else 2
        body += field(2, field(2, b"".join(map(varint, tags))) + field(3, kind) + field(4, geometry(lines)))
    body += b"".join(field(3, k.encode()) for k in keys) + b"".join(field(4, v) for v in values)
    return field(3, field(1, name.encode()) + body + field(5, 4096) + field(15, 2))


SEQ = "kx7r2uYeFwT6XCfvqh30VZ"
TILE = layer(
    "image",
    [
        (
            [[(0, 0)]],
            {
                "id": 315219450124680,
                "captured_at": 1641206630491,
                "compass_angle": 271,
                "creator_id": 7,
                "sequence_id": SEQ,
                "organization_id": 9,
                "is_pano": True,
                "quality_score": 0.75,
            },
        ),
        ([[(2048, 4096)]], {"id": "42", "compass_angle": 360.0, "sequence_id": "short", "is_pano": False}),
        ([[(1, 1)]], {"id": 43, "compass_angle": -1.0}),
    ],
) + layer(
    "sequence",
    [
        (
            [[(0, 0), (10, 20), (30, 5)], [(4096, 0), (4000, 9)]],
            {"id": SEQ, "image_id": 42, "captured_at": 5},
        ),
        ([[(7, 7), (8, 8)]], {"id": "b", "is_pano": True}),
    ],
)


def test_images():
    got = mapillary.images(TILE, X, Y)
    assert got["id"].tolist() == [315219450124680, 42, 43]
    assert got["t"].tolist() == [1641206630491, NO_TIME, NO_TIME]
    assert got["heading"].tolist() == [2710, 0, NO_HEADING]
    assert got["seq"].tolist() == [SEQ.encode(), b"short", b""]
    assert got["is_pano"].tolist() == [True, False, False]
    assert got["creator"].tolist() == [7, 0, 0]
    assert got["organization"].tolist() == [9, 0, 0]
    assert got["quality"][0] == 0.75 and np.isnan(got["quality"][1:]).all()
    assert got["lon"].dtype == got["lat"].dtype == np.int32
    # Corner of the tile, by the formula of the tile scheme: x / 2^14 * 360 - 180.
    assert got["lon"][0] == round((X / 2**14 * 360 - 180) * 1e7)
    assert got["lon"][1] == round(((X + 0.5) / 2**14 * 360 - 180) * 1e7)
    assert 48.8e7 < got["lat"][1] < got["lat"][2] < got["lat"][0] < 48.95e7
    assert {len(v) for v in got.values()} == {3}


def test_sequences():
    got = mapillary.sequences(gzip.compress(TILE, mtime=0), X, Y)
    assert got["seq"].tolist() == [SEQ.encode(), SEQ.encode(), b"b"]
    assert got["image"].tolist() == [42, 42, 0]
    assert got["t"].tolist() == [5, 5, NO_TIME]
    assert got["is_pano"].tolist() == [False, False, True]
    assert got["start"].tolist() == [0, 3, 5, 7]
    assert len(got["lon"]) == len(got["lat"]) == 7
    assert got["lon"][3] == round(((X + 1) / 2**14 * 360 - 180) * 1e7)


def test_empty_tile():
    assert {len(v) for v in mapillary.images(b"", X, Y).values()} == {0}
    got = mapillary.sequences(b"", X, Y)
    assert got["start"].tolist() == [0] and len(got["seq"]) == 0


@pytest.mark.parametrize(
    "data",
    [
        b"<!DOCTYPE html><html>log in</html>",
        TILE[:-30],
        b"\x1f\x8bbroken",
        gzip.compress(TILE, mtime=0)[:12] + b"\xff" * 40,
    ],
)
def test_what_is_no_tile_is_an_error(data):
    with pytest.raises(AgentMapError, match="not a readable vector tile"):
        mapillary.images(data, X, Y)
        mapillary.sequences(data, X, Y)


def test_tile_url():
    url = mapillary.tile_url(14, X, Y, "MLY|1|a&b")
    assert (
        url == f"https://tiles.mapillary.com/maps/vtp/mly1_public/2/14/{X}/{Y}?access_token=MLY%7C1%7Ca%26b"
    )
    assert "/mly1_computed_public/" in mapillary.tile_url(14, X, Y, "t", computed=True)
    for z, x, y in ((15, 0, 0), (14, 2**14, 0), (14, 0, -1)):
        with pytest.raises(ValueError):
            mapillary.tile_url(z, x, y, "t")


@pytest.mark.parametrize("value", [None, "", " "])
def test_without_a_token_nothing_is_sent(monkeypatch, value):
    monkeypatch.delenv(mapillary.TOKEN, raising=False)
    if value is not None:
        monkeypatch.setenv(mapillary.TOKEN, value)
    monkeypatch.setattr(mapillary.http, "get", lambda *a, **k: pytest.fail("a request was sent"))
    with pytest.raises(AgentMapError, match="AGENTMAP_MAPILLARY_TOKEN.*mapillary.com/dashboard/developers"):
        mapillary.fetch(X, Y)


def test_login_page_is_neither_followed_nor_cached(monkeypatch, tmp_path):
    asked = []

    def answer(request):
        asked.append(request.url)
        return httpx.Response(302, headers={"Location": "https://www.mapillary.com/login"})

    monkeypatch.setenv(mapillary.TOKEN, "secret")
    monkeypatch.setenv("AGENTMAP_CACHE", str(tmp_path))

    def client(**kwargs):
        return httpx.Client(transport=httpx.MockTransport(answer), **kwargs)

    monkeypatch.setattr(mapillary.http, "client", client)
    with pytest.raises(AgentMapError, match="302") as e:
        mapillary.fetch(X, Y)
    assert "secret" not in str(e.value)
    assert [u.host for u in asked] == ["tiles.mapillary.com"]
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]
