"""Every answer is compared with a slow, obvious computation over the same made-up pictures."""

import functools
import http.server
import json
import math
import shutil
import threading
import uuid

import httpcore
import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("pyarrow")

from agentmap import atlas
from agentmap.atlas import build, layout
from agentmap.atlas.sources import panoramax
from agentmap.core import AgentMapError

HOST = "https://pictures.example"


def upstream(n: int, seed: int = 0, center=(2.34, 48.86), spread=0.05) -> pa.Table:
    """A piece of an export in the shape Panoramax publishes, with its irregularities."""
    r = np.random.default_rng(seed)
    ids = [str(uuid.UUID(bytes=r.bytes(16))) for _ in range(n)]
    sequences = [str(uuid.UUID(bytes=r.bytes(16))) for _ in range(9)]
    lon = np.clip(r.normal(center[0], spread, n), -180, 180)
    lat = np.clip(r.normal(center[1], spread, n), -90, 90)
    pano = r.random(n) < 0.6

    def assets(i):
        x = ids[i]
        split = "/".join((x[:2], x[2:4], x[4:6], x[6:8], x[9:]))
        if i % 3:
            return [f"{HOST}/api/{x}/{q}.jpg" for q in ("hd", "sd", "thumb")]
        return [
            f"{HOST}/images/{split}.jpg",
            f"{HOST}/small/{split}/sd.jpg",
            f"{HOST}/small/{split}/thumb.jpg",
        ]

    def camera(i):
        if pano[i]:
            return {
                "camera_manufacturer": "A",
                "camera_model": "B",
                "field_of_view": 360,
                "sensor_array_dimensions": [5760, 2880],
            }
        if i % 5 == 0:
            return {
                "camera_manufacturer": None,
                "camera_model": None,
                "field_of_view": None,
                "sensor_array_dimensions": None,
            }
        return {
            "camera_manufacturer": "C",
            "camera_model": None,
            "field_of_view": 92,
            "sensor_array_dimensions": [4000, 3000],
        }

    cam = pa.struct(
        [("camera_manufacturer", pa.string()), ("camera_model", pa.string()), ("field_of_view", pa.int16())]
        + [("sensor_array_dimensions", pa.list_(pa.int32()))]
    )
    return pa.table(
        {
            "id": ids,
            "bbox": [{"xmin": a, "ymin": b} for a, b in zip(lon.tolist(), lat.tolist(), strict=True)],
            "collection": [sequences[k] for k in r.integers(0, 9, n)],
            "datetime": pa.array(1_600_000_000_000_000 + r.integers(0, 10**14, n), pa.timestamp("us")),
            "license": np.where(r.random(n) < 0.5, "etalab-2.0", "CC-BY-SA-4.0"),
            "original_file:size": pa.array(r.integers(10**5, 10**7, n), pa.int32()),
            "quality:horizontal_accuracy": pa.array(np.where(r.random(n) < 0.3, None, 4.0), pa.float32()),
            "view:azimuth": pa.array(
                [None if i % 11 == 0 else int(h) for i, h in enumerate(r.integers(0, 361, n))], pa.int32()
            ),
            "pers:interior_orientation": pa.array([camera(i) for i in range(n)], cam),
            "assets": [[{"href": u} for u in assets(i)] for i in range(n)],
            "providers": [[{"name": "somebody"}] if i % 7 else [] for i in range(n)],
            "instance": [{"name": "test"}] * n,
        }
    )


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("atlas")
    tables = [
        upstream(6000, 1),
        upstream(5000, 2),
        upstream(3000, 3, (179.99, -17), 0.05),
        upstream(500, 4, (0, 89.99), 0.02),
    ]
    pieces = root / "panoramax" / "pieces"
    pieces.mkdir(parents=True)
    leaf, layout.LEAF_ROWS = layout.LEAF_ROWS, 700
    try:
        for i, t in enumerate(tables):
            build.spool(*panoramax.normalize(t), pieces, str(i))
        manifest = build.join(pieces, root / "panoramax", {"source": "panoramax"}, 0, file_rows=4000)
    finally:
        layout.LEAF_ROWS = leaf
    return root, pa.concat_tables(tables).to_pylist(), manifest, pieces


def metres(lat, lon, r):
    """Great-circle distance and bearing from the picture to the point."""
    a, b = math.radians(r["bbox"]["ymin"]), math.radians(lat)
    d = math.radians(lon - r["bbox"]["xmin"])
    h = math.sin((b - a) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(d / 2) ** 2
    bearing = math.atan2(
        math.sin(d) * math.cos(b), math.cos(a) * math.sin(b) - math.sin(a) * math.cos(b) * math.cos(d)
    )
    return 2 * math.asin(math.sqrt(h)) / math.radians(1) * 111_320, math.degrees(bearing) % 360


def names(found):
    return {str(uuid.UUID(bytes=i.tobytes())) for i in found.id}


@pytest.mark.parametrize(
    "place", [(48.86, 2.34), (48.9, 2.45), (-17.0, 179.999), (-17.02, -179.995), (0.0, 0.0)]
)
@pytest.mark.parametrize("radius", [50, 700, 4000])
def test_near_finds_exactly_what_is_there(world, place, radius):
    root, rows, _, _ = world
    found = atlas.open(root).near(*place, radius)
    at = {r["id"]: metres(*place, r)[0] for r in rows}
    # The two formulas differ by far less than half a metre at this distance.
    assert (
        {i for i, d in at.items() if d < radius - 0.5}
        <= names(found)
        <= {i for i, d in at.items() if d < radius + 0.5}
    )
    assert (np.diff(found.distance_m) >= 0).all()


def test_seeing_respects_direction(world):
    root, rows, _, _ = world
    place = (48.86, 2.34)
    want = set()
    for r in rows:
        d, bearing = metres(*place, r)
        c = r["pers:interior_orientation"]
        fov, heading = c["field_of_view"] or 70, r["view:azimuth"]
        off = 999 if heading is None else abs((bearing - heading + 180) % 360 - 180)
        if d <= 1500 and (fov == 360 or off <= fov / 2):
            want.add(r["id"])
    found = atlas.open(root).seeing(*place, 1500)
    assert len(want) > 100
    assert len(names(found) ^ want) <= 2  # exactly on an edge
    assert (np.diff(found.px_per_m) <= 0).all()


def test_a_view_says_what_the_source_said(world):
    root, rows, manifest, _ = world
    by_id = {r["id"]: r for r in rows}
    views = atlas.open(root).near(48.86, 2.34, 20_000).views()
    assert manifest["pictures"] == len(rows) and len(views) > 10_000
    for v in views[::17]:
        r = by_id[v.provenance.source_id]
        assert [a["href"] for a in r["assets"]] == [v.remote_url] + [
            v.extra["renditions"][i]["url"] for i in (1, 0)
        ]
        assert v.camera.heading == (None if r["view:azimuth"] is None else r["view:azimuth"] % 360)
        assert v.camera.hfov == r["pers:interior_orientation"]["field_of_view"]
        assert v.provenance.license.id == r["license"]
        assert v.provenance.license.attribution == (r["providers"][0]["name"] if r["providers"] else None)
        assert v.extra["sequence"] == r["collection"]
        assert abs((v.provenance.captured_at.replace(tzinfo=None) - r["datetime"]).total_seconds()) < 0.0011
        assert v.camera.position_error_m == r["quality:horizontal_accuracy"]


def test_filters(world):
    a = atlas.open(world[0])
    every = a.near(48.86, 2.34, 3000)
    pano, flat = (a.near(48.86, 2.34, 3000, pano=p) for p in (True, False))
    assert len(pano) + len(flat) == len(every) and pano.pano.all() and not flat.pano.any()
    old, new = a.near(48.86, 2.34, 3000, until="2022-01-01"), a.near(48.86, 2.34, 3000, since="2022-01-01")
    assert len(old) + len(new) == len(every) and min(len(old), len(new)) > 0
    assert ((every.score >= 0) & (every.score <= 1)).all()


def test_nothing_found_says_who_was_asked(world):
    root, _, _, _ = world
    f = atlas.open(root).near(0, 0, 100)
    assert len(f) == 0 and f.sources == [{"source": "panoramax", "as_of": None, "complete": True}]
    f = atlas.open(root).near(48.86, 2.34, 300)
    assert [k["producer"] for k in f.kinds()] == [v.extra.get("producer") for v in f.views()]


def test_sources_with_other_kinds_of_names_mix(world, tmp_path):
    shutil.copytree(world[0] / "panoramax", tmp_path / "panoramax", ignore=shutil.ignore_patterns("pieces"))
    pieces = tmp_path / "other" / "pieces"
    pieces.mkdir(parents=True)
    rows, kinds = panoramax.normalize(upstream(200, 9, spread=0.001))
    names = [10**15 + i for i in range(200)]
    rows = rows.drop_columns(["id", "seq"])
    rows = rows.append_column("id", layout.pack(names, "int"))
    rows = rows.append_column("seq", layout.pack([f"drive-{n % 7}" for n in names], "text"))
    kinds = kinds.set_column(
        kinds.column_names.index("full"), "full", pa.array([HOST + "/{id}"] * len(kinds))
    )
    build.spool(rows, kinds, pieces, "0")
    build.join(pieces, tmp_path / "other", {"source": "other", "names": ["int", "text"]}, 0)
    views = atlas.open(tmp_path).near(48.86, 2.34, 2000).views()
    other = [v for v in views if v.provenance.source == "other"]
    assert len(other) == 200 and len(views) > 300
    assert {v.remote_url for v in other} == {f"{HOST}/{n}" for n in names}
    assert {v.extra["sequence"] for v in other} == {f"drive-{i}" for i in range(7)}


def test_building_again_changes_nothing(world):
    root, _, first, pieces = world
    leaf, layout.LEAF_ROWS = layout.LEAF_ROWS, 700
    try:
        second = build.join(pieces, root / "panoramax", {"source": "panoramax"}, 0, file_rows=4000)
    finally:
        layout.LEAF_ROWS = leaf
    assert len(first["files"]) > 2 and first["files"] == second["files"]


def test_same_index_from_a_plain_file_server(world, monkeypatch):
    class Handler(http.server.SimpleHTTPRequestHandler):
        """The standard one plus ranges, which every real file host has."""

        def log_message(self, *_):
            pass

        def do_GET(self):  # noqa: N802
            wanted = self.headers.get("Range")
            if not wanted:
                return super().do_GET()
            a, b = map(int, wanted.removeprefix("bytes=").split("-"))
            with open(self.translate_path(self.path), "rb") as f:
                f.seek(a)
                data = f.read(b - a + 1)
            self.send_response(206)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=str(world[0]))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("AGENTMAP_ALLOW_HOSTS", f"127.0.0.1:{server.server_port}")
    try:
        far = atlas.open(f"http://127.0.0.1:{server.server_port}").near(48.86, 2.34, 800)
    finally:
        server.shutdown()
    here = atlas.open(world[0]).near(48.86, 2.34, 800)
    assert len(here) > 10 and names(far) == names(here)


def test_cuts_are_small_and_complete():
    r = np.random.default_rng(5)
    lon = (r.normal(2, 0.5, 50_000) * 1e7).astype(np.int32)
    lat = (r.normal(48, 0.5, 50_000) * 1e7).astype(np.int32)
    lon[:3000], lat[:3000] = 5, 5  # one place that no cut can divide
    keys = np.sort(layout.key_of(lon, lat))
    sizes = np.diff(layout.cut(keys, 1000))
    assert sizes.sum() == 50_000 and (sizes > 0).all()
    assert (sizes > 1000).sum() == 1


def test_a_file_made_from_a_slice_is_ordered_by_its_own_sequences(tmp_path):
    rows, _ = panoramax.normalize(upstream(1000, 6))
    rows = rows.append_column("copy", pa.array(np.zeros(1000, np.uint8))).combine_chunks()
    part = rows.slice(700, 200)
    entry, _ = layout.write_part(part, tmp_path)
    t = pq.read_table(tmp_path / entry["name"])
    assert sorted(t["id"].to_pylist()) == sorted(part["id"].to_pylist())
    order = list(zip(t["seq"].to_pylist(), t["t"].to_pylist(), strict=True))
    assert order == sorted(order)


@pytest.mark.parametrize(
    ("change", "copy"),
    [
        ({}, 1),
        ({"heading": 900}, 0),
        ({"t": 61_001}, 0),
        ({"seq": 1}, 0),
        ({"size": 300}, 0),
        ({"lon": 6}, 0),
    ],
)
def test_only_another_upload_of_the_same_exposure_is_a_copy(change, copy):
    first = {"lon": 5, "lat": 7, "t": 61_000, "heading": 0, "seq": 1, "size": 200}
    pair = [first, first | {"seq": 2, "size": 205} | change]
    t = {n: np.array([r[n] for r in pair]) for n in first if n != "seq"}
    t = pa.table({"seq": layout.pack([r["seq"] for r in pair], "int")} | t)
    assert layout.mark_copies(t, np.array([20, 10])).tolist() == [0, copy]
    t = t.set_column(t.column_names.index("t"), "t", pa.array([60_000, 60_000]))  # only a date or a minute
    assert layout.mark_copies(t, np.array([20, 10])).tolist() == [0, 0]


def test_a_changed_export_is_refused_not_misread():
    t = upstream(50)
    assets = t["assets"].to_pylist()
    assets[7][0]["href"] = f"{HOST}/unrelated.jpg"
    t = t.set_column(t.column_names.index("assets"), "assets", pa.array(assets))
    with pytest.raises(AgentMapError, match="does not hold the picture's id"):
        panoramax.normalize(t)


def test_an_address_that_no_pattern_gives_is_left_to_a_lookup():
    t = upstream(50)
    assets = t["assets"].to_pylist()
    for a in assets[7]:
        a["href"] = f"{HOST}/{t['id'][7].as_py()}-{'0a' * 15}.webp"
    t = t.set_column(t.column_names.index("assets"), "assets", pa.array(assets))
    rows, kinds = panoramax.normalize(t)
    full = kinds["full"].to_pylist()
    assert [i for i, k in enumerate(rows["kind"].to_pylist()) if full[k] is None] == [7]


def test_places_that_do_not_exist(world):
    with pytest.raises(AgentMapError, match="not a place"):
        atlas.open(world[0]).near(91, 0, 10)
    with pytest.raises(AgentMapError, match="no index"):
        atlas.open(world[0] / "panoramax")
    assert json.loads((world[0] / "panoramax" / "manifest.json").read_text())["format"] == 1


def test_a_broken_connection_is_tried_again(monkeypatch):
    from agentmap.atlas import remote

    class Client:
        broken = 2

        def head(self, url):
            return httpx.Response(
                200, headers={"content-length": "10", "etag": "a"}, request=httpx.Request("HEAD", url)
            )

        def get(self, url, headers):
            if self.broken:
                self.broken -= 1
                raise AgentMapError("reset") from httpcore.ReadError("reset")
            tag = {"etag": self.tag}
            return httpx.Response(206, headers=tag, content=b"345", request=httpx.Request("GET", url))

    monkeypatch.setattr(remote.time, "sleep", lambda s: None)
    client = Client()
    client.tag = "a"
    f = remote.RemoteFile("https://example.org/x", client)
    f.seek(3)
    assert f.read(3) == b"345" and f.tell() == 6
    client.tag = "b"
    with pytest.raises(AgentMapError, match="was replaced"):
        f.read(3)


def test_a_negative_heading_that_lost_its_sign_is_put_right():
    from agentmap.atlas.sources.panoramax import headings

    stated = np.array([42_949_663, 42_949_672, 42_949_457, -90, 361, 450, 360, 0, 359.96, np.nan])
    got = headings(stated)
    assert np.allclose(got[:-1], [3500, 3590, 1440, 2700, 10, 900, 0, 0, 0], atol=0.5) and np.isnan(got[-1])
