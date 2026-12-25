"""Make or update a layer.  python -m agentmap.atlas.build panoramax <atlas> [--workers 4]

Two passes, neither of which ever holds the layer in memory:
1. Each piece of the source becomes a small file sorted by place. Pieces already there are kept, so an interrupted
   run continues.
2. The world is cut into cells of at most FILE_ROWS pictures; each cell collects its rows and is written in order.
Files whose content did not change keep their name. The old manifest stays valid until the new one replaces it.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import shutil
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .layout import COLUMNS, FILE_ROWS, KIND, SCALE, cut, key_of, layers_in, mark_copies, write_part
from .left_out import LEFT_OUT, country_of
from .sources import panoramax

COARSE = 32  # bits of the key used to plan files: cells of 0.0066 degrees, 700 m


def _write_ipc(path: Path, table: pa.Table) -> None:
    tmp = path.with_suffix(".tmp")
    with pa.OSFile(str(tmp), "wb") as f, pa.ipc.new_file(f, table.schema) as w:
        w.write_table(table.combine_chunks())
    tmp.replace(path)


def _open_ipc(path: Path) -> pa.Table:
    return pa.ipc.open_file(pa.memory_map(str(path))).read_all()


def drop(rows: pa.Table) -> tuple[pa.Table, dict[str, int]]:
    """The rows outside the countries of `left_out`, and how many were inside, by country."""
    country = country_of(rows["lon"].to_numpy() / SCALE, rows["lat"].to_numpy() / SCALE)
    names = list(LEFT_OUT)
    gone = {names[i]: int(n) for i, n in enumerate(np.bincount(country + 1, minlength=1)[1:]) if n}
    return (rows.filter(pa.array(country < 0)) if gone else rows), gone


def spool(rows: pa.Table, kinds: pa.Table, folder: Path, name: str) -> None:
    """One piece, sorted by place. The kinds are written last: they say that the piece is complete.
    What lies in a country of `left_out` is not written; only its number is."""
    rows, gone = drop(rows)
    (folder / f"{name}.left_out").write_text(json.dumps(gone))
    key = key_of(rows["lon"].to_numpy(), rows["lat"].to_numpy())
    order = np.argsort(key, kind="stable")
    rows = rows.append_column("key", pa.array(key)).take(pa.array(order))
    _write_ipc(folder / f"{name}.rows", rows)
    _write_ipc(folder / f"{name}.kinds", kinds)


_export: panoramax.Export | None = None


def _start(footer: str) -> None:
    global _export
    _export = panoramax.Export(footer=pq.read_metadata(footer))


def _fetch(job: tuple[int, str]) -> tuple[int, int]:
    group, folder = job
    before = _export.file.received
    spool(*_export.read(group), Path(folder), f"{group:06d}")
    return group, _export.file.received - before


def fetch_panoramax(folder: Path, workers: int, groups: list[int] | None = None) -> dict:
    """Pass 1 for the Panoramax export; all of it, or some of its row groups."""
    export = panoramax.Export()
    version = export.version
    stamp = folder / "version.json"
    if stamp.exists() and json.loads(stamp.read_text()) != version:
        shutil.rmtree(folder)  # pieces of an older export
    folder.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps(version))
    export.footer.write_metadata_file(str(folder / "footer.parquet"))
    wanted = range(export.footer.num_row_groups) if groups is None else groups
    todo = [(g, str(folder)) for g in wanted if not (folder / f"{g:06d}.kinds").exists()]
    began, received = time.time(), 0
    with mp.get_context("spawn").Pool(workers, _start, (str(folder / "footer.parquet"),)) as pool:
        for i, (_, n) in enumerate(pool.imap_unordered(_fetch, todo), 1):
            received += n
            if i % 50 == 0 or i == len(todo):
                print(
                    f"{i}/{len(todo)} pieces, {received / 1e9:.2f} GB, {time.time() - began:.0f} s",
                    flush=True,
                )
    return version


def _plan(paths: list[Path], file_rows: int) -> np.ndarray:
    """Key bounds of the files to write."""
    cells, counts = [], []
    for p in paths:
        c, n = np.unique(_open_ipc(p)["key"].to_numpy() >> np.uint64(64 - COARSE), return_counts=True)
        cells.append(c)
        counts.append(n)
    cell, inverse = np.unique(np.concatenate(cells), return_inverse=True)
    count = np.bincount(inverse, np.concatenate(counts)).astype(np.int64)
    keys = cell << np.uint64(64 - COARSE)
    cuts = cut(keys, file_rows, count, depth=COARSE // 2)
    return keys[np.array(cuts[:-1])]


def _join(job: tuple) -> tuple[dict, dict]:
    paths, maps, low, high, pixels, folder = job
    parts = []
    for path, numbers in zip(paths, maps, strict=True):
        t = _open_ipc(path)
        key = t["key"].to_numpy()
        a = np.searchsorted(key, np.uint64(low))
        b = len(key) if high is None else np.searchsorted(key, np.uint64(high))
        if a < b:
            t = t.slice(a, b - a)
            kind = numbers[t["kind"].to_numpy()].astype(np.int32)
            parts.append(t.drop_columns(["key", "kind"]).append_column("kind", pa.array(kind)))
    t = pa.concat_tables(parts).combine_chunks()
    copy = mark_copies(t, pixels[t["kind"].to_numpy()])
    entry, leaves = write_part(t.append_column("copy", pa.array(copy)), Path(folder))
    return entry | {"copies": int(copy.sum())}, leaves


def join(spooled: Path, layer: Path, about: dict, workers: int, file_rows: int = FILE_ROWS) -> dict:
    """Pass 2: from sorted pieces to a finished layer."""
    gone = Counter()
    for p in spooled.glob("*.left_out"):
        gone.update(json.loads(p.read_text()))
    paths = [p for p in sorted(spooled.glob("*.rows")) if len(_open_ipc(p))]
    tables = [_open_ipc(p.with_suffix(".kinds")) for p in paths]
    every = pa.concat_tables(tables).combine_chunks()
    kinds = every.group_by(KIND.names).aggregate([]).sort_by([(n, "ascending") for n in KIND.names])
    # Number every local kind by looking its row up in the sorted, distinct list.
    code, shared = np.zeros(len(every), np.int64), np.zeros(len(kinds), np.int64)
    for name in KIND.names:
        d = pa.chunked_array(every[name].chunks + kinds[name].chunks).combine_chunks()
        ids = pc.dictionary_encode(d, null_encoding="encode")
        i = ids.indices.to_numpy(zero_copy_only=False)
        both = np.concatenate([code, shared]) * len(ids.dictionary) + i
        both = np.unique(both, return_inverse=True)[1]
        code, shared = both[: len(every)], both[len(every) :]
    back = np.empty(len(kinds), np.int32)
    back[shared] = np.arange(len(kinds))
    number = back[code]
    maps = np.split(number, np.cumsum([len(t) for t in tables])[:-1])
    width, height = (kinds[n].combine_chunks().fill_null(0).to_numpy() for n in ("width", "height"))
    pixels = width.astype(np.int64) * height

    lows = _plan(paths, file_rows)
    # Which pieces have anything in which file.
    spans = [(k[0].as_py(), k[-1].as_py()) for k in (_open_ipc(p)["key"] for p in paths)]
    jobs = []
    for i, low in enumerate(lows.tolist()):
        high = lows[i + 1].item() if i + 1 < len(lows) else None
        use = [j for j, (a, b) in enumerate(spans) if b >= low and (high is None or a < high)]
        jobs.append(([paths[j] for j in use], [maps[j] for j in use], low, high, pixels, str(layer / "data")))
    if workers:
        with mp.get_context("spawn").Pool(workers) as pool:
            done = pool.map(_join, jobs, chunksize=1)
    else:
        done = [_join(j) for j in jobs]

    about = about | {"left_out": {c: gone[c] for c in LEFT_OUT}}
    return _finish(layer, about, kinds, done)


def _finish(layer: Path, about: dict, kinds: pa.Table, done: list[tuple[dict, dict]]) -> dict:
    """Leaves, kinds and manifest of the files in `done`; files that are no longer named are deleted."""
    files = [d[0] for d in done]
    leaves = {n: np.concatenate([d[1][n] for d in done]) for n in done[0][1]}
    each = [len(d[1]["rows"]) for d in done]
    leaves["file"] = np.repeat(np.arange(len(done), dtype=np.int32), each)
    leaves["group"] = np.concatenate([np.arange(n, dtype=np.int32) for n in each])
    pq.write_table(pa.table(leaves), layer / "leaves.tmp", compression="zstd")
    pq.write_table(kinds, layer / "kinds.tmp", compression="zstd")
    manifest = about | {
        "format": 1,
        "made": datetime.now(UTC).isoformat(timespec="seconds"),
        "pictures": sum(f["rows"] for f in files),
        "copies": sum(f["copies"] for f in files),
        "bytes": sum(f["bytes"] for f in files),
        "columns": COLUMNS,
        "files": files,
    }
    (layer / "leaves.tmp").replace(layer / "leaves.parquet")
    (layer / "kinds.tmp").replace(layer / "kinds.parquet")
    (layer / "manifest.tmp").write_text(json.dumps(manifest, indent=1))
    (layer / "manifest.tmp").replace(layer / "manifest.json")
    # A web address cannot be listed, so the layers are named in a file.
    names = [p.name for p in layers_in(layer.parent)]
    (layer.parent / "layers.json").write_text(json.dumps(names))
    keep = {f["name"] for f in files}
    for old in (layer / "data").iterdir():
        if old.name not in keep and re.fullmatch(r"([0-9a-f]{20}\.parquet|\.\d+\.tmp)", old.name):
            old.unlink()
    return manifest


def apply_left_out(layer: Path) -> dict[str, int] | None:
    """Take what lies in newly listed countries out of a finished layer. Rows gone by country, None if up to date."""
    manifest = json.loads((layer / "manifest.json").read_text())
    before = manifest.get("left_out", {})
    if all(c in before for c in LEFT_OUT):
        return None
    leaves = pq.read_table(layer / "leaves.parquet")
    leaves = {n: leaves[n].to_numpy() for n in leaves.column_names}
    kinds = pq.read_table(layer / "kinds.parquet").combine_chunks()
    total, done = Counter(before), []
    for i, entry in enumerate(manifest["files"]):
        t = pq.read_table(layer / "data" / entry["name"])
        rest, gone = drop(t)
        total.update(gone)
        mine = leaves["file"] == i
        bounds = {n: v[mine] for n, v in leaves.items() if n not in ("file", "group")}
        if gone and len(rest):
            made, bounds = write_part(rest, layer / "data")
            entry = made | {"copies": int(rest["copy"].to_numpy().sum())}
        if len(rest):
            done.append((entry, bounds))
    about = {k: v for k, v in manifest.items() if k not in ("files", "columns")}
    about["left_out"] = {c: total[c] for c in LEFT_OUT}
    _finish(layer, about, kinds, done)
    return about["left_out"]


def build_panoramax(atlas: Path, workers: int = 4, groups: list[int] | None = None, name="panoramax") -> dict:
    layer = Path(atlas) / name
    began = time.time()
    version = fetch_panoramax(layer / "pieces", workers, groups)
    fetched = time.time()
    about = {"source": "panoramax", "upstream": version, "part": groups is not None}
    manifest = join(layer / "pieces", layer, about, workers)
    print(f"fetched in {fetched - began:.0f} s, written in {time.time() - fetched:.0f} s")
    shutil.rmtree(layer / "pieces")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", choices=["panoramax"])
    p.add_argument("atlas", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--groups", help="only these row groups of the export, as 300-303, for a trial")
    p.add_argument("--fetch-only", action="store_true")
    a = p.parse_args()
    groups = None
    if a.groups:
        first, _, last = a.groups.partition("-")
        groups = list(range(int(first), int(last or first) + 1))
    if a.fetch_only:
        fetch_panoramax(a.atlas / "panoramax" / "pieces", a.workers, groups)
        return
    m = build_panoramax(a.atlas, a.workers, groups)
    print(
        f"{m['pictures']:,} pictures, {m['bytes'] / 1e9:.3f} GB, {len(m['files'])} files, {m['copies']:,} copies"
    )


if __name__ == "__main__":
    main()
