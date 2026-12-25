"""How fast the index answers.  python -m agentmap.atlas.bench <atlas folder> [--n 300]

Places are drawn from the pictures themselves, so that crowded cities come up as often as they hold pictures: the hard
case. `first` is a place whose rows are not in memory (the operating system may have the file cached), `again` the same
place once more.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .index import Atlas, Layer
from .layout import SCALE


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("atlas", type=Path)
    p.add_argument("--layer", default="panoramax")
    p.add_argument("--n", type=int, default=300)
    a = p.parse_args()
    began = time.perf_counter()
    layer = Layer(a.atlas / a.layer)
    atlas = Atlas([layer])
    print(f"open: {(time.perf_counter() - began) * 1000:.0f} ms, {layer.manifest['pictures']:,} pictures")
    print(
        f"{layer.manifest['bytes'] / layer.manifest['pictures']:.2f} bytes a picture, {len(layer.leaves['rows'])} leaves"
    )
    r = np.random.default_rng(7)
    leaf = r.choice(len(layer.leaves["rows"]), a.n, p=layer.leaves["rows"] / layer.leaves["rows"].sum())
    places = []
    for i in leaf.tolist():
        name = layer.manifest["files"][layer.leaves["file"][i]]["name"]
        t = pq.ParquetFile(a.atlas / a.layer / "data" / name).read_row_group(
            int(layer.leaves["group"][i]), columns=["lat", "lon"]
        )
        j = int(r.integers(len(t)))
        places.append((t["lat"][j].as_py() / SCALE, t["lon"][j].as_py() / SCALE))
    for what, ask in (
        ("near 100 m", lambda la, lo: atlas.near(la, lo, 100)),
        ("near 300 m", lambda la, lo: atlas.near(la, lo, 300)),
        ("near 2000 m", lambda la, lo: atlas.near(la, lo, 2000)),
        ("seeing 80 m", lambda la, lo: atlas.seeing(la, lo, 80)),
    ):
        first, again, found = [], [], []
        for la, lo in places:
            layer._decoded.clear()
            for times in (first, again):
                began = time.perf_counter()
                n = len(ask(la, lo))
                times.append((time.perf_counter() - began) * 1000)
            found.append(n)
        f, g = (np.percentile(t, [50, 95, 99]) for t in (first, again))
        print(
            f"{what:12} pictures (median, most) {np.median(found):6.0f} {max(found):7d}   first ms p50 {f[0]:6.1f} "
            f"p95 {f[1]:6.1f} p99 {f[2]:6.1f}   again ms p50 {g[0]:5.2f} p95 {g[1]:5.2f}"
        )


if __name__ == "__main__":
    main()
