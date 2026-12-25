"""Prove catalogue entries: valid, covering their own test places, and answering with a picture.

    python -m agentmap.overhead.check catalog/usa.json [--only id,id] [--out sheet.jpg]

Writes a contact sheet of 150 m wide crops. Whether they show real detail is for eyes to decide.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw
from pydantic import TypeAdapter, ValidationError

from agentmap.core import AgentMapError, LatLon, http

from . import dates
from .api import editions
from .model import Source
from .readers import Window, read
from .sources import covers


def one(job: tuple[Source, tuple[float, float]]) -> tuple[Source, LatLon, Image.Image | None, str]:
    s, (lat, lon) = job
    at, started = LatLon(lat=lat, lon=lon), time.time()
    width = max(150.0, s.gsd_m * 400)
    try:
        if not covers(s.area, at):
            raise AgentMapError("the test place is outside `area`")
        rgb, valid = read(s, Window(at, width, width, max(s.gsd_m, width / 800)))
    except AgentMapError as e:
        return s, at, None, f"FAIL {e}"
    day, gsd = dates.lookup(s, at)
    found = f"{day or 'no date'}{f' {gsd:g} m' if gsd else ''}" if s.dates else ""
    return s, at, Image.fromarray(rgb), f"{valid.mean():.0%} {time.time() - started:.1f}s {found}"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--only", help="ids, comma-separated")
    p.add_argument("--editions", action="store_true", help="also every other year, at the first test place")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    try:
        found = TypeAdapter(list[Source]).validate_json(a.file.read_bytes())
    except ValidationError as e:
        print(e)
        return 1
    twice = {s.id for s in found if sum(o.id == s.id for o in found) > 1}
    if twice:
        print("ids used twice:", ", ".join(sorted(twice)))
        return 1
    if a.only:
        found = [s for s in found if s.id in a.only.split(",")]
    jobs = [(s, t) for s in found for t in s.tests]
    if a.editions:
        jobs += [(e, s.tests[0]) for s in found for e in editions(s)[1:]]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(one, jobs))
    side, across = 400, 5
    sheet = Image.new("RGB", (across * side, -(-len(results) // across) * (side + 22)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (s, at, image, note) in enumerate(results):
        print(f"{s.id:45} {at.lat:9.4f},{at.lon:9.4f} {s.gsd_m:5g} m  {note}")
        x, y = i % across * side, i // across * (side + 22)
        if image:
            sheet.paste(image.resize((side - 4, side - 4), Image.LANCZOS), (x, y))
        draw.text((x + 4, y + side), f"{s.id} {s.gsd_m:g}m {s.captured or ''}"[:62], fill="black")
    out = a.out or http.cache_dir() / f"check_{a.file.stem}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    bad = sum(image is None for _, _, image, _ in results)
    print(f"{len(found)} sources, {len(results)} pictures, {bad} failed. Look at {out}")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
