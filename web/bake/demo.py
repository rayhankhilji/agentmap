"""Survey the two demo places with Agent Map itself and keep what a browser needs.

    python demo.py <folder that holds paris/ and sharjah/>

Run with the repository's own environment. Terrain is thinned to a 4 m or 5 m grid; everything else is as delivered.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

from agentmap.core import LatLon, Workspace
from agentmap.ground import survey

PLACES = {
    "paris": ("Paris, by the Louvre", LatLon(lat=48.860, lon=2.341), 320),
    "sharjah": ("Sharjah, by the Heart of Sharjah", LatLon(lat=25.3575, lon=55.3880), 500),
}

for name, (title, centre, size) in PLACES.items():
    root = Path(sys.argv[1]) / name
    shutil.rmtree(root / "files/ground", ignore_errors=True)
    scene = survey(centre, size_m=size, workspace=Workspace(root))
    folder = root / "files/ground" / scene.id
    record = json.loads((folder / "scene.json").read_text())
    t = record["terrain"]
    grid = np.load(root / t["path"])
    k = max(1, round(4 / t["step"]))
    grid = grid[::k, ::k].astype("<f4")
    np.save(root / t["path"], grid)
    t["step"], t["shape"] = t["step"] * k, list(grid.shape)
    record["surface"] = None
    (folder / "scene.json").write_text(json.dumps(record, separators=(",", ":"), ensure_ascii=False))
    for extra in ("surface.npy", "plan.png", "oblique.png"):
        (folder / extra).unlink(missing_ok=True)
    records = {p.stem: p.read_bytes().count(b"\n") for p in sorted((root / "records").glob("*.jsonl"))}
    files = [
        dict(path=str(p.relative_to(root)), size=p.stat().st_size) for p in sorted((root / "files").rglob("*")) if p.is_file()
    ]
    (root / "index.json").write_text(json.dumps(dict(name=title, records=records, files=files), indent=1))
    print(name, len(record["buildings"]), "buildings", sum(f["size"] for f in files) // 1000, "kB")
