"""Nearly every tool and mode once, on real places, through the command line: `uv run python live.py`.

For what tests with drawn data cannot see. Not part of `./check`: it asks public servers, so run it a few times a day
at most. Left out are compare_model and footage_views, which need a model or a video of one's own. Results stay in a
new folder. The last line counts what failed; the exit code is 1 if anything did.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image

LILLE, PARIS = "Rue Esquermoise, Lille", "46 rue Jean-Pierre Timbaud, Paris"
CALLS: list[tuple[str, dict]] = [
    ("map_around", {"place": LILLE}),
    ("street_coverage", {"place": LILLE}),
    ("look", {"place": PARIS}),
    ("look", {"place": LILLE, "heading": 45, "move_m": 40}),
    ("collect", {"place": LILLE, "what": "sides"}),
    ("collect", {"place": LILLE, "what": "ahead"}),
    ("collect", {"place": LILLE, "what": "fronts"}),
    ("collect", {"place": LILLE, "what": "streets", "reach_m": 80}),
    ("collect", {"place": PARIS, "what": "facade"}),
    ("collect", {"place": "Basilique Saint-Sernin, Toulouse", "what": "building"}),
    ("collect", {"place": LILLE, "what": "nearby", "limit": 20}),
    ("place_pictures", {"place": "Holstentor, Lübeck"}),
    ("look_from_above", {"place": LILLE}),
    ("look_from_above", {"place": LILLE, "pitch": -40}),
    ("city_block", {"place": "Rotterdam Centraal"}),
    ("survey_place", {"place": LILLE, "size_m": 150}),
    ("survey_place", {"place": LILLE, "size_m": 150, "photos": True}),
    ("workspace", {}),
]


def main() -> int:
    exe = Path(sys.executable).parent / "agentmap"
    env = os.environ | {"AGENTMAP_HOME": tempfile.mkdtemp(prefix="agentmap-live-")}
    print("results in", env["AGENTMAP_HOME"])
    failed, scene, view = 0, None, {}

    def call(tool: str, args: dict) -> dict | None:
        nonlocal failed
        t = time.monotonic()
        run = subprocess.run([exe, tool, "--json", json.dumps(args)], capture_output=True, text=True, env=env)
        try:
            answer = json.loads(run.stdout) if run.returncode == 0 else None
        except ValueError:
            answer = None
        failed += answer is None
        last = (run.stderr.strip().splitlines() or [""])[-1]
        gaps = [g["what"][:60] for g in (answer or {}).get("gaps") or [] if isinstance(g, dict)]
        note = f"gaps: {gaps}" if answer is not None else last[:200]
        print(
            f"{'ok  ' if answer is not None else 'FAIL'} {time.monotonic() - t:5.0f} s  {tool} {args}  {note}",
            flush=True,
        )
        return answer

    for tool, args in CALLS:
        answer = call(tool, args) or {}
        scene = answer.get("scene_id") or scene
        if tool == "look" and not view:  # the first: a panorama, whose field of view is known
            view = answer
    if scene:
        call("measure_place", {"scene_id": scene, "at": [0, 0], "to": [20, 10]})
    if view:
        with Image.open(view["preview"]) as im:
            middle, low = im.width // 2, im.height - 5
        call("show", {"views": [view["id"]]})
        call("height_from_view", {"view": view["id"], "top": [middle, 5], "foot": [middle, low]})
    print(f"{failed} failed")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
