"""No call may take more than 1.5 GB, whatever the size of the pictures, and four at once no more than 3 GB.

Each case runs in a process of its own with made-up survey panoramas of 75 megapixels and no network. An area that
opens large pictures adds a case. If one has to be over the limit for a while: pytest.param(..., marks=xfail(reason
with a date, strict=True)).
"""

import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="peak memory is read the way Linux gives it")

START = """
import sys, threading
from pathlib import Path
from agentmap.core import Camera, LatLon, License, Provenance, View, Workspace, picture
picture.keep_no_spare_memory()
folder = Path(sys.argv[1])
files = sorted(folder.glob("*.jpg"))

class Net:
    def file(self, url, **_):
        return folder / url.rsplit("/", 1)[1]

def panorama(i):
    return View(
        id=f"made-up:{i}", width=12288, height=6144,
        camera=Camera(position=LatLon(lat=48.8, lon=2.3), heading=0, projection="equirectangular"),
        provenance=Provenance(source="made-up", source_id=str(i), license=License(id="CC0-1.0")),
        extra={"renditions": [{"url": f"http://x/{files[i].name}", "width": 12288}]},
    )
"""
WALK = """
from agentmap.street import shots
def walk(name, hfov=90):
    views = [panorama(i) for i in range(len(files))]
    asked = [shots.Shot(v, "a", heading=h, hfov=hfov) for v in views for h in (10, 100)]
    made, problems = shots.take(Net(), Workspace(folder / name), asked, "walk")
    assert len(made) == len(asked), problems
"""
BLUR = """
import numpy as np
from agentmap.finds import blur, look
class Session:  # as much memory as the detectors take, and what they answer when they see nothing
    def __init__(self, name): self.name = name
    def get_outputs(self): return []
    def run(self, names, given):
        work = np.ones(150 * 2**20, np.uint8)
        return [np.full((1, 300, 1), -9, np.float32), np.zeros((1, 300, 4), np.float32)]
blur._load = Session
blur._faces_in = lambda part: blur._load("faces").run(None, None) and []
threads = [threading.Thread(target=blur.blur_file, args=(f, folder / f"{f.stem}_covered{WIDTH}.jpg"),
                            kwargs={"panorama": False, "width": WIDTH}) for f in files[:4]]
[t.start() for t in threads]
[t.join() for t in threads]
assert len(list(folder.glob(f"*_covered{WIDTH}.jpg"))) == 4
"""
CASES = {
    "covering large scans, four at once": (1.5, "WIDTH = 4096" + BLUR),
    "views along a street": (1.5, WALK + "walk('one')"),
    "close-ups, which need every pixel": (1.5, WALK + "walk('near', 30)"),
    "four walks at once": (
        3.0,
        WALK
        + """
threads = [threading.Thread(target=walk, args=(f'w{i}', 90 - 20 * i)) for i in range(4)]
[t.start() for t in threads]
[t.join() for t in threads]
""",
    ),
}


@pytest.fixture(scope="module")
def panoramas(tmp_path_factory):
    folder = tmp_path_factory.mktemp("panoramas")
    small = np.random.default_rng(0).integers(0, 255, (384, 768, 3), np.uint8)
    Image.fromarray(small).resize((12288, 6144)).save(folder / "0.jpg", quality=80)
    for i in range(1, 6):
        os.link(folder / "0.jpg", folder / f"{i}.jpg")
    return folder


@pytest.mark.parametrize("name", CASES)
def test_peak(name, panoramas):
    pytest.importorskip("cv2")
    limit, code = CASES[name]
    # Not ru_maxrss: a new process inherits that from the one that started it, here all of pytest.
    end = "\nprint(Path('/proc/self/status').read_text().split('VmHWM:')[1].split()[0])"
    done = subprocess.run(
        [sys.executable, "-c", START + code + end, panoramas], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr[-2000:]
    peak = int(done.stdout.split()[-1]) / 2**20
    print(f"{name}: {peak:.2f} GB")
    assert peak < limit, f"{name} took {peak:.2f} GB, over the limit of {limit} GB for all tools"
