"""Real calls that were once over 1.5 GB, each in a process of its own: pytest -m live -s tests/core/test_memory_live.py

The downloads are kept in the usual cache; the first run, which fetches them, may take more memory than later ones.
"""

import subprocess
import sys

import pytest

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(sys.platform != "linux", reason="peak memory is read the way Linux gives it"),
]
CALLS = {
    "a front seen from many close panoramas": (
        "collect",
        dict(place="46 rue Jean-Pierre Timbaud, Paris", what="facade"),
    ),
    "a photographed street": (
        "survey_place",
        dict(place="Rue Mercière, Lyon", photos=True),
    ),
}
CODE = """
import sys, time
from pathlib import Path
import agentmap
from agentmap.core import picture
picture.keep_no_spare_memory()
name, given = eval(sys.argv[1])
began = time.time()
getattr(agentmap, name)(**given)
print(round(time.time() - began), Path('/proc/self/status').read_text().split('VmHWM:')[1].split()[0])
"""


@pytest.mark.parametrize("name", CALLS)
def test_peak(name, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTMAP_HOME", str(tmp_path))
    done = subprocess.run([sys.executable, "-c", CODE, repr(CALLS[name])], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    seconds, peak = (int(x) for x in done.stdout.split()[-2:])
    print(f"{name}: {peak / 2**20:.2f} GB, {seconds} s")
    assert peak / 2**20 < 1.5
