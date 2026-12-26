"""Three squares of 700 m for judging 8cb0a8c against ff32b21: `python3 squares.py 6761693`. Written before the round existed.

Points by SHA-256(random + k), even over a disc of 5 km around 45.7578, 4.8320. Skipped: a centre within 900 m of a square an owner was told about or
within 700 m of an earlier one, and fewer than 300 buildings.
Better if, over all three together, among buildings with one level in the flight (90 % less median < 3 m), those improved by more than 0.5 m are at least
10 more than those worsened AND the worsened are no more than a quarter of the improved AND small tall ones that are too low are no more than before.
Worse if more worsened than improved. Else no difference.
"""

import hashlib
import math
import re
import sys
import urllib.parse
import urllib.request


def get(url) -> str:
    ask = urllib.request.Request(url, headers={"User-Agent": "street-survey-client/1.0"})
    return urllib.request.urlopen(ask, timeout=90).read().decode()


def metres(a, b) -> float:
    return math.hypot((a[0] - b[0]) * 111200, (a[1] - b[1]) * 77700)


def buildings(p) -> int:
    """In the square, by the French national map. (At first by OpenStreetMap in a circle of 350 m, until its server stopped answering.)"""
    box = f"{p[0] - 350 / 111200},{p[1] - 350 / 77700},{p[0] + 350 / 111200},{p[1] + 350 / 77700},urn:ogc:def:crs:EPSG::4326"
    ask = dict(SERVICE="WFS", VERSION="2.0.0", REQUEST="GetFeature", TYPENAMES="BDTOPO_V3:batiment", RESULTTYPE="hits", SRSNAME="EPSG:4326", BBOX=box)
    return int(re.search(r'numberMatched="(\d+)"', get("https://data.geopf.fr/wfs/ows?" + urllib.parse.urlencode(ask)))[1])


drawn = re.search(r'"randomness":"(\w+)"', get(f"https://api.drand.sh/public/{int(sys.argv[1])}"))[1]
told, out = [(45.759516, 4.833092), (45.7745, 4.832)], []
for k in range(60):
    h = hashlib.sha256(f"{drawn}{k}".encode()).digest()
    turn, far = 2 * math.pi * int.from_bytes(h[:8]) / 2**64, 5000 * math.sqrt(int.from_bytes(h[8:16]) / 2**64)
    p = round(45.7578 + far * math.sin(turn) / 111200, 6), round(4.832 + far * math.cos(turn) / 77700, 6)
    if len(out) < 3 and not any(metres(p, t) < 900 for t in told) and not any(metres(p, t) < 700 for t in out):
        n = buildings(p)
        print(k, p, n)
        if n >= 300:
            out.append(p)
print(out)
