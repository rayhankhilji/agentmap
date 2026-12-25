"""Open street pictures that look at a point, cut to a normal perspective.

    python proof/truth/look.py <lat> <lon> <up m> <hfov> <count> <folder> <prefix> [nearest m, default 7]

Takes 360 degree pictures from Panoramax, nearest first, one per capture sequence,
and writes source notes. Used to check facts and as judging photos.
"""

import io
import json
import math
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

lat, lon, up, fov = map(float, sys.argv[1:5])
count, folder, prefix = int(sys.argv[5]), sys.argv[6], sys.argv[7]
nearest = float(sys.argv[8]) if len(sys.argv) > 8 else 7


def get(url):
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "agentmap-proof/0.1"}), timeout=60).read()


dy, dx = 40 / 111200, 40 / (111320 * math.cos(math.radians(lat)))
found = json.loads(get(f"https://api.panoramax.xyz/api/search?limit=1000&bbox={lon-dx},{lat-dy},{lon+dx},{lat+dy}"))
rows = []
for f in found["features"]:
    p, (x, y) = f["properties"], f["geometry"]["coordinates"][:2]
    e, n = (lon - x) * 111320 * math.cos(math.radians(lat)), (lat - y) * 111200
    if p.get("pers:interior_orientation", {}).get("field_of_view") == 360 and math.hypot(e, n) > nearest:
        rows.append((math.hypot(e, n), math.degrees(math.atan2(e, n)) % 360, f))
rows.sort(key=lambda r: r[0])
picked, seen = [], set()
for r in rows:
    if r[2]["collection"] not in seen:
        seen.add(r[2]["collection"])
        picked.append(r)


def cut(job):
    i, (dist, head, f) = job
    p = f["properties"]
    im = np.asarray(Image.open(io.BytesIO(get(f["assets"]["hd"]["href"]))).convert("RGB"))
    h, w = im.shape[:2]
    pw, ph = 1200, 1000
    fl = pw / 2 / math.tan(math.radians(fov / 2))
    u, v = np.meshgrid(np.arange(pw) - pw / 2, ph / 2 - np.arange(ph))
    tilt = math.atan2(up - 2.3, dist)
    yy, zz = fl * math.cos(tilt) - v * math.sin(tilt), fl * math.sin(tilt) + v * math.cos(tilt)
    # The middle of a 360 degree picture looks along view:azimuth.
    lon_ = np.arctan2(u, yy) + math.radians(head - p.get("view:azimuth", 0))
    lat_ = np.arctan2(zz, np.hypot(u, yy))
    px, py = ((lon_ / (2 * math.pi) + 0.5) % 1) * (w - 1), (0.5 - lat_ / math.pi) * (h - 1)
    out = np.stack([map_coordinates(im[..., k], [py, px], order=1, mode="wrap") for k in range(3)], -1)
    name = f"{prefix}{i}.jpg"
    Image.fromarray(out).save(f"{folder}/{name}", quality=88)
    return {"file": name, "id": f["id"], "date": p["datetime"][:10], "license": p.get("license"),
            "by": f.get("providers", [{}])[0].get("name"), "distance": round(dist, 1), "heading": round(head)}


with ThreadPoolExecutor(3) as ex:
    notes = list(ex.map(cut, enumerate(picked[:count])))
json.dump(notes, open(f"{folder}/{prefix}notes.json", "w"), indent=1)
for n in notes:
    print(n)
