"""One call from above at fifty places, easy ones and hard ones, on every continent.

    python -m agentmap.overhead.trial --out DIR [--only text] [--width 200]

Writes `trial.json` and contact sheets: whether a picture shows its place is for eyes to decide.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

from agentmap.core import AgentMapError, LatLon

from .api import picture
from .readers import Window

# name, latitude, longitude; the comment says why the place is on the list
PLACES = [
    # Europe
    ("Paris, Marais", 48.8590, 2.3622),
    ("London, Soho", 51.5136, -0.1340),
    ("Berlin, Kreuzberg", 52.4990, 13.4180),
    ("Madrid, Sol", 40.4169, -3.7035),
    ("Rome, Pantheon", 41.8986, 12.4769),
    ("Athens, Plaka", 37.9715, 23.7300),
    ("Kharkiv, war zone", 49.9935, 36.2304),
    ("Longyearbyen, 78 north", 78.2232, 15.6267),
    ("Vatican, tiny state", 41.9022, 12.4539),
    ("Nuuk, Greenland", 64.1814, -51.6941),
    # North America
    ("New York, SoHo", 40.7233, -74.0030),
    ("Houston suburb", 29.7050, -95.7500),
    ("Toronto, Kensington", 43.6547, -79.4005),
    ("Mexico City, Centro", 19.4326, -99.1332),
    ("Port-au-Prince", 18.5430, -72.3390),
    ("Havana Vieja", 23.1380, -82.3520),
    ("Utqiagvik, 71 north", 71.2906, -156.7886),
    ("Guatemala City", 14.6349, -90.5069),
    # South America
    ("Rio, Rocinha", -22.9880, -43.2480),
    ("Sao Paulo, Se", -23.5505, -46.6333),
    ("Buenos Aires, San Telmo", -34.6210, -58.3730),
    ("Bogota, Candelaria", 4.5964, -74.0730),
    ("La Paz, 3600 m high", -16.4960, -68.1335),
    ("Amazon village, clouds", -3.3590, -64.7110),
    ("Santiago, Lastarria", -33.4380, -70.6400),
    # Africa
    ("Lagos, Makoko", 6.4960, 3.3940),
    ("Cairo, Khan el-Khalili", 30.0477, 31.2623),
    ("Nairobi, Kibera", -1.3133, 36.7876),
    ("Kinshasa, Gombe", -4.3050, 15.3030),
    ("Johannesburg, Soweto", -26.2485, 27.8540),
    ("Addis Ababa, Piazza", 9.0350, 38.7520),
    ("Dakar, Medina", 14.6800, -17.4500),
    ("Agadez, Sahara", 16.9730, 7.9900),
    ("Zanzibar, Stone Town", -6.1620, 39.1890),
    # Asia
    ("Sharjah, Al Majaz", 25.3260, 55.3860),
    ("Tokyo, Shibuya", 35.6595, 139.7005),
    ("Delhi, Chandni Chowk", 28.6562, 77.2300),
    ("Mumbai, Dharavi", 19.0400, 72.8540),
    ("Dhaka, old town", 23.7100, 90.4070),
    ("Shanghai, Bund", 31.2400, 121.4900),
    ("Seoul, Jongno", 37.5700, 126.9920),
    ("Jakarta, Kota", -6.1350, 106.8130),
    ("Karachi, Saddar", 24.8600, 67.0200),
    ("Tehran, Bazaar", 35.6730, 51.4200),
    ("Lhasa, Tibet", 29.6530, 91.1320),
    ("Yakutsk, polar night", 62.0280, 129.7330),
    # Oceania, the open sea and the ends of the Earth
    ("Sydney, Surry Hills", -33.8840, 151.2110),
    ("Funafuti, atoll", -8.5210, 179.1980),
    ("Mid Pacific, open sea", -20.0000, -130.0000),
    ("South Pole", -90.0000, 0.0000),
]


def one(job: tuple[tuple[str, float, float], float]) -> tuple[dict, Image.Image | None]:
    (name, lat, lon), width = job
    at, started = LatLon(lat=lat, lon=lon), time.time()
    row: dict = {"place": name, "lat": lat, "lon": lon}
    try:
        got = picture(Window(at, width, width, width / 640))
    except AgentMapError as e:
        return row | {"problem": str(e), "seconds": round(time.time() - started, 1)}, None
    row["seconds"] = round(time.time() - started, 1)
    row["problems"] = got.problems
    if not got.sources:
        return row, None
    s = got.sources[0]
    row |= {
        "source": s.id,
        "gsd_m": s.gsd_m,
        "captured": s.captured,
        "license": s.license.id,
        "filled_by": [o.id for o in got.sources[1:]],
        "covered": round(float((got.layer > 0).mean()), 3),
    }
    return row, Image.fromarray(got.rgb)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", default="")
    p.add_argument("--width", type=float, default=200.0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    places = [q for q in PLACES if a.only.lower() in q[0].lower()]
    with ThreadPoolExecutor(8) as pool:
        done = list(pool.map(one, [(q, a.width) for q in places]))
    (a.out / "trial.json").write_text(json.dumps([r for r, _ in done], indent=1))
    for r, _ in done:
        print(
            f"{r['place']:26} {r.get('gsd_m') or '-':>6} m  {r.get('captured') or '?':24} "
            f"{r.get('license') or r.get('problem', 'nothing'):16} {r.get('source', '')} {r['seconds']} s"
        )
    size = 400
    for k in range(0, len(done), 25):
        some = done[k : k + 25]
        sheet = Image.new("RGB", (size * 5, (size + 30) * ((len(some) + 4) // 5)), "white")
        pen = ImageDraw.Draw(sheet)
        for n, (r, im) in enumerate(some):
            x, y = n % 5 * size, n // 5 * (size + 30)
            if im:
                sheet.paste(im.resize((size - 4, size - 4)), (x, y))
            pen.text(
                (x + 3, y + size - 2), f"{r['place']}  {r.get('gsd_m')} m\n{r.get('captured')}", fill="black"
            )
        sheet.save(a.out / f"sheet{k // 25 + 1}.jpg", quality=85)


if __name__ == "__main__":
    main()
