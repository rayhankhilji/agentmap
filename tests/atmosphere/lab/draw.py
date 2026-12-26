"""Draws three views for the test of the night picture. The rules and the seed were written down and pushed before
the first draw.

Three countries, one city over 100,000 inhabitants from each, Lille and Paris left out. A country whose cities show no
panorama that may be altered is passed over. In a city: a random point within 2 km of its centre; if there is no
panorama of at least 5,000 pixels width within 250 m, the next random point, 12 points at most. Of the panoramas found,
one at random. The view looks along the drive, forwards or backwards, up to 35 degrees to either side, 8 degrees up,
90 degrees wide. Time: the evening of the day the photo was taken, sun 14 degrees below the horizon. Whatever comes is
used: no second draw.
"""

import json
import sys
from datetime import UTC, datetime, timedelta

import numpy as np

from agentmap.atmosphere.sun import celestial
from agentmap.core import LatLon, http

SEED = 20261226
SEARCH = "https://api.panoramax.xyz/api/search"
CITIES = {
    "France": {"Lyon": (45.764, 4.836), "Marseille": (43.296, 5.370), "Toulouse": (43.604, 1.444),
               "Nantes": (47.218, -1.554), "Strasbourg": (48.573, 7.752), "Rennes": (48.117, -1.678),
               "Montpellier": (43.611, 3.877), "Grenoble": (45.188, 5.724)},
    "Germany": {"Berlin": (52.520, 13.405), "Hamburg": (53.551, 9.994), "Munich": (48.137, 11.576),
                "Cologne": (50.938, 6.960), "Dresden": (51.050, 13.737), "Karlsruhe": (49.007, 8.404)},
    "Belgium": {"Brussels": (50.847, 4.352), "Ghent": (51.054, 3.725), "Antwerp": (51.219, 4.402),
                "Liege": (50.633, 5.568), "Bruges": (51.209, 3.224)},
    "Italy": {"Rome": (41.903, 12.496), "Milan": (45.464, 9.190), "Turin": (45.070, 7.687),
              "Bologna": (44.494, 11.343), "Florence": (43.770, 11.256)},
    "Spain": {"Madrid": (40.417, -3.704), "Barcelona": (41.387, 2.170), "Valencia": (39.470, -0.376),
              "Zaragoza": (41.649, -0.889)},
    "Netherlands": {"Amsterdam": (52.373, 4.893), "Rotterdam": (51.922, 4.479), "Utrecht": (52.091, 5.122)},
    "Switzerland": {"Zurich": (47.377, 8.541), "Geneva": (46.204, 6.143), "Lausanne": (46.520, 6.634)},
    "Poland": {"Warsaw": (52.230, 21.012), "Krakow": (50.062, 19.938), "Wroclaw": (51.108, 17.039)},
    "Norway": {"Oslo": (59.914, 10.752), "Bergen": (60.393, 5.324), "Trondheim": (63.430, 10.395)},
}  # fmt: skip


def near(lat, lon):
    dy, dx = 250 / 111_320, 250 / 111_320 / np.cos(np.radians(lat))
    found = http.get_json(
        SEARCH, {"bbox": f"{lon - dx:.5f},{lat - dy:.5f},{lon + dx:.5f},{lat + dy:.5f}", "limit": 100}
    )["features"]
    good = []
    for f in found:
        p = f["properties"]
        look = p.get("pers:interior_orientation") or {}
        width = (look.get("sensor_array_dimensions") or [0])[0]
        licence = str(p.get("license", "")).lower()
        if look.get("field_of_view") == 360 and width >= 5000 and "nd" not in licence.split("-"):
            good.append(f)
    return sorted(good, key=lambda f: f["id"])


def evening(place, taken):
    t = taken.replace(hour=11, minute=0, second=0) + timedelta(hours=-place.lon / 15)
    while celestial(place, t).sun_elevation > -14 and t < taken + timedelta(days=2):
        t += timedelta(minutes=5)
    return t


def draw(seed=SEED):
    rng = np.random.default_rng(seed)
    views, log = [], []
    for country in rng.permutation(sorted(CITIES)):
        if len(views) == 3:
            break
        found = None
        for city in rng.permutation(sorted(CITIES[country])):
            lat, lon = CITIES[country][city]
            for _ in range(12):
                r, a = 2000 * np.sqrt(rng.random()), 2 * np.pi * rng.random()
                y = lat + r * np.sin(a) / 111_320
                x = lon + r * np.cos(a) / 111_320 / np.cos(np.radians(lat))
                good = near(y, x)
                if good:
                    found = good[rng.integers(len(good))]
                    break
            log.append(f"{city}: {'found' if found else 'nothing in 12 points'}")
            if found:
                break
        if not found:
            continue
        back, turn = rng.integers(2), rng.uniform(-35, 35)
        lon, lat = found["geometry"]["coordinates"]
        p = found["properties"]
        course = float(p.get("view:azimuth") or 0)
        taken = datetime.fromisoformat(p["datetime"]).astimezone(UTC)
        views.append({
            "city": str(city), "country": str(country), "id": found["id"], "lat": lat, "lon": lon,
            "taken": taken.isoformat(), "when": evening(LatLon(lat=lat, lon=lon), taken).isoformat(),
            "pano_heading": course, "heading": (course + 180 * int(back) + turn) % 360, "licence": p.get("license"),
            "by": [q.get("name") for q in found.get("providers", [])], "file": found["assets"]["hd"]["href"],
        })  # fmt: skip
    return {"seed": seed, "looked": log, "views": views}


if __name__ == "__main__":
    json.dump(draw(), open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
