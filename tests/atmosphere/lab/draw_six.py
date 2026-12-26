"""Draws six places for the second test of the night picture. Rules, seed and pass mark were written down and pushed
before the draw.

Six cities over 100,000 inhabitants from at least three countries, two at most from one; not Lille, Paris, nor the three
of the first test. In a city: a random point within 2 km of its centre; if there is no panorama of at least 5,000 pixels
width within 250 m, the next random point, 12 at most, then the next city. Of the panoramas found, one at random. The view
looks along the drive, forwards or backwards, up to 35 degrees to either side. Whatever comes is used: no second draw.
The method may take another photo within 100 m, and then says so.

Pass mark (set by the lead): at least four of six convincing or rightly refused, and none wrongly accepted.
- Convincing: at full size no shadow of the sun, no light where no lamp or lit window is, nothing torn or smeared that is
  seen without looking for it.
- Rightly refused: the reason given is true when the photo is looked at. "No lamp" is true only if no street lamp can be
  seen in the view.
- Fewer than three pictures drawn: the test says nothing about the pictures, and there is no tool, whatever the count.
"""

import json
import sys

import numpy as np

from agentmap.core import http

SEED = 20261227
SEARCH = "https://api.panoramax.xyz/api/search"
CITIES = {
    "France": {"Lyon": (45.764, 4.836), "Toulouse": (43.604, 1.444),
               "Nantes": (47.218, -1.554), "Strasbourg": (48.573, 7.752), "Rennes": (48.117, -1.678),
               "Montpellier": (43.611, 3.877), "Grenoble": (45.188, 5.724)},
    "Germany": {"Berlin": (52.520, 13.405), "Munich": (48.137, 11.576),
                "Cologne": (50.938, 6.960), "Dresden": (51.050, 13.737), "Karlsruhe": (49.007, 8.404)},
    "Belgium": {"Brussels": (50.847, 4.352), "Ghent": (51.054, 3.725), "Antwerp": (51.219, 4.402),
                "Liege": (50.633, 5.568), "Bruges": (51.209, 3.224)},
    "Italy": {"Rome": (41.903, 12.496), "Milan": (45.464, 9.190), "Turin": (45.070, 7.687),
              "Bologna": (44.494, 11.343), "Florence": (43.770, 11.256)},
    "Spain": {"Madrid": (40.417, -3.704), "Barcelona": (41.387, 2.170), "Valencia": (39.470, -0.376),
              "Zaragoza": (41.649, -0.889)},
    "Netherlands": {"Amsterdam": (52.373, 4.893), "Rotterdam": (51.922, 4.479), "Utrecht": (52.091, 5.122)},
    "Switzerland": {"Geneva": (46.204, 6.143), "Lausanne": (46.520, 6.634)},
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


def draw(seed=SEED):
    rng = np.random.default_rng(seed)
    order = [(k, c) for k in sorted(CITIES) for c in sorted(CITIES[k])]
    order = [order[i] for i in rng.permutation(len(order))]
    views, log = [], []
    for country, city in order:
        if len(views) == 6:
            break
        have = [v["country"] for v in views]
        # The last places are kept for new countries until there are three.
        if have.count(country) == 2 or (country in have and 3 - len(set(have)) >= 6 - len(have)):
            log.append(f"{city}: passed over, enough from {country}")
            continue
        found = None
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
        if not found:
            continue
        back, turn = rng.integers(2), rng.uniform(-35, 35)
        lon, lat = found["geometry"]["coordinates"]
        course = float(found["properties"].get("view:azimuth") or 0)
        views.append({
            "city": city, "country": country, "id": found["id"], "lat": lat, "lon": lon,
            "heading": (course + 180 * int(back) + turn) % 360,
        })  # fmt: skip
    return {"seed": seed, "looked": log, "views": views}


if __name__ == "__main__":
    json.dump(draw(), open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
