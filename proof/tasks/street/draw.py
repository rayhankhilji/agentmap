"""Draw five cities by lot for the district task, so that nobody chooses them.

    uv run python proof/tasks/street/draw.py <drand round>

Fixed before the draw: all GeoNames places with at least 500,000 people, one from each of Africa, Asia, Europe, North
and South America (Oceania has too few), at the coordinate GeoNames gives. The random number is a public drand round that
did not exist yet when this file was pushed. A city already in the test is replaced by the next in the list.
"""

import hashlib
import io
import json
import sys
import zipfile

from agentmap.core import http

IN_USE = {"Paris", "Strasbourg", "Sharjah"}
GEONAMES = "https://download.geonames.org/export/dump/"

number = int(sys.argv[1])
drawn = http.get_json(f"https://api.drand.sh/public/{number}")["randomness"]
frame = http.get(GEONAMES + "cities15000.zip")
countries = {c[0]: c[8] for line in http.get(GEONAMES + "countryInfo.txt").decode().splitlines()
             if not line.startswith("#") and len(c := line.split("\t")) > 8}
rows = [line.split("\t") for line in zipfile.ZipFile(io.BytesIO(frame)).read("cities15000.txt").decode().splitlines()]
result = {"drand_round": number, "randomness": drawn, "frame_sha256": hashlib.sha256(frame).hexdigest(), "cities": []}
for continent in ("AF", "AS", "EU", "NA", "SA"):
    places = sorted((int(r[0]), r[1], r[8], float(r[4]), float(r[5]), int(r[14])) for r in rows
                    if countries.get(r[8]) == continent and int(r[14]) >= 500_000 and r[1] not in IN_USE)
    pick = int(hashlib.sha256((drawn + continent).encode()).hexdigest(), 16) % len(places)
    _, name, country, lat, lon, people = places[pick]
    result["cities"].append({"continent": continent, "out_of": len(places), "city": name, "country": country,
                             "lat": lat, "lon": lon, "people": people})
print(json.dumps(result, indent=1, ensure_ascii=False))
