from agentmap.core import LatLon, Projection
from agentmap.finds import rides
from agentmap.finds.sources import commons

RIDE = "Fzip5vaWG8dPtNuU472beS"
CATEGORY = f"Photographs of Medellín from Mapillary ({RIDE})"


def page(n, size=(4096, 2048), title=None):
    title = title or f"File:Mapillary (82307310587{n:04}, {RIDE}) (someone) 2023-07-05 04H00M{n:02}S499.jpg"
    return {
        "pageid": n,
        "title": title,
        "coordinates": [{"lat": 6.245 + n * 0.0002, "lon": -75.5715, "primary": True, "type": "camera"}],
        "categories": [{"title": f"Category:{CATEGORY}"}],
        "imageinfo": [
            {
                "url": f"https://c.test/{n}.jpg",
                "width": size[0],
                "height": size[1],
                "mime": "image/jpeg",
                "extmetadata": {
                    "DateTimeOriginal": {"value": "Taken on 5 July 2023, 04:00:05"},
                    "LicenseShortName": {"value": "CC BY-SA 4.0"},
                    "LicenseUrl": {"value": "https://creativecommons.org/licenses/by-sa/4.0"},
                },
            }
        ],
    }


def test_a_ride_is_recognised_and_told_in_words():
    views = [commons.to_view(page(n), "near") for n in range(1, 8)]
    assert {v.camera.projection for v in views} == {Projection.EQUIRECTANGULAR}
    assert views[0].provenance.captured_at.date().isoformat() == "2023-07-05"
    found = rides.among(views, LatLon(lat=6.245, lon=-75.5715))
    assert [(r.id, r.seen, r.panoramas, r.nearest_m) for r in found] == [(RIDE, 7, 7, 22)]
    said = str(found[0])
    assert "at least 7 street-level 360-degree panoramas of one ride, 2023-07-05, CC-BY-SA-4.0" in said
    assert CATEGORY in said
    assert rides.among(views[:4], LatLon(lat=6.245, lon=-75.5715)) == []


def test_a_wide_picture_is_not_a_panorama_of_all_directions():
    wide = commons.to_view(page(1, title="File:Harbour.jpg"), "near")
    assert wide.camera.projection == Projection.PERSPECTIVE and "ride" not in wide.extra
    flat = commons.to_view(page(1, size=(4000, 3000)), "near")
    assert flat.camera.projection == Projection.PERSPECTIVE and flat.extra["ride"] == RIDE


def test_the_whole_ride_comes_in_order_with_the_way_travelled(monkeypatch):
    views = [commons.to_view(page(n), "category") for n in (3, 1, 2, 5, 4)]
    monkeypatch.setattr(commons, "members", lambda http, name: [3, 1, 2, 5, 4])
    monkeypatch.setattr(commons, "details", lambda http, ids: views)
    ride = rides.among(views, LatLon(lat=6.245, lon=-75.5715))[0]
    got = rides.views(ride, http=object())
    assert [v.id for v in got] == [f"commons:{n}" for n in range(1, 6)]
    assert all(v.extra["way_deg"] == 0 and v.camera.heading is None for v in got)
