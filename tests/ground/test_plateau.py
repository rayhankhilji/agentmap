from agentmap.ground.sources import plateau

HEAD = (
    '<core:CityModel xmlns:core="http://www.opengis.net/citygml/2.0" xmlns:gml="http://www.opengis.net/gml" '
    'xmlns:bldg="http://www.opengis.net/citygml/building/2.0" xmlns:uro="https://www.geospatial.jp/iur/uro/3.1">'
)


def polygon(*points):
    text = " ".join(f"{35 + y / 111_000:.9f} {139 + x / 91_187:.9f} {z}" for x, y, z in points)
    return f"<gml:Polygon><gml:exterior><gml:LinearRing><gml:posList>{text}</gml:posList></gml:LinearRing></gml:exterior></gml:Polygon>"


def square(x0, x1, z):
    return polygon((x0, 0, z), (x1, 0, z), (x1, 10, z), (x0, 10, z), (x0, 0, z))


def test_a_building_with_a_podium_and_a_small_mast_room():
    # 20 m podium over 100 m2, 50 m tower over 90 m2, 55 m machine room over 4 m2; the ground is at 3 m.
    roofs = "".join(
        f"<bldg:boundedBy><bldg:RoofSurface>{square(*r)}</bldg:RoofSurface></bldg:boundedBy>"
        for r in ((0, 10, 23), (10, 19, 53), (19, 19.4, 58))
    )
    text = (
        f'{HEAD}<core:cityObjectMember><bldg:Building gml:id="b1"><bldg:measuredHeight uom="m">55</bldg:measuredHeight>'
        "<bldg:storeysAboveGround>12</bldg:storeysAboveGround><bldg:storeysBelowGround>9999</bldg:storeysBelowGround>"
        f"<bldg:lod0RoofEdge>{square(0, 19.4, 0)}</bldg:lod0RoofEdge>"
        f"<bldg:lod1Solid>{square(0, 19.4, 3)}{square(0, 19.4, 45)}</bldg:lod1Solid>{roofs}"
        "<uro:surveyYear>2021</uro:surveyYear></bldg:Building></core:cityObjectMember>"
        '<core:cityObjectMember><bldg:Building gml:id="b2"><bldg:measuredHeight>-9999</bldg:measuredHeight>'
        f"<bldg:storeysAboveGround>9999</bldg:storeysAboveGround><bldg:lod0RoofEdge>{square(30, 40, 0)}"
        "</bldg:lod0RoofEdge></bldg:Building></core:cityObjectMember></core:CityModel>"
    ).encode()
    b1, b2 = plateau.parse([text[:700], text[700:]])
    assert (b1["id"], b1["height"], b1["floors"], b1["year"]) == ("b1", 55, 12, 2021)
    assert b1["top"] == 50 and b1["block"] == 42
    assert b2["height"] is None and b2["top"] is None and b2["floors"] is None
    assert len(b1["outline"][0]) == 5 and b1["outline"][0][0][0] == 139
