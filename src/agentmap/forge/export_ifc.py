"""IFC4 for building software: typed elements in a storey, true dimensions, shared shapes, evidence as properties.

Shapes are triangulated surfaces, as in the Reference View: to look at, measure, schedule and draw over, not
parametric walls to edit. Written as plain text, so nothing needs to be installed.
"""

from __future__ import annotations

import uuid

import numpy as np

from .export_lod import weld
from .scene import Model

ELEMENT = {
    "wall": ("IFCWALL", ".NOTDEFINED."),
    "window": ("IFCWINDOW", ".WINDOW."),
    "door": ("IFCDOOR", ".DOOR."),
    "roof": ("IFCROOF", ".NOTDEFINED."),
    "slab": ("IFCSLAB", ".FLOOR."),
    "floor": ("IFCSLAB", ".FLOOR."),
    "column": ("IFCCOLUMN", ".COLUMN."),
    "beam": ("IFCBEAM", ".BEAM."),
    "stair": ("IFCSTAIR", ".NOTDEFINED."),
    "ramp": ("IFCRAMP", ".NOTDEFINED."),
    "railing": ("IFCRAILING", ".NOTDEFINED."),
    "balustrade": ("IFCRAILING", ".BALUSTRADE."),
    "cornice": ("IFCCOVERING", ".MOLDING."),
    "moulding": ("IFCCOVERING", ".MOLDING."),
    "chimney": ("IFCCHIMNEY", ".NOTDEFINED."),
}
_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$"


def _guid(key: str) -> str:
    n = uuid.uuid5(uuid.NAMESPACE_URL, "agentmap:" + key).int
    return _DIGITS[n >> 126] + "".join(_DIGITS[(n >> (6 * i)) & 63] for i in range(20, -1, -1))


def _text(s) -> str:
    if s is None or s == "":
        return "$"
    out = []
    for c in str(s).replace("\\", "\\\\").replace("'", "''"):
        if 32 <= ord(c) < 127:
            out.append(c)
        elif ord(c) < 0x10000:
            out.append(f"\\X2\\{ord(c):04X}\\X0\\")
        else:
            out.append(f"\\X4\\{ord(c):08X}\\X0\\")
    return "'" + "".join(out) + "'"


def _num(x: float) -> str:
    s = f"{x:.5f}".rstrip("0")
    return "0." if s in ("-0.", "0.") else s


def _degrees(x: float) -> str:
    sign, x = (-1 if x < 0 else 1), abs(x)
    whole = round(x * 3600 * 1e6)
    parts = (whole // 3600000000, whole // 60000000 % 60, whole // 1000000 % 60, whole % 1000000)
    return "(" + ",".join(str(sign * p) for p in parts) + ")"


def ifc(model: Model, *, credit: str = "", stamp: str = "1970-01-01T00:00:00") -> str:
    """The model as an IFC4 file. Every part with geometry becomes one element, typed by its `kind`."""
    lines: list[str] = []

    def add(text: str) -> str:
        lines.append(f"#{len(lines) + 1}={text};")
        return f"#{len(lines)}"

    def many(ids) -> str:
        return "(" + ",".join(ids) + ")"

    def point(p) -> str:
        return add("IFCCARTESIANPOINT((" + ",".join(_num(x) for x in p) + "))")

    def axes(m: np.ndarray) -> str:
        z, x = (add("IFCDIRECTION((" + ",".join(_num(v) for v in m[:3, k]) + "))") for k in (2, 0))
        return add(f"IFCAXIS2PLACEMENT3D({point(m[:3, 3])},{z},{x})")

    def place(m: np.ndarray, inside: str = "$") -> str:
        return add(f"IFCLOCALPLACEMENT({inside},{axes(m)})")

    zero = np.eye(4)
    units = [
        add(f"IFCSIUNIT(*,.{k}.,$,.{u}.)")
        for k, u in (
            ("LENGTHUNIT", "METRE"),
            ("AREAUNIT", "SQUARE_METRE"),
            ("VOLUMEUNIT", "CUBIC_METRE"),
            ("PLANEANGLEUNIT", "RADIAN"),
        )
    ]
    units = add(f"IFCUNITASSIGNMENT({many(units)})")
    north = add("IFCDIRECTION((0.,1.))")
    context = add(f"IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,{axes(zero)},{north})")
    body = add(f"IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Body','Model',*,*,*,*,{context},$,.MODEL_VIEW.,$)")
    key = model.name
    project = add(
        f"IFCPROJECT('{_guid(key)}',$,{_text(model.name)},{_text(credit)},$,$,$,{many([context])},{units})"
    )
    ground = place(zero)
    lat = lon = alt = "$"
    if model.frame:
        o = model.frame.origin
        lat, lon = _degrees(o.lat), _degrees(o.lon)
        alt = _num(o.alt) if o.alt is not None else "$"
    site = add(f"IFCSITE('{_guid(key + '/site')}',$,'Site',$,$,{ground},$,$,.ELEMENT.,{lat},{lon},{alt},$,$)")
    house_at = place(zero, ground)
    building = add(
        f"IFCBUILDING('{_guid(key + '/building')}',$,{_text(model.name)},$,$,{house_at},$,$,.ELEMENT.,$,$,$)"
    )
    floor_at = place(zero, house_at)
    storey = add(
        f"IFCBUILDINGSTOREY('{_guid(key + '/storey')}',$,'Ground level',$,$,{floor_at},$,$,.ELEMENT.,0.)"
    )
    for i, (a, b) in enumerate(((project, site), (site, building), (building, storey))):
        add(f"IFCRELAGGREGATES('{_guid(f'{key}/tree{i}')}',$,$,$,{a},({b}))")

    styles: dict[str, str] = {}

    def style(name: str) -> str:
        if name not in styles:
            m = model.materials[name]
            color = m.color
            if m.texture is not None:
                from PIL import Image

                im = m.texture if isinstance(m.texture, np.ndarray) else Image.open(m.texture).convert("RGB")
                color = np.asarray(im)[..., :3].reshape(-1, 3).mean(0) / 255
            rgb = add("IFCCOLOURRGB($," + ",".join(_num(float(c)) for c in color) + ")")
            shade = add(f"IFCSURFACESTYLESHADING({rgb},{_num(1 - m.opacity)})")
            styles[name] = add(f"IFCSURFACESTYLE({_text(name)},.BOTH.,({shade}))")
        return styles[name]

    maps: dict[tuple, str] = {}
    origin = axes(zero)
    base = point((0, 0, 0))

    def shape(geo, m: np.ndarray | None) -> str:
        k = (id(geo), None if m is None else m.tobytes())
        if k not in maps:
            items = []
            for name, part in sorted(geo.parts.items()):
                v, f = weld(part.v if m is None else part.v @ m[:3, :3].T + m[:3, 3], part.f)
                if not len(f):
                    continue
                if m is not None and np.linalg.det(m[:3, :3]) < 0:
                    f = f[:, ::-1]
                pts = ",".join("(" + ",".join(_num(x) for x in p) + ")" for p in v)
                tri = ",".join(f"({a},{b},{c})" for a, b, c in f + 1)
                pts = add(f"IFCCARTESIANPOINTLIST3D(({pts}))")
                items.append(add(f"IFCTRIANGULATEDFACESET({pts},$,$,({tri}),$)"))
                add(f"IFCSTYLEDITEM({items[-1]},({style(name)}),$)")
            rep = add(f"IFCSHAPEREPRESENTATION({body},'Body','Tessellation',{many(items)})")
            maps[k] = add(f"IFCREPRESENTATIONMAP({origin},{rep})")
        target = add(f"IFCCARTESIANTRANSFORMATIONOPERATOR3D($,$,{base},1.,$)")
        item = add(f"IFCMAPPEDITEM({maps[k]},{target})")
        rep = add(f"IFCSHAPEREPRESENTATION({body},'Body','MappedRepresentation',({item}))")
        return add(f"IFCPRODUCTDEFINITIONSHAPE($,$,({rep}))")

    elements, count = [], {}
    for n, world, fact in model.root.walk():
        if not (n.geo and any(len(weld(p.v, p.f)[1]) for p in n.geo.parts.values())):
            continue
        count[n.name] = k = count.get(n.name, 0) + 1
        name = f"{n.name} {k}" if k > 1 else n.name
        # A placement can turn and move but not stretch.
        rigid = (
            np.allclose(world[:3, :3].T @ world[:3, :3], np.eye(3), atol=1e-6)
            and np.linalg.det(world[:3, :3]) > 0
        )
        at, form = (
            (place(world, floor_at), shape(n.geo, None))
            if rigid
            else (place(zero, floor_at), shape(n.geo, world))
        )
        cls, kind = ELEMENT.get(n.kind, ("IFCBUILDINGELEMENTPROXY", ".NOTDEFINED."))
        head = (
            f"{cls}('{_guid(f'{key}/{name}')}',$,{_text(name)},$,{_text(n.kind)},{at},{form},{_text(n.name)}"
        )
        if cls in ("IFCWINDOW", "IFCDOOR"):
            size = np.ptp(n.geo.bounds, axis=0)
            tall, wide = (size[1], size[0]) if n.up == "y" else (size[2], max(size[0], size[1]))
            head += f",{_num(tall)},{_num(wide)}"
            element = add(f"{head},{kind},.NOTDEFINED.,$)")
        else:
            element = add(f"{head},{kind})")
        elements.append(element)
        rows = {"Evidence": str(fact.evidence), "Sources": ", ".join(fact.sources), "Note": fact.note}
        got = [
            add(f"IFCPROPERTYSINGLEVALUE('{a}',$,IFCLABEL({_text(b[:255])}),$)") for a, b in rows.items() if b
        ]
        if fact.error is not None:
            got.append(add(f"IFCPROPERTYSINGLEVALUE('Error',$,IFCLENGTHMEASURE({_num(fact.error)}),$)"))
        facts = add(f"IFCPROPERTYSET('{_guid(f'{key}/{name}/facts')}',$,'AgentMap_Evidence',$,{many(got)})")
        add(f"IFCRELDEFINESBYPROPERTIES('{_guid(f'{key}/{name}/has')}',$,$,$,({element}),{facts})")
    add(f"IFCRELCONTAINEDINSPATIALSTRUCTURE('{_guid(key + '/in')}',$,$,$,{many(elements)},{storey})")
    head = [
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('ViewDefinition [ReferenceView_V1.2]'),'2;1');",
        f"FILE_NAME({_text(model.name + '.ifc')},'{stamp}',(''),(''),'agentmap forge','agentmap forge','');",
        "FILE_SCHEMA(('IFC4'));",
        "ENDSEC;",
        "DATA;",
    ]
    return "\n".join([*head, *lines, "ENDSEC;", "END-ISO-10303-21;", ""])
