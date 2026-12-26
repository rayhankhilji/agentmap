"""What is done of a street, kept in the workspace: the next call for the same place goes on where the last one stopped.

A street of 350 m takes several calls. Its fronts are fetched and its ground is laid flat piece by piece, the nearest
first. Pieces are counted in metres along the whole street, which is the same line every time.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
from dataclasses import dataclass, field

import numpy as np

from agentmap.core import Evidence, Gap, Provenance, Workspace

from .geo import Geo, Part
from .paving import NO_TIME, Paved
from .scene import Fact, Material, Model, Node

VERSION = 2  # another number leaves everything kept so far aside
KEPT = 7 * 86400  # seconds that a piece is good for: new photographs may have come
EMPTY = 3600  # the same where no front got its photograph: a service may just have been silent
STUB = 15.0  # metres of street not worth a piece of their own


@dataclass
class Piece:
    first: float  # metres along the street
    last: float
    fronts: object  # agentmap.street.Fronts, as it came
    paved: Paved | None = None  # None: not laid yet
    tiles: list[tuple[Material, Node]] = field(default_factory=list)
    sources: dict[str, Provenance] = field(default_factory=dict)  # of the tiles
    made: float = field(default_factory=time.time)

    @property
    def metres(self) -> float:
        return self.last - self.first


class Pieces:
    """The pieces of one street in one surveyed place. They lie end to end."""

    def __init__(self, scene, ws: Workspace, line, name: str):
        import shapely

        self.frame, self.ws, self.line = scene.frame, ws, line
        self.middle = line.project(shapely.Point(0, 0))
        same = [VERSION, name, np.round(np.asarray(line.coords), 1).tolist()]
        same += sorted((b.id, round(b.height.value, 1) if b.height else None) for b in scene.buildings)
        self.folder = f"{scene.id}_{hashlib.sha256(json.dumps(same).encode()).hexdigest()[:8]}"
        self.all: list[Piece] = []
        read = [self._read(path) for path in ws.path(f"files/forge/{self.folder}").glob("*.json")]
        for piece in sorted((p for p in read if p), key=lambda p: p.made):
            if not self.all or self._joins(piece):
                self.all.append(piece)

    @property
    def metres(self) -> float:
        return sum(p.metres for p in self.all)

    def next(self, metres: float) -> tuple[float, float] | None:
        """The nearest stretch that is still to do, `metres` long at most; None if the street is done."""
        whole = self.line.length
        if not self.all:
            first = max(0.0, min(self.middle - metres / 2, whole - metres))
            return first, min(whole, first + metres)
        low, high = min(p.first for p in self.all), max(p.last for p in self.all)
        before, after = low > 0.5, high < whole - 0.5
        if before and (not after or self.middle - low < high - self.middle):
            return (0.0 if low - metres < STUB else low - metres), low
        if after:
            return high, (whole if whole - high - metres < STUB else high + metres)
        return None

    def ends(self, first: float, last: float) -> list:
        return [
            self.frame.to_world((p.x, p.y, 0.0)) for p in (self.line.interpolate(d) for d in (first, last))
        ]

    def add(self, piece: Piece) -> None:
        self.all.append(piece)
        self.keep(piece)

    def fronts(self):
        """All pieces as one `Fronts`, numbered anew along the street: left side first."""
        import shapely

        found = []
        for p in self.all:
            for f in p.fronts.fronts:
                at = self.line.project(shapely.Point(self.frame.to_local(f.at)[:2]))
                found.append((f.side, at - f.width_m / 2, at + f.width_m / 2, f, p))
        # A house at the end of one piece is seen again in the next. The better picture stays.
        found.sort(key=lambda x: (x[3].preview is None, x[3].doubt is not None, -x[3].width_m))
        kept = []
        for side, a, b, f, p in found:
            twice = any(
                side == s and q is not p and min(b, d) - max(a, c) > 0.5 * min(b - a, d - c)
                for s, c, d, _, q in kept
            )
            if not twice:
                kept.append((side, a, b, f, p))
        kept.sort(key=lambda x: (x[0], x[1]))
        first = self.all[0].fronts
        fronts, views, gaps = [], [], []
        for n, (_, a, b, f, p) in enumerate(kept):
            fronts.append(f.model_copy(update={"number": n, "from_m": round(a, 1), "to_m": round(b, 1)}))
            for v in p.fronts.views:
                folder, _, file = v.path.rpartition("/")
                if re.match(rf"{f.number:03d}-\d", file):
                    views.append(v.model_copy(update={"path": f"{folder}/{n:03d}{file[3:]}"}))
            if not f.preview:
                gaps.append(Gap(what=f"front {n}", why=why_plain(p.fronts.gaps, f.number)))
        others = {(g.what, g.why): g for p in self.all for g in p.fronts.gaps if not _of_fronts(g)}
        return first.model_copy(
            update={
                "fronts": fronts,
                "views": views,
                "gaps": gaps + list(others.values()),
                "count": sum(f.preview is not None for f in fronts),
                "length_m": round(self.metres, 1),
            }
        )

    def lay(self, model: Model) -> Paved:
        """Adds the ground of all pieces to `model`, and says what it is together."""
        tiles = [t for p in self.all for t in p.tiles]
        if tiles:
            group = Node("paving", kind="paving", fact=tiles[0][1].fact)
            for k, (material, node) in enumerate(tiles):
                name = f"paving_{k}"
                part = next(iter(node.geo.parts.values()))
                model.paint(
                    Material(name, (1, 1, 1), 1.0, texture=material.texture, size=material.size, unlit=True,
                             pictures=material.pictures, fact=node.fact)
                )  # fmt: skip
                group.add(Node(name, Geo({name: part}), kind="street", fact=node.fact))
            model.root.add(group)
        for p in self.all:
            model.sources.update(p.sources)
        done = [p.paved for p in self.all if p.paved and not p.paved.why_not]
        if not done:
            why = next((p.paved.why_not for p in self.all if p.paved), None)
            return Paved(why_not=why or NO_TIME)
        keys = sorted({k for d in done for k in d.keys})
        return Paved(
            length_m=round(sum(d.length_m for d in done), 1),
            pictures=len(keys),
            covered=round(float(np.mean([d.covered for d in done])), 3),
            off_cm=round(float(np.average([d.off_cm for d in done], weights=[d.pictures for d in done])), 1),
            camera_m=round(float(np.median([d.camera_m for d in done])), 2),
            keys=keys,
        )

    def keep(self, piece: Piece) -> None:
        about = {
            "first": piece.first,
            "last": piece.last,
            "made": piece.made,
            "fronts": piece.fronts.model_dump(mode="json"),
            "paved": vars(piece.paved) if piece.paved else None,
            "sources": {k: s.model_dump(mode="json") for k, s in piece.sources.items()},
            "tiles": [{"size": m.size, "pictures": m.pictures, "note": n.fact.note} for m, n in piece.tiles],
        }
        name = f"{self.folder}/{10 * piece.first:05.0f}-{10 * piece.last:05.0f}"
        if piece.tiles:
            arrays = {}
            for k, (m, n) in enumerate(piece.tiles):
                m.pack()
                part = next(iter(n.geo.parts.values()))
                arrays |= {
                    f"v{k}": part.v,
                    f"f{k}": part.f,
                    f"uv{k}": part.uv,
                    f"t{k}": np.frombuffer(m.texture, np.uint8),
                }
            packed = io.BytesIO()
            np.savez_compressed(packed, **arrays)
            self.ws.write("forge", f"{name}.npz", packed.getvalue())
        self.ws.write("forge", f"{name}.json", json.dumps(about).encode())

    def _joins(self, piece: Piece) -> bool:
        ends = [p.first for p in self.all] + [p.last for p in self.all]
        return min(abs(piece.last - min(ends)), abs(piece.first - max(ends))) < 0.01

    def _read(self, path) -> Piece | None:
        from agentmap.street.models import Fronts

        try:
            about = json.loads(path.read_text())
            fronts = Fronts.model_validate(about["fronts"])
            age, empty = time.time() - about["made"], not any(f.preview for f in fronts.fronts)
            if age > (EMPTY if empty else KEPT) or not all(
                self.ws.path(f.preview).exists() for f in fronts.fronts if f.preview
            ):
                return None
            piece = Piece(about["first"], about["last"], fronts, made=about["made"])
            piece.paved = Paved(**about["paved"]) if about["paved"] else None
            piece.sources = {k: Provenance.model_validate(s) for k, s in about["sources"].items()}
            if about["tiles"]:
                with np.load(path.with_suffix(".npz")) as z:
                    for k, t in enumerate(about["tiles"]):
                        fact = Fact(Evidence.OBSERVED, tuple(t["pictures"]), t["note"])
                        part = Part(z[f"v{k}"], z[f"f{k}"], z[f"uv{k}"])
                        look = Material(
                            f"paving_{k}",
                            texture=z[f"t{k}"].tobytes(),
                            size=tuple(t["size"]),
                            pictures=fact.sources,
                        )
                        piece.tiles.append((look, Node(f"paving_{k}", Geo({f"paving_{k}": part}), fact=fact)))
            return piece
        except (OSError, ValueError, KeyError, TypeError):  # a call that was cut off, or another version
            return None


def why_plain(gaps, number: int) -> str:
    """Why a front has no photograph, from what `fronts` said."""
    for g in gaps:
        if _of_fronts(g) and str(number) in re.findall(r"\b\d+\b(?! fronts| of)", g.what):
            return g.why.removesuffix("; seen from the side instead")
    return "no photograph sees it squarely"


def _of_fronts(gap) -> bool:
    return gap.what.startswith("front ") or " fronts: " in gap.what
