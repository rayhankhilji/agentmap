"""What a camera above can see on the map below, and how fine it needs it."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FAR = 40_000.0


@dataclass(frozen=True)
class Eye:
    """A camera over the point `x`, `y` in local metres, `height` above the ground of its subject."""

    x: float
    y: float
    height: float
    heading: float
    half: float  # radians to either side of the heading, on the map
    far: float  # metres on the map to the farthest ground in the picture
    per_m: float  # metres per pixel for each metre of distance

    @classmethod
    def make(cls, x, y, height, heading, pitch, hfov, pixels) -> Eye:
        p, wide = math.radians(pitch), math.tan(math.radians(hfov) / 2)
        half, far = 0.0, 0.0
        for v in (0.75 * wide, -0.75 * wide):
            ahead, down = math.cos(p) - v * math.sin(p), -(math.sin(p) + v * math.cos(p))
            half = max(half, math.atan2(wide, ahead))
            far = max(far, height * math.hypot(ahead, wide) / down if down > 0.01 else FAR)
        half = math.pi if half > math.radians(80) else half  # it sees the ground under itself
        return cls(x, y, height, heading % 360, half, min(1.1 * far, FAR), 2 * wide / pixels)

    def need(self, x: float, y: float, r: float) -> float | None:
        """Metres per pixel for what stands inside a circle on the map, None where the camera does not look."""
        dx, dy = x - self.x, y - self.y
        d = math.hypot(dx, dy)
        if d - r > self.far:
            return None
        if d > r and self.half < math.pi:
            off = math.atan2(dx, dy) - math.radians(self.heading)
            off = abs((off + math.pi) % (2 * math.pi) - math.pi)
            if off - math.asin(r / d) > self.half + 0.03:
                return None
        return self.per_m * math.hypot(max(d - r, 0.0), 0.5 * self.height)

    def field(self):
        """The part of the map it looks at, as a shapely polygon."""
        from shapely import Point, Polygon

        if self.half >= math.pi:
            return Point(self.x, self.y).buffer(self.far)
        a = math.radians(self.heading) + np.linspace(-self.half - 0.03, self.half + 0.03, 24)
        arc = np.stack([self.x + self.far * np.sin(a), self.y + self.far * np.cos(a)], -1)
        return Polygon([(self.x, self.y), *arc])


def need(eyes: list[Eye], x: float, y: float, r: float, slack: float = 1) -> float | None:
    """The finest that any of them needs, `slack` times coarser than one pixel."""
    return min((n * slack for e in eyes if (n := e.need(x, y, r)) is not None), default=None)


def seen(eyes: list[Eye], half: float, inner: float = 0) -> tuple[float, float, float, float] | None:
    """west, south, east, north of what they see of a square around the subject, None if it is all in `inner`."""
    from shapely import box, unary_union

    part = unary_union([e.field() for e in eyes]).intersection(box(-half, -half, half, half))
    if inner:
        part = part.difference(box(-inner, -inner, inner, inner))
    return None if part.is_empty else part.bounds
