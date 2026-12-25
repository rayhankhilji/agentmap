"""Measure one picture (sharpness, exposure) and compare two (same shot, or a new viewpoint?).

Sharpness is the share of fine contrast that a small blur removes: a sharp picture loses most of it, a blurred
one has little left to lose. Being a ratio, it hardly depends on how much there is to see in the picture. It is
taken at one working size, in the worse of the two directions, because motion blur has a direction.

Two pictures are the same shot when small patches of one are found in the other exactly where a shift and a
scale put them, and one picture shows nothing the other lacks. A step to the side breaks the first condition
through parallax, turning the camera breaks the second.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from agentmap.core import AgentMapError

Picture = str | Path | Image.Image

SHARP_SIZE = 960  # long side at which sharpness is measured
TRACK_SIZE = 320  # long side at which pictures are compared
_PATCH = 6  # patches are 13 x 13 pixels


class Quality(BaseModel):
    sharpness: float = Field(description="0 to 1. Below about 0.35 blur is visible at full size")
    brightness: float = Field(description="Mean luma, 0 black to 1 white")
    clipped_dark: float = Field(description="Fraction of pixels without detail because they are black")
    clipped_light: float = Field(description="Fraction of pixels without detail because they are white")


def _open(image: Picture) -> Image.Image:
    if isinstance(image, Image.Image):
        return image
    try:
        with Image.open(image) as f:
            # JPEG can decode at reduced size directly; ask for no more than is needed.
            f.draft("L", (2 * SHARP_SIZE, 2 * SHARP_SIZE))
            return ImageOps.exif_transpose(f)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        raise AgentMapError(f"cannot read picture {Path(image).name}: {e}") from e


def gray(image: Picture, size: int) -> np.ndarray:
    """Luma as float32, 0 to 255, long side at most `size`."""
    im = _open(image).convert("L")
    scale = size / max(im.size)
    if scale < 1:
        im = im.resize([max(1, round(n * scale)) for n in im.size], Image.Resampling.BOX, reducing_gap=3)
    return np.asarray(im, dtype=np.float32)


def sharpness(luma: np.ndarray) -> float:
    """Sharpness of a luma array whose long side is about SHARP_SIZE."""
    if min(luma.shape) < 16:
        return 0.0

    def kept(a: np.ndarray, b: np.ndarray, far_a: np.ndarray, far_b: np.ndarray) -> float:
        edge = np.abs(b - a)
        # The gradient of a 9-pixel running mean needs no mean: it is the difference of its two ends.
        lost = edge - np.abs(far_b - far_a) / 9
        solid = edge > 3  # smaller steps are noise and compression
        if solid.mean() < 0.001:
            return 0.0
        return float(np.maximum(lost, 0, out=lost).sum(where=solid) / edge.sum(where=solid))

    rows, columns = luma[::2], luma[:, ::2]  # every other line says the same
    return min(
        kept(rows[:, 4:-5], rows[:, 5:-4], rows[:, :-9], rows[:, 9:]),
        kept(columns[4:-5], columns[5:-4], columns[:-9], columns[9:]),
    )


def assess(image: Picture) -> Quality:
    luma = gray(image, SHARP_SIZE)
    return Quality(
        sharpness=round(sharpness(luma), 3),
        brightness=round(float(luma.mean()) / 255, 3),
        clipped_dark=round(float((luma <= 4).mean()), 4),
        clipped_light=round(float((luma >= 251).mean()), 4),
    )


def _dct(n: int, keep: int) -> np.ndarray:
    k = np.arange(1, keep + 1)[:, None]
    return np.cos(np.pi * k * (2 * np.arange(n) + 1) / (2 * n))


def fingerprint(image: Picture) -> str:
    """64-bit perceptual hash as 16 hex digits: the signs of the low frequencies, without the mean."""
    small = np.asarray(_open(image).convert("L").resize((32, 32), Image.Resampling.BOX), dtype=np.float64)
    basis = _dct(32, 8)
    waves = basis @ small @ basis.T
    return np.packbits(waves > np.median(waves)).tobytes().hex()


def hamming(a: str, b: str) -> int:
    """Number of differing bits. Unrelated pictures differ in about 32 of 64."""
    return (int(a, 16) ^ int(b, 16)).bit_count()


# Comparing pictures by following small patches ----------------------------------------------------------------


def pyramid(luma: np.ndarray, levels: int = 4) -> list[np.ndarray]:
    """The picture and its halvings, finest first."""
    out = [luma]
    while len(out) < levels and min(out[-1].shape) >= 32:
        a = out[-1][: out[-1].shape[0] // 2 * 2, : out[-1].shape[1] // 2 * 2]
        out.append((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4)
    return out


def corners(luma: np.ndarray, across: int = 18) -> np.ndarray:
    """The best trackable point (x, y) of each grid cell; cells without texture give none."""
    h, w = luma.shape
    gy, gx = np.gradient(luma)

    def around(a: np.ndarray, r: int = 3) -> np.ndarray:
        c = np.pad(a, ((r + 1, r), (r + 1, r))).cumsum(0, dtype=np.float64).cumsum(1)
        n = 2 * r + 1
        return (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / n**2

    xx, yy, xy = around(gx * gx), around(gy * gy), around(gx * gy)
    strength = (xx + yy) / 2 - np.sqrt(((xx - yy) / 2) ** 2 + xy**2)
    cell = max(8, round(max(h, w) / across))
    rows, cols = h // cell, w // cell
    tiles = strength[: rows * cell, : cols * cell].reshape(rows, cell, cols, cell).swapaxes(1, 2)
    tiles = tiles.reshape(rows * cols, -1)
    best = tiles.argmax(1)
    keep = tiles.max(1) > 4
    index = np.arange(rows * cols)
    points = np.stack([index % cols * cell + best % cell, index // cols * cell + best // cell], 1)
    return points[keep].astype(np.float32)


def _patches(a: np.ndarray, centres: np.ndarray, r: int) -> np.ndarray:
    """Square patches of 2r + 1 pixels around fractional positions; beyond the border its pixels repeat."""
    h, w = a.shape
    corner = np.floor(centres)
    fx, fy = (centres - corner).astype(np.float32).T[..., None, None]
    span = np.arange(-r, r + 2)
    x = np.clip(corner[:, :1].astype(np.int32) + span, 0, w - 1)
    y = np.clip(corner[:, 1:].astype(np.int32) + span, 0, h - 1)
    raw = a.ravel()[y[:, :, None] * w + x[:, None, :]]
    rows = raw[:, :, :-1] + (raw[:, :, 1:] - raw[:, :, :-1]) * fx
    return rows[:, :-1] + (rows[:, 1:] - rows[:, :-1]) * fy


def slide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How far the picture as a whole moved from a to b, in pixels, up to half its size: phase correlation."""
    h, w = a.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    both = np.fft.rfft2((b - b.mean()) * window) * np.fft.rfft2((a - a.mean()) * window).conj()
    y, x = np.unravel_index(np.fft.irfft2(both / (np.abs(both) + 1e-6), (h, w)).argmax(), (h, w))
    return np.array([(x + w // 2) % w - w // 2, (y + h // 2) % h - h // 2], dtype=np.float32)


def follow(
    a: list[np.ndarray], b: list[np.ndarray], points: np.ndarray, start: np.ndarray | float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Find `points` of pyramid `a` in pyramid `b`: pyramidal Lucas-Kanade, all patches at once.

    The search begins `start` pixels away from each point and reaches about a tenth of the picture from there.
    Returns the new positions and how well each patch matches, as correlation from -1 to 1.
    """
    r, n = _PATCH, len(points)
    moved = np.zeros_like(points) + np.float32(start) / 2 ** len(a)
    score = np.zeros(n, dtype=np.float32)

    def dot(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->i", p, q)

    def flat(p: np.ndarray) -> np.ndarray:
        p = p.reshape(len(p), -1)
        return p - p.mean(1, keepdims=True)

    for level in reversed(range(len(a))):
        at = (points + 0.5) / 2**level - 0.5
        moved = moved * 2
        wide = _patches(a[level], at, r + 1)
        gx = ((wide[:, 1:-1, 2:] - wide[:, 1:-1, :-2]) / 2).reshape(n, -1)
        gy = ((wide[:, 2:, 1:-1] - wide[:, :-2, 1:-1]) / 2).reshape(n, -1)
        patch = flat(wide[:, 1:-1, 1:-1])
        xx, yy, xy = dot(gx, gx) + 1, dot(gy, gy) + 1, dot(gx, gy)
        det = xx * yy - xy * xy
        turn = np.stack([yy, -xy, -xy, xx], 1).reshape(n, 2, 2) / det[:, None, None]
        moving = np.arange(n)
        for _ in range(4):
            miss = patch[moving] - flat(_patches(b[level], at[moving] + moved[moving], r))
            pull = np.stack([dot(miss, gx[moving]), dot(miss, gy[moving])], 1)
            step = np.clip(np.einsum("nij,nj->ni", turn[moving], pull), -r, r)
            moved[moving] += step
            moving = moving[np.abs(step).max(1) > 0.03]  # the others have settled
            if not len(moving):
                break
        if level == 0:
            there = flat(_patches(b[0], at + moved, r))
            score = dot(patch, there) / (np.sqrt(dot(patch, patch) * dot(there, there)) + 1e-6)
    return points + moved, score


def inside(points: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    return ((points >= 0) & (points <= (shape[1] - 1, shape[0] - 1))).all(1)


def fit(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale per axis and shift that take p to q, ignoring outliers; and each point's distance from it."""
    keep = np.ones(len(p), dtype=bool)
    for _ in range(4):
        centre = p[keep].mean(0)
        spread = ((p[keep] - centre) ** 2).sum(0) + 1e-6
        scale = ((p[keep] - centre) * (q[keep] - q[keep].mean(0))).sum(0) / spread
        model = np.stack([scale, q[keep].mean(0) - scale * centre])
        off = np.hypot(*(p * model[0] + model[1] - q).T)
        keep = off <= max(0.25, 2.5 * float(np.median(off[keep])))
    return model, off


def near_duplicate(a: Picture | np.ndarray, b: Picture | np.ndarray) -> bool:
    """Whether two pictures are practically the same shot: resized, recompressed, brightened or cropped.

    Pictures taken a step apart, or after turning the camera, are different. Arrays are luma from `gray`.
    """
    pa, pb = (x if isinstance(x, np.ndarray) else gray(x, TRACK_SIZE) for x in (a, b))
    if min(len(corners(pa)), len(corners(pb))) < 12:  # nothing to hold on to: a wall, fog, night
        return hamming(fingerprint(Image.fromarray(pa)), fingerprint(Image.fromarray(pb))) <= 4
    return _within(pa, pb) or _within(pb, pa)


def _within(pa: np.ndarray, pb: np.ndarray) -> bool:
    """Whether pa is pb or a crop of it (a slightly larger pa passes too, when its patches survive)."""
    points = corners(pa)
    h, w = pa.shape
    whole = Image.fromarray(pb)
    box = np.array([0, 0, *whole.size], dtype=float)  # the part of b that a shows, in b's pixels
    for _ in range(3):
        view = whole.transform((w, h), Image.Transform.EXTENT, tuple(box), Image.Resampling.BILINEAR)
        found, score = follow(pyramid(pa), pyramid(np.asarray(view)), points)
        good = (score > 0.8) & inside(found, pa.shape)
        if good.sum() < max(12, 0.4 * len(points)):
            return False
        (scale, shift), off = fit(points[good], found[good])
        unit = (box[2:] - box[:2]) / (w, h)
        box = np.concatenate([box[:2] + shift * unit, box[:2] + (shift + scale * (w, h)) * unit])
    edge = np.array(whole.size)
    common = np.clip(np.minimum(box[2:], edge) - np.maximum(box[:2], 0), 0, None).prod()
    contained = common / min(edge.prod(), (box[2:] - box[:2]).prod())
    expected = inside(box[:2] + points * (box[2:] - box[:2]) / (w, h), pb.shape)
    return bool(contained > 0.97 and (off < 0.0025 * w).sum() > 0.85 * expected.sum())
