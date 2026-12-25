"""Materials from evidence: seamless, metric, physically based, computed and never generated.

A picture shows albedo times light. `clean_patch` finds what several photos of a wall agree on, `gain`
estimates the light from something whose reflectance is known, `from_patch` divides the light out and
quilts a repeating texture from real pixels, `pick_color` reads the colour of a small part. Where a photo
cannot resolve the surface, the procedural surfaces below draw it at true scale in a measured colour.

Images are h x w x 3 sRGB bytes with v upwards, as `plane.rectify` returns them; `ppm` is pixels per metre.
The same input and seed give the same bytes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from agentmap.core import AgentMapError, Evidence

from .scene import Fact, Material

_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


# --- what is known about materials before looking at a photo -------------------------------------------


@dataclass(frozen=True)
class Kind:
    """Plausible reflectance of a class of material, used only where the photo leaves the light open.

    `albedo` is the usual range of linear luminance; `tint` is linear (R/G, B/G); `relief` is the depth in
    metres between dark and light detail; `grain` the size in metres and log contrast of its texture.
    """

    albedo: tuple[float, float]
    tint: tuple[float, float]
    tint_error: float
    roughness: float
    metallic: float = 0.0
    relief: float = 0.0005
    grain: tuple[float, float] = (0.004, 0.04)


KINDS: dict[str, Kind] = {
    "limestone": Kind((0.48, 0.65), (1.14, 0.76), 0.06, 0.88, relief=0.0008, grain=(0.004, 0.05)),
    "plaster": Kind((0.55, 0.8), (1.06, 0.86), 0.08, 0.92, relief=0.0008, grain=(0.003, 0.03)),
    "coral": Kind((0.4, 0.62), (1.2, 0.68), 0.08, 0.95, relief=0.004, grain=(0.006, 0.07)),
    "concrete": Kind((0.25, 0.45), (1.04, 0.92), 0.05, 0.9, relief=0.0008, grain=(0.004, 0.06)),
    "brick": Kind((0.12, 0.32), (1.9, 0.6), 0.25, 0.9, relief=0.003, grain=(0.004, 0.08)),
    "granite": Kind((0.18, 0.38), (1.03, 0.95), 0.06, 0.75, relief=0.001, grain=(0.004, 0.14)),
    "asphalt": Kind((0.04, 0.12), (1.03, 0.94), 0.04, 0.92, relief=0.002, grain=(0.007, 0.2)),
    "zinc": Kind((0.28, 0.48), (0.96, 1.05), 0.05, 0.5, 0.4, relief=0.0002, grain=(0.02, 0.03)),
    "slate": Kind((0.05, 0.13), (0.95, 1.08), 0.07, 0.6, relief=0.001, grain=(0.006, 0.08)),
    "tile": Kind((0.15, 0.35), (2.1, 0.5), 0.25, 0.85, relief=0.002, grain=(0.004, 0.08)),
    "teak": Kind((0.1, 0.3), (1.7, 0.5), 0.2, 0.65, relief=0.0008, grain=(0.003, 0.1)),
    "iron": Kind((0.02, 0.06), (1.0, 1.0), 0.1, 0.55, relief=0.0002, grain=(0.004, 0.04)),
    "paint": Kind((0.03, 0.85), (1.0, 1.0), 1.0, 0.5, relief=0.0001, grain=(0.004, 0.01)),
}


def _kind(kind: str) -> Kind:
    if kind not in KINDS:
        raise AgentMapError(f"unknown kind {kind!r}; known: {', '.join(sorted(KINDS))}")
    return KINDS[kind]


# --- small tools ---------------------------------------------------------------------------------------


def _linear(srgb: np.ndarray) -> np.ndarray:
    c = np.asarray(srgb)
    if c.dtype == np.uint8:
        t = np.arange(256) / 255
        return np.where(t <= 0.04045, t / 12.92, ((t + 0.055) / 1.055) ** 2.4).astype(np.float32)[c]
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def _encode(linear) -> np.ndarray:
    c = np.clip(linear, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)


def _bytes(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def _log(image: np.ndarray) -> np.ndarray:
    # The floor of one eighth of a grey step keeps black finite without lifting real shadows.
    return np.log(np.maximum(_linear(image[..., :3]), 4e-5)).astype(np.float32)


def _blur(x: np.ndarray, sigma: float, wrap: bool = False) -> np.ndarray:
    """Gaussian blur; wide ones on a smaller copy, because a wide blur holds no fine detail."""
    import cv2

    if sigma < 0.25:
        return x
    if wrap:
        pad = [min(n, math.ceil(3 * sigma) + 1) for n in x.shape[:2]]
        full = np.pad(x, [(pad[0],) * 2, (pad[1],) * 2] + [(0, 0)] * (x.ndim - 2), "wrap")
        return _blur(full, sigma)[pad[0] : pad[0] + x.shape[0], pad[1] : pad[1] + x.shape[1]]
    k = int(min(sigma / 4, min(x.shape[:2]) / 16))
    if k < 2:
        return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    h, w = x.shape[:2]
    small = cv2.resize(x, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _masked_blur(x: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Average of the valid pixels nearby. Far from any, the average of all of them."""
    m = mask.astype(np.float32)
    mean = x[mask].mean(0) if mask.any() else np.zeros(x.shape[2:], np.float32)
    k = m[..., None] if x.ndim == 3 else m
    top, low = _blur((x - mean) * k, sigma), _blur(m, sigma)
    return mean + top / np.maximum(low[..., None] if x.ndim == 3 else low, 1e-3)


def _disk(radius: float) -> np.ndarray:
    import cv2

    r = max(1, round(radius))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _morph(mask: np.ndarray, how: str, radius: float) -> np.ndarray:
    import cv2

    if radius < 0.5:
        return mask
    disk, out = _disk(radius), mask.astype(np.uint8)

    # The edge of the picture is not the edge of the material: nothing is eaten from there, nothing grows in.
    def erode(x):
        return cv2.erode(x, disk, borderType=cv2.BORDER_CONSTANT, borderValue=1)

    def grow(x):
        return cv2.dilate(x, disk, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    steps = {"open": (erode, grow), "close": (grow, erode), "erode": (erode,)}[how]
    for step in steps:
        out = step(out)
    return out > 0


# --- light ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Gain:
    """What turns the linear pixels of one photo into albedo: albedo = pixel * rgb, per channel.

    `error` is the relative uncertainty (one sigma) of brightness, `tint_error` that of the colour ratios.
    """

    rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    error: float = 0.7
    tint_error: float = 0.15
    fact: Fact = field(default_factory=lambda: Fact(note="light unknown; pixels taken as albedo"))

    def apply(self, linear) -> np.ndarray:
        return np.asarray(linear) * np.asarray(self.rgb)


def gain(
    pixels: np.ndarray,
    kind: str | None = None,
    *,
    albedo: float | tuple[float, float, float] | None = None,
    albedo_error: float = 0.05,
    sources: tuple[str, ...] = (),
) -> Gain:
    """The light on a surface, read from pixels of something known in the same light.

    `albedo` is its known linear reflectance: a grey card, a colour chart, or a stone measured elsewhere.
    Without it, `kind` supplies the usual range of that material, which is an assumption and is weighed
    against the camera's own exposure (trusted to one stop) and white balance (trusted to 10 percent).
    """
    p = np.asarray(pixels)
    p = p.reshape(-1, p.shape[-1])[:, :3]
    if not len(p):
        raise AgentMapError("no pixels to read the light from")
    seen = np.median(np.log(np.maximum(_linear(p), 4e-5)), 0)
    if albedo is not None:
        known = np.broadcast_to(np.asarray(albedo, float), 3)
        if (known <= 0).any() or (known > 1).any():
            raise AgentMapError(f"albedo must be above 0 and at most 1, not {albedo}")
        note = f"light from a surface of known albedo {np.round(known, 3).tolist()}"
        rgb = np.exp(np.log(known) - seen)
        return Gain(tuple(map(float, rgb)), albedo_error, albedo_error / 2, _fact("derived", sources, note))
    if kind is None:
        raise AgentMapError("the light needs a reference: give `albedo` or `kind`")
    k = _kind(kind)
    # Bayes in log space: the range of the material is the prior, camera exposure a weak observation.
    lo, hi = np.log(k.albedo)
    prior, spread = (lo + hi) / 2, (hi - lo) / 2
    bright = float(np.log(np.exp(seen) @ _LUMA))
    w = spread**2 / (spread**2 + 0.7**2)
    luma = prior + w * (bright - prior)
    ratio = np.array([seen[0] - seen[1], seen[2] - seen[1]])
    w2 = k.tint_error**2 / (k.tint_error**2 + 0.1**2)
    ratio = np.log(k.tint) + w2 * (ratio - np.log(k.tint))
    target = np.exp([ratio[0], 0.0, ratio[1]])
    target *= math.exp(luma) / (target @ _LUMA)
    note = (
        f"albedo {math.exp(luma):.2f} assumed from the usual {k.albedo[0]:g} to {k.albedo[1]:g} of {kind}; "
        "colour from the photo, pulled towards what is usual for it"
    )
    return Gain(
        tuple(map(float, np.exp(np.log(target) - seen))),
        spread * math.sqrt(1 - w),
        0.1 * math.sqrt(w2),
        _fact("assumed", sources, note),
    )


def _fact(evidence: str, sources=(), note: str = "") -> Fact:
    return Fact(Evidence(evidence), tuple(sources), note)


def _smooth_basis(shape: tuple[int, int]) -> np.ndarray:
    y, x = (np.linspace(-1, 1, n, dtype=np.float32) for n in shape)
    x, y = np.meshgrid(x, y)
    return np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1)


def _shadow(L: np.ndarray, mask: np.ndarray, ppm: float) -> tuple[np.ndarray, np.ndarray]:
    """Cast shadow on one material: (step to add per pixel, penumbra where nothing can be read).

    A shadow is a large region, darker by a clear step on top of any smooth gradient, and not yellower than
    the rest, because it keeps the blue sky and loses the sun. Mortar, stains and stones of another colour
    fail one of these. Gradient, step and outline are found together, starting from several guesses.
    """
    import cv2

    none = np.zeros((*mask.shape, 1), np.float32), np.zeros_like(mask)
    pick = np.flatnonzero(mask)
    pick = pick[:: max(1, len(pick) // 20000)]
    if len(pick) < 400:
        return none
    luma = L @ _LUMA
    basis = _smooth_basis(mask.shape)
    a = basis.reshape(-1, 6)[pick].astype(float)
    # Averaged over more than a stone or a brick, so that joints do not pass for shadow.
    b = _masked_blur(luma, mask, 0.1 * ppm).ravel()[pick].astype(float)
    best = None
    for q in (0.15, 0.3, 0.45, 0.6):
        dark = b < np.quantile(b, q)
        for _ in range(12):
            A = np.column_stack([a, dark])
            c = np.linalg.lstsq(A, b, rcond=None)[0]
            now = b - a @ c[:6] < c[6] / 2
            if c[6] > -0.3 or (now == dark).all():
                break
            dark = now
        left = float(np.std(b - np.column_stack([a, dark]) @ c))
        if c[6] < -0.35 and 0.03 < dark.mean() < 0.97 and (best is None or left < best[0]):
            best = (left, c)
    if best is None or -best[1][6] < 3 * best[0]:
        return none
    # Sharper outline, and the step again without the pixels near it, which are half and half.
    c = best[1]
    fine = _masked_blur(luma, mask, 0.05 * ppm)
    disk = _disk(0.08 * ppm)
    for _ in range(4):
        rest = fine - basis @ c[:6].astype(np.float32)
        dark = _morph(_morph(rest < c[6] / 2, "open", 0.1 * ppm), "close", 0.1 * ppm)
        flat = dark.astype(np.uint8)
        away = (cv2.dilate(flat, disk) == cv2.erode(flat, disk)).ravel()[pick]
        side = dark.ravel()[pick]
        if min((away & side).sum(), (away & ~side).sum()) < 0.03 * len(pick):
            return none
        A = np.column_stack([a, side])[away]
        c = np.linalg.lstsq(A, fine.ravel()[pick][away].astype(float), rcond=None)[0]
    rest = fine - basis @ c[:6].astype(np.float32)
    raw = mask & (rest < c[6] / 2)
    wide = _disk(0.2 * ppm)
    beside = [mask & m & (cv2.dilate((~m).astype(np.uint8), wide) > 0) for m in (dark, ~dark)]
    # Two sides that differ but never meet are no shadow, nor is one full of holes.
    if (raw != (dark & mask)).sum() > 0.12 * mask.sum() or c[6] > -0.4:
        return none
    if min(m.sum() for m in beside) < 0.03 * ppm * mask.sum() ** 0.5:
        return none
    if np.median(rest[beside[1]]) - np.median(rest[beside[0]]) < -0.5 * c[6]:
        return none
    # The smooth gradient above swallows part of the step, so its size is read across the outline itself.
    clear = cv2.dilate(flat, disk) == cv2.erode(flat, disk)
    wide = _disk(0.35 * ppm)
    lit, shaded = (mask & clear & m & (cv2.dilate((~m).astype(np.uint8), wide) > 0) for m in (~dark, dark))
    if min(lit.sum(), shaded.sum()) < 100:
        return none
    step = np.median(L[lit], 0) - np.median(L[shaded], 0)
    if step[2] > step[0] + 0.05:
        return none
    # With the true step known the gradient can be freed of it, and the outline drawn once more.
    drop = float(step @ _LUMA)
    even = (fine + drop * dark).ravel()[pick][away].astype(float)
    c = np.linalg.lstsq(a[away], even, rcond=None)[0]
    rest = fine - basis @ c.astype(np.float32)
    dark = _morph(_morph(rest < -drop / 2, "open", 0.1 * ppm), "close", 0.1 * ppm)
    near = _blur(dark.astype(np.float32), 0.02 * ppm)
    return (dark[..., None] * step).astype(np.float32), mask & (near > 0.02) & (near < 0.98)


def _delight(
    L: np.ndarray, mask: np.ndarray, ppm: float, scale: float
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Remove light from log pixels. Returns (log pixels around their mean, mask, what was removed).

    Light on a flat wall is smooth, so only what varies slower than `scale` metres goes. A quadratic takes
    the bulk first: it follows a gradient to the edge of the area, where a blur alone would bend.
    """
    add, penumbra = _shadow(L, mask, ppm)
    L, mask = L + add, mask & ~penumbra
    basis = _smooth_basis(mask.shape)
    pick = np.flatnonzero(mask)[:: max(1, int(mask.sum()) // 40000)]
    a, b = basis.reshape(-1, 6)[pick].astype(float), L.reshape(-1, 3)[pick].astype(float)
    weight = np.ones(len(a))
    for _ in range(6):
        c = np.linalg.lstsq(a * weight[:, None], b * weight[:, None], rcond=None)[0]
        r = np.abs((b - a @ c) @ _LUMA)
        weight = 1 / np.sqrt(1 + (r / (1.5 * np.median(r) + 1e-6)) ** 2)
    smooth = (basis @ c).astype(np.float32)
    smooth += _masked_blur(L - smooth, mask, scale * ppm)
    mean = L[mask].mean(0)
    y = smooth[mask] @ _LUMA
    info = {
        "gradient": float(np.exp(np.percentile(y, 98) - np.percentile(y, 2))),
        "shadow": float(np.exp((add @ _LUMA).max())) if add.any() else 1.0,
    }
    return L - smooth + mean, mask, info


# --- several photos of one wall ------------------------------------------------------------------------


@dataclass
class Patch:
    """What several photos of a wall agree on. Pixels are still pixels of the reference photo's light."""

    image: np.ndarray
    ppm: float
    mask: np.ndarray  # where the wanted material is visible, unobstructed and flat
    confidence: np.ndarray  # 0 to 1: how many photos agree here
    box: tuple[int, int, int, int]  # the best clean rectangle: left, top, right, bottom in pixels
    used: list[int] = field(default_factory=list)  # which of the given photos could be aligned
    shift: list[float] = field(default_factory=list)  # metres each of them had to move, median
    sources: tuple[str, ...] = ()

    def crop(self) -> np.ndarray:
        x0, y0, x1, y1 = self.box
        return self.image[y0:y1, x0:x1]


def _detail(L: np.ndarray, small: float, large: float) -> np.ndarray:
    y = L @ _LUMA
    return _blur(y, small) - _blur(y, large)


def _align(ref: np.ndarray, img: np.ndarray, mask: np.ndarray, ppm: float, reach: float):
    """Homography from the reference to another elevation, by matching tiles of wall texture.

    Tiles outside `mask` are ignored in the fine steps: windows and mouldings lie in other planes and shift
    by parallax, so following them would blur the wall.
    """
    import cv2

    H = np.eye(3)
    h, w = ref.shape[:2]
    for tile, radius, ds, inside, least in (
        (3.0, reach, max(1, round(ppm / 25)), 0.0, 0.5),
        (1.6, reach / 4, max(1, round(ppm / 50)), 0.6, 0.35),
        (1.0, reach / 10, max(1, round(ppm / 100)), 0.8, 0.3),
        (1.0, reach / 20, max(1, round(ppm / 100)), 0.8, 0.3),
    ):
        p = ppm / ds
        size = (max(1, w // ds), max(1, h // ds))
        s = np.diag([ds, ds, 1.0])
        small = lambda x, size=size: cv2.resize(x, size, interpolation=cv2.INTER_AREA)  # noqa: E731
        moved = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        a = _detail(small(ref), 0.012 * p, 0.12 * p)
        b = _detail(small(moved), 0.012 * p, 0.12 * p)
        # Clamp the few strong edges, so that faint joints and stains count as much as a railing.
        lim = 3 * np.median(np.abs(a)) + 1e-6
        a, b = np.clip(a, -lim, lim), np.clip(b, -lim, lim)
        ok = small(mask.astype(np.float32))
        t = int(min(tile * p, min(size) * 0.35))
        r = max(2, min(int(math.ceil(radius * p)), (min(size) - t) // 2))
        if t < 12:
            continue
        src, dst = [], []
        for y in range(r, size[1] - t - r + 1, max(1, t // 2)):
            for x in range(r, size[0] - t - r + 1, max(1, t // 2)):
                if ok[y : y + t, x : x + t].mean() < inside:
                    continue
                q = a[y : y + t, x : x + t]
                c = cv2.matchTemplate(b[y - r : y + t + r, x - r : x + t + r], q, cv2.TM_CCOEFF_NORMED)
                j, i = np.unravel_index(int(np.argmax(c)), c.shape)
                if c[j, i] < least or i in (0, 2 * r) or j in (0, 2 * r):
                    continue
                e = [
                    (c[j, i + 1] - c[j, i - 1]) / (2 * (2 * c[j, i] - c[j, i + 1] - c[j, i - 1]) + 1e-9),
                    (c[j + 1, i] - c[j - 1, i]) / (2 * (2 * c[j, i] - c[j + 1, i] - c[j - 1, i]) + 1e-9),
                ]
                src.append([x + t / 2, y + t / 2])
                dst.append([x + t / 2 + i - r + e[0], y + t / 2 + j - r + e[1]])
        if len(src) < 4:
            continue
        src, dst = np.array(src), np.array(dst)
        spread = np.ptp(src, 0)
        if len(src) >= 8 and spread.min() > t:
            cv2.setRNGSeed(1)
            G, good = cv2.findHomography(src, dst, cv2.RANSAC, max(1.0, 0.02 * p))
            if G is None or good.sum() < 6:
                continue
        else:  # too little spread for perspective
            G = np.eye(3)
            G[:2, 2] = np.median(dst - src, 0)
        H = H @ (s @ G @ np.linalg.inv(s))
        H /= H[2, 2]
    moved = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    a, b = _detail(ref, 0.015 * ppm, 0.12 * ppm)[mask], _detail(moved, 0.015 * ppm, 0.12 * ppm)[mask]
    lim = 3 * np.median(np.abs(a)) + 1e-6
    a, b = np.clip(a, -lim, lim), np.clip(b, -lim, lim)
    return H, float(np.corrcoef(a, b)[0, 1]) if len(a) > 99 and a.std() > 0 and b.std() > 0 else 0.0


def _tilt(L: np.ndarray, ppm: float) -> np.ndarray:
    """How far horizontals and verticals of a building lean in an elevation: slopes at centre and per pixel.

    Rows (horizontal, vertical); columns (slope at the centre, change along the other axis).
    """
    y = _blur(L @ _LUMA, 0.015 * ppm)
    gx, gy = y[1:-1, 2:] - y[1:-1, :-2], y[2:, 1:-1] - y[:-2, 1:-1]
    h, w = gx.shape
    out = np.zeros((2, 2))
    for i, (along, across) in enumerate(((gx, gy), (gy, gx))):
        strong = np.abs(across)
        sel = (strong > np.percentile(strong[::4, ::4], 90)) & (np.abs(along) < 0.08 * strong)
        r, c = np.nonzero(sel)
        if len(r) < 500:
            continue
        slope = -along[r, c] / across[r, c]
        t = (r - h / 2) if i == 0 else (c - w / 2)
        a = np.column_stack([np.ones(len(t)), t])
        weight = np.ones(len(t))
        for _ in range(12):
            k = weight * strong[r, c]
            fit = np.linalg.lstsq(a * k[:, None], slope * k, rcond=None)[0]
            e = np.abs(slope - a @ fit)
            weight = 1 / (1 + (e / (np.median(e) + 1e-6)) ** 2)
        out[i] = fit
    return out


def _level(img: np.ndarray, tilt: np.ndarray) -> np.ndarray:
    """Straighten small leans, so that courses run along pixel rows."""
    import cv2

    h, w = img.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    dx, dy = x - w / 2, y - h / 2
    mx = x + dy * (tilt[1, 0] + tilt[1, 1] * dx)
    my = y + dx * (tilt[0, 0] + tilt[0, 1] * dy)
    return cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderValue=0)


def _poisson(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """The image whose forward differences are nearest to these, mean zero."""
    from scipy.fft import dctn, idctn

    div = np.zeros_like(gx)
    div[:, :-1] += gx[:, :-1]
    div[:, 1:] -= gx[:, :-1]
    div[:-1] += gy[:-1]
    div[1:] -= gy[:-1]
    h, w = div.shape
    lam = 2 * np.cos(np.pi * np.arange(h) / h)[:, None] + 2 * np.cos(np.pi * np.arange(w) / w)[None] - 4
    lam[0, 0] = 1
    f = dctn(div, type=2, norm="ortho", workers=-1) / lam.astype(np.float32)
    f[0, 0] = 0
    return idctn(f, type=2, norm="ortho", workers=-1)


def _median(stack: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Median over the first axis of the valid entries; of two, the one nearer zero; of none, zero."""
    n = valid.sum(0)
    s = np.sort(np.where(valid, stack, np.inf), 0)
    lo, hi = np.maximum(n - 1, 0) // 2, np.minimum(n // 2, len(stack) - 1)
    a, b = np.take_along_axis(s, lo[None], 0)[0], np.take_along_axis(s, hi[None], 0)[0]
    a, b = np.where(n > 0, a, 0), np.where(n > 0, b, 0)
    return np.where(n == 2, np.where(np.abs(a) < np.abs(b), a, b), (a + b) / 2)


def _consensus(logs: list[np.ndarray], valid: list[np.ndarray], ppm: float) -> tuple[np.ndarray, np.ndarray]:
    """What the photos agree on, and the share of them that does.

    A person, a car, a shadow's edge or a reflection makes gradients in one photo; the wall makes the same
    ones in all. So the median of the gradients is the wall, whatever the light in each photo was. The sum
    of small errors would drift over metres, so the slowest variations come from the median brightness.
    """
    ok = np.stack(valid)
    seen = ok.any(0)
    out = np.empty_like(logs[0])
    wide = 0.75 * ppm
    both = ok.all(0) if ok.all(0).mean() > 0.02 else seen
    lead = [np.median((L - logs[0])[both][::7], 0) for L in logs]
    right, down = np.zeros_like(ok), np.zeros_like(ok)
    right[:, :, :-1], down[:, :-1] = ok[:, :, 1:] & ok[:, :, :-1], ok[:, 1:] & ok[:, :-1]
    level = []
    for c in range(3):
        s = np.stack([L[..., c] - k[c] for L, k in zip(logs, lead, strict=True)])
        gx = np.diff(s, axis=2, append=s[:, :, -1:])
        gy = np.diff(s, axis=1, append=s[:, -1:])
        fine = _poisson(_median(gx, right), _median(gy, down))
        # For two photos the shadowless level is the brighter one; `_median` picks by size, so shift it.
        base = _median(s - s.max(0), ok) + s.max(0)
        out[..., c] = fine + _masked_blur(np.where(seen, base - fine, 0).astype(np.float32), seen, wide)
        level.append(s)
    y = out @ _LUMA
    agree = np.zeros(seen.shape, np.float32)
    for i in range(len(logs)):
        d = sum(level[c][i] * _LUMA[c] for c in range(3)) - y
        d -= _masked_blur(d.astype(np.float32), ok[i], 0.25 * ppm)
        agree += ok[i] & (np.abs(_blur(d.astype(np.float32), 0.01 * ppm)) < 0.12)
    return out, agree / len(logs)


def _same_material(
    L: np.ndarray, like: np.ndarray, seen: np.ndarray, ppm: float, narrow: float
) -> np.ndarray:
    """Where the picture shows flat wall in the colour of the sample."""
    y = L @ _LUMA
    f = np.stack([_blur(y, 0.02 * ppm), L[..., 0] - L[..., 1], L[..., 2] - L[..., 1]], -1)
    f[..., 1:] = _blur(f[..., 1:], 0.03 * ppm)
    rough = np.sqrt(np.maximum(_blur((y - _blur(y, 0.05 * ppm)) ** 2, 0.03 * ppm), 0))
    pick = f[like]
    mid = np.median(pick, 0)
    mad = 1.48 * np.median(np.abs(pick - mid), 0)
    # Light varies over a wall: brightness is compared with its own surroundings, widely.
    lim = np.maximum(mad * [4, 5, 5], [0.35, 0.1, 0.14])
    good = seen & (np.abs(f - mid) < lim).all(-1)
    good &= rough < max(2.5 * float(np.median(rough[like])), 0.04)
    good = _morph(good, "close", 0.012 * ppm) & seen
    good = _fill(good, 0.04 * ppm**2)
    return _fill(_morph(good, "open", narrow / 2 * ppm), 0.04 * ppm**2)


def _fill(mask: np.ndarray, area: float) -> np.ndarray:
    """Close enclosed holes up to an area in pixels: a stain or a chipped joint belongs to the wall."""
    import cv2

    n, label, stats, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8), connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] <= area
    small[0] = False
    return mask | small[label]


def _best_box(mask: np.ndarray, score: np.ndarray, ppm: float) -> tuple[int, int, int, int]:
    """The rectangle inside the mask with the most trusted area, no thinner than a fifth of its length."""
    import cv2

    k = max(1, round(ppm / 25))
    h, w = mask.shape[0] // k, mask.shape[1] // k
    if min(h, w) < 1 or not mask.any():
        return (0, 0, mask.shape[1], mask.shape[0])
    m = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.98
    total = np.zeros((h + 1, w + 1))
    total[1:, 1:] = (
        cv2.resize(score.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA).cumsum(0).cumsum(1)
    )
    height, best, box = np.zeros(w, int), 0.0, (0, 0, w, h)
    for y in range(h):
        height = np.where(m[y], height + 1, 0)
        stack: list[tuple[int, int]] = []
        for x in range(w + 1):
            now, start = int(height[x]) if x < w else 0, x
            while stack and stack[-1][1] >= now:
                start, tall = stack.pop()
                a, b = y + 1 - tall, y + 1
                if tall and min(tall, x - start) * 5 >= max(tall, x - start):
                    s = total[b, x] - total[a, x] - total[b, start] + total[a, start]
                    if s > best:
                        best, box = s, (start, a, x, b)
            stack.append((start, now))
    return tuple(int(v * k) for v in box)


def clean_patch(
    images: list[np.ndarray] | np.ndarray,
    ppm: float,
    *,
    like: tuple[float, float, float, float] | None = None,
    reach: float = 1.0,
    level: bool = True,
    narrow: float = 0.3,
    sources: tuple[str, ...] = (),
) -> Patch:
    """Combine elevations of the same area of a wall into one without people, cars, shadows and flare.

    `images` are rectified photos of the same rectangle at `ppm`; they are aligned to the first by matching
    wall texture, up to `reach` metres. `like` is a sample of the wanted material as (left, bottom, right,
    top) in metres from the lower left corner; without it the most common colour is taken. Areas thinner
    than `narrow` metres are left out of the mask. Photos that cannot be aligned are dropped, see `used`.
    """
    import cv2

    images = [images] if isinstance(images, np.ndarray) else list(images)
    if not images or any(i.shape != images[0].shape for i in images):
        raise AgentMapError("clean_patch needs one or more pictures of the same area and size")
    if level:
        first = _log(images[0])
        images = [_level(images[0], _tilt(first, ppm)), *images[1:]]
    h, w = images[0].shape[:2]
    logs, valid = [], []

    def usable(im):  # neither outside the picture nor burnt out, with a margin for flare around it
        burnt = _blur((im.max(-1) > 250).astype(np.float32), 0.03 * ppm) > 0.02
        return (im.max(-1) > 2) & ~burnt

    ref = _log(images[0])
    logs.append(ref)
    valid.append(usable(images[0]))
    sample = np.zeros((h, w), bool)
    if like is not None:
        x0, y0, x1, y1 = (round(v * ppm) for v in like)
        sample[max(0, h - y1) : max(0, h - y0), max(0, x0) : max(0, x1)] = True
        if sample.sum() < 50:
            raise AgentMapError(f"the sample {like} lies outside the picture of {w / ppm:g} x {h / ppm:g} m")
    else:
        sample = _dominant(ref, valid[0], ppm)
    flat = _same_material(ref, sample, valid[0], ppm, narrow)
    used, shift = [0], [0.0]
    for i, im in enumerate(images[1:], 1):
        L = _log(im)
        H, match = _align(ref, L, flat, ppm, reach)
        corners = np.array([[[0, 0], [w, 0], [w, h], [0, h], [w / 2, h / 2]]], float)
        moved = np.linalg.norm(cv2.perspectiveTransform(corners, H) - corners, axis=-1)[0] / ppm
        if match < 0.1 or moved.max() > 3 * reach:
            continue
        how = dict(dsize=(w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        logs.append(cv2.warpPerspective(L, H, **how, borderValue=(-10, -10, -10)))
        ok = cv2.warpPerspective(usable(im).astype(np.float32), H, **how, borderValue=0)
        valid.append(ok > 0.99)
        used.append(i)
        shift.append(float(np.median(moved)))
    if len(logs) > 1:
        L, share = _consensus(logs, valid, ppm)
        need = 0.5 if len(logs) > 2 else 0.99
        sure = _blur(share, 0.02 * ppm) >= need - 0.01
    else:
        L, share, sure = ref, valid[0] * 0.5, valid[0]
    mask = _same_material(L, sample & flat if (sample & flat).any() else sample, sure, ppm, narrow)
    image = _bytes(_encode(np.exp(L)))
    return Patch(image, ppm, mask, share, _best_box(mask, share, ppm), used, shift, tuple(sources))


def _dominant(L: np.ndarray, ok: np.ndarray, ppm: float) -> np.ndarray:
    """Pixels around the most common colour, by the peak of a smoothed three-way histogram."""
    from scipy.ndimage import gaussian_filter

    s = _blur(L, 0.02 * ppm)
    f = np.stack([s @ _LUMA, s[..., 0] - s[..., 1], s[..., 2] - s[..., 1]], -1)
    step = np.array([0.12, 0.05, 0.05])
    lo = np.array([-8.0, -1.5, -2.5])
    n = np.array([70, 70, 90])
    q = np.clip(((f - lo) / step).astype(int), 0, n - 1)
    hist = np.bincount(np.ravel_multi_index(q[ok].T, n), minlength=n.prod()).reshape(n).astype(float)
    peak = np.array(np.unravel_index(int(np.argmax(gaussian_filter(hist, 1))), n))
    near = ok & (np.abs(q - peak) <= [2, 1, 1]).all(-1)
    return near if near.any() else ok


# --- the colour of a small part ------------------------------------------------------------------------


@dataclass(frozen=True)
class Swatch:
    """The colour of a part under neutral light. `error` is one sigma, relative, of linear reflectance."""

    color: tuple[float, float, float]  # sRGB 0 to 1, ready for `Material.color`
    linear: tuple[float, float, float]
    error: float
    share: float  # of the pixels that agree with it
    fact: Fact


def pick_color(
    image: np.ndarray,
    box: tuple[int, int, int, int] | None = None,
    *,
    mask: np.ndarray | None = None,
    light: Gain | None = None,
    kind: str | None = None,
    sources: tuple[str, ...] = (),
) -> Swatch:
    """The colour of a shutter, awning, door or railing from a few pixels of a photo.

    `box` is left, top, right, bottom in pixels. Takes the most common hue, and of that the lit part, so
    gaps between slats, reflections and a bit of wall in the box do not count. `light` from `gain` on a
    known surface beside it in the same photo and the same light turns brightness into reflectance; without
    it `kind` gives the usual range, and without both the error says that exposure is unknown.
    """
    from scipy.ndimage import gaussian_filter, gaussian_filter1d

    x0, y0, x1, y1 = box or (0, 0, image.shape[1], image.shape[0])
    p = image[max(y0, 0) : y1, max(x0, 0) : x1, :3]
    keep = np.ones(p.shape[:2], bool) if mask is None else mask[max(y0, 0) : y1, max(x0, 0) : x1].astype(bool)
    keep = keep & (p.max(-1) < 252) & (p.max(-1) > 3)
    if keep.sum() < 9:
        raise AgentMapError(
            f"only {int(keep.sum())} usable pixels in {box}: burnt out, black or outside the picture"
        )
    L = _log(p)[keep].astype(float)
    y = L @ _LUMA
    ratio = np.stack([L[:, 0] - L[:, 1], L[:, 2] - L[:, 1]], -1)
    trust = np.exp(np.clip(y - np.median(y), -3, 1))  # dark pixels hardly know their hue
    q = np.clip(((ratio + 4) / 0.1).astype(int), 0, 79)
    hist = np.zeros((80, 80))
    np.add.at(hist, (q[:, 0], q[:, 1]), trust)
    peak = (
        np.array(np.unravel_index(int(np.argmax(gaussian_filter(hist, 1.0))), hist.shape)) + 0.5
    ) * 0.1 - 4
    for width in (0.35, 0.25, 0.25, 0.25):
        near = np.linalg.norm(ratio - peak, axis=1) < width
        if near.any():
            peak = np.average(ratio[near], axis=0, weights=trust[near])
    if near.sum() < 5:
        near = np.ones(len(y), bool)
    bins = np.arange(-10, 0.6, 0.04)
    h = gaussian_filter1d(np.histogram(y[near], bins)[0].astype(float), 2.5)
    top = [i for i in range(1, len(h) - 1) if h[i] >= h[i - 1] and h[i] > h[i + 1] and h[i] > 0.4 * h.max()]
    mids = (bins[1:] + bins[:-1]) / 2
    lit, main = mids[top[-1] if top else int(np.argmax(h))], mids[int(np.argmax(h))]
    core = near & (np.abs(y - lit) < 0.2)
    if core.sum() < 5:
        core = near
    value = np.median(L[core], 0)
    if light is None and kind:
        light = gain(_bytes(_encode(np.exp(value)))[None], kind)
    light = light or Gain()
    # Neighbouring pixels are not independent; a ninth of them is a sober count.
    noise = float(np.std(y[core])) / math.sqrt(max(core.sum() / 9, 1))
    share = float(core.sum() / keep.sum())
    # A box full of other things may have named the wrong one, and a part hardly ever faces the light
    # exactly as the reference does: 10 percent for that.
    doubt = math.hypot(0.1, 0.4 * (1 - min(1.0, 2 * share)))
    error = math.sqrt(light.error**2 + light.tint_error**2 + noise**2 + ((lit - main) / 2) ** 2 + doubt**2)
    linear = light.apply(np.exp(value))
    clipped = (
        " Brighter than a white surface could be: the part is in stronger light." if linear.max() > 1 else ""
    )
    linear = np.clip(linear, 0, 1)
    note = f"{int(core.sum())} pixels, {100 * share:.0f} percent of the area; {light.fact.note}; reflectance good to {100 * error:.0f} percent.{clipped}"
    fact = _fact(light.fact.evidence, dict.fromkeys((*sources, *light.fact.sources)), note)
    color = tuple(float(v) for v in _encode(linear))
    return Swatch(color, tuple(map(float, linear)), error, share, fact)


# --- a repeating texture from a patch ------------------------------------------------------------------


def _joints(L: np.ndarray, mask: np.ndarray, ppm: float) -> tuple[np.ndarray, np.ndarray]:
    """Rows where a dark or light line runs across the material: (positions, strengths in sigmas)."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d

    y = L @ _LUMA
    d = _masked_blur(y, mask, 0.008 * ppm) - _masked_blur(y, mask, 0.03 * ppm)
    inner = _morph(mask, "erode", 0.05 * ppm)
    n = inner.sum(1)
    rows = np.where(n > 0.2 * max(n.max(), 1), (d * inner).sum(1) / np.maximum(n, 1), 0)
    rows = gaussian_filter1d(np.abs(rows), 0.004 * ppm)
    noise = 1.48 * np.median(np.abs(rows[rows > 0] - np.median(rows[rows > 0]))) if (rows > 0).any() else 0
    if noise <= 0:
        return np.zeros(0, int), np.zeros(0)
    z = (rows - np.median(rows[rows > 0])) / noise
    peak = np.flatnonzero((z == maximum_filter1d(z, max(3, round(0.05 * ppm)))) & (z > 4))
    return peak, z[peak]


def _period(L: np.ndarray, mask: np.ndarray, ppm: float, axis: int) -> float | None:
    """The spacing in pixels of a pattern that repeats along an axis, such as brick courses."""
    y = L @ _LUMA
    d = np.where(mask, _masked_blur(y, mask, 0.004 * ppm) - _masked_blur(y, mask, 0.06 * ppm), 0)
    n = d.shape[axis]
    F = np.abs(np.fft.rfft(d, 2 * n, axis=axis)) ** 2
    G = np.abs(np.fft.rfft(mask.astype(np.float32), 2 * n, axis=axis)) ** 2
    a = np.fft.irfft(F.sum(1 - axis))[: n // 3] / np.maximum(np.fft.irfft(G.sum(1 - axis))[: n // 3], 1)
    a = a / max(a[0], 1e-12)
    lo = max(3, round(0.04 * ppm))
    peaks = [i for i in range(lo, len(a) - 1) if a[i] > a[i - 1] and a[i] >= a[i + 1] and a[i] > 0.3]
    if not peaks:
        return None
    best = max(a[i] for i in peaks)
    first = next(i for i in peaks if a[i] > 0.75 * best)
    # Later repeats measure the same spacing more finely.
    k, spacing = 1, float(first)
    while (k + 1) * spacing < len(a) - 2 and k < 12:
        g = (k + 1) * spacing
        w = max(1, round(0.15 * first))
        at = int(round(g)) - w + int(np.argmax(a[int(round(g)) - w : int(round(g)) + w + 1]))
        if at + 1 >= len(a) or a[at] < 0.2:
            break
        k, spacing = k + 1, at / (k + 1)
    return spacing


def _path(cost: np.ndarray) -> np.ndarray:
    """The cheapest way from the first to the last row, moving at most one column per row."""
    from scipy.ndimage import minimum_filter1d

    total = cost.astype(np.float64).copy()
    for r in range(1, len(total)):
        total[r] += minimum_filter1d(total[r - 1], 3, mode="constant", cval=np.inf)
    out = np.empty(len(total), int)
    out[-1] = int(np.argmin(total[-1]))
    for r in range(len(total) - 2, -1, -1):
        a = max(0, out[r + 1] - 1)
        out[r] = a + int(np.argmin(total[r, a : out[r + 1] + 2]))
    return out


def _quilt(
    src: np.ndarray,
    mask: np.ndarray,
    shape: tuple[int, int],
    block: tuple[int, int],
    rng: np.random.Generator,
    pitch: float | None = None,
    phase: float = 0.0,
) -> np.ndarray:
    """A texture on a torus, sewn from blocks of the source along the cheapest cuts (Efros and Freeman).

    The last blocks also overlap the first ones, so it repeats without a seam. With `pitch`, a block may
    only come from a height that differs by whole multiples of it, which keeps courses in line. Fine detail
    changes hands over a pixel, slow variation over the whole overlap, so nothing blurs and nothing steps.
    """
    import cv2

    H, W = shape
    bh, bw = block
    ov = (max(3, bh // 4), max(3, bw // 4))
    ny, nx = max(2, math.ceil(H / (bh - ov[0]))), max(2, math.ceil(W / (bw - ov[1])))
    ys, xs = np.round(np.arange(ny) * H / ny).astype(int), np.round(np.arange(nx) * W / nx).astype(int)
    bh, bw = min(bh, math.ceil(H / ny) + ov[0]), min(bw, math.ceil(W / nx) + ov[1])
    fits = cv2.boxFilter(mask.astype(np.float32), -1, (bw, bh), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    fits = fits[: mask.shape[0] - bh + 1, : mask.shape[1] - bw + 1] > 1 - 0.5 / (bh * bw)
    if not fits.any():
        raise AgentMapError("no block of the material fits into the clean area")
    fill = np.where(mask[..., None], src, 0).astype(np.float32)
    slow = _masked_blur(src, mask, min(ov) / 3).astype(np.float32)
    out_low, out_high = np.zeros((H, W, 3), np.float32), np.zeros((H, W, 3), np.float32)
    done = np.zeros((H, W), bool)
    used = np.zeros(fits.shape, np.float32)
    sigma = float(np.std(fill[mask], 0).mean()) + 1e-6
    # What stands out is what the eye finds again in every repeat, so such spots are taken last.
    odd = ((slow - src[mask].mean(0)) ** 2).sum(-1)
    odd = np.maximum(odd / (np.median(odd[mask]) + 1e-9) - 6, 0) * mask
    odd = cv2.boxFilter(odd.astype(np.float32), -1, (bw, bh), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    used += np.minimum(odd[: fits.shape[0], : fits.shape[1]], 8)
    gy = np.arange(fits.shape[0])
    for i, y0 in enumerate(ys):
        turn = int(rng.integers(0, W)) if i else 0  # staggered blocks: cuts never line up across the tile
        ok = fits
        if pitch:
            off = np.abs((gy - phase - y0 + pitch / 2) % pitch - pitch / 2)
            for tol in (1, 3, pitch):
                ok = fits & (off <= tol)[:, None]
                if ok.any():
                    break
        for j, x0 in enumerate(xs):
            iy, ix = (y0 + np.arange(bh)) % H, (x0 + turn + np.arange(bw)) % W
            at = np.ix_(iy, ix)
            have = done[at]
            now = out_low[at] + out_high[at]
            cost = np.zeros(fits.shape, np.float32)
            if have.any():
                m = np.repeat(have[..., None], 3, -1).astype(np.float32)
                cost = cv2.matchTemplate(
                    fill, np.where(have[..., None], now, 0).astype(np.float32), cv2.TM_SQDIFF, mask=m
                )
                cost = np.maximum(cost, 0) / (3 * have.sum())
            cost = np.where(ok, cost + sigma**2 * (0.02 + used), np.inf)
            good = np.flatnonzero(cost.ravel() <= cost.min() * (1.1 if have.any() else 1.0) + 1e-12)
            sy, sx = np.unravel_index(int(good[rng.integers(0, len(good))]), cost.shape)
            # Taking the same spot twice is what makes a repeat visible.
            tall = np.clip(1 - np.abs(np.arange(fits.shape[0]) - sy) / bh, 0, 1)
            wide = np.clip(1 - np.abs(np.arange(fits.shape[1]) - sx) / bw, 0, 1)
            used += 4 * np.outer(tall, wide).astype(np.float32)
            new, new_low = fill[sy : sy + bh, sx : sx + bw], slow[sy : sy + bh, sx : sx + bw]
            e = ((new - now) ** 2).sum(-1) + 1e-3 * sigma**2
            take, soft = np.ones((bh, bw), bool), np.ones((bh, bw), np.float32)
            r, c = np.arange(bh)[:, None], np.arange(bw)[None]
            ramp = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))  # noqa: E731
            if j > 0:
                take &= c >= _path(e[:, : ov[1]])[:, None]
                soft = soft * ramp((c + 0.5) / ov[1])
            if j == nx - 1:
                n = max(3, bw - (int(xs[0] + W) - x0))
                take &= c < bw - n + _path(e[:, bw - n :])[:, None]
                soft = soft * ramp((bw - c - 0.5) / n)
            if i > 0:
                take &= r >= _path(e[: ov[0]].T)[None]
                soft = soft * ramp((r + 0.5) / ov[0])
            if i == ny - 1:
                n = max(3, bh - (H - y0))
                take &= r < bh - n + _path(e[bh - n :].T)[None]
                soft = soft * ramp((bh - r - 0.5) / n)
            soft = np.where(have, soft, 1.0)[..., None]
            hard = np.where(have, cv2.GaussianBlur(take.astype(np.float32), (0, 0), 0.6), 1.0)[..., None]
            out_low[at] = out_low[at] * (1 - soft) + new_low * soft
            out_high[at] = out_high[at] * (1 - hard) + (new - new_low) * hard
            done[at] = True
    return out_low + out_high


def from_patch(
    image: np.ndarray | Patch,
    ppm: float | None = None,
    name: str = "wall",
    *,
    kind: str = "limestone",
    size: tuple[float, float] | None = None,
    mask: np.ndarray | None = None,
    light: Gain | None = None,
    even: float = 1.2,
    courses: bool | None = None,
    texel: float | None = None,
    grain: bool = True,
    relief: float | None = None,
    sources: tuple[str, ...] = (),
    seed: int = 0,
) -> Material:
    """A repeating material from a photo of a wall in true scale.

    `image` is a rectified picture with `ppm`, or a `Patch`. `size` is the repeat wanted in metres; it is
    adjusted to whole courses, see `Material.size`. `light` comes from `gain`; without it the brightness is
    assumed from `kind` and the note says so. Variation slower than `even` metres is taken for light and
    removed, faster variation is kept as the colour of the wall. `courses` keeps horizontal joints in line;
    None looks for them. Height is read from dark detail and never exceeds `relief` metres. Below the
    photo's resolution, at `texel` pixels per metre, `grain` adds the usual texture of the kind.
    """
    import cv2

    k = _kind(kind)
    if isinstance(image, Patch):
        mask = image.mask if mask is None else mask
        ppm, sources = ppm or image.ppm, (*image.sources, *sources)
        image = image.image
    if not ppm or ppm <= 0:
        raise AgentMapError("the scale is needed: ppm, pixels per metre")
    image = np.asarray(image)[..., :3]
    mask = np.ones(image.shape[:2], bool) if mask is None else np.asarray(mask, bool)
    if mask.shape != image.shape[:2] or mask.sum() < 1024:
        raise AgentMapError(f"too little clean material: {int(mask.sum())} pixels")
    r, c = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    cut = np.s_[r[0] : r[-1] + 1, c[0] : c[-1] + 1]
    image, mask = image[cut], mask[cut]
    rng = np.random.default_rng(seed)
    L, mask, removed = _delight(_log(image), mask, ppm, even)
    if mask.sum() < 1024:
        raise AgentMapError("too little clean material is left beside the edge of a shadow")
    if light is None:  # read from the evened picture, so that a shadow in it does not count
        light = gain(_encode(np.exp(L[mask][:: max(1, int(mask.sum()) // 100000)])), kind, sources=sources)

    # Regular courses fix the repeat; irregular ones only allow whole bands between two joints.
    pitch, phase, spacing = None, 0.0, None
    if courses is not False:
        pitch = _period(L, mask, ppm, 0)
        spacing = _period(L, mask, ppm, 1) if pitch else None
        rows, strength = _joints(L, mask, ppm)
        if pitch:
            phase = float(rows[np.argmax(strength)]) if len(rows) else 0.0
        elif len(rows) >= 2:
            pitch, phase = _band(rows, strength, mask)
        if courses and not pitch:
            raise AgentMapError("no horizontal joints were found; leave out `courses` or set it to False")
    block = _block(mask, pitch)
    want = size or (max(2.5 * block[1] / ppm, 1.0), max(2.0 * block[0] / ppm, 1.0))
    H, W = round(want[1] * ppm), round(want[0] * ppm)
    if pitch:
        H = max(1, round(H / pitch)) * pitch
    if spacing:
        W = max(2, round(W / spacing)) * spacing
    H, W = max(16, round(H)), max(16, round(W))
    tile = _quilt(L, mask, (H, W), (min(block[0], H), min(block[1], W)), rng, pitch, phase)

    # To the output grid; what the photo could not show is added, not invented as if seen.
    metres = (W / ppm, H / ppm)
    out = max(ppm, min(256.0, 2048 / max(metres))) if texel is None else float(texel)
    shape = (max(16, round(metres[1] * out)), max(16, round(metres[0] * out)))
    if shape != (H, W):
        pad = 8
        big = np.pad(tile, [(pad, pad), (pad, pad), (0, 0)], "wrap")
        gx = (np.arange(shape[1]) + 0.5) * W / shape[1] - 0.5 + pad
        gy = (np.arange(shape[0]) + 0.5) * H / shape[0] - 0.5 + pad
        mx, my = np.meshgrid(gx.astype(np.float32), gy.astype(np.float32))
        tile = cv2.remap(big, mx, my, cv2.INTER_CUBIC)
        out = shape[0] / metres[1]
    deep = k.relief if relief is None else relief
    height = _height(tile, out, deep)
    added = ""
    if grain and out > 1.2 * ppm:
        fine = _noise(shape, out, k.grain[0], rng, slope=2.5)
        fine = fine - _blur(fine, 0.6 * out / ppm, wrap=True)
        fine /= fine.std() + 1e-9
        tile = tile + (fine * k.grain[1])[..., None]
        height = height + fine * 0.12 * k.relief
        added = f"; grain finer than {1000 / ppm:.0f} mm is procedural"
    lum = tile @ _LUMA
    rough = k.roughness + 0.25 * np.clip(_blur(lum, 0.004 * out, True) - lum.mean(), -0.3, 0.3) * -1
    linear = np.exp(tile)
    linear = linear / linear.mean((0, 1)) * light.apply(np.exp(L[mask]).mean(0))
    note = (
        f"photo at {ppm:g} px/m, light variation of {removed['gradient']:.2f}x"
        + (f" and a cast shadow of {removed['shadow']:.1f}x" if removed["shadow"] > 1 else "")
        + f" removed; {light.fact.note}; relief up to {1000 * deep:.1f} mm estimated from dark detail, "
        f"roughness {k.roughness:g} usual for {kind}{added}"
    )
    fact = _fact("derived", dict.fromkeys((*sources, *light.fact.sources)), note)
    return replace(
        _material(name, linear, height, rough, k.metallic, out, metres, fact),
        pictures=tuple(dict.fromkeys(sources)),
    )


def _band(rows: np.ndarray, strength: np.ndarray, mask: np.ndarray) -> tuple[float | None, float]:
    """The tallest band between two clear joints that some block of the mask still covers."""
    best, out = 0.0, (None, 0.0)
    full = mask.sum(1)
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            share = full[a:b].min() / max(full.max(), 1)
            s = (b - a) * min(strength[i], strength[j], 12.0) ** 0.25 * share
            if s > best and b - a >= 16:
                best, out = s, (float(b - a), float(a))
    return out


def _block(mask: np.ndarray, pitch: float | None) -> tuple[int, int]:
    """The largest block that still finds enough different places in the clean area."""
    import cv2

    h, w = mask.shape
    m = mask.astype(np.float32)
    best = None
    for tall in (1.0, 0.75, 0.55, 0.4, 0.3, 0.2, 0.12, 0.07):
        for wide in (0.9, 0.7, 0.55, 0.4, 0.3, 0.2, 0.12, 0.07):
            side = min(h, w)
            bh, bw = int(side * tall), int(side * wide)
            if min(bh, bw) < 12 or max(bh, bw) > 2.5 * min(bh, bw):
                continue
            f = cv2.boxFilter(m, -1, (bw, bh), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
            n = float((f[: h - bh + 1, : w - bw + 1] > 1 - 0.5 / (bh * bw)).sum())
            # Different places, counted in blocks shifted by an eighth.
            places = n / max(1, (bh // 8 if not pitch else 1) * (bw // 8))
            score = (bh * bw) ** 0.5 * min(1.0, places / 16) ** 0.7
            if n and (best is None or score > best[0]):
                best = (score, (bh, bw))
    if best is None:
        raise AgentMapError("the clean area is too small or too broken up to make a texture")
    return best[1]


# --- from fields to texture maps -----------------------------------------------------------------------


def _height(tile: np.ndarray, ppm: float, relief: float) -> np.ndarray:
    """Relief in metres from dark detail, kept small on purpose.

    Hollows are dark because less light gets in, which changes brightness and not hue: detail that also
    changes hue is a stain and stays flat. Weak detail makes weak relief.
    """
    y = tile @ _LUMA
    d = _blur(y, 0.002 * ppm, True) - _blur(y, 0.03 * ppm, True)
    hue = np.stack([tile[..., 0] - tile[..., 1], tile[..., 2] - tile[..., 1]], -1)
    hue = np.linalg.norm(_blur(hue, 0.004 * ppm, True) - _blur(hue, 0.03 * ppm, True), axis=-1)
    d = d * np.abs(d) / (np.abs(d) + hue + 1e-4)
    s = 1.48 * float(np.median(np.abs(d))) + 1e-6
    return (relief * min(1.0, s / 0.02) * np.clip(d / (4 * s), -1, 0.4)).astype(np.float32)


def _normal(height: np.ndarray, ppm: float, steepest: float = 3.0) -> np.ndarray:
    """Tangent-space normals of a repeating height field in metres; green points up."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * ppm / 2
    dy = (np.roll(height, 1, 0) - np.roll(height, -1, 0)) * ppm / 2
    s = np.hypot(dx, dy)
    k = np.minimum(1, steepest / np.maximum(s, 1e-9))
    n = np.stack([-dx * k, -dy * k, np.ones_like(dx)], -1)
    # Capping steep steps would leave the whole surface leaning; a repeating one is level on average.
    for _ in range(4):
        unit = n / np.linalg.norm(n, axis=-1, keepdims=True)
        n[..., :2] -= unit[..., :2].mean((0, 1)) / unit[..., 2].mean()
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def _open_sky(height: np.ndarray, ppm: float) -> np.ndarray:
    """Ambient occlusion: how deep a point lies below its surroundings, against their distance."""
    out = np.ones_like(height)
    for r in (0.004, 0.012, 0.036):
        if r * ppm >= 0.5:
            out *= 1 / (1 + 1.3 * np.maximum(_blur(height, r * ppm, True) - height, 0) / r)
    return out


def _material(name, linear, height, rough, metal, ppm, size, fact) -> Material:
    height = height.astype(np.float32)
    normal = _bytes(_normal(height, ppm) * 0.5 + 0.5)
    rough = np.clip(np.broadcast_to(rough, height.shape), 0.04, 1)
    metal = np.clip(np.broadcast_to(metal, height.shape), 0, 1)
    mean = linear.reshape(-1, 3).mean(0)
    return Material(
        name,
        tuple(float(v) for v in _encode(mean)),
        float(rough.mean()),
        float(metal.mean()),
        texture=_bytes(_encode(linear)),
        normal=normal,
        orm=_bytes(np.stack([_open_sky(height, ppm), rough, metal], -1)),
        size=(float(size[0]), float(size[1])),
        fact=fact,
    )


def _noise(
    shape, ppm, scale, rng, slope: float = 2.0, stretch: tuple[float, float] = (1.0, 1.0)
) -> np.ndarray:
    """Repeating noise with unit deviation. Features are about `scale` metres, `stretch`ed along u and v;
    a higher `slope` is smoother. Its look does not depend on the resolution."""
    h, w = shape
    fy = np.fft.fftfreq(h, 1 / ppm)[:, None] * scale * stretch[1]
    fx = np.fft.rfftfreq(w, 1 / ppm)[None] * scale * stretch[0]
    f = (1 + (2 * (fx * fx + fy * fy)) ** 2) ** (-slope / 4)
    f[0, 0] = 0
    n = np.fft.irfft2(np.fft.rfft2(rng.standard_normal(shape)) * f, shape)
    return (n / (n.std() + 1e-12)).astype(np.float32)


# --- procedural surfaces -------------------------------------------------------------------------------


class _Canvas:
    """A repeating rectangle in metres: x right, y up, one value per texel."""

    def __init__(self, size: tuple[float, float], ppm: float, seed: int):
        if min(size) <= 0 or ppm <= 0:
            raise AgentMapError(f"size {size} and ppm {ppm} must be above zero")
        self.w, self.h = float(size[0]), float(size[1])
        self.shape = (max(16, round(self.h * ppm)), max(16, round(self.w * ppm)))
        if max(self.shape) > 8192:
            raise AgentMapError(f"{self.shape[1]} x {self.shape[0]} texels is too large; lower ppm or size")
        self.ppm = self.shape[1] / self.w
        self.rng = np.random.default_rng(seed)
        x = (np.arange(self.shape[1]) + 0.5) * self.w / self.shape[1]
        y = self.h - (np.arange(self.shape[0]) + 0.5) * self.h / self.shape[0]
        self.x, self.y = np.meshgrid(x, y)

    def noise(self, scale: float, slope: float = 2.0, stretch=(1.0, 1.0)) -> np.ndarray:
        return _noise(self.shape, self.ppm, scale, self.rng, slope, stretch)

    def wobble(self, amount: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
        """Coordinates bent by a few millimetres, so that no edge is ruled with a ruler."""
        return self.x + amount * self.noise(scale, 3), self.y + amount * self.noise(scale, 3)

    def points(self, spacing: float) -> np.ndarray:
        """Evenly scattered points: a jittered grid that wraps around."""
        nx, ny = max(2, round(self.w / spacing)), max(2, round(self.h / spacing))
        i, j = np.meshgrid(np.arange(nx), np.arange(ny))
        p = np.stack([i, j], -1).reshape(-1, 2) + self.rng.random((nx * ny, 2)) * 0.9 + 0.05
        return p * [self.w / nx, self.h / ny]

    def cells(self, points: np.ndarray, k: int = 2, x=None, y=None) -> tuple[np.ndarray, np.ndarray]:
        """Distance to and index of the k nearest points, around the edges too."""
        from scipy.spatial import cKDTree

        x, y = self.x if x is None else x, self.y if y is None else y
        q = np.stack([x % self.w, y % self.h], -1).reshape(-1, 2)
        q = np.minimum(q, np.nextafter([self.w, self.h], 0))
        d, i = cKDTree(points, boxsize=[self.w, self.h]).query(q, k, workers=-1)
        return d.reshape(*self.shape, k).astype(np.float32), i.reshape(*self.shape, k)


@dataclass
class _Blocks:
    """Which block of a coursed bond each texel lies in, and where in it, in metres from its middle."""

    id: np.ndarray
    x: np.ndarray
    y: np.ndarray
    w: np.ndarray
    h: np.ndarray
    count: int

    @property
    def edge(self) -> np.ndarray:
        """Distance to the nearest edge of the block, joints counted half to each side."""
        return np.minimum(self.w / 2 - np.abs(self.x), self.h / 2 - np.abs(self.y))

    def each(self, values: np.ndarray) -> np.ndarray:
        return values[self.id]


def _lay(c: _Canvas, rows: list[tuple[float, list[float], float]], x=None, y=None) -> _Blocks:
    """Lay courses from the bottom: (height, block lengths that add up to the width, offset)."""
    x, y = (c.x if x is None else x), (c.y if y is None else y)
    y = y % c.h
    top = np.cumsum([r[0] for r in rows])
    top *= c.h / top[-1]
    row = np.minimum(np.searchsorted(top, y, side="right"), len(rows) - 1)
    out = {k: np.zeros(c.shape) for k in ("x", "y", "w", "h")}
    ident, base = np.zeros(c.shape, int), 0
    for i, (_, lengths, offset) in enumerate(rows):
        s = row == i
        ends = np.cumsum(lengths)
        ends *= c.w / ends[-1]
        starts = np.concatenate([[0], ends[:-1]])
        u = (x[s] - offset) % c.w
        k = np.minimum(np.searchsorted(ends, u, side="right"), len(ends) - 1)
        lo = top[i - 1] if i else 0.0
        out["x"][s], out["w"][s] = u - (starts[k] + ends[k]) / 2, (ends - starts)[k]
        out["y"][s], out["h"][s] = y[s] - (lo + top[i]) / 2, top[i] - lo
        ident[s] = base + k
        base += len(lengths)
    return _Blocks(ident, count=base, **out)


def _step(x, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _whole(size: tuple[float, float], unit: tuple[float, float], even: bool = False):
    """The nearest repeat that holds whole units, and how many; an even number of rows for staggered ones."""
    if min(unit) <= 0:
        raise AgentMapError(f"dimensions must be above zero, not {unit}")
    nx, ny = max(1, round(size[0] / unit[0])), max(1, round(size[1] / unit[1]))
    if even:
        ny = max(2, 2 * round(ny / 2))
    return (nx * unit[0], ny * unit[1]), nx, ny


def _drawn(
    name: str,
    kind: str,
    c: _Canvas,
    color: tuple[float, float, float] | Swatch | None,
    height: np.ndarray,
    tone: np.ndarray,
    what: str,
    *,
    rough: np.ndarray | float | None = None,
    metal: np.ndarray | float | None = None,
    joint: tuple[np.ndarray, tuple[float, float, float] | None] | None = None,
) -> Material:
    """Dress a height field: the colour of the faces averages exactly to `color`, joints have their own."""
    k = _kind(kind)
    if isinstance(color, Swatch):
        base, src, said = (
            np.array(color.linear),
            color.fact.sources,
            f"colour from evidence: {color.fact.note}",
        )
    elif color is None:
        base = np.array([k.tint[0], 1.0, k.tint[1]])
        base *= np.mean(k.albedo) / (base @ _LUMA)
        src, said = (), f"colour assumed from what is usual for {kind}"
    else:
        base, src, said = _linear(np.asarray(color, float)), (), "colour as given"
    tone = tone if tone.ndim == 3 else tone[..., None]
    linear = np.exp(tone) * np.ones(3)
    # An 8 bit texture clips at white; keep the brightest faces inside it.
    if joint is None:
        linear = linear / linear.mean((0, 1)) * base
    else:
        part, joint_color = joint
        share = part[..., None]
        face = linear / np.maximum((linear * (1 - share)).mean((0, 1)) / (1 - share).mean(), 1e-9) * base
        fill = base * 0.75 if joint_color is None else _linear(np.asarray(joint_color, float))
        linear = face * (1 - share) + fill * np.exp(0.5 * tone) * share
    fact = _fact("assumed", src, f"procedural {what}; {said}")
    rough = k.roughness if rough is None else rough
    metal = k.metallic if metal is None else metal
    return _material(name, linear, height, rough, metal, c.ppm, (c.w, c.h), fact)


def _tints(rng: np.random.Generator, n: int, light: float, hue: float) -> np.ndarray:
    """One log colour per block: some lighter or darker, some warmer or cooler."""
    a, b = (
        rng.standard_normal((n, 1)).clip(-2.5, 2.5) * light,
        rng.standard_normal((n, 1)).clip(-2.5, 2.5) * hue,
    )
    return (a + b * [1.0, 0.0, -1.0]).astype(np.float32)


Color = tuple[float, float, float] | Swatch | None


def ashlar(
    color: Color = None,
    *,
    course: float = 0.42,
    block: float = 1.0,
    joint: float = 0.004,
    mortar: tuple[float, float, float] | None = None,
    skin: Material | None = None,
    size: tuple[float, float] = (6.0, 4.2),
    ppm: float = 256,
    seed: int = 0,
    name: str = "ashlar",
) -> Material:
    """Dressed limestone in courses with fine joints. `skin`, a material made by `from_patch`, supplies the
    real variation of the stone; joints and grain are drawn, because photos rarely resolve them."""
    size, _, ny = _whole(size, (size[0], course), even=True)
    c = _Canvas(size, ppm, seed)
    n = max(2, round(size[0] / block))
    rows, last = [], 0.0
    for _ in range(ny):
        lengths = np.clip(1 + 0.16 * c.rng.standard_normal(n), 0.65, 1.4)
        # Break joint: at least a quarter of a block away from the course below.
        last += block * (0.5 + c.rng.uniform(-0.2, 0.2))
        rows.append((course, list(lengths * size[0] / lengths.sum()), last))
    b = _lay(c, rows, *c.wobble(0.0004, 0.05))
    edge = b.edge
    open_ = 1 - _step(edge, joint / 2, joint / 2 + 0.0015 + 0.5 / c.ppm)
    beds = c.noise(0.05, 1.6, (6, 1))
    grain = c.noise(0.004, 2.5)
    fossil = np.clip(c.noise(0.009, 3) - 2.1, 0, 1)
    vary = 1.0 if skin is None else 0.5
    tone = (
        b.each(_tints(c.rng, b.count, 0.045 * vary, 0.008 * vary))
        + (0.018 * beds + 0.035 * grain - 0.35 * fossil)[..., None]
    )
    if skin is not None:
        tone = tone + _skin(skin, c, b)
    tilt = c.rng.uniform(-0.0004, 0.0004, (b.count, 3))
    face = tilt[b.id, 0] + 2 * (tilt[b.id, 1] * b.x + tilt[b.id, 2] * b.y)
    face = face + 0.00006 * grain + 0.00015 * c.noise(0.06, 2.5) - 0.0008 * fossil
    height = np.where(open_ > 0, face * (1 - open_) - 0.0035 * open_, face)
    height = height - 0.0008 * np.exp(-np.maximum(edge - joint / 2, 0) / 0.002)
    what = f"ashlar: courses {course:g} m, blocks about {block:g} m, joints {1000 * joint:g} mm"
    if skin is not None:
        what += f"; variation of the stone from {skin.name!r}"
        if color is None:
            of = skin.fact or _fact("assumed", note=f"taken from {skin.name!r}")
            color = Swatch(skin.color, tuple(map(float, _linear(np.array(skin.color)))), 0.15, 1.0, of)
    out = _drawn(name, "limestone", c, color, height, tone, what, joint=(open_, mortar))
    if skin is not None:
        out.pictures = skin.pictures
    if skin is not None and skin.fact:
        out.fact = _fact(
            out.fact.evidence, dict.fromkeys((*out.fact.sources, *skin.fact.sources)), out.fact.note
        )
    return out


def _skin(skin: Material, c: _Canvas, b: _Blocks) -> np.ndarray:
    """The log colour variation of a measured material, a different piece of it on every block."""
    import cv2

    if not isinstance(skin.texture, np.ndarray):
        raise AgentMapError(f"material {skin.name!r} has no texture array to take the stone from")
    L = _log(skin.texture)
    L = L - L.mean((0, 1))
    h, w = L.shape[:2]
    pad = 2
    L = np.pad(L, [(pad, pad), (pad, pad), (0, 0)], "wrap")
    at = c.rng.random((b.count, 2)) * skin.size
    flip = np.where(c.rng.random(b.count) < 0.5, -1.0, 1.0)
    u = ((flip[b.id] * b.x + at[b.id, 0]) % skin.size[0]) / skin.size[0] * w - 0.5 + pad
    v = ((-b.y + at[b.id, 1]) % skin.size[1]) / skin.size[1] * h - 0.5 + pad
    return cv2.remap(L, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)


def brick(
    color: Color = None,
    *,
    bond: str = "flemish",
    unit: tuple[float, float, float] = (0.22, 0.105, 0.06),
    joint: float = 0.01,
    mortar: tuple[float, float, float] | None = (0.72, 0.68, 0.61),
    size: tuple[float, float] = (2.3, 2.1),
    ppm: float = 512,
    seed: int = 0,
    name: str = "brick",
) -> Material:
    """Brickwork. `unit` is length, width and height of a brick without joints in metres; `bond` is stretcher,
    header, english, flemish or stack."""
    long, short, tall = unit[0] + joint, unit[1] + joint, unit[2] + joint
    # (lengths of one repeat of the pattern, offset) for the two alternating courses
    pattern = {
        "stretcher": (([long], 0.0), ([long], long / 2)),
        "stack": (([long], 0.0), ([long], 0.0)),
        "header": (([short], 0.0), ([short], short / 2)),
        "english": (([long], 0.0), ([long / 2, long / 2], long / 4)),
        "flemish": (([long, short], 0.0), ([long, short], (long + short) / 2)),
    }
    if bond not in pattern:
        raise AgentMapError(f"unknown bond {bond!r}; known: {', '.join(pattern)}")
    size, nx, ny = _whole(size, (sum(pattern[bond][0][0]), tall), even=True)
    c = _Canvas(size, ppm, seed)
    rows = [(tall, pattern[bond][i % 2][0] * nx, pattern[bond][i % 2][1]) for i in range(ny)]
    b = _lay(c, rows, *c.wobble(0.0006, 0.05))
    edge = b.edge + 0.0006 * c.noise(0.008, 2)
    gap = 1 - _step(edge, joint / 2 - 0.0005, joint / 2 + 0.002)
    grain, blotch = c.noise(0.003, 2), c.noise(0.04, 2)
    sand = c.noise(0.0025, 1.5)
    tone = b.each(_tints(c.rng, b.count, 0.16, 0.05)) + (0.06 * grain + 0.07 * blotch)[..., None]
    tone = tone + (0.06 * sand * gap)[..., None]
    lift = c.rng.normal(0, 0.0007, b.count)[b.id]
    face = (
        lift + 0.00022 * grain + 0.0004 * blotch - 0.0015 * np.exp(-np.maximum(edge - joint / 2, 0) / 0.003)
    )
    height = face * (1 - gap) + (-0.004 + 0.0003 * sand) * gap
    what = f"brick in {bond} bond, {1000 * unit[0]:g} x {1000 * unit[2]:g} mm, joints {1000 * joint:g} mm"
    return _drawn(name, "brick", c, color, height, tone, what, joint=(gap, mortar))


def plaster(
    color: Color = None,
    *,
    style: str = "smooth",
    size: tuple[float, float] = (3.0, 3.0),
    ppm: float = 340,
    seed: int = 0,
    name: str = "plaster",
) -> Material:
    """Rendered wall. `smooth` is the lime and gypsum plaster of Paris; `coral` is the rough gypsum over coral
    stone of the old towns on the Gulf: uneven, pitted, with aggregate showing."""
    if style not in ("smooth", "coral"):
        raise AgentMapError(f"unknown plaster {style!r}; known: smooth, coral")
    c = _Canvas(size, ppm, seed)
    if style == "smooth":
        float_marks = c.noise(0.12, 2.6, (2.5, 1)) + 0.6 * c.noise(0.05, 2.4, (1, 2))
        grain, wash = c.noise(0.0025, 1.8), c.noise(0.35, 2.2)
        height = 0.0004 * float_marks + 0.00007 * grain + 0.0012 * c.noise(0.5, 3)
        tone = 0.022 * wash + 0.012 * float_marks + 0.02 * grain
        return _drawn(name, "plaster", c, color, height, tone, "smooth lime plaster")
    x, y = c.wobble(0.004, 0.02)
    d, i = c.cells(c.points(0.055), 2, x, y)
    size_ = c.rng.uniform(0.0, 0.03, i.max() + 1)[i[..., 0]]
    lump = _step(size_ - d[..., 0], -0.006, 0.012) * _step(c.noise(0.25, 2), 0.3, 1.2)
    pits, _ = c.cells(c.points(0.018), 1, x, y)
    deep = c.noise(0.05, 2)
    pit = (1 - _step(pits[..., 0], 0.0012, 0.0045)) * _step(deep, 0.5, 1.3)
    trowel, grain, wash = c.noise(0.14, 2.4, (1.8, 1)), c.noise(0.004, 1.8), c.noise(0.4, 2)
    height = 0.0022 * trowel + 0.003 * lump - 0.004 * pit + 0.0002 * grain + 0.0005 * c.noise(0.02, 2.2)
    tone = 0.05 * wash + 0.05 * trowel.clip(-2, 2) + 0.05 * grain + 0.1 * lump - 0.3 * pit
    hue = 0.02 * c.noise(0.5, 2)[..., None] * np.array([1.0, 0.0, -1.5])
    return _drawn(name, "coral", c, color, height, tone[..., None] + hue, "gypsum plaster over coral stone")


def zinc(
    color: Color = None,
    *,
    seam: float = 0.65,
    sheet: float = 2.0,
    roll: tuple[float, float] = (0.04, 0.035),
    size: tuple[float, float] = (2.6, 2.0),
    ppm: float = 400,
    seed: int = 0,
    name: str = "zinc",
) -> Material:
    """Weathered zinc roofing: v runs up the slope, battens of `roll` (width, height) every `seam` metres, one
    fold across every `sheet` metres. For a view along the roof, model the battens and use this between."""
    size, nx, ny = _whole(size, (seam, sheet))
    c = _Canvas(size, ppm, seed)
    b = _lay(c, [(sheet, [seam] * nx, 0.0)] * ny)
    side = b.w / 2 - np.abs(b.x)
    batten = 1 - _step(side, roll[0] / 2 - 0.002, roll[0] / 2 + 0.008)
    fold = 1 - _step(b.y + b.h / 2, 0.012, 0.016)
    # Thin sheet never lies flat: it bulges between its fixings, which is what makes zinc look like zinc.
    bulge = 0.0012 * c.noise(0.35, 3.2, (1, 0.6)) * _step(side, 0.02, 0.15)
    streak, bloom, fine = c.noise(0.03, 1.8, (1, 14)), c.noise(0.12, 2.2), c.noise(0.004, 1.6)
    wash = np.exp(-(b.y + b.h / 2) / 0.12) + 0.6 * np.exp(-np.maximum(side - roll[0] / 2, 0) / 0.02)
    tone = b.each(_tints(c.rng, b.count, 0.035, 0.008))
    tone = tone + (0.035 * streak + 0.03 * bloom + 0.012 * fine - 0.1 * wash)[..., None]
    height = roll[1] * batten + 0.004 * fold * (1 - batten) + bulge
    rough = 0.5 + 0.05 * bloom + 0.03 * streak
    what = f"zinc sheets with battens every {seam:g} m and folds every {sheet:g} m, half covered by patina"
    return _drawn(name, "zinc", c, color, height, tone, what, rough=rough)


def slate(
    color: Color = None,
    *,
    width: float = 0.22,
    gauge: float = 0.11,
    thick: float = 0.005,
    size: tuple[float, float] = (2.2, 2.2),
    ppm: float = 460,
    seed: int = 0,
    name: str = "slate",
) -> Material:
    """Slate roofing: v runs up the slope, `gauge` is the height of each course that stays visible."""
    size, nx, ny = _whole(size, (width, gauge), even=True)
    c = _Canvas(size, ppm, seed)
    rows = [(gauge, [width] * nx, width / 2 * (i % 2) + c.rng.normal(0, 0.002)) for i in range(ny)]
    b = _lay(c, rows, c.x + 0.0005 * c.noise(0.02, 2), c.y + 0.0007 * c.noise(0.012, 1.8))
    gap = 1 - _step(b.w / 2 - np.abs(b.x), 0.0008, 0.0026)
    cleft, vein = c.noise(0.03, 1.8, (0.5, 2)), c.noise(0.005, 1.6, (1, 3))
    up = (b.y + b.h / 2) / b.h
    tilt = c.rng.normal(0, 1, (b.count, 2)).clip(-2, 2)
    height = thick * (1 - up) + 0.0006 * tilt[b.id, 0] + 0.004 * tilt[b.id, 1] * b.x
    height = height + 0.00025 * cleft + 0.00005 * vein - (thick * (1 - up) + 0.001) * gap
    tone = b.each(_tints(c.rng, b.count, 0.14, 0.03)) + (0.05 * cleft + 0.04 * vein)[..., None]
    tone = tone - (0.5 * gap + 0.35 * _step(up, 0.93, 1.0))[..., None]
    rough = 0.6 + 0.06 * cleft + 0.08 * c.rng.uniform(-1, 1, b.count)[b.id]
    what = f"slate {1000 * width:g} mm wide, {1000 * gauge:g} mm of each course showing"
    return _drawn(name, "slate", c, color, height, tone, what, rough=rough)


def clay_tiles(
    color: Color = None,
    *,
    shape: str = "flat",
    width: float | None = None,
    gauge: float | None = None,
    size: tuple[float, float] = (2.0, 2.0),
    ppm: float = 512,
    seed: int = 0,
    name: str = "clay_tiles",
) -> Material:
    """Clay roof tiles, v up the slope. `flat` are small plain tiles; `canal` are half-round covers over
    channels, whose relief of some 6 cm needs real geometry when seen from close or along the slope."""
    if shape not in ("flat", "canal"):
        raise AgentMapError(f"unknown tile {shape!r}; known: flat, canal")
    flat = shape == "flat"
    width, gauge = width or (0.17 if flat else 0.21), gauge or (0.08 if flat else 0.33)
    size, nx, ny = _whole(size, (width, gauge), even=flat)
    c = _Canvas(size, ppm, seed)
    rows = [(gauge, [width] * nx, (width / 2 * (i % 2) if flat else 0.0)) for i in range(ny)]
    b = _lay(c, rows, *c.wobble(0.0007, 0.06))
    up = (b.y + b.h / 2) / b.h
    grain, blotch, lichen = c.noise(0.003, 1.8), c.noise(0.03, 2), c.noise(0.025, 1.6)
    tone = b.each(_tints(c.rng, b.count, 0.2, 0.07)) + (0.05 * grain + 0.09 * blotch)[..., None]
    tilt = c.rng.normal(0, 1, (b.count, 2)).clip(-2, 2)
    if flat:
        gap = 1 - _step(b.w / 2 - np.abs(b.x), 0.001, 0.004)
        height = (
            0.012 * (1 - up) + 0.0012 * tilt[b.id, 0] + 0.01 * tilt[b.id, 1] * b.x - 0.02 * (b.x) ** 2 / width
        )
        height = height - (0.012 * (1 - up) + 0.002) * gap
    else:
        r = 0.3 * width  # half the width of a cover, seen from above
        x = np.abs(b.x)
        over = x < r
        round_ = np.sqrt(np.maximum(1 - (x / r) ** 2, 0)) * r * 0.75
        channel = -np.sqrt(np.maximum(1 - ((width / 2 - x) / (width / 2 - r + 0.012)) ** 2, 0)) * r * 0.35
        height = np.where(over, round_ + 0.004, channel)
        height = height + 0.012 * (1 - up) + 0.002 * tilt[b.id, 0] * over
        gap = np.where(over, 0, _step(r + 0.006 - x, 0, 0.006))
        # The channels are tiles of their own, half a width aside.
        under = _lay(c, [(r_[0], r_[1], width / 2) for r_ in rows], c.x, c.y)
        shade = 0.05 * grain + 0.09 * blotch - 0.25
        lower = under.each(_tints(c.rng, under.count, 0.2, 0.07)) + shade[..., None]
        tone = np.where(over[..., None], tone, lower)
    height = height + 0.0002 * grain + 0.0004 * blotch
    spots = _step(lichen, 1.4, 2.0)[..., None]
    tone = tone * (1 - spots) + spots * np.array([0.05, 0.35, 0.45])
    tone = tone - (0.6 * gap + 0.4 * _step(up, 0.94, 1.0))[..., None]
    what = f"{shape} clay tiles, {1000 * width:g} mm wide, {1000 * gauge:g} mm of each course showing"
    return _drawn(name, "tile", c, color, height, tone, what)


def cobbles(
    color: Color = None,
    *,
    sett: tuple[float, float] = (0.2, 0.14),
    joint: float = 0.012,
    dome: float = 0.008,
    filling: tuple[float, float, float] | None = (0.36, 0.33, 0.29),
    size: tuple[float, float] = (2.8, 2.8),
    ppm: float = 400,
    seed: int = 0,
    name: str = "cobbles",
) -> Material:
    """Granite or sandstone setts in rows along u, as in Paris streets. `sett` is length and width of a stone;
    (0.1, 0.1) gives the small ones of squares and gutters. `dome` is how far the crown rises."""
    size, nx, ny = _whole(size, sett, even=True)
    c = _Canvas(size, ppm, seed)
    rows = []
    for i in range(ny):
        lengths = np.clip(1 + 0.12 * c.rng.standard_normal(nx), 0.7, 1.35)
        tall = sett[1] * float(np.clip(1 + 0.03 * c.rng.standard_normal(), 0.93, 1.07))
        rows.append((tall, list(lengths), sett[0] * (0.5 * (i % 2) + c.rng.uniform(-0.12, 0.12))))
    b = _lay(c, rows, *c.wobble(0.0025, 0.06))
    turn = np.radians(c.rng.normal(0, 1.2, b.count))[b.id]
    x, y = b.x + turn * b.y, b.y - turn * b.x
    a, h = b.w / 2 - joint / 2, b.h / 2 - joint / 2
    px, py = np.abs(x) / a, np.abs(y) / h
    # Rounded rectangle: 1 on the rim, 0 in the middle; worn corners are rounder than sawn ones.
    rim = np.maximum((px**7 + py**7) ** (1 / 7) + 0.014 * c.noise(0.03, 2.4), 0)
    gap = _step(rim, 0.965, 1.02)
    crown = np.sqrt(np.clip(1 - np.minimum(rim, 1) ** 3.5, 0, 1))
    speck, wear, sand = c.noise(0.003, 1.4), c.noise(0.03, 2), c.noise(0.0035, 1.5)
    tilt = c.rng.normal(0, 1, (b.count, 3)).clip(-2, 2)
    stone = dome * crown + 0.0015 * tilt[b.id, 0] + 0.012 * (tilt[b.id, 1] * x + tilt[b.id, 2] * y)
    stone = stone + 0.0006 * wear + 0.0002 * speck
    height = stone * (1 - gap) + (-0.006 + 0.0008 * sand + 0.001 * wear) * gap
    tone = b.each(_tints(c.rng, b.count, 0.17, 0.02)) + (0.1 * speck + 0.05 * wear)[..., None]
    tone = tone + (0.1 * crown)[..., None]
    rough = np.where(gap > 0.5, 0.95, 0.78 - 0.14 * crown + 0.04 * wear)
    what = f"setts {1000 * sett[0]:g} x {1000 * sett[1]:g} mm in rows, joints {1000 * joint:g} mm"
    return _drawn(name, "granite", c, color, height, tone, what, rough=rough, joint=(gap, filling))


def asphalt(
    color: Color = None,
    *,
    stone: float = 0.008,
    wear: float = 0.6,
    size: tuple[float, float] = (2.0, 2.0),
    ppm: float = 512,
    seed: int = 0,
    name: str = "asphalt",
) -> Material:
    """Road surface: crushed stone of about `stone` metres in bitumen, which `wear` (0 to 1) has polished off."""
    c = _Canvas(size, ppm, seed)
    points = c.points(stone)
    d, i = c.cells(points, 2, *c.wobble(stone * 0.1, stone))
    rng = c.rng
    near = (d[..., 1] - d[..., 0]) / stone  # 0 on the border between two stones
    big = rng.uniform(0.25, 1.0, len(points))[i[..., 0]]
    top = _step(near, 0.05, 0.55) * big
    patch, fine = c.noise(0.25, 2), c.noise(0.0025, 1.2)
    bare = _step(top + 0.06 * patch, 0.95 - 0.75 * wear, 1.2 - 0.75 * wear)
    height = 0.0016 * top + 0.0001 * fine + 0.0008 * c.noise(0.3, 3)
    kind = _tints(rng, len(points), 0.3, 0.05)[i[..., 0]]
    tone = bare[..., None] * (0.7 + kind) + (0.12 * top + 0.05 * patch + 0.1 * fine)[..., None]
    rough = 0.93 - 0.12 * bare
    what = f"asphalt with {1000 * stone:g} mm stone, {100 * wear:.0f} percent worn"
    return _drawn(name, "asphalt", c, color, height, tone, what, rough=rough)


def teak(
    color: Color = None,
    *,
    plank: float = 0.14,
    gap: float = 0.004,
    along: str = "v",
    weather: float = 0.3,
    size: tuple[float, float] = (1.12, 2.4),
    ppm: float = 700,
    seed: int = 0,
    name: str = "teak",
) -> Material:
    """Teak boards of width `plank` running `along` u or v, as in old doors of the Gulf. `weather` greys it
    and opens the grain."""
    if along not in ("u", "v"):
        raise AgentMapError("`along` is u or v")
    across, length = (size[0], size[1]) if along == "v" else (size[1], size[0])
    n = max(1, round(across / plank))
    c = _Canvas((n * plank, length), ppm, seed)
    b = _lay(c, [(length, [plank] * n, 0.0)])
    # A board cuts through the year rings of a slightly conical, slightly bent trunk.
    heart, depth = c.rng.uniform(-0.6, 0.6, b.count)[b.id] * plank, c.rng.uniform(0.01, 0.09, b.count)[b.id]
    shift = c.rng.random(b.count)
    bend = np.zeros(c.shape)
    for k in range(1, 5):
        amp = c.rng.normal(0, 0.012 / k, b.count)[b.id]
        bend += amp * np.sin(2 * np.pi * (k * c.y / c.h + (shift * (k + 3))[b.id]))
    r = np.hypot(b.x - heart + 0.35 * bend + 0.0012 * c.noise(0.03, 2, (0.4, 6)), depth + bend)
    ring = (r / 0.0042 + 0.5 * c.noise(0.05, 2, (0.5, 8))) % 1
    late = _step(ring, 0.45, 0.95) * (1 - _step(ring, 0.96, 1.0))
    fibre, streak = c.noise(0.0014, 1.4, (1, 30)), c.noise(0.012, 1.8, (1, 14))
    pore = _step(c.noise(0.0012, 1.6, (1, 14)), 1.3, 2.2) * (1 - late)
    split = 1 - _step(b.w / 2 - np.abs(b.x), gap / 2, gap / 2 + 0.0015)
    round_ = np.exp(-np.maximum(b.w / 2 - np.abs(b.x) - gap / 2, 0) / 0.002)
    tone = -0.32 * late + 0.07 * fibre + 0.1 * streak - 0.45 * pore
    tone = (b.each(_tints(c.rng, b.count, 0.1, 0.03)) + tone[..., None]) * (1 - 0.35 * weather)
    tone = tone - (1.6 * split)[..., None]
    lift = c.rng.normal(0, 0.0004, b.count)[b.id]
    height = lift + (0.00012 + 0.0004 * weather) * late + 0.00004 * fibre - (0.0002 + 0.0003 * weather) * pore
    height = height - 0.001 * round_ - 0.005 * split
    rough = 0.6 + 0.2 * weather + 0.03 * streak + 0.08 * pore
    grey = None
    if color is None and weather > 0:
        k = KINDS["teak"]
        grey = np.array([k.tint[0], 1.0, k.tint[1]]) ** (1 - 0.7 * weather)
        grey = tuple(_encode(grey * np.mean(k.albedo) / (grey @ _LUMA)))
    what = f"teak boards {1000 * plank:g} mm wide"
    m = _drawn(name, "teak", c, color or grey, height, tone, what, rough=rough)
    return m if along == "v" else _turned(m)


def _turned(m: Material) -> Material:
    """A quarter turn anticlockwise: what ran up now runs to the left. Normals turn with the surface."""
    m.texture, m.orm = np.rot90(m.texture).copy(), np.rot90(m.orm).copy()
    n = np.rot90(m.normal)
    m.normal = np.stack([255 - n[..., 1], n[..., 0], n[..., 2]], -1)
    m.size = (m.size[1], m.size[0])
    return m


def iron(
    color: Color = None,
    *,
    rust: float = 0.0,
    size: tuple[float, float] = (0.5, 0.5),
    ppm: float = 1024,
    seed: int = 0,
    name: str = "iron",
) -> Material:
    """Wrought iron under many coats of paint: forged unevenness, brush marks, softened edges. `rust` is the
    share of the surface where it breaks through."""
    c = _Canvas(size, ppm, seed)
    forged, brush, orange = c.noise(0.02, 2.6), c.noise(0.0015, 1.6, (1, 16)), c.noise(0.003, 2.5)
    height = 0.00025 * forged + 0.000012 * brush + 0.00002 * orange
    tone = np.repeat((0.05 * c.noise(0.05, 2) + 0.03 * brush)[..., None], 3, -1)
    rough = 0.5 + 0.05 * c.noise(0.03, 2)
    what = "painted wrought iron"
    if rust > 0:
        n = c.noise(0.03, 1.5) + 0.3 * c.noise(0.004, 1.5)
        lim = float(np.quantile(n, 1 - min(rust, 1.0)))
        bare = _step(n, lim - 0.1, lim + 0.1)
        fine = c.noise(0.002, 1.3)
        base = _linear(np.asarray(color.color if isinstance(color, Swatch) else color or (0.18, 0.18, 0.19)))
        red = np.log(np.array([0.13, 0.045, 0.02])) - np.log(np.maximum(base, 1e-3))
        height = height + bare * (0.00008 * fine - 0.0001)
        rough = rough * (1 - bare) + 0.92 * bare
        m = _drawn(
            name, "iron", c, color, height, tone, f"{what}, {100 * rust:.0f} percent rusted", rough=rough
        )
        # Rust is not part of the measured paint, so it goes on after the average is fixed.
        flat = _linear(m.texture) * np.exp(bare[..., None] * (red + 0.25 * fine[..., None]))
        m.texture = _bytes(_encode(flat))
        m.color = tuple(float(v) for v in _encode(flat.mean((0, 1))))
        return m
    return _drawn(name, "iron", c, color, height, tone, what, rough=rough)
