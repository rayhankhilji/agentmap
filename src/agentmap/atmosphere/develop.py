"""From light to a picture: what a camera does. Exposure, white balance, lens glow, grain and tone."""

from __future__ import annotations

import cv2
import numpy as np

from .detail import LUMA, to_srgb

_M = np.array(
    [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.072175], [0.0193339, 0.119192, 0.9503041]]
)
_CAT = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])  # Bradford


def blackbody(kelvin: float) -> np.ndarray:
    """Linear RGB of a glowing body at this temperature, luminance 1."""
    nm = np.arange(380, 781, 5.0)
    c2 = 1.438777e7
    power = nm**-5.0 / (np.exp(c2 / (nm * kelvin)) - 1)

    def lobe(peak, left, right):
        return np.exp(-0.5 * ((nm - peak) / np.where(nm < peak, left, right)) ** 2)

    # Colour matching functions: Wyman, Sloan and Shirley 2013, multi-lobe fit.
    x = 1.056 * lobe(599.8, 37.9, 31.0) + 0.362 * lobe(442.0, 16.0, 26.7) - 0.065 * lobe(501.1, 20.4, 26.2)
    y = 0.821 * lobe(568.8, 46.9, 40.5) + 0.286 * lobe(530.9, 16.3, 31.1)
    z = 1.217 * lobe(437.0, 11.8, 36.0) + 0.681 * lobe(459.0, 26.0, 13.8)
    xyz = np.array([(power * c).sum() for c in (x, y, z)])
    rgb = np.maximum(np.linalg.solve(_M, xyz), 0)
    return rgb / (rgb @ LUMA)


def balance(white: np.ndarray, amount: float) -> np.ndarray:
    """RGB matrix that takes `amount` (0..1) of the cast of a light of colour `white` out of the picture."""
    white = np.asarray(white, float) / (np.asarray(white, float) @ LUMA)
    cone = _CAT @ _M
    have, want = cone @ white, cone @ np.ones(3)
    gain = np.diag((want / have) ** amount)
    return np.linalg.inv(cone) @ gain @ cone


def glow(light: np.ndarray, amount: float = 0.06) -> np.ndarray:
    """Light scattered in lens and eye: a small share of every point spread widely, most of it close by."""
    h, w = light.shape[:2]
    out = light * (1 - amount)
    for share, size in ((0.45, 0.0012), (0.3, 0.006), (0.17, 0.025), (0.08, 0.09)):
        sigma = size * w
        k = max(1, int(sigma / 3))
        small = cv2.resize(light, (max(8, w // k), max(8, h // k)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / k, borderType=cv2.BORDER_REPLICATE)
        out += amount * share * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.maximum(out, 0)


def grain(light: np.ndarray, electrons: float, seed: int = 0, read: float = 3.0) -> np.ndarray:
    """Photon and sensor noise when a value of 1 fills a pixel with this many electrons."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(light.shape, np.float32)
    # Raw noise passes through demosaicing, which ties neighbours together and colours less than brightness.
    noise = cv2.GaussianBlur(noise, (0, 0), 0.7) / 0.42
    common = noise.mean(-1, keepdims=True) * 1.2
    noise = 0.55 * noise + 0.6 * common
    return light + noise * np.sqrt(np.maximum(light, 0) / electrons + (read / electrons) ** 2)


def tone(light: np.ndarray, contrast: float = 1.0, stops: tuple[float, float] = (-9.0, 4.5)) -> np.ndarray:
    """Scene light, 0.18 = middle grey, to display values: a film-like curve in log light per channel, taken
    in slightly muted primaries so that very bright colours run to white instead of to a pure hue."""
    mute = 0.12
    inset = (1 - mute) * np.eye(3) + mute * np.outer(np.ones(3), LUMA)
    outset = np.linalg.inv((1 - 0.8 * mute) * np.eye(3) + 0.8 * mute * np.outer(np.ones(3), LUMA))
    v = np.maximum(light @ inset.T.astype(np.float32), 1e-9)
    e = np.log2(v / 0.18)
    low, high = stops
    grey = 0.18 ** (1 / 2.2)
    slope = 0.105 * contrast
    # Two shoulders that leave middle grey at the given slope and level off at black and white.
    p = np.where(e < 0, 1.6, 1.7)
    room = np.where(e < 0, grey, 1 - grey)
    reach = np.where(e < 0, -low, high)
    k = slope * np.abs(e) / room
    full = slope * reach / room
    curve = room * k / (1 + k**p) ** (1 / p) * (1 + full**p) ** (1 / p) / full * np.minimum(full, 1.0)
    curve = np.where(full < 1, room * k, curve)
    shown = np.clip(grey + np.sign(e) * curve, 0, 1) ** 2.2
    return to_srgb(np.clip(shown.astype(np.float32) @ outset.T.astype(np.float32), 0, 1))


def finish(shown: np.ndarray, seed: int = 0) -> np.ndarray:
    """To 8 bits with a dither, so smooth skies do not band."""
    noise = np.random.default_rng(seed + 1).random(shown.shape, np.float32) - 0.5
    return np.clip(np.rint(shown * 255 + noise), 0, 255).astype(np.uint8)
