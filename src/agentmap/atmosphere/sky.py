"""The colour and brightness of the sky, computed from the physics of light in air.

Light from the sun (or moon) is followed through a spherical atmosphere at 15 wavelengths: scattering by air
molecules and aerosol, absorption by ozone and aerosol, reflection by the ground, refraction, and scattering of
every order. The spectra are turned into colour with the CIE 1931 observer at the very end.

Units: linear RGB with Rec.709/sRGB primaries and D65 white, scaled so that 0.2126 R + 0.7152 G + 0.0722 B is
luminance in cd/m2, or illuminance in lux for a light. Axes: x east, y north, z up; azimuth in degrees clockwise
from north. The sun and moon elevations you pass in are geometric (no refraction), as an almanac gives them before
its refraction correction; `apparent_elevation` is where the disc is actually seen.

Method. The diffuse field is solved by successive orders of scattering, with the angular shape of the field kept
to second-order spherical harmonics around every point and the aerosol forward peak treated by delta-M scaling
(Wiscombe 1977). Rayleigh scattering needs exactly that many moments. Light scattered once is integrated
separately with the full phase function (the TMS correction of Nakajima & Tanaka 1988), so the glow around the sun
stays sharp. Hillaire (2020) approximates every order above the second as isotropic and local; this does not.

Not modelled: polarisation (up to a few per cent of clear-sky radiance), water vapour and oxygen absorption lines
(one or two per cent of sunlight), the bending of the line of sight, and individual clouds: `cloud_cover` gives the average
luminance of a partly cloudy sky, without cloud shapes.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property, lru_cache
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

LUMA = np.array([0.2126, 0.7152, 0.0722])

# --- Spectral data, 380 to 780 nm in steps of 10 nm --------------------------------------------------------------
_NM = np.arange(380.0, 781.0, 10.0)
# CIE 1931 2 degree colour matching functions (CIE 018).
_CMF = np.array(
    """.001368 .000039 .00645 .004243 .00012 .02005 .01431 .000396 .06785 .04351 .00121 .2074 .13438 .004 .6456
    .2839 .0116 1.3856 .34828 .023 1.74706 .3362 .038 1.77211 .2908 .06 1.6692 .19536 .09098 1.28764
    .09564 .13902 .81295 .03201 .20802 .46518 .0049 .323 .272 .0093 .503 .1582 .06327 .71 .07825
    .1655 .862 .04216 .2904 .954 .0203 .43345 .99495 .00875 .5945 .995 .0039 .7621 .952 .0021
    .9163 .87 .00165 1.0263 .757 .0011 1.0622 .631 .0008 1.0026 .503 .00034 .85445 .381 .00019
    .6424 .265 .00005 .4479 .175 .00002 .2835 .107 0 .1649 .061 0 .0874 .032 0 .04677 .017 0
    .0227 .00821 0 .011359 .004102 0 .00579 .002091 0 .002899 .001047 0 .00144 .00052 0 .00069 .000249 0
    .000332 .00012 0 .000166 .00006 0 .000083 .00003 0 .000042 .000015 0""".split(),
    dtype=float,
).reshape(-1, 3)
# Sunlight outside the atmosphere in W/m2/nm: ASTM G173-03 extraterrestrial spectrum, 10 nm means.
_SUN = np.array(
    """1.0839 1.0705 1.4961 1.7099 1.7418 1.5781 1.8273 1.9899 2.037 2.0022 2.0394 1.9028 1.9264 1.9234 1.8263
    1.8771 1.8669 1.8682 1.8363 1.837 1.8365 1.7808 1.7676 1.7297 1.6849 1.6576 1.6308 1.5821 1.5173 1.5317
    1.4905 1.4614 1.4237 1.3932 1.3507 1.3279 1.2917 1.2785 1.2569 1.2148 1.1968""".split(),
    dtype=float,
)
# Ozone absorption at 233 K in 1e-25 m2, 365 to 775 nm (Serdyuchenko et al. 2014, 10 nm means, as tabulated by
# Bruneton 2017).
_O3 = np.array(
    """.00118 .002182 .002818 .006636 .01527 .02763 .0552 .08451 .1582 .2316 .3669 .4924 .7752 .9016 1.48 1.602
    2.139 2.755 3.091 3.5 4.266 4.672 4.398 4.701 5.019 4.305 3.74 3.215 2.662 2.238 1.852 1.473 1.209 .9423
    .7455 .6566 .5105 .415 .4228 .3237 .2451 .2801""".split(),
    dtype=float,
)
_XYZ_TO_RGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.969266, 1.8760108, 0.041556],
        [0.0556434, -0.2040259, 1.0572252],
    ]
)

_LAM = np.arange(380.0, 731.0, 25.0)  # the wavelengths that are simulated


def _band_weights() -> np.ndarray:
    """(wavelength, RGB): colour of sunlight whose spectrum is multiplied by the simulated values."""
    fine = np.arange(380.0, 781.0, 1.0)
    cmf = np.stack([np.interp(fine, _NM, _CMF[:, i]) for i in range(3)], 1)
    hats = np.stack([np.interp(fine, _LAM, row) for row in np.eye(len(_LAM))])
    xyz = 683.002 * hats @ (cmf * np.interp(fine, _NM, _SUN)[:, None])
    return xyz @ _XYZ_TO_RGB.T


_RGB = _band_weights()

_R = 6371.0  # km
_TOP = 100.0  # km
_SUN_RADIUS = 0.2666  # degrees
_MOON_RADIUS = 0.2591
_G_RAY = np.array([1.0, 0.0, 0.1])  # Legendre moments of Rayleigh scattering

Kind = Literal["clean", "continental", "urban", "desert", "maritime"]

# Single scattering albedo at 440, 550, 675 nm and phase function (three Henyey-Greenstein lobes: g, weight) come
# from Mie calculations with the size distributions and refractive indices of the AERONET climatology (Dubovik et
# al. 2002). Optical depth, Angstrom exponent and scale height are typical values for the kind of place.
_KINDS: dict[str, dict] = {
    "clean": {
        "aod": 0.06, "angstrom": 1.3, "scale_height_m": 1500, "ssa": (0.964, 0.957, 0.947),
        "lobes": ((0.97, 0.034), (0.61, 0.958), (-0.6, 0.008)), "albedo": (0.14, 0.15, 0.12),
    },
    "continental": {
        "aod": 0.15, "angstrom": 1.4, "scale_height_m": 1500, "ssa": (0.953, 0.944, 0.932),
        "lobes": ((0.98, 0.014), (0.64, 0.979), (-0.6, 0.007)), "albedo": (0.16, 0.15, 0.12),
    },
    "urban": {
        "aod": 0.35, "angstrom": 1.5, "scale_height_m": 1200, "ssa": (0.922, 0.911, 0.895),
        "lobes": ((0.97, 0.021), (0.64, 0.975), (-0.6, 0.004)), "albedo": (0.15, 0.14, 0.13),
    },
    "desert": {
        "aod": 0.35, "angstrom": 0.6, "scale_height_m": 2000, "ssa": (0.918, 0.949, 0.963),
        "lobes": ((0.95, 0.375), (0.61, 0.615), (-0.6, 0.01)), "albedo": (0.36, 0.28, 0.19),
    },
    "maritime": {
        "aod": 0.12, "angstrom": 0.6, "scale_height_m": 1000, "ssa": (0.985, 0.985, 0.985),
        "lobes": ((0.97, 0.18), (0.73, 0.798), (-0.6, 0.022)), "albedo": (0.05, 0.06, 0.07),
    },
}  # fmt: skip


class Air(BaseModel):
    """The state of the air and what lies under it. Defaults describe a clear day over countryside."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Kind = Field(
        default="continental", description="Which aerosol: sets its colour and scattering shape"
    )
    aod: float = Field(default=0.15, ge=0, le=5, description="Aerosol optical depth at 550 nm")
    angstrom: float = Field(
        default=1.4, ge=-0.5, le=3, description="How fast that depth falls with wavelength"
    )
    scale_height_m: float = Field(default=1500, ge=50, le=5000, description="Aerosol e-folding height")
    stratospheric_aod: float = Field(default=0.005, ge=0, le=0.3, description="High haze; volcanoes raise it")
    ozone_du: float = Field(default=320, ge=0, le=700)
    albedo: tuple[float, float, float] = Field(
        default=(0.16, 0.15, 0.12), description="Ground RGB reflectance"
    )
    altitude_m: float = Field(default=0, ge=-500, le=6000, description="Ground height above the sea")
    cloud_cover: float = Field(default=0, ge=0, le=1)
    light_pollution: float = Field(
        default=0,
        ge=0,
        le=1,
        description="Artificial zenith luminance on a clear night in cd/m2: village 0.0003, suburb 0.002, "
        "city 0.01, centre of a megacity 0.05 (range as in Falchi et al. 2016)",
    )

    @classmethod
    def preset(cls, kind: Kind, **changes) -> Air:
        """Typical air of a kind. 'desert' is an ordinary dusty day on the Gulf coast, not a dust storm."""
        known = {k: v for k, v in _KINDS[kind].items() if k in cls.model_fields}
        return cls(**{"kind": kind, **known, **changes})

    @classmethod
    def from_visibility(cls, visibility_m: float, kind: Kind = "continental", **changes) -> Air:
        """Air in which a dark object fades into the horizon at this distance (Koschmieder, 2 % contrast).

        Visibility fixes the haze at the ground. How high it reaches is assumed: the usual height of the kind down
        to 10 km visibility, shrinking to a 200 m layer at 1 km and below, as mist and fog are shallow.
        """
        if visibility_m <= 0:
            raise ValueError("visibility must be positive")
        height = changes.pop("scale_height_m", None)
        if height is None:
            t = min(1.0, max(0.0, math.log10(visibility_m / 1000)))
            height = 200 * (_KINDS[kind]["scale_height_m"] / 200) ** t
        clear = _rayleigh_depth(np.array([550.0]))[0] * _air_density(changes.get("altitude_m", 0) / 1000)
        aerosol = max(0.0, 3.912 / (visibility_m / 1000) - clear / _AIR_COLUMN)
        return cls.preset(
            kind, **{"aod": min(5.0, aerosol * height / 1000), "scale_height_m": height, **changes}
        )

    @property
    def visibility_m(self) -> float:
        clear = _rayleigh_depth(np.array([550.0]))[0] / _AIR_COLUMN * _air_density(self.altitude_m / 1000)
        return 3912.0 / (float(clear) + self.aod / (self.scale_height_m / 1000))


class Moon(BaseModel):
    """Where the moon is (geometric, degrees). Its phase follows from the sun's position when not given."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    azimuth: float
    elevation: float = Field(ge=-90, le=90)
    phase_angle: float | None = Field(default=None, ge=0, le=180, description="0 full, 90 half, 180 new")
    distance_km: float = Field(default=384400, gt=300000, lt=450000)


# --- Vertical structure -----------------------------------------------------------------------------------------


def _air_density(h: np.ndarray | float) -> np.ndarray:
    """Density relative to sea level, US Standard Atmosphere 1976, exponential above 86 km."""
    h = np.asarray(h, dtype=float)
    z = 6356.766 * h / (6356.766 + h)
    base = [0.0, 11.0, 20.0, 32.0, 47.0, 51.0, 71.0]
    lapse = [-6.5, 0.0, 1.0, 2.8, 0.0, -2.8, -2.0]
    out = np.zeros_like(z)
    t0, p0 = 288.15, 1.0
    for i, (b, slope) in enumerate(zip(base, lapse, strict=True)):
        end = base[i + 1] if i < 6 else 1e9
        d = np.minimum(z, 84.85) - b
        t = t0 + slope * d
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            p = p0 * (t0 / t) ** (34.1632 / slope) if slope else p0 * np.exp(-34.1632 * d / t0)
        inside = (z >= b if i else np.ones_like(z, bool)) & (z < end)
        out = np.where(inside, p * 288.15 / t, out)
        if i < 6:
            d = end - b
            t1 = t0 + slope * d
            p0 = p0 * (t0 / t1) ** (34.1632 / slope) if slope else p0 * math.exp(-34.1632 * d / t0)
            t0 = t1
    return out * np.exp(-np.maximum(z - 84.85, 0) / 5.6)


def _rayleigh_depth(nm: np.ndarray) -> np.ndarray:
    """Optical depth of the whole atmosphere above sea level (Hansen & Travis 1974)."""
    w = (nm / 1000) ** -2
    return 0.008569 * w**2 * (1 + 0.0113 * w + 0.00013 * w**2)


_FINE_H = np.linspace(0, 1, 4001) ** 2 * _TOP
_AIR_COLUMN = float(np.trapezoid(_air_density(_FINE_H), _FINE_H))  # km of sea-level air

_NU = 512  # heights are looked up at uniform steps of sqrt(height)


def _hu(h: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(h, 0, _TOP) / _TOP)


def _lerp(table: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Linear lookup along the first axis; x in table steps."""
    i = np.clip(x.astype(np.int64), 0, len(table) - 2)
    f = np.clip(x - i, 0, 1).astype(table.dtype).reshape(x.shape + (1,) * (table.ndim - 1))
    return table[i] * (1 - f) + table[i + 1] * f


def _spline(x: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Matrix taking values at x to a natural cubic spline's values at `at`."""
    n, h = len(x), np.diff(x)
    a, b = np.eye(n), np.zeros((n, n))
    for i in range(1, n - 1):
        a[i, i - 1 : i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        b[i, i - 1 : i + 2] = 6 / h[i - 1], -6 / h[i - 1] - 6 / h[i], 6 / h[i]
    m = np.linalg.solve(a, b)
    k = np.clip(np.searchsorted(x, at, side="right") - 1, 0, n - 2)
    w, t = h[k], np.clip((at - x[k]) / h[k], 0, 1)
    eye = np.eye(n)
    p, q = (1 - t)[:, None], t[:, None]
    c = (w**2 / 6)[:, None]
    return p * eye[k] + q * eye[k + 1] + c * ((p**3 - p) * m[k] + (q**3 - q) * m[k + 1])


def _hg(g: float, c: np.ndarray) -> np.ndarray:
    d = 1 + g * g - 2 * g * c
    return (1 - g * g) / (4 * math.pi) / (d * np.sqrt(d))


def _phase_rayleigh(c: np.ndarray) -> np.ndarray:
    """With the anisotropy of air molecules (depolarisation 0.0279)."""
    k = 0.0142
    return 3 / (16 * math.pi * (1 + 2 * k)) * ((1 + 3 * k) + (1 - k) * c * c)


def _basis(z: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Orthonormal harmonics up to order 2, even about the sun's plane. z: up, x: towards the sun."""
    y2 = np.maximum(1 - z * z - x * x, 0)
    k = math.sqrt(1 / (4 * math.pi))
    return np.stack(
        [
            np.full_like(z, k),
            math.sqrt(3) * k * z,
            math.sqrt(3) * k * x,
            math.sqrt(5) * k * (1.5 * z * z - 0.5),
            math.sqrt(15) * k * x * z,
            math.sqrt(15) / 2 * k * (x * x - y2),
        ],
        -1,
    )


_ORDER = np.array([0, 1, 1, 2, 2, 2])

_threads = ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1))


class _Atmosphere:
    """Everything that depends on the air but not on where the sun is. Light is per unit of solar irradiance."""

    THETA = np.concatenate([[0, 15, 30, 45, 55, 63, 70, 75, 79, 82, 85, 87], np.arange(88.5, 123, 1.5)])
    DTHETA = 0.75
    NMU, NPHI, NSTEP, ORDERS, NU = 7, 6, 22, 3, 128

    def __init__(self, air: Air):
        kind = _KINDS[air.kind]
        self.lobes = kind["lobes"]
        moments = np.array([sum(a * g**n for g, a in self.lobes) for n in range(4)])
        f = moments[3]
        self.g_aer = np.maximum((moments[:3] - f) / (1 - f), 0)
        # Absorption between and beyond the three wavelengths follows a power law.
        known, absorbs = np.log([440, 550, 675]), np.log(1 - np.array(kind["ssa"]))
        slope = np.diff(absorbs) / np.diff(known)
        x = np.log(_LAM)
        absorbs = np.where(
            x < known[1], absorbs[1] + slope[0] * (x - known[1]), absorbs[1] + slope[1] * (x - known[1])
        )
        ssa = 1 - np.exp(absorbs)

        # Coefficients per km on the sqrt(height) grid. "cut" quantities have the forward peak taken as unscattered.
        h = np.linspace(0, 1, _NU) ** 2 * _TOP
        z0, hs = air.altitude_m / 1000, air.scale_height_m / 1000
        fine = _FINE_H
        self.layer = min(hs, 2.0)
        air_n = _air_density(h + z0)
        ozone = np.exp(-(((fine + z0) - 22) ** 2) / (2 * 5.0**2)) + 0.05 * np.exp(-(fine + z0) / 6)
        ozone_n = np.interp(h, fine, ozone) / np.trapezoid(ozone, fine)
        high = np.exp(-(((fine + z0) - 20) ** 2) / (2 * 3.0**2))
        aer_n = np.exp(-h / hs) / hs
        high_n = np.interp(h, fine, high) / np.trapezoid(high, fine)
        ray = _rayleigh_depth(_LAM) / _AIR_COLUMN
        o3 = np.interp(_LAM, 365 + 10.0 * np.arange(len(_O3)), _O3) * 1e-25 * 2.687e20 * air.ozone_du
        aer = (_LAM / 550) ** -air.angstrom
        aer_ext = aer_n[:, None] * air.aod * aer + high_n[:, None] * air.stratospheric_aod * aer
        self.s_ray = (air_n[:, None] * ray).astype(np.float32)
        self.s_aer = (aer_ext * ssa).astype(np.float32)
        self.s_cut = self.s_aer * np.float32(1 - f)
        self.ext = (self.s_ray + ozone_n[:, None] * o3 + aer_ext).astype(np.float32)
        self.ext_cut = (self.ext - self.s_aer * f).astype(np.float32)
        red, green, blue = air.albedo
        violet = min(1.0, max(blue - 0.5 * (green - blue), 0.5 * blue))
        self.albedo = np.interp(_LAM, [380, 450, 540, 610], [violet, blue, green, red])
        self._weights = [w / np.trapezoid(w, h) for w in (np.cbrt(air_n), air_n, aer_n + 0.02 * high_n)]
        self._columns = (
            air_n,
            ray,
            ozone_n,
            o3,
            aer_n * air.aod + high_n * air.stratospheric_aod,
            aer,
            ssa * f,
        )
        self._sunlight()
        self._multiple()

    # -- direct light --

    def _sunlight(self) -> None:
        """Sunlight reaching any height, with refraction and the width of the disc.

        Rays are traced outwards from each height through the refracting air. The brightness of the disc is
        unchanged by refraction, but its apparent size is squeezed, so flux is integrated over apparent angle and
        reported per geometric angle.
        """
        air_n, ray, ozone_n, o3, aer_n, aer, peak = self._columns
        nh, na, self.nt = 80, 260, 200
        self.nh = nh
        h0 = np.linspace(0, 1, nh) ** 2 * _TOP
        refr = 2.78e-4 * air_n
        u_h = np.linspace(0, 1, _NU) ** 2 * _TOP
        grad = -np.gradient(refr, u_h)
        profile = np.stack([air_n, ozone_n, aer_n, grad, refr], 1)
        n0 = 1 + np.interp(h0, u_h, refr)
        limit = math.pi - np.arcsin(np.clip((1 + refr[0]) * _R / (n0 * (_R + h0)), 0, 1))
        limit[0] = math.pi / 2
        q = 1 - (1 - np.linspace(0, 1, na)) ** 3
        app = limit[:, None] * q
        beta = app.copy().ravel()
        r = np.repeat(_R + h0, na)
        phi = np.zeros_like(r)
        col = np.zeros((len(r), 3))
        idx = np.arange(len(r))
        out_beta, out_col = beta.copy(), col.copy()
        for _ in range(600):
            c = np.cos(beta - phi)
            h = np.maximum(r - _R, 0)
            ds = np.minimum((0.15 + 0.05 * h) / np.maximum(np.abs(c), 1e-3), 3 + 0.2 * h)
            half = 0.5 * ds
            r1, phi1 = r + c * half, phi + np.sin(beta - phi) / r * half
            p0 = _lerp(profile, _hu(r - _R) * (_NU - 1))
            b1 = beta + np.sin(beta - phi) * p0[:, 3] * half
            p = _lerp(profile, _hu(r1 - _R) * (_NU - 1))
            c1, s1 = np.cos(b1 - phi1), np.sin(b1 - phi1)
            r = r + c1 * ds
            phi = phi + s1 / r1 * ds
            beta = beta + s1 * p[:, 3] * ds
            col = col + p[:, :3] * ds[:, None]
            r = np.maximum(r, _R)
            done = r >= _R + _TOP
            out_beta[idx[done]], out_col[idx[done]] = beta[done], col[done]
            keep = ~done
            idx, r, phi, beta, col = idx[keep], r[keep], phi[keep], beta[keep], col[keep]
            if not len(idx):
                break
        geo = np.degrees(out_beta).reshape(nh, na)
        geo = np.maximum.accumulate(geo, 1) + np.arange(na) * 1e-9
        cols = out_col.reshape(nh, na, 3)
        app = np.degrees(app)
        self.app_ground, self.geo_ground = app[0], geo[0]

        self.dip = np.degrees(np.arccos(_R / (_R + h0)))
        v = np.linspace(0, 1, self.nt)
        edge = np.linspace(-1, 1, 11)
        area = np.arccos(-edge) + edge * np.sqrt(1 - edge**2)
        strip = np.diff(area) / math.pi
        tau = cols[..., :1] * ray + cols[..., 1:2] * o3 + cols[..., 2:] * aer
        tau_cut = tau - cols[..., 2:] * aer * peak
        self.sun_cut = np.empty((nh, self.nt, len(_LAM)), np.float32)

        def table(row: int, optical: np.ndarray, theta: np.ndarray) -> np.ndarray:
            trans = np.exp(-optical)
            step = np.diff(app[row])[:, None]
            cum = np.concatenate(
                [np.zeros((1, len(_LAM))), np.cumsum(0.5 * (trans[1:] + trans[:-1]) * step, 0)]
            )
            out = np.empty((len(theta), len(_LAM)))
            at = theta[:, None] + edge * _SUN_RADIUS
            for k in range(len(_LAM)):
                c = np.interp(at, geo[row], cum[:, k])
                seen = (np.diff(c, axis=1) / (np.diff(edge) * _SUN_RADIUS)) @ strip
                high = np.interp(theta, geo[row], trans[:, k])
                out[:, k] = np.where(theta < geo[row, -1] - 8, high, seen)
            return out

        for i in range(nh):
            top = 90 + self.dip[i] + 1.5
            self.sun_cut[i] = table(i, tau_cut[i], top * (1 - v**2))
        self.ground_theta = np.concatenate([np.linspace(0, 80, 81), np.linspace(80.05, 92, 240)])
        self.ground_sun = table(0, tau[0], self.ground_theta)
        self.ground_trans = np.exp(-tau[0])  # along single rays, by apparent angle

    def _sun(self, h: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Sunlight left at height h where the sun stands theta degrees from the local zenith."""
        top = 91.5 + np.degrees(np.arccos(_R / (_R + np.maximum(h, 0))))
        x = np.sqrt(np.clip(1 - theta / top, 0, 1)) * (self.nt - 1)
        y = _hu(h) * (self.nh - 1)
        i = np.clip(y.astype(np.int64), 0, self.nh - 2)
        j = np.clip(x.astype(np.int64), 0, self.nt - 2)
        fy, fx = (y - i).astype(np.float32)[..., None], (x - j).astype(np.float32)[..., None]
        flat = self.sun_cut.reshape(-1, len(_LAM))
        k = i * self.nt + j
        a = flat[k] * (1 - fx) + flat[k + 1] * fx
        b = flat[k + self.nt] * (1 - fx) + flat[k + self.nt + 1] * fx
        return a * (1 - fy) + b * fy

    # -- geometry of a path --

    def _path(self, h0: float, mu: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample points along rays from height h0 with cosine mu: distances (ray, n+1), and whether they land."""
        r0 = _R + h0
        rim = np.maximum(r0 * r0 * (1 - mu * mu), 0)
        lands = (mu < 0) & (rim < _R * _R)
        far = np.where(
            lands, -r0 * mu - np.sqrt(np.maximum(_R**2 - rim, 0)), -r0 * mu + np.sqrt((_R + _TOP) ** 2 - rim)
        )
        t = np.linspace(0, 1, 401)
        s = far[:, None] * t**2
        h = np.sqrt(r0 * r0 + s * s + 2 * r0 * mu[:, None] * s) - _R
        ds = np.diff(s, axis=1)
        mid = _hu(0.5 * (h[:, 1:] + h[:, :-1])) * (_NU - 1)
        cum = np.zeros_like(s)
        for w in [np.ones(_NU) / _TOP, *self._weights]:
            c = np.cumsum(_lerp(w, mid) * ds, 1)
            cum[:, 1:] += c / np.maximum(c[:, -1:], 1e-12)
        cum += t * 1e-6
        want = np.linspace(0, 1, n + 1)
        nodes = np.stack([np.interp(want * c[-1], c, row) for c, row in zip(cum, s, strict=True)])
        return nodes, lands, far

    def _march(self, h0: float, mu: np.ndarray, nodes: np.ndarray):
        """Along each ray: mid heights, light-weighted segment lengths, transmittance before each segment."""
        r0 = _R + h0
        a, b = nodes[:, :-1], nodes[:, 1:]
        mid, ds = 0.5 * (a + b), b - a
        r = np.sqrt(r0 * r0 + mid * mid + 2 * r0 * mu[:, None] * mid)
        h = np.maximum(r - _R, 0)
        u = _hu(h) * (_NU - 1)
        ext = _lerp(self.ext_cut, u)
        tau = ext * ds[..., None].astype(np.float32)
        before = np.exp(-(np.cumsum(tau, 1) - tau))
        seen = before * -np.expm1(-tau) / np.maximum(ext, 1e-20)
        through = np.exp(-tau.sum(1))
        return mid, r, h, u, seen, through

    # -- light scattered more than once --

    def _lookup(self, field: np.ndarray) -> np.ndarray:
        """Field moments at the solver's points -> (height step, theta step, wavelength * moment) fine table."""
        base = np.log(np.maximum(field[..., 0], 1e-34))
        shape = field / np.maximum(field[..., :1], 1e-34)
        base = np.einsum("hi,tj,ijw->htw", self._to_u, self._to_theta, base, optimize=True)
        shape = np.einsum("hi,tj,ijwm->htwm", self._to_u, self._to_theta_linear, shape, optimize=True)
        return np.exp(base).astype(np.float32)[..., None] * shape.astype(np.float32)

    def _multiple(self) -> None:
        low = np.array([0, 0.15, 0.4, 0.8, 1.3, 2, 3]) * self.layer
        high = np.array([2.5, 4, 6, 8, 10, 12.5, 15, 18, 21, 25, 30, 36, 43, 52, 62, 75, 100])
        self.heights = heights = np.concatenate([low, high[high > low[-1] * 1.15]])
        self.nu = self.NU
        grid = np.linspace(0, 1, self.nu) ** 2 * _TOP
        self._to_u = np.stack([np.interp(grid, heights, e) for e in np.eye(len(heights))], 1)
        tgrid = np.arange(0, self.THETA[-1] + 1e-6, self.DTHETA)
        self._to_theta = _spline(self.THETA, tgrid)
        self._to_theta_linear = np.stack(
            [np.interp(tgrid, self.THETA, e) for e in np.eye(len(self.THETA))], 1
        )

        nmu, nphi, nstep = self.NMU, self.NPHI, self.NSTEP
        q, w = np.polynomial.legendre.leggauss(nmu)
        q, w = (q + 1) / 2, w / 2
        phi = (np.arange(nphi) + 0.5) * math.pi / nphi
        theta = np.radians(self.THETA)
        sun = np.stack([np.sin(theta), np.zeros_like(theta), np.cos(theta)], 1)
        plans = []
        for h0 in heights:
            rim = -math.sqrt(max(0.0, 1 - (_R / (_R + h0)) ** 2))
            # Gauss points crowded towards the horizon, where twilight comes from.
            mu = np.concatenate([rim - (1 + rim) * q**2, rim + (1 - rim) * q**2])
            wmu = np.concatenate([(1 + rim) * 2 * q * w, (1 - rim) * 2 * q * w])
            nodes, lands, far = self._path(h0, mu, nstep)
            mid, r, h, u, seen, through = self._march(h0, mu, nodes)
            sm = np.sqrt(1 - mu * mu)
            omega = np.stack(
                [
                    sm[:, None] * np.cos(phi),
                    sm[:, None] * np.sin(phi),
                    np.broadcast_to(mu[:, None], (2 * nmu, nphi)),
                ],
                -1,
            )
            cs_dir = omega @ sun.T  # (mu, phi, sun)
            # Local frame at every sample: (mu, phi, step, sun)
            along = mid[:, None, :, None]
            rr = r[:, None, :, None]
            cz = np.clip(((_R + h0) * sun[:, 2] + along * cs_dir[:, :, None, :]) / rr, -1, 1)
            oz = ((_R + h0) * mu[:, None] + mid) / r
            sz = np.sqrt(np.maximum(1 - cz * cz, 1e-9))
            ox = (cs_dir[:, :, None, :] - oz[:, None, :, None] * cz) / sz
            basis = _basis(np.broadcast_to(oz[:, None, :, None], cz.shape), ox).astype(np.float32)
            z_here = np.broadcast_to(mu[:, None, None], cs_dir.shape)
            x_here = np.broadcast_to((sm[:, None] * np.cos(phi))[..., None], cs_dir.shape)
            weight = _basis(z_here, x_here) * (wmu[:, None, None] * (2 * math.pi / nphi))[..., None]
            tdeg = np.degrees(np.arccos(cz))
            land_cos = ((_R + h0) * sun[:, 2] + far[:, None, None] * cs_dir) / _R
            plans.append(
                {
                    "sig": np.stack(
                        [
                            _lerp(self.s_ray, u) * _G_RAY[n]
                            + _lerp(self.s_cut, u) * self.g_aer[n].astype(np.float32)
                            for n in range(3)
                        ],
                        -1,
                    )[..., _ORDER]
                    * seen[..., None],  # (mu, step, wavelength, moment)
                    "u": u * (self.nu - 1) / (_NU - 1),
                    "basis": basis,
                    "t": tdeg / self.DTHETA,
                    "h": np.broadcast_to(h[:, None, :, None], cz.shape),
                    "cz": cz,
                    "through": through * lands[:, None],
                    "lands": lands,
                    "land_t": np.degrees(np.arccos(np.clip(land_cos, -1, 1))),
                    "weight": weight.astype(np.float32),
                    "down": (np.maximum(mu, 0) * wmu * 2 * math.pi / nphi).astype(np.float32),
                }
            )

        nl = len(_LAM)

        def lit_ground(sky_part: np.ndarray, direct: bool) -> np.ndarray:
            """Radiance leaving the ground, on the fine sun angle grid."""
            e = np.exp(self._to_theta @ np.log(np.maximum(sky_part, 1e-34)))
            if direct:
                e = (
                    self._sun(np.zeros(len(tgrid)), tgrid)
                    * np.maximum(np.cos(np.radians(tgrid)), 0.002)[:, None]
                )
            return (e * self.albedo / math.pi).astype(np.float32)

        def collect(plan: dict, radiance: np.ndarray, ground: np.ndarray):
            radiance = radiance + plan["through"][:, None, None, :] * _lerp(
                ground, plan["land_t"] / self.DTHETA
            )
            field = np.einsum("aptw,aptm->twm", radiance, plan["weight"])
            return field, np.einsum("aptw,a->tw", radiance, plan["down"])

        # First order: sunlight scattered once, and sunlight off the ground.
        ns = len(self.THETA)
        ground = lit_ground(np.ones((ns, nl)), True)
        field = np.empty((len(heights), ns, nl, 6))
        for i, plan in enumerate(plans):
            cz = plan["cz"]
            pole = _basis(cz, np.sqrt(np.maximum(1 - cz * cz, 0))).astype(np.float32)
            light = self._sun(plan["h"], np.degrees(np.arccos(cz)))
            shape = plan["basis"] * pole
            source = np.einsum("apstm,aswm->apstw", shape, plan["sig"], optimize=True) * light
            field[i], down = collect(plan, source.sum(2), ground)
            if i == 0:
                sky_part = down
        total, ground_total = field.copy(), sky_part.copy()
        for _ in range(self.ORDERS):
            table = self._lookup(field)
            ground = lit_ground(sky_part, False)
            width = len(tgrid)

            def gather(plan: dict, table=table, ground=ground, width=width) -> tuple[np.ndarray, np.ndarray]:
                y, t = plan["u"], plan["t"]
                iy = np.clip(y.astype(np.int64), 0, self.nu - 2)
                fy = (y - iy).astype(np.float32)[..., None, None, None]
                it = np.clip(t.astype(np.int64), 0, width - 2)
                f = np.clip(t - it, 0, 1).astype(np.float32).reshape(-1, 1, 1)
                rows = table[iy] * (1 - fy) + table[iy + 1] * fy  # (mu, step, theta, wavelength, moment)
                flat = (rows * plan["sig"][:, :, None]).reshape(-1, nl, 6)
                a, s = np.arange(t.shape[0])[:, None, None, None], np.arange(t.shape[2])[None, None, :, None]
                k = ((a * t.shape[2] + s) * width + it).reshape(-1)
                basis = plan["basis"].reshape(-1, 6, 1)
                got = np.matmul(flat[k], basis * (1 - f)) + np.matmul(flat[k + 1], basis * f)
                return collect(plan, got.reshape(t.shape + (nl,)).sum(2), ground)

            results = list(_threads.map(gather, plans))
            new, next_down = np.stack([r[0] for r in results]), results[0][1]
            ratio = np.clip(new[..., 0] / np.maximum(field[..., 0], 1e-34), 0, 0.97)
            ratio_down = np.clip(next_down / np.maximum(sky_part, 1e-34), 0, 0.97)
            field, sky_part = new, next_down
            total += field
            ground_total += sky_part
        total += field * (ratio / (1 - ratio))[..., None]
        ground_total += sky_part * ratio_down / (1 - ratio_down)
        self.field = self._lookup(total)
        self.down = np.exp(self._to_theta @ np.log(np.maximum(ground_total, 1e-34)))  # without the peak

    # -- what an observer on the ground sees --

    def view(
        self,
        theta: float,
        el: np.ndarray,
        az: np.ndarray,
        nodes=None,
        weights: np.ndarray = _RGB,
        steps: int = 56,
    ) -> np.ndarray:
        """Light arriving along each direction, RGB, in three parts: (elevation, azimuth, [distance,] part, RGB).

        The parts are to be multiplied by the Rayleigh phase function, the aerosol phase function, and 1. With
        `nodes` (km) the value is cumulative at those distances; without, it is the whole way to space.
        """
        mu = np.sin(np.radians(el))
        whole = nodes is None
        if whole:
            nodes, _, _ = self._path(0.0, mu, steps)
        else:
            nodes = np.broadcast_to(nodes, (len(el), len(nodes)))
        mid, r, h, u, seen, _ = self._march(0.0, mu, nodes)
        t = math.radians(theta)
        cs = np.cos(np.radians(el))[:, None] * np.cos(np.radians(az)) * math.sin(t) + mu[:, None] * math.cos(
            t
        )
        cz = np.clip((_R * math.cos(t) + mid[:, None] * cs[..., None]) / r[:, None], -1, 1)
        oz = np.broadcast_to(((_R * mu[:, None] + mid) / r)[:, None], cz.shape)
        ox = (cs[..., None] - oz * cz) / np.sqrt(np.maximum(1 - cz * cz, 1e-9))
        basis = _basis(oz, ox).astype(np.float32)
        deg = np.degrees(np.arccos(cz))
        light = self._sun(np.broadcast_to(h[:, None], cz.shape), deg) * seen[:, None]
        sr, sa, sc = (
            _lerp(self.s_ray, u)[:, None],
            _lerp(self.s_aer, u)[:, None],
            _lerp(self.s_cut, u)[:, None],
        )
        y = np.broadcast_to((u * (self.nu - 1) / (_NU - 1))[:, None], cz.shape)
        iy = np.clip(y.astype(np.int64), 0, self.nu - 2)
        x = deg / self.DTHETA
        ix = np.clip(x.astype(np.int64), 0, self.field.shape[1] - 2)
        fy, fx = (
            (y - iy).astype(np.float32)[..., None, None],
            (np.clip(x - ix, 0, 1)).astype(np.float32)[..., None, None],
        )
        flat = self.field.reshape(-1, len(_LAM), 6)
        k = iy * self.field.shape[1] + ix
        w = self.field.shape[1]
        m = (flat[k] * (1 - fx) + flat[k + 1] * fx) * (1 - fy) + (
            flat[k + w] * (1 - fx) + flat[k + w + 1] * fx
        ) * fy
        m = m * basis[..., None, :]
        many = sum(
            m[..., _ORDER == n].sum(-1) * (sr * np.float32(_G_RAY[n]) + sc * np.float32(self.g_aer[n]))
            for n in range(3)
        )
        many = many * seen[:, None]
        parts = np.stack([light * sr, light * sa, many], -2).astype(np.float64)
        if whole:
            return parts.sum(2) @ weights
        cum = np.cumsum(parts, 2) @ weights
        return np.concatenate([np.zeros_like(cum[:, :, :1]), cum], 2)

    def phase(self, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _phase_rayleigh(c), sum(a * _hg(g, c) for g, a in self.lobes)

    def apparent(self, elevation: float) -> float:
        """Refracted elevation. Below the horizon the lift at the horizon is kept."""
        el, seen = 90 - self.geo_ground[::-1], 90 - self.app_ground[::-1]
        return elevation - float(el[0]) if elevation < el[0] else float(np.interp(elevation, el, seen))

    def direct(self, elevation: float) -> np.ndarray:
        """Spectral transmittance times the visible part of the disc, at the ground."""
        t = 90 - elevation
        if t > self.ground_theta[-1]:
            return np.zeros(len(_LAM))
        return np.array([np.interp(t, self.ground_theta, c) for c in self.ground_sun.T])

    def downwelling(self, elevation: float) -> np.ndarray:
        """Spectral diffuse illumination of the horizontal ground, forward-scattered sunlight excluded."""
        return _lerp(self.down, np.array([(90 - elevation) / self.DTHETA]))[0]


@lru_cache(maxsize=8)
def _solve(air: Air) -> _Atmosphere:
    return _Atmosphere(air)


def _atmosphere(air: Air) -> _Atmosphere:
    return _solve(air.model_copy(update={"cloud_cover": 0.0, "light_pollution": 0.0}))


# --- The sky seen from the ground -------------------------------------------------------------------------------

_SUNLIGHT_LUX = float(_RGB.sum(0) @ LUMA)  # above the atmosphere, about 133 100
_EYE_KM = 0.002
# Natural moonless sky, about 21.8 V magnitudes per square arcsecond at the zenith: airglow, zodiacal light and
# faint stars (Leinert et al. 1998). Colour: a 4200 K radiator, which matches B-V = 1.03 and V-R = 0.74 at Paranal
# (Patat 2003), with 15 % of the light in the green oxygen line at 557.7 nm.
_NIGHT_ZENITH = 2.0e-4
_NIGHT_RGB = np.array([1.22, 0.99, 0.47])
_NIGHT_RGB = _NIGHT_RGB / (_NIGHT_RGB @ LUMA)
_LAMP_RGB = np.array([1.0, 0.50, 0.18])  # about 3000 K, a mixture of sodium and LED street lighting
_LAMP_RGB = _LAMP_RGB / (_LAMP_RGB @ LUMA)


def _in_gamut(rgb: np.ndarray) -> np.ndarray:
    """Move colours outside Rec.709 towards grey of the same luminance until no channel is negative."""
    low = rgb.min(-1)
    if not (low < 0).any():
        return rgb
    bad = low < 0
    c = rgb[bad]
    y = np.maximum(c @ LUMA.astype(c.dtype), 0)[:, None]
    m = c.min(-1, keepdims=True)
    rgb[bad] = np.maximum(y + (c - y) * (y / np.maximum(y - m, 1e-38)), 0)
    return rgb


def _vector(azimuth: float, elevation: float) -> np.ndarray:
    a, e = math.radians(azimuth), math.radians(elevation)
    return np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])


class _Source:
    """The sun or the moon in one atmosphere, with its smooth tables ready for lookup."""

    NEL, NAZ = 384, 192

    def __init__(self, air: _Atmosphere, azimuth: float, elevation: float, tint: np.ndarray, radius: float):
        self.air, self.azimuth, self.elevation, self.radius = air, azimuth % 360, elevation, radius
        self.tint = tint  # spectrum relative to sunlight above the atmosphere
        self.apparent = air.apparent(elevation)
        self.seen = _vector(azimuth, self.apparent)
        self.weights = tint[:, None] * _RGB
        self.beam = air.direct(elevation)  # spectral, facing the source
        cut = air._sun(np.zeros(1), np.array([90 - elevation]))[0]
        self.beam_rgb = _in_gamut((self.beam @ self.weights)[None])[0]
        self.horizontal = cut * max(math.sin(math.radians(self.apparent)), 0.002) + air.downwelling(elevation)
        self.horizontal_rgb = self.horizontal @ self.weights

    def _view(self, el: np.ndarray, az: np.ndarray, nodes: np.ndarray | None = None) -> np.ndarray:
        return self.air.view(90 - self.elevation, el, az, nodes, self.weights)

    @cached_property
    def table(self) -> np.ndarray:
        """(elevation, azimuth from source, 9): the three parts, on steps of sqrt(elevation) and azimuth."""
        nel, naz = 80, 37
        v, az = np.linspace(0, 1, nel), np.linspace(0, 180, naz)
        coarse = self._view(90 * v**2, az).reshape(nel, naz, 9)
        up = _spline(v, np.linspace(0, 1, self.NEL))
        # The sky is mirror-symmetric about the sun's plane, so the spline is mirrored at both ends.
        k = np.arange(-6, naz + 6)
        side = _spline(k * 5.0, np.linspace(0, 180, self.NAZ))
        mirrored = coarse[:, np.where(k < 0, -k, np.where(k >= naz, 2 * naz - 2 - k, k))]
        return np.einsum("ei,aj,ijc->eac", up, side, mirrored, optimize=True).astype(np.float32)

    @cached_property
    def horizon(self) -> np.ndarray:
        """Radiance factors at the horizon, for the haze in front of the ground."""
        return self.table[0]

    def relative(self, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Azimuth away from the source in degrees, and cosine of the angle to it as seen."""
        a = math.radians(self.azimuth)
        along = dirs[:, 1] * math.cos(a) + dirs[:, 0] * math.sin(a)
        across = dirs[:, 0] * math.cos(a) - dirs[:, 1] * math.sin(a)
        cos = np.clip(dirs @ self.seen.astype(dirs.dtype), -1, 1)
        return np.degrees(np.abs(np.arctan2(across, along))), cos

    def combine(self, parts: np.ndarray, cos: np.ndarray) -> np.ndarray:
        ray, aer = self.air.phase(cos)
        return parts[:, :3] * ray[:, None] + parts[:, 3:6] * aer[:, None] + parts[:, 6:]

    def radiance(self, el: np.ndarray, dirs: np.ndarray) -> np.ndarray:
        az, cos = self.relative(dirs)
        y = np.sqrt(np.maximum(el, 0) / 90) * (self.NEL - 1)
        x = az * ((self.NAZ - 1) / 180)
        iy = np.clip(y.astype(np.int32), 0, self.NEL - 2)
        ix = np.clip(x.astype(np.int32), 0, self.NAZ - 2)
        fy, fx = (y - iy)[:, None], (x - ix)[:, None]
        flat = self.table.reshape(-1, 9)
        k = iy * self.NAZ + ix
        a = flat[k] * (1 - fx) + flat[k + 1] * fx
        k += self.NAZ
        b = flat[k] * (1 - fx) + flat[k + 1] * fx
        return self.combine(a * (1 - fy) + b * fy, cos)


class Sky:
    """The sky over a point on the ground, for one position of the sun and one state of the air.

    `sun_elevation` and the moon's are geometric. A new `Air` costs a few seconds once per process; another sun
    position in the same air a fraction of a second.
    """

    def __init__(
        self, sun_azimuth: float, sun_elevation: float, air: Air | None = None, moon: Moon | None = None
    ):
        if not -90 <= sun_elevation <= 90:
            raise ValueError("sun_elevation must be between -90 and 90 degrees")
        self.air = air or Air()
        self.sun_azimuth, self.sun_elevation, self.moon = float(sun_azimuth), float(sun_elevation), moon
        self._atm = _atmosphere(self.air)
        self._sun = self._moon = None
        self.apparent_elevation = self._atm.apparent(self.sun_elevation)
        if sun_elevation > -20:
            self._sun = _Source(self._atm, sun_azimuth, sun_elevation, np.ones(len(_LAM)), _SUN_RADIUS)
        if moon is not None and moon.elevation > -10:
            self._moon = _Source(self._atm, moon.azimuth, moon.elevation, self._moonlight(moon), _MOON_RADIUS)
        self._sources = [s for s in (self._sun, self._moon) if s]
        self._clouds()

    def _moonlight(self, moon: Moon) -> np.ndarray:
        """Moonlight above the atmosphere relative to sunlight, per wavelength.

        Brightness by phase from Allen (1976), V = -12.73 when full; the moon reflects red better than blue (its
        B-V is 0.92 against the sun's 0.65).
        """
        phase = moon.phase_angle
        if phase is None:
            to_sun = _vector(self.sun_azimuth, self.sun_elevation)
            apart = float(np.clip(to_sun @ _vector(moon.azimuth, moon.elevation), -1, 1))
            phase = 180 - math.degrees(math.acos(apart))
        magnitude = -12.73 + 0.026 * phase + 4e-9 * phase**4
        lux = 10 ** (-0.4 * (magnitude + 13.98)) * (384400 / moon.distance_km) ** 2
        colour = (_LAM / 550) ** 1.1
        return colour * lux / float((colour @ _RGB) @ LUMA)

    def _clouds(self) -> None:
        """Average cloud: how much light, and how it is spread over the sky.

        Fully overcast, the ground gets Krochmann's 300 + 21000 sin(elevation) lux and the sky has the CIE
        (Moon-Spencer) gradation. In between, total light falls as 1 - (1 - r) N^3.4 (Kasten & Czeplak 1980), the
        sun shines for the fraction 1 - N, and what remains comes from the clouds. Clouds are white: their colour is
        that of all daylight, sun and sky together, made slightly bluer by light passing back and forth between the
        cloud top and the air above it (Lee & Hernandez-Andres 2005).
        """
        n = self.air.cloud_cover
        self._clear = 1 - n
        self._cloud_even, self._cloud_top = np.zeros(3), np.zeros(3)
        natural, lamp = self._night_parts()
        self._e_night = math.pi * (natural * _NIGHT_RGB * 1.15 + lamp * _LAMP_RGB * 1.6)
        if n:
            total = np.zeros(3)
            above = 0.75 * 0.75 * _rayleigh_depth(_LAM)  # share the air above a cloud sends back down
            bluer = 1 / (1 - 0.75 * above / (1 + above))
            for s in self._sources:
                e = max(float(s.horizontal_rgb @ LUMA), 1e-30)
                day = _SUNLIGHT_LUX / max(float((s.tint @ _RGB) @ LUMA), 1e-30)
                sine = max(math.sin(math.radians(s.apparent)), 0.0)
                clear_at = e * day
                if s.apparent < 0:
                    ref = _Source(s.air, 0, 90 - float(s.air.geo_ground[-1]), np.ones(len(_LAM)), _SUN_RADIUS)
                    clear_at = float(ref.horizontal_rgb @ LUMA)
                passed = min(0.9, (300 + 21000 * sine) / clear_at)
                colour = (s.horizontal * bluer) @ s.weights
                total += (
                    colour
                    * float(s.horizontal_rgb @ LUMA)
                    / float(colour @ LUMA)
                    * (n - (1 - passed) * n**3.4)
                )
            total += math.pi * natural * _NIGHT_RGB * (n - 0.7 * n**3.4)
            # Clouds throw city light back: about 3 times in the country, 10 times in a city (Kyba et al. 2011).
            gain = 3 * 10 ** (0.52 * min(1, max(0, math.log10(max(lamp, 1e-9) / 3e-4) / 1.5)))
            total += math.pi * lamp * _LAMP_RGB * gain * n
            level = total / (math.pi * (1 + 4 * n / 3))
            self._cloud_even, self._cloud_top = level, level * 2 * n
        ground = self._clear * self._e_night + math.pi * (self._cloud_even + self._cloud_top * 2 / 3)
        ground = ground * np.array(self.air.albedo)
        for s in self._sources:
            ground = ground + self._clear * (s.horizontal * self._atm.albedo) @ s.weights
        self._ground = _in_gamut((ground / math.pi)[None])[0]
        self._haze = self._atm.ext[0] @ _RGB / _RGB.sum(0)  # RGB extinction per km at the ground

    def _night_parts(self) -> tuple[float, float]:
        return _NIGHT_ZENITH, self.air.light_pollution

    def _night(self, el: np.ndarray) -> np.ndarray:
        """Airglow, stars and city glow by elevation. Airglow brightens towards the horizon (van Rhijn)."""
        s = np.sin(np.radians(np.maximum(el, 0)))
        rhijn = 1 / np.sqrt(1 - (1 - s * s) * (_R / (_R + 100)) ** 2)
        mass = 1 / (s + 0.50572 * (np.maximum(el, 0) + 6.07995) ** -1.6364)
        depth = float(self._atm.ext[:, 7] @ np.gradient(np.linspace(0, 1, _NU) ** 2 * _TOP))
        # What the air takes from starlight it mostly scatters back in from the rest of the sky.
        through = np.exp(-depth * mass)
        natural = (0.6 * rhijn + 0.4) * through + 0.85 * (1 - through)
        natural = natural * _NIGHT_ZENITH / (math.exp(-depth) + 0.85 * (1 - math.exp(-depth)))
        lamp = self.air.light_pollution * (1 + 4 * (1 - s) ** 3)
        return natural[..., None] * _NIGHT_RGB + lamp[..., None] * _LAMP_RGB

    @cached_property
    def _fixed(self) -> np.ndarray:
        """Everything that depends on elevation only, on the tables' elevation steps."""
        el = 90 * np.linspace(0, 1, _Source.NEL) ** 2
        cloud = self._cloud_even + self._cloud_top * np.sin(np.radians(el))[:, None]
        return (self._clear * self._night(el) + cloud).astype(np.float32)

    # -- radiance --

    def _radiance(self, dirs: np.ndarray) -> np.ndarray:
        z = np.clip(dirs[:, 2], -1, 1)
        el = np.degrees(np.arcsin(z))
        out = _lerp(self._fixed, np.sqrt(np.maximum(el, 0) / 90) * (_Source.NEL - 1))
        for s in self._sources:
            out += s.radiance(el, dirs) * np.float32(self._clear)
        down = z < 0
        if down.any():
            # The ground, seen from eye height through the haze in front of it.
            far = np.minimum(_EYE_KM / np.maximum(-z[down], 1e-9), math.sqrt(2 * _R * _EYE_KM))
            left = np.exp(-far[:, None] * self._haze.astype(np.float32))
            out[down] = out[down] * (1 - left) + self._ground.astype(np.float32) * left
        return _in_gamut(out)

    def radiance(self, dirs: np.ndarray) -> np.ndarray:
        """Luminous RGB radiance in cd/m2 arriving from unit vectors (..., 3), without the discs of sun and moon.

        Below the horizon this is flat ground with the air's albedo, seen from 2 m.
        """
        dirs = np.asarray(dirs, dtype=np.float32)
        flat = dirs.reshape(-1, 3)
        for s in self._sources:
            s.table  # noqa: B018  build once, before the threads
        self._fixed  # noqa: B018
        size = 1 << 16
        if len(flat) <= size:
            return self._radiance(flat).reshape(dirs.shape)
        out = np.empty_like(flat)

        def work(i: int) -> None:
            out[i : i + size] = self._radiance(flat[i : i + size])

        list(_threads.map(work, range(0, len(flat), size)))
        return out.reshape(dirs.shape)

    # -- the lights --

    @property
    def sun_illuminance(self) -> np.ndarray:
        """RGB lux from the sun's disc on a surface facing it, at the ground, averaged over passing clouds."""
        return self._sun.beam_rgb * self._clear if self._sun else np.zeros(3)

    @property
    def moon_illuminance(self) -> np.ndarray:
        """RGB lux from the moon's disc on a surface facing it."""
        return self._moon.beam_rgb * self._clear if self._moon else np.zeros(3)

    def disc_radiance(self, body: Literal["sun", "moon"] = "sun") -> np.ndarray:
        """Mean RGB cd/m2 of the visible disc in a clear patch of sky; zero once it has set."""
        s = self._sun if body == "sun" else self._moon
        if s is None or not s.beam.any():
            return np.zeros(3)
        middle = max(s.apparent, 0.5 * max(s.apparent + s.radius, 0))
        t = np.array([np.interp(90 - middle, self._atm.app_ground, c) for c in self._atm.ground_trans.T])
        solid = 2 * math.pi * (1 - math.cos(math.radians(s.radius)))
        return _in_gamut((t @ s.weights / solid)[None])[0]

    @cached_property
    def _irradiance_table(self) -> np.ndarray:
        """Illuminance from the upper hemisphere: (normal elevation step 5, azimuth step 7.5, RGB)."""
        az = (np.arange(720) + 0.5) * 0.5
        el = (np.arange(180) + 0.5) * 0.5
        a, e = np.radians(az), np.radians(el)[:, None]
        dirs = np.stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e) * np.ones_like(a)], -1)
        solid = (np.cos(e) * math.radians(0.5) ** 2)[..., None]
        power = (self.radiance(dirs) * solid).reshape(60, 3, 240, 3, 3).sum((1, 3)).reshape(-1, 3)
        mean = (dirs * solid).reshape(60, 3, 240, 3, 3).sum((1, 3)).reshape(-1, 3)
        mean = (mean / np.linalg.norm(mean, axis=1, keepdims=True)).astype(np.float32)
        ne, na = np.meshgrid(
            np.radians(np.linspace(-90, 90, 37)), np.radians(np.arange(49) * 7.5), indexing="ij"
        )
        normals = np.stack([np.cos(ne) * np.sin(na), np.cos(ne) * np.cos(na), np.sin(ne)], -1).reshape(-1, 3)
        out = np.concatenate(
            [np.maximum(n.astype(np.float32) @ mean.T, 0) @ power for n in np.array_split(normals, 8)]
        )
        return out.reshape(37, 49, 3)

    def irradiance(self, normals: np.ndarray, ground: bool = True) -> np.ndarray:
        """RGB lux on surfaces with these unit normals (..., 3) from the open sky, without sun and moon discs.

        `ground` adds light reflected by flat, fully lit ground (sun included).
        """
        n = np.asarray(normals, dtype=float)
        el = np.degrees(np.arcsin(np.clip(n[..., 2], -1, 1)))
        az = np.degrees(np.arctan2(n[..., 0], n[..., 1])) % 360
        y, x = (el + 90) / 5, az / 7.5
        i, j = np.clip(y.astype(int), 0, 35), np.clip(x.astype(int), 0, 47)
        fy, fx = (y - i)[..., None], (x - j)[..., None]
        t = self._irradiance_table
        e = (t[i, j] * (1 - fx) + t[i, j + 1] * fx) * (1 - fy) + (
            t[i + 1, j] * (1 - fx) + t[i + 1, j + 1] * fx
        ) * fy
        if ground:
            e = e + math.pi * self._ground * (0.5 * (1 - n[..., 2:]))
        return e

    # -- environment map --

    @staticmethod
    def environment_directions(width: int, heading: float = 0) -> np.ndarray:
        """Unit vectors (width/2, width, 3) of the pixel centres of `environment`."""
        az = np.radians(heading + (np.arange(width) + 0.5) / width * 360 - 180)
        el = np.radians(90 - (np.arange(width // 2) + 0.5) / (width // 2) * 180)[:, None]
        return np.stack(
            [np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el) * np.ones_like(az)], -1
        ).astype(np.float32)

    def environment(self, width: int = 2048, sun: bool = True, heading: float = 0) -> np.ndarray:
        """Equirectangular RGB radiance in cd/m2, float32, (width/2, width, 3).

        The top row is the zenith, the centre column looks towards `heading` (north by default) and azimuth grows
        to the right: east is at three quarters of the width. With `sun`, the discs of sun and moon are drawn where they are
        seen, with a total that gives exactly `sun_illuminance`, however few pixels they cover. Noon sun is about
        1.5e9 cd/m2, beyond a 16-bit half float.
        """
        if width < 8 or width % 2:
            raise ValueError("width must be an even number of at least 8")
        image = self.radiance(self.environment_directions(width, heading))
        if sun:
            for s in self._sources:
                self._draw(image, s, heading)
        return image

    def _draw(self, image: np.ndarray, s: _Source, heading: float) -> None:
        lux = s.beam_rgb * self._clear
        if not lux.any():
            return
        h, w = image.shape[:2]
        pixel = 360 / w
        sub = max(4, math.ceil(pixel / 0.02))
        rows = np.arange(
            max(0, int((90 - s.apparent - 0.35) / pixel)), min(h, int((90 - s.apparent + 0.35) / pixel) + 1)
        )
        reach = 0.35 / max(math.cos(math.radians(min(abs(s.apparent) + 0.35, 90))), 1e-6)
        x0 = ((s.azimuth - heading + 180) % 360) / pixel
        half = min(math.ceil(reach / pixel) + 1, w // 2)
        cols = np.arange(int(x0) - half, int(x0) - half + min(2 * half + 1, w))
        seen = 90 - (rows[:, None] + (np.arange(sub) + 0.5) / sub) * pixel
        atm = self._atm
        true = np.interp(seen, 90 - atm.app_ground[::-1], 90 - atm.geo_ground[::-1])
        turn = np.radians(((cols[:, None] + (np.arange(sub) + 0.5) / sub) - x0) * pixel)
        e, e0 = np.radians(true)[:, :, None, None], math.radians(s.elevation)
        # Haversine: single-precision-safe at small angles.
        apart = np.sin((e - e0) / 2) ** 2 + np.cos(e) * math.cos(e0) * np.sin(turn / 2) ** 2
        inside = (apart < math.sin(math.radians(s.radius) / 2) ** 2) & (seen >= 0)[:, :, None, None]
        cover = inside.mean((1, 3))
        solid = np.radians(pixel) * (
            np.sin(np.radians(90 - rows * pixel)) - np.sin(np.radians(90 - (rows + 1) * pixel))
        )
        total = float((cover * solid[:, None]).sum())
        if total <= 0:  # a sliver thinner than the sampling
            row = min(h - 1, max(0, int((90 - max(s.apparent, 0.0)) / pixel - 1e-6)))
            band = math.sin(math.radians(90 - row * pixel)) - math.sin(math.radians(90 - (row + 1) * pixel))
            image[row, int(x0) % w] += (lux / (math.radians(pixel) * band)).astype(np.float32)
            return
        image[np.ix_(rows, cols % w)] += (cover[..., None] * lux / total).astype(np.float32)

    # -- aerial perspective --

    _FAR = np.concatenate([[0], np.geomspace(0.01, 300, 48)])  # km

    @cached_property
    def _aerial_tables(self) -> tuple[np.ndarray, list[np.ndarray]]:
        v = np.linspace(-1, 1, 41)
        el = 90 * v * np.abs(v)
        az = np.linspace(0, 180, 19)
        mu = np.sin(np.radians(el))
        fine = np.concatenate([[0], np.geomspace(0.01, 300, 48 * 3 - 2)])
        pick = np.concatenate([[0], np.arange(1, len(fine), 3)])
        # Paths that go down end at the ground; beyond it the last value simply stays.
        nodes = np.minimum(fine, np.where(mu < -1e-6, 0.3 / np.maximum(-mu, 1e-6), np.inf)[:, None])
        mid, ds = 0.5 * (nodes[:, 1:] + nodes[:, :-1]), np.diff(nodes, axis=1)
        h = np.maximum(np.sqrt(_R**2 + mid**2 + 2 * _R * mu[:, None] * mid) - _R, 0)
        tau = np.cumsum(_lerp(self._atm.ext, _hu(h) * (_NU - 1)) * ds[..., None], 1)
        tau = np.concatenate([np.zeros_like(tau[:, :1]), tau], 1)[:, pick]
        rgb = np.maximum(np.exp(-tau) @ (_RGB / _RGB.sum(0)), 1e-12)
        per_km = -np.log(rgb) / np.maximum(self._FAR, 1e-9)[:, None]
        per_km[:, 0] = per_km[:, 1]
        tables = []
        for s in self._sources:
            t = np.stack([s._view(np.array([e]), az, n)[0] for e, n in zip(el, nodes, strict=True)])[
                :, :, pick
            ]
            tables.append(np.moveaxis(t.reshape(*t.shape[:3], 9), 1, 2).astype(np.float32))
        return per_km.astype(
            np.float32
        ), tables  # (elevation, distance, RGB), (elevation, distance, azimuth, 9)

    def _aerial(self, distance: np.ndarray, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        per_km, tables = self._aerial_tables
        km = np.clip(distance / 1000, 0, self._FAR[-1])
        el = np.degrees(np.arcsin(np.clip(dirs[:, 2], -1, 1)))
        y = (np.sign(el) * np.sqrt(np.abs(el) / 90) + 1) * 20
        first, ratio = 0.01, math.log(300 / 0.01) / 47
        d = np.where(km < first, km / first, 1 + np.log(np.maximum(km, first) / first) / ratio)
        ny, nd = per_km.shape[:2]
        iy, iz = np.clip(y.astype(np.int64), 0, ny - 2), np.clip(d.astype(np.int64), 0, nd - 2)
        fy, fz = (y - iy).astype(np.float32)[:, None], (d - iz).astype(np.float32)[:, None]
        corners = [(0, 0, (1 - fy) * (1 - fz)), (0, 1, (1 - fy) * fz), (1, 0, fy * (1 - fz)), (1, 1, fy * fz)]
        depth = sum(per_km[iy + a, iz + b] * w for a, b, w in corners) * km.astype(np.float32)[:, None]
        left = np.exp(-depth)
        light = (1 - left) * (self._clear * self._night(np.zeros(1))[0] + self._cloud_even).astype(np.float32)
        for s, t in zip(self._sources, tables, strict=True):
            az, cos = s.relative(dirs)
            x = az / 10
            ix = np.clip(x.astype(np.int64), 0, 17)
            fx = (x - ix).astype(np.float32)[:, None]
            parts = sum(
                (t[iy + a, iz + b, ix] * (1 - fx) + t[iy + a, iz + b, ix + 1] * fx) * w for a, b, w in corners
            )
            light += s.combine(parts, cos) * np.float32(self._clear)
        return left, _in_gamut(light)

    def aerial(self, distance_m: np.ndarray, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Air between the eye and something `distance_m` (...) away along unit vectors `dirs` (..., 3).

        Returns (transmittance RGB, light added RGB in cd/m2): what is seen is `object * t + light`. The eye is on
        the ground; up to 300 km. Transmittance is averaged over each colour channel for sunlit, neutral objects.
        """
        dirs = np.asarray(dirs, dtype=np.float32)
        shape = np.broadcast_shapes(np.shape(distance_m), dirs.shape[:-1])
        far = np.broadcast_to(np.asarray(distance_m, dtype=np.float32), shape).reshape(-1)
        flat = np.broadcast_to(dirs, shape + (3,)).reshape(-1, 3)
        self._aerial_tables  # noqa: B018
        left, light = np.empty_like(flat), np.empty_like(flat)
        size = 1 << 16

        def work(i: int) -> None:
            left[i : i + size], light[i : i + size] = self._aerial(far[i : i + size], flat[i : i + size])

        list(_threads.map(work, range(0, len(flat), size)))
        return left.reshape(shape + (3,)), light.reshape(shape + (3,))
