// Where the sun is, after the low-precision formulas of the Astronomical Almanac (about 0.01 degrees, 1950 to 2050).
const R = Math.PI / 180

/** @returns {{azimuth: number, elevation: number}} degrees; azimuth clockwise from north. `ms` is Unix time. */
export function sun(ms, lat, lon) {
  const n = ms / 864e5 - 10957.5, L = 280.46 + 0.9856474 * n, g = (357.528 + 0.9856003 * n) * R
  const l = (L + 1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g)) * R, e = (23.439 - 4e-7 * n) * R
  const ra = Math.atan2(Math.cos(e) * Math.sin(l), Math.cos(l)), dec = Math.asin(Math.sin(e) * Math.sin(l))
  const h = ((18.697374558 + 24.06570982441908 * n) * 15 + lon) * R - ra, p = lat * R
  const up = Math.asin(Math.sin(p) * Math.sin(dec) + Math.cos(p) * Math.cos(dec) * Math.cos(h))
  const az = Math.atan2(-Math.cos(dec) * Math.sin(h), Math.sin(dec) * Math.cos(p) - Math.cos(dec) * Math.cos(h) * Math.sin(p))
  return { azimuth: ((az / R) % 360 + 360) % 360, elevation: up / R }
}
