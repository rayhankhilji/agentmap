"""Offline checks of the HDR readers and writers. They were also checked against OpenEXR, OpenCV and imageio."""

import struct

import numpy as np
import pytest

from agentmap.atmosphere import hdr
from agentmap.core import AgentMapError


def picture(h=37, w=61, peak=1.6e9):
    rng = np.random.default_rng(4)
    a = np.exp(rng.uniform(-9, 9, (h, w, 3))).astype(np.float32)
    a[5:20] = 1234.5  # long runs
    a[3, 4] = peak
    a[0, 0] = 0
    return a


@pytest.mark.parametrize("compression", ["zip", "zips", "none"])
def test_exr_float_is_exact(tmp_path, compression):
    a = picture()
    hdr.write_exr(tmp_path / "a.exr", a, {"comments": "Sharjah, 25.3°N", "sunElevation": 30.5}, compression=compression)
    b, meta = hdr.read_exr(tmp_path / "a.exr")
    assert np.array_equal(a, b)
    assert meta["comments"] == "Sharjah, 25.3°N"
    assert meta["sunElevation"] == 30.5
    assert meta["whiteLuminance"] == 1.0


def test_exr_picks_half_only_when_it_fits(tmp_path):
    small = picture(peak=60000.0)
    hdr.write_exr(tmp_path / "h.exr", small)
    b, _ = hdr.read_exr(tmp_path / "h.exr")
    assert np.array_equal(b, small.astype(np.float16).astype(np.float32))
    hdr.write_exr(tmp_path / "f.exr", picture())
    assert hdr.read_exr(tmp_path / "f.exr")[0].max() == np.float32(1.6e9)
    with pytest.raises(ValueError, match="half"):
        hdr.write_exr(tmp_path / "x.exr", picture(), pixel="half")


def test_exr_header_follows_the_specification(tmp_path):
    hdr.write_exr(tmp_path / "a.exr", picture(20, 9))
    data = (tmp_path / "a.exr").read_bytes()
    assert data[:8] == struct.pack("<ii", 20000630, 2)
    assert data[8:24] == b"channels\0chlist\0"
    assert data[28:30] == b"B\0"  # channels are sorted by name
    # Two blocks of 16 scanlines; the first offset points at the chunk of line 0, the second at line 16.
    for start in range(len(data) - 16):
        first, second = struct.unpack_from("<QQ", data, start)
        if first == start + 16 and second < len(data) and struct.unpack_from("<i", data, second)[0] == 16:
            assert struct.unpack_from("<i", data, first)[0] == 0
            break
    else:
        pytest.fail("no offset table")


@pytest.mark.parametrize("width", [5, 8, 61, 400])
def test_radiance_keeps_colour_within_its_precision(tmp_path, width):
    a = picture(w=width)
    hdr.write_hdr(tmp_path / "a.hdr", a, {"SOFTWARE": "agentmap"})
    b, meta = hdr.read_hdr(tmp_path / "a.hdr")
    assert meta == {"SOFTWARE": "agentmap"}
    assert (np.abs(a - b) <= a.max(-1, keepdims=True) / 255).all()
    assert abs(b.sum() / a.sum() - 1) < 0.002


def test_radiance_reads_exposure_and_old_runs(tmp_path):
    pixel = bytes((128, 64, 32, 129))
    body = pixel + bytes((1, 1, 1, 3)) + bytes((1, 2, 3, 128))
    (tmp_path / "a.hdr").write_bytes(b"#?RADIANCE\nEXPOSURE=2\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 5\n" + body)
    b, _ = hdr.read_hdr(tmp_path / "a.hdr")
    assert np.allclose(b[0, :4], [0.5, 0.25, 0.125])


def test_mantissa_rounding_does_not_overflow():
    a = np.array([[255.7 / 256, 0.1, 0.0]], np.float32)
    assert np.allclose(hdr.from_rgbe(hdr.to_rgbe(a)), a, atol=0.005)


def test_errors_say_what_is_wrong(tmp_path):
    with pytest.raises(AgentMapError, match="exr or .hdr"):
        hdr.write(tmp_path / "a.png", picture())
    hdr.write(tmp_path / "a.exr", picture())
    data = (tmp_path / "a.exr").read_bytes()
    (tmp_path / "b.exr").write_bytes(data[: len(data) // 2])
    with pytest.raises(AgentMapError, match="damaged"):
        hdr.read(tmp_path / "b.exr")
    method = b"compression\0compression\0\x01\0\0\0"
    (tmp_path / "c.exr").write_bytes(data.replace(method + b"\x03", method + b"\x04"))
    with pytest.raises(AgentMapError, match="PIZ"):
        hdr.read(tmp_path / "c.exr")
    with pytest.raises(ValueError, match="undefined"):
        hdr.write(tmp_path / "d.exr", np.full((2, 2, 3), np.nan))
