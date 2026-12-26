"""Read and write high dynamic range pictures with numpy alone: Radiance `.hdr` and OpenEXR `.exr`.

Pictures are (height, width, 3) float32 arrays of linear RGB, first row at the top, Rec.709 primaries. Values are
stored as given, never scaled or tone mapped. `write` and `read` choose by file ending.

EXR: single-part scanline files, half or 32-bit float, uncompressed, ZIPS or ZIP. The reader also takes RLE files
and any channel names that include R, G, B or a lone Y. Tiles, multi-part, deep data and the lossy or wavelet
compressions (PIZ, PXR24, B44, DWA) are refused with a clear message.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Literal

import numpy as np

from agentmap.core import AgentMapError

Metadata = dict[str, str | int | float]
HALF_MAX = 65504.0
_REC709 = (0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290)


def write(path: str | Path, rgb: np.ndarray, metadata: Metadata | None = None) -> None:
    """Write `.exr` or `.hdr` by file ending."""
    _by_ending(path, write_exr, write_hdr)(path, rgb, metadata)


def read(path: str | Path) -> tuple[np.ndarray, Metadata]:
    """Read `.exr` or `.hdr`, giving the picture and its metadata."""
    return _by_ending(path, read_exr, read_hdr)(path)


def _by_ending(path, exr, hdr):
    ending = Path(path).suffix.lower()
    if ending == ".exr":
        return exr
    if ending in (".hdr", ".pic", ".rgbe"):
        return hdr
    raise AgentMapError(f"{Path(path).name}: HDR pictures are .exr or .hdr files")


def _check(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or 0 in rgb.shape:
        raise ValueError(f"expected a (height, width, 3) picture, got shape {rgb.shape}")
    rgb = rgb.astype(np.float32)
    if not np.isfinite(rgb).all():
        raise ValueError("the picture contains infinite or undefined values")
    return rgb


# --- Radiance ----------------------------------------------------------------------------------------------------


def to_rgbe(rgb: np.ndarray) -> np.ndarray:
    """Shared-exponent bytes. Mantissas are rounded to nearest, so readers that decode m/256 are unbiased."""
    rgb = np.maximum(rgb, 0).astype(np.float64)
    top = rgb.max(-1)
    exponent = np.frexp(top)[1]
    exponent = np.where(np.rint(np.ldexp(top, 8 - exponent)) > 255, exponent + 1, exponent)
    if (exponent > 127).any():
        raise ValueError("values above 1.7e38 do not fit the Radiance format")
    out = np.zeros(rgb.shape[:-1] + (4,), np.uint8)
    out[..., :3] = np.rint(np.ldexp(rgb, (8 - exponent)[..., None]))
    out[..., 3] = exponent + 128
    out[(top < 1e-38) | (exponent < -127)] = 0
    return out


def from_rgbe(rgbe: np.ndarray) -> np.ndarray:
    exponent = rgbe[..., 3:].astype(np.int32)
    return np.where(exponent > 0, np.ldexp(rgbe[..., :3].astype(np.float32), exponent - 136), 0).astype(
        np.float32
    )


def _pack_runs(row: np.ndarray) -> bytes:
    """Radiance run-length coding of one channel of one scanline."""
    starts = np.concatenate([[0], np.flatnonzero(row[1:] != row[:-1]) + 1])
    lengths = np.diff(np.append(starts, len(row)))
    long = lengths >= 4
    runs = list(zip(starts[long].tolist(), lengths[long].tolist(), strict=True))
    data = row.tobytes()
    out = bytearray()
    done = 0
    for start, length in [*runs, (len(row), 0)]:
        for i in range(done, start, 128):
            piece = data[i : min(i + 128, start)]
            out.append(len(piece))
            out += piece
        done = start + length
        while length:
            n = min(127, length)
            out += bytes((128 + n, data[start]))
            length -= n
    return bytes(out)


def write_hdr(path: str | Path, rgb: np.ndarray, metadata: Metadata | None = None) -> None:
    """Radiance RGBE with run-length coding. Negative values become 0; precision is about 0.4 % of the brightest
    channel of each pixel."""
    rgb = _check(rgb)
    height, width = rgb.shape[:2]
    lines = ["#?RADIANCE"]
    for key, value in (metadata or {}).items():
        text = " ".join(str(value).split())
        if "=" in key or not key.strip() or key.upper() in ("FORMAT", "EXPOSURE", "COLORCORR", "PRIMARIES"):
            raise ValueError(f"{key!r} cannot be used as a metadata name in a Radiance file")
        lines.append(f"{' '.join(key.split())}={text}")
    lines += ["PRIMARIES=" + " ".join(f"{v:.4f}" for v in _REC709), "FORMAT=32-bit_rle_rgbe"]
    header = "\n".join(lines) + f"\n\n-Y {height} +X {width}\n"
    rgbe = to_rgbe(rgb)
    if 8 <= width < 32768:
        mark = bytes((2, 2, width >> 8, width & 255))
        body = b"".join(mark + b"".join(_pack_runs(row[:, c]) for c in range(4)) for row in rgbe)
    else:
        body = rgbe.tobytes()
    Path(path).write_bytes(header.encode("utf-8") + body)


def read_hdr(path: str | Path) -> tuple[np.ndarray, Metadata]:
    data = Path(path).read_bytes()
    name = Path(path).name
    if not data.startswith(b"#?"):
        raise AgentMapError(f"{name} is not a Radiance picture")
    metadata: Metadata = {}
    scale = 1.0
    at = data.index(b"\n") + 1
    while True:
        end = data.find(b"\n", at)
        if end < 0:
            raise AgentMapError(f"{name}: the header has no end")
        line = data[at:end].decode("utf-8", "replace").strip()
        at = end + 1
        if not line:
            break
        key, eq, value = line.partition("=")
        if not eq or line.startswith("#"):
            continue
        if key == "FORMAT":
            if value.strip() != "32-bit_rle_rgbe":
                raise AgentMapError(f"{name}: pixel format {value.strip()!r} is not supported, only RGBE")
        elif key == "EXPOSURE":
            scale /= float(value)
        elif key != "PRIMARIES":
            metadata[key] = value
    end = data.index(b"\n", at)
    size = data[at:end].split()
    at = end + 1
    if len(size) != 4 or size[0] not in (b"-Y", b"+Y") or size[2] not in (b"+X", b"-X"):
        raise AgentMapError(f"{name}: unsupported picture orientation {data[at:end]!r}")
    height, width = int(size[1]), int(size[3])
    out = np.empty((height, width, 4), np.uint8)
    mark = bytes((2, 2, width >> 8, width & 255)) if 8 <= width < 32768 else None
    try:
        for y in range(height):
            if mark is None or data[at : at + 4] != mark:
                at = _old_scanline(data, at, out[y])
                continue
            at += 4
            for c in range(4):
                row = bytearray()
                while len(row) < width:
                    n = data[at]
                    if n > 128:
                        row += data[at + 1 : at + 2] * (n - 128)
                        at += 2
                    else:
                        if not n:
                            raise ValueError
                        row += data[at + 1 : at + 1 + n]
                        at += 1 + n
                out[y, :, c] = np.frombuffer(row, np.uint8)
    except (IndexError, ValueError):
        raise AgentMapError(f"{name}: the pixel data is damaged or cut off") from None
    rgb = from_rgbe(out)
    if size[0] == b"+Y":
        rgb = rgb[::-1]
    if size[2] == b"-X":
        rgb = rgb[:, ::-1]
    return np.ascontiguousarray(rgb * np.float32(scale)), metadata


def _old_scanline(data: bytes, at: int, row: np.ndarray) -> int:
    """Uncompressed pixels, with the original format's repeat marker (1, 1, 1, count)."""
    width, x, shift = len(row), 0, 0
    whole = np.frombuffer(data, np.uint8, min(4 * width, len(data) - at), at)
    if len(whole) == 4 * width:
        pixels = whole.reshape(-1, 4)
        if not (pixels[:, :3] == 1).all(1).any():
            row[:] = pixels
            return at + 4 * width
    while x < width:
        pixel = data[at : at + 4]
        if len(pixel) < 4:
            raise ValueError
        at += 4
        if pixel[:3] == b"\x01\x01\x01":
            if not x:
                raise ValueError
            n = pixel[3] << shift
            row[x : x + n] = row[x - 1]
            x += n
            shift += 8
        else:
            row[x] = np.frombuffer(pixel, np.uint8)
            x += 1
            shift = 0
    return at


# --- OpenEXR -----------------------------------------------------------------------------------------------------

_TYPES = {0: np.dtype("<u4"), 1: np.dtype("<f2"), 2: np.dtype("<f4")}
_BLOCK = {0: 1, 1: 1, 2: 1, 3: 16}  # scanlines per chunk: none, RLE, ZIPS, ZIP
_NAMES = {4: "PIZ", 5: "PXR24", 6: "B44", 7: "B44A", 8: "DWAA", 9: "DWAB"}


def write_exr(
    path: str | Path,
    rgb: np.ndarray,
    metadata: Metadata | None = None,
    pixel: Literal["auto", "half", "float"] = "auto",
    compression: Literal["zip", "zips", "none"] = "zip",
    white_luminance: float | None = 1.0,
) -> None:
    """OpenEXR scanline file.

    `auto` stores halves unless something is brighter than 65504, which a half cannot hold and the sun always is,
    or the picture is so dark that halves lose precision. `white_luminance` is the standard attribute saying how many
    cd/m2 RGB (1, 1, 1) stands for; None leaves it out.
    """
    rgb = _check(rgb)
    peak = float(np.abs(rgb).max())
    if pixel == "auto":
        pixel = "float" if peak > HALF_MAX or 0 < peak < 0.1 else "half"
    if pixel == "half" and peak > HALF_MAX:
        raise ValueError(f"the brightest value, {peak:.4g}, does not fit a half float; use pixel='float'")
    code = 1 if pixel == "half" else 2
    method = {"none": 0, "zips": 2, "zip": 3}[compression]
    height, width = rgb.shape[:2]

    # An sRGB "chromaticities" and "whiteLuminance" make the meaning of the numbers explicit.
    channels = b"".join(c + b"\0" + struct.pack("<iB3xii", code, 0, 1, 1) for c in (b"B", b"G", b"R")) + b"\0"
    window = struct.pack("<4i", 0, 0, width - 1, height - 1)
    header = [
        ("channels", "chlist", channels),
        ("compression", "compression", bytes((method,))),
        ("dataWindow", "box2i", window),
        ("displayWindow", "box2i", window),
        ("lineOrder", "lineOrder", b"\0"),
        ("pixelAspectRatio", "float", struct.pack("<f", 1)),
        ("screenWindowCenter", "v2f", struct.pack("<2f", 0, 0)),
        ("screenWindowWidth", "float", struct.pack("<f", 1)),
        ("chromaticities", "chromaticities", struct.pack("<8f", *_REC709)),
    ]
    if white_luminance is not None:
        header.append(("whiteLuminance", "float", struct.pack("<f", white_luminance)))
    taken = {h[0] for h in header}
    for key, value in (metadata or {}).items():
        if key in taken or not key or "\0" in key or len(key.encode()) > 255:
            raise ValueError(f"{key!r} cannot be used as a metadata name in an EXR file")
        if isinstance(value, float):
            header.append((key, "float", struct.pack("<f", value)))
        elif isinstance(value, int) and not isinstance(value, bool) and -(2**31) <= value < 2**31:
            header.append((key, "int", struct.pack("<i", value)))
        else:
            header.append((key, "string", str(value).encode("utf-8")))
    long_names = any(len(h[0].encode()) > 31 for h in header)
    head = struct.pack("<ii", 20000630, 2 | (0x400 if long_names else 0))
    for key, kind, value in header:
        head += key.encode() + b"\0" + kind.encode() + b"\0" + struct.pack("<i", len(value)) + value
    head += b"\0"

    planes = rgb[..., ::-1].astype(_TYPES[code]).transpose(0, 2, 1)  # (row, channel B G R, column)
    chunks = []
    for y in range(0, height, _BLOCK[method]):
        raw = planes[y : y + _BLOCK[method]].tobytes()
        packed = _zip(raw) if method else raw
        body = packed if len(packed) < len(raw) else raw
        chunks.append(struct.pack("<ii", y, len(body)) + body)
    offset = len(head) + 8 * len(chunks)
    table = bytearray()
    for chunk in chunks:
        table += struct.pack("<Q", offset)
        offset += len(chunk)
    with Path(path).open("wb") as f:
        f.write(head)
        f.write(table)
        f.writelines(chunks)


def _zip(raw: bytes) -> bytes:
    """Even bytes, then odd bytes, then differences offset by 128, then deflate."""
    a = np.frombuffer(raw, np.uint8)
    a = np.concatenate([a[::2], a[1::2]])
    d = a.copy()
    d[1:] = a[1:] - a[:-1] + np.uint8(128)
    return zlib.compress(d.tobytes(), 4)


def _undo_split(packed: bytes) -> bytes:
    d = np.frombuffer(packed, np.uint8).copy()
    d[1:] += np.uint8(128)
    a = np.cumsum(d, dtype=np.uint8)
    out = np.empty_like(a)
    half = (len(a) + 1) // 2
    out[::2], out[1::2] = a[:half], a[half:]
    return out.tobytes()


def _undo_rle(packed: bytes) -> bytes:
    out, at = bytearray(), 0
    while at < len(packed):
        n = packed[at] - 256 if packed[at] > 127 else packed[at]
        if n < 0:
            out += packed[at + 1 : at + 1 - n]
            at += 1 - n
        else:
            out += packed[at + 1 : at + 2] * (n + 1)
            at += 2
    return bytes(out)


def read_exr(path: str | Path) -> tuple[np.ndarray, Metadata]:
    data = Path(path).read_bytes()
    name = Path(path).name
    if data[:4] != struct.pack("<i", 20000630):
        raise AgentMapError(f"{name} is not an OpenEXR picture")
    (version,) = struct.unpack_from("<i", data, 4)
    if version & (0x200 | 0x800 | 0x1000):
        raise AgentMapError(f"{name}: tiled, multi-part and deep EXR files are not supported")
    try:
        return _read_scanlines(data, name)
    except (struct.error, IndexError, ValueError, KeyError, zlib.error):
        raise AgentMapError(f"{name}: the file is damaged or cut off") from None


def _read_scanlines(data: bytes, name: str) -> tuple[np.ndarray, Metadata]:
    at = 8

    def text() -> str:
        nonlocal at
        end = data.index(b"\0", at)
        value = data[at:end].decode("utf-8", "replace")
        at = end + 1
        return value

    head: dict[str, bytes] = {}
    metadata: Metadata = {}
    while key := text():
        kind = text()
        (size,) = struct.unpack_from("<i", data, at)
        value = data[at + 4 : at + 4 + size]
        at += 4 + size
        head[key] = value
        if kind == "string":
            metadata[key] = value.decode("utf-8", "replace")
        elif kind in ("float", "int") and key not in ("pixelAspectRatio", "screenWindowWidth"):
            metadata[key] = struct.unpack("<f" if kind == "float" else "<i", value)[0]
    table = at

    channels, chlist, at = [], head["channels"], 0
    while chlist[at] != 0:
        end = chlist.index(b"\0", at)
        code, _, dx, dy = struct.unpack_from("<iB3xii", chlist, end + 1)
        if (dx, dy) != (1, 1):
            raise AgentMapError(f"{name}: subsampled channels are not supported")
        channels.append((chlist[at:end].decode(), _TYPES[code]))
        at = end + 17
    method = head["compression"][0]
    if method not in _BLOCK:
        raise AgentMapError(f"{name}: {_NAMES.get(method, 'unknown')} compression is not supported; use ZIP")
    x0, y0, x1, y1 = struct.unpack("<4i", head["dataWindow"])
    width, height = x1 - x0 + 1, y1 - y0 + 1
    names = [c for c, _ in channels]
    wanted = ["R", "G", "B"] if {"R", "G", "B"} <= set(names) else ["Y"] * 3 if "Y" in names else None
    if wanted is None:
        raise AgentMapError(f"{name} has no R, G, B or Y channels, only {', '.join(names)}")
    stride = width * sum(t.itemsize for _, t in channels)
    out = np.empty((height, width, 3), np.float32)
    count = -(-height // _BLOCK[method])
    for offset in struct.unpack_from(f"<{count}Q", data, table):
        y, size = struct.unpack_from("<ii", data, offset)
        body = data[offset + 8 : offset + 8 + size]
        first = y - y0
        rows = min(_BLOCK[method], height - first)
        if size < rows * stride:
            if method:
                body = _undo_split(_undo_rle(body) if method == 1 else zlib.decompress(body))
        block = np.frombuffer(body, np.uint8, rows * stride).reshape(rows, stride)
        start, found = 0, {}
        for channel, kind in channels:
            end = start + width * kind.itemsize
            found[channel] = np.ascontiguousarray(block[:, start:end]).view(kind)
            start = end
        for i, channel in enumerate(wanted):
            out[first : first + rows, :, i] = found[channel]
    return out, metadata
