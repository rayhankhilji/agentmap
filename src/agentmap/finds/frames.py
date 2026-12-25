"""Turn a video into the still pictures worth having: sharp, overlapping, none twice.

The video is decoded once into small grey pictures. Patches are followed from the last kept frame until only
some of them are still in view; the sharpest frame around that point is kept next. So frames are spaced by what
the camera saw, not by the clock: standing still adds nothing, a quick turn adds many. Where nothing can be
followed from one moment to the next, a cut or a blackout, a new segment begins. Only then are the chosen
frames decoded at full size.

Needs the `ffmpeg` and `ffprobe` programs.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, LatLon

from . import geotags, quality

# Share of the last kept frame that should still be in view: the next one is chosen inside this band.
OVERLAP = (0.65, 0.85)
_RATE = 10  # frames a second that are looked at
_FEW = 20  # fewer patches than this are not enough to follow
_HOLD = 0.7  # correlation at which a patch counts as found again
_WORKERS = 4
# Untrusted files: only real containers, never playlists, and nothing but local files behind them.
_SAFE = [
    "-protocol_whitelist",
    "file,pipe",
    "-format_whitelist",
    "mov,mp4,matroska,webm,avi,mpegts,mpeg,ogg,asf,flv",
]


class VideoInfo(BaseModel):
    duration_s: float
    fps: float = Field(description="Average; phones vary it while recording")
    width: int = Field(description="Upright, after rotation")
    height: int
    codec: str
    hdr: str | None = Field(default=None, description="'hlg' or 'pq'")
    equirectangular: bool = False
    created: datetime | None = Field(
        default=None, description="Start of recording as the file says; some phones write the end instead"
    )
    created_local: datetime | None = Field(default=None, description="Camera clock, zone not recorded")
    location: LatLon | None = Field(default=None, description="Where recording started, not where it went")
    make: str | None = None
    model: str | None = None
    telemetry: str | None = Field(default=None, description="'gopro' or 'subtitles'")


class Frame(BaseModel):
    path: Path
    t: float = Field(description="Seconds from the start of the video, by the frame's own timestamp")
    sharpness: float
    segment: int = Field(description="Frames of one segment follow each other without a break")
    overlap: float | None = Field(description="Share of the previous frame still in view; None after a break")
    width: int
    height: int


@dataclass(frozen=True)
class Pick:
    """A frame chosen from the small pictures, not decoded at full size yet."""

    pts: int
    t: float
    sharpness: float
    segment: int
    overlap: float | None
    video: str = ""  # tells the videos apart when several are thinned together


@dataclass
class Survey:
    """What one pass over a video found."""

    picks: list[Pick] = field(default_factory=list)
    seen: int = 0  # frames looked at
    blank: int = 0  # of these, without anything to follow


# The ffmpeg programs ------------------------------------------------------------------------------------------


def _source(path: Path) -> str:
    return f"file:{Path(path).resolve()}"


def _call(program: str, *args: str) -> bytes:
    try:
        done = subprocess.run([program, "-v", "error", *args], capture_output=True, stdin=subprocess.DEVNULL)
    except FileNotFoundError as e:
        raise _missing(program) from e
    if done.returncode:
        raise AgentMapError(_reason(done.stderr))
    return done.stdout


def _missing(program: str) -> AgentMapError:
    return AgentMapError(f"reading video needs the program {program!r}; install FFmpeg (https://ffmpeg.org)")


def _reason(log: bytes) -> str:
    """The last line of a log, without the folders of the person's computer."""
    lines = [x for x in log.decode("utf-8", "replace").splitlines() if x.strip()]
    return re.sub(r"(file:)?/\S*/", "", lines[-1]) if lines else "the file cannot be decoded"


def probe(path: str | Path) -> VideoInfo:
    """What a video file says about itself. Raises AgentMapError when it is not a readable video."""
    path = Path(path)
    if not path.is_file():
        raise AgentMapError(f"no such file: {path.name}")
    try:
        found = _probe(path)
    except AgentMapError as e:
        raise AgentMapError(f"cannot read video {path.name}: {e}") from e
    streams = found.get("streams", [])
    videos = [
        s
        for s in streams
        if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
    ]
    if not videos:
        raise AgentMapError(f"{path.name} contains no video")
    video, container = videos[0], found.get("format", {})
    tags = {k.lower(): v for s in (video, container) for k, v in s.get("tags", {}).items()}
    sides = video.get("side_data_list", [])

    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    if not width or not height:
        raise AgentMapError(f"{path.name} does not say how large its picture is; it is probably cut off")
    width = max(1, round(width * _ratio(video.get("sample_aspect_ratio"), 1.0)))
    turned = next((float(s["rotation"]) for s in sides if "rotation" in s), 0.0)
    if round(turned / 90) % 2:
        width, height = height, width

    def tag(*names: str) -> str | None:
        return next((tags[n] for n in names if tags.get(n)), None)

    gopro = any("gopro" in s.get("tags", {}).get("handler_name", "").lower() for s in streams)
    kinds = {
        s.get("codec_tag_string") if s.get("codec_type") == "data" else s.get("codec_type") for s in streams
    }
    when = _date(tag("com.apple.quicktime.creationdate", "creation_time"))
    return VideoInfo(
        duration_s=float(container.get("duration") or video.get("duration") or 0),
        fps=round(_ratio(video.get("avg_frame_rate"), 0.0) or _ratio(video.get("r_frame_rate"), 0.0), 3),
        width=width,
        height=height,
        codec=video.get("codec_name", "unknown"),
        hdr={"arib-std-b67": "hlg", "smpte2084": "pq"}.get(video.get("color_transfer", "")),
        equirectangular=any(s.get("projection") == "equirectangular" for s in sides),
        # GoPro cameras write local time and label it UTC.
        created=None if gopro else when,
        created_local=when.replace(tzinfo=None) if gopro and when else None,
        location=geotags.iso6709(tag("com.apple.quicktime.location.iso6709", "location")),
        make="GoPro" if gopro else tag("com.apple.quicktime.make", "com.android.manufacturer", "make"),
        model=tag("com.apple.quicktime.model", "com.android.model", "model"),
        telemetry="gopro" if "gpmd" in kinds else "subtitles" if "subtitle" in kinds else None,
    )


def _probe(path: Path, *args: str) -> dict[str, Any]:
    args = args or ("-show_format", "-show_streams")
    return json.loads(_call("ffprobe", *_SAFE, *args, "-of", "json", "-i", _source(path)) or b"{}")


def _ratio(text: str | None, default: float) -> float:
    try:
        a, b = re.split("[:/]", text or "")
        return float(a) / float(b) or default
    except (ValueError, ZeroDivisionError):
        return default


def _date(text: str | None) -> datetime | None:
    try:
        when = datetime.fromisoformat(text or "")
    except ValueError:
        return None
    return when if when.year >= 1990 and when.tzinfo else None


def video_track(path: str | Path, info: VideoInfo | None = None) -> geotags.Track | None:
    """The positions recorded inside a video or in a subtitle file beside it, on the video's clock."""
    path = Path(path)
    info = info or probe(path)
    if info.telemetry == "gopro":
        streams = _probe(path)["streams"]
        index = next(s["index"] for s in streams if s.get("codec_tag_string") == "gpmd")
        listed = _probe(
            path, "-select_streams", str(index), "-show_entries", "packet=pts_time,duration_time,size"
        )
        body = _call(
            "ffmpeg",
            "-nostdin",
            *_SAFE,
            "-i",
            _source(path),
            "-map",
            f"0:{index}",
            "-c",
            "copy",
            "-f",
            "data",
            "-",
        )
        packets, at = [], 0
        for p in listed.get("packets", []):
            size = int(p["size"])
            packets.append(
                (float(p.get("pts_time", 0)), float(p.get("duration_time", 1)), body[at : at + size])
            )
            at += size
        return geotags.gopro(packets)
    beside = next((p for p in (path.with_suffix(".SRT"), path.with_suffix(".srt")) if p.is_file()), None)
    if beside:
        return geotags.dji(beside.read_text("utf-8", "replace"))
    if info.telemetry == "subtitles":
        text = _call("ffmpeg", "-nostdin", *_SAFE, "-i", _source(path), "-map", "0:s:0", "-f", "srt", "-")
        return geotags.dji(text.decode("utf-8", "replace"))
    return None


# Choosing -----------------------------------------------------------------------------------------------------


class _Look:
    """One small picture on its way through the selection."""

    def __init__(self, index: int, luma: np.ndarray):
        self.index = index
        self.sharpness = quality.sharpness(luma)
        h, w = (n // 3 * 3 for n in luma.shape)
        self.levels = quality.pyramid(luma[:h, :w].reshape(h // 3, 3, w // 3, 3).mean((1, 3)))


def _choose(looks: Iterator[_Look], survey: Survey) -> Iterator[tuple[_Look, int, float | None]]:
    """Yield (look, segment, overlap with the one before)."""
    ahead: deque[_Look] = deque()
    segment = -1
    while True:
        while len(ahead) < _RATE // 2 and (look := next(looks, None)):
            ahead.append(look)
        if not ahead:
            return
        first = max(list(ahead)[: _RATE // 2], key=lambda x: x.sharpness)
        while ahead.popleft() is not first:
            pass
        if len(quality.corners(first.levels[0])) < _FEW:
            survey.blank += 1
            continue
        segment += 1
        yield first, segment, None
        for look, overlap in _onward(first, ahead, looks):
            yield look, segment, overlap


def _onward(key: _Look, ahead: deque[_Look], looks: Iterator[_Look]) -> Iterator[tuple[_Look, float]]:
    """The keepers that follow `key`, until sight is lost for good. Unused looks go back to `ahead`."""
    drift = np.zeros(2)  # how far the picture has shifted since the last keeper, across restarts
    while len(points := quality.corners(key.levels[0])) >= _FEW:
        last, origin, total, gone = key, points, len(points), 0
        shape = key.levels[0].shape
        band: list[tuple[_Look, float]] = []  # candidates for the next keeper
        lost: list[_Look] = []
        while len(lost) < _RATE // 2 and len(band) < 10 * _RATE:
            look = ahead.popleft() if ahead else next(looks, None)
            if look is None:
                break
            there, score = quality.follow(last.levels, look.levels, points)
            held = (score > _HOLD) & quality.inside(there, shape)
            if held.sum() < max(8, 0.3 * len(points)):
                # A blurred frame or a passer-by may be in the way, so look a little further.
                lost.append(look)
                continue
            lost.clear()
            gone += _left(points, there, held, shape)
            last, points, origin = look, there[held], origin[held]
            overlap = len(points) / (len(points) + gone)
            # Patches also vanish behind things. That alone is no new view, until too few are left.
            near = min(overlap, len(points) / total + 0.2)
            if near <= OVERLAP[1]:
                band.append((look, overlap))
            if near <= OVERLAP[0]:
                break

        moved = drift + points - origin
        overlap = len(points) / (len(points) + gone)
        if np.quantile(np.hypot(*moved.T), 0.8) < 0.01 * shape[1]:
            # Only people, cars or water moved. Take new patches and go on waiting.
            if last is key:
                ahead.extendleft(reversed(lost))
                return
            key, drift = last, np.median(moved, axis=0)
            ahead.extendleft(reversed(lost))
            continue
        if not band:
            # Sight was lost, or the video ended, before the next frame was due: go on from the last that connects.
            if last is key:
                ahead.extendleft(reversed(lost))
                return
            band = [(last, overlap)]
        best = max(range(len(band)), key=lambda i: band[i][0].sharpness)
        ahead.extendleft(reversed([x for x, _ in band[best + 1 :]] + lost))
        key, overlap = band[best]
        drift = np.zeros(2)
        yield key, round(overlap, 2)


def _left(points: np.ndarray, there: np.ndarray, held: np.ndarray, shape: tuple[int, ...]) -> int:
    """How many of the patches lost in this step went out of the picture, rather than behind something."""
    (scale, shift), _ = quality.fit(points[held], there[held])
    margin = 8
    where = points[~held] * scale + shift
    return int((~quality.inside(where - margin, tuple(n - 2 * margin for n in shape))).sum())


def _filters(path: Path) -> list[str]:
    field_order = _probe(path, "-select_streams", "V:0", "-show_entries", "stream=field_order")
    order = (field_order.get("streams") or [{}])[0].get("field_order")
    return ["yadif"] if order in ("tt", "bb", "tb", "bt") else []


def survey(
    path: str | Path, info: VideoInfo | None = None, *, start: float | None = None, end: float | None = None
) -> Survey:
    """Choose the frames worth keeping between `start` and `end` seconds, without writing anything."""
    path = Path(path)
    info = info or probe(path)
    scale = quality.SHARP_SIZE / max(info.width, info.height)
    w, h = (max(48, round(n * min(1.0, scale))) for n in (info.width, info.height))
    chain = [
        *_filters(path),
        f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{1 / _RATE - 0.004})'",
        f"scale={w}:{h}:flags=area,format=gray,showinfo=checksum=0",
    ]
    window = _window(start, None if end is None else end - (start or 0))
    result = Survey()
    with tempfile.TemporaryFile() as log:
        command = _decode(path, window, chain, "info")
        with _spawn(command, log) as process:

            def look(raw: bytes, index: int) -> _Look:
                return _Look(index, np.frombuffer(raw, np.uint8).reshape(h, w).astype(np.float32))

            def looks() -> Iterator[_Look]:
                # Measured a few frames ahead, in parallel with the choosing.
                waiting: deque[Future[_Look]] = deque()
                while len(raw := process.stdout.read(w * h)) == w * h:
                    waiting.append(pool.submit(look, raw, result.seen))
                    result.seen += 1
                    if len(waiting) > 2 * _WORKERS:
                        yield waiting.popleft().result()
                while waiting:
                    yield waiting.popleft().result()

            with ThreadPoolExecutor(_WORKERS) as pool:
                try:
                    chosen = [(x.index, x.sharpness, s, o) for x, s, o in _choose(looks(), result)]
                finally:
                    process.stdout.close()
        log.seek(0)
        text = log.read()
    base = re.search(rb"config in time_base: (\d+)/(\d+)", text)
    stamps = [int(x) for x in re.findall(rb"\] n: *\d+ pts: *(-?\d+)", text)]
    if not result.seen or not base:
        raise AgentMapError(f"cannot decode video {path.name}: {_reason(text)}")
    unit = int(base[1]) / int(base[2])
    origin = float(_probe(path, "-show_entries", "format=start_time")["format"].get("start_time") or 0)
    picks = [
        Pick(stamps[i], round(stamps[i] * unit - origin, 6), round(sharp, 3), segment, overlap)
        for i, sharp, segment, overlap in chosen
    ]
    result.picks = _tidy(picks)
    return result


def _across(picks: list[Pick], i: int) -> float:
    """The overlap that remains across the place of pick i once it is gone."""
    here, follower = picks[i].overlap, picks[i + 1].overlap if i + 1 < len(picks) else None
    # At either end of a segment nothing closes the place; what only that frame shows is lost.
    return (here or 0.0) * OVERLAP[0] if here is None or follower is None else here * follower


def _drop(picks: list[Pick], i: int) -> None:
    if i + 1 < len(picks) and picks[i + 1].overlap is not None:
        merged = None if picks[i].overlap is None else round(_across(picks, i), 3)
        picks[i + 1] = replace(picks[i + 1], overlap=merged)
    del picks[i]


def _tidy(picks: list[Pick]) -> list[Pick]:
    """Take out frames far blurrier than the rest of their segment, unless they hold it together, and last
    frames that show nothing new."""
    usual = {
        n: float(np.median([p.sharpness for p in picks if p.segment == n]))
        for n in {p.segment for p in picks}
    }
    picks = list(picks)
    for i in reversed(range(len(picks))):
        last = i + 1 == len(picks) or picks[i + 1].overlap is None
        if last and (picks[i].overlap or 0) > 0.9:
            _drop(picks, i)
            continue
        joins = not last and picks[i].overlap is not None
        alone = sum(p.segment == picks[i].segment for p in picks) == 1
        if picks[i].sharpness < 0.6 * usual[picks[i].segment] and not alone:
            if not joins or _across(picks, i) > 0.5:
                _drop(picks, i)
    return picks


def thin(picks: list[Pick], limit: int) -> list[Pick]:
    """Drop picks until `limit` remain, each time the one whose neighbours overlap most without it."""
    picks = list(picks)
    cost = [_across(picks, i) for i in range(len(picks))]
    while len(picks) > max(1, limit):
        i = cost.index(max(cost))
        _drop(picks, i)
        del cost[i]
        for j in (i - 1, i):
            if 0 <= j < len(picks):
                cost[j] = _across(picks, j)
    return picks


# Writing ------------------------------------------------------------------------------------------------------


def _window(start: float | None, length: float | None) -> list[str]:
    return [*(["-ss", f"{start:.6f}"] if start else []), *(["-t", f"{length:.6f}"] if length else [])]


def _decode(path: Path, window: list[str], chain: list[str], level: str = "error") -> list[str]:
    source = [*_SAFE, *window, "-copyts", "-i", _source(path), "-map", "0:V:0", "-an", "-sn", "-dn"]
    return [
        *("ffmpeg", "-nostdin", "-nostats", "-v", level, *source),
        *("-vf", ",".join(chain), "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"),
    ]


def _spawn(command: list[str], log) -> subprocess.Popen:
    try:
        return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, stdin=subprocess.DEVNULL)
    except FileNotFoundError as e:
        raise _missing(command[0]) from e


def to_sdr(rgb: np.ndarray, transfer: str) -> np.ndarray:
    """16-bit BT.2020 HLG or PQ to 8-bit sRGB.

    Diffuse white (203 nits, BT.2408) lands just below the top. Up to 60 % of it is reproduced as it is; what
    is brighter is rolled off, halfway between keeping its colour and fading to white.
    """
    e = np.arange(65536, dtype=np.float32) / 65535
    if transfer == "hlg":
        a, b, c = 0.17883277, 0.28466892, 0.55991073
        curve = np.where(e <= 0.5, e * e / 3, (np.exp((e - c) / a) + b) / 12)
    else:
        p = np.power(e, 1 / 78.84375)
        curve = 10000 * np.power(
            np.clip(p - 0.8359375, 0, None) / (18.8515625 - 18.6875 * p), 1 / 0.1593017578125
        )
    light = curve.astype(np.float32)[rgb]
    if transfer == "hlg":
        # Scene light becomes that of a 1000-nit display (BT.2100 reference OOTF).
        y = light @ np.array([0.2627, 0.6780, 0.0593], np.float32)
        light = 1000 * light * np.power(np.maximum(y, 1e-6), 0.2)[..., None]
    to_709 = np.array(
        [[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]], np.float32
    )
    light = np.maximum(light / 203 @ to_709.T, 0)

    def roll(x: np.ndarray) -> np.ndarray:
        return np.where(x > 0.6, 0.6 + 0.4 * (1 - np.exp((0.6 - x) / 0.4)), x)

    peak = np.maximum(light.max(-1, keepdims=True), 1e-6)
    light = (light * (roll(peak) / peak) + roll(light)) / 2
    shown = np.where(
        light <= 0.0031308, 12.92 * light, 1.055 * np.power(np.maximum(light, 1e-6), 1 / 2.4) - 0.055
    )
    return (shown * 255 + 0.5).clip(0, 255).astype(np.uint8)


def write(path: str | Path, info: VideoInfo, picks: list[Pick], name) -> list[Frame]:
    """Decode `picks` at full size into JPEG files; `name(pick)` gives each one's path."""
    path = Path(path)
    if not picks:
        return []
    found = _probe(path, "-select_streams", "V:0", "-show_entries", "stream=color_space,pix_fmt")["streams"][
        0
    ]
    # Unlabelled video is BT.709 from HD upwards and BT.601 below; ffmpeg would assume BT.601 for all.
    matrix = {"bt2020nc": "bt2020", "bt2020c": "bt2020", "bt709": "bt709"}.get(found.get("color_space", ""))
    if matrix is None:
        labelled = found.get("color_space") in ("smpte170m", "bt470bg")
        matrix = "bt601" if labelled or min(info.width, info.height) < 720 else "bt709"
    deep = info.hdr is not None
    form, kind = ("rgb48le", np.dtype("<u2")) if deep else ("rgb24", np.dtype("u1"))
    look = f"scale={info.width}:{info.height}:in_color_matrix={matrix}:out_range=pc"
    look += ":flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp"
    before = _filters(path)

    def one(group: list[Pick]) -> list[Frame]:
        wanted = "+".join(f"eq(pts,{p.pts})" for p in group)
        # A little early, so that rounding never skips the first; a little long, for the same at the end.
        first = max(0.0, group[0].t - 0.5)
        window = _window(first, group[-1].t - first + 1)
        chain = [*before, f"select='{wanted}'", look, f"format={form}"]
        size = info.width * info.height * 3 * kind.itemsize
        done = []
        with (
            tempfile.TemporaryFile() as log,
            _spawn(["ffmpeg", "-threads", "2", *_decode(path, window, chain)[1:]], log) as process,
        ):
            for pick in group:
                if len(raw := process.stdout.read(size)) < size:
                    break
                rgb = np.frombuffer(raw, kind).reshape(info.height, info.width, 3)
                target = Path(name(pick))
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(to_sdr(rgb, info.hdr) if deep else rgb).save(target, "JPEG", quality=95)
                done.append(
                    Frame(
                        path=target,
                        t=pick.t,
                        sharpness=pick.sharpness,
                        segment=pick.segment,
                        overlap=pick.overlap,
                        width=info.width,
                        height=info.height,
                    )
                )
            process.stdout.close()
        return done

    # Neighbouring frames share one decoding run; long stretches without a keeper are skipped by seeking.
    most = max(4, min(40, -(-len(picks) // _WORKERS)))
    groups: list[list[Pick]] = []
    for pick in picks:
        if groups and len(groups[-1]) < most and pick.t - groups[-1][-1].t < 15:
            groups[-1].append(pick)
        else:
            groups.append([pick])
    with ThreadPoolExecutor(_WORKERS) as pool:
        return [frame for group in pool.map(one, groups) for frame in group]


def extract(
    path: str | Path,
    out_dir: str | Path,
    *,
    start: float | None = None,
    end: float | None = None,
    max_frames: int = 300,
) -> list[Frame]:
    """Write the frames worth keeping to `out_dir` as JPEG, named by their time in milliseconds.

    Neighbours in a segment show 65 to 85 % of the same scene. When that makes more than `max_frames`, the most
    redundant ones go first and the overlap falls; each frame's `overlap` says how far.
    """
    path, out = Path(path), Path(out_dir)
    info = probe(path)
    picks = thin(survey(path, info, start=start, end=end).picks, max_frames)
    return write(path, info, picks, lambda p: out / f"{round(p.t * 1000):09d}.jpg")
