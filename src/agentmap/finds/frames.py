"""Turn a video into the still pictures worth having: sharp, overlapping, none twice.

The video is decoded once into small grey pictures, ten a second, and the camera's movement is measured from
each to the next. Frames are then taken at even times, leaving out the time the camera stood still, with a
sharper one near by where the frame due is blurred. More are added where the picture changes too fast for neighbours to overlap. Where
nothing can be followed, a cut or a blackout, a new segment begins. Only the chosen frames are decoded at full
size.

Needs the `ffmpeg` and `ffprobe` programs.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, LatLon

from . import geotags, quality

EVERY = 0.5  # seconds of movement between frames
OVERLAP = 0.5  # share of a frame that the next one should still show; frames are added where it would be less
_RATE = 10  # frames a second that are looked at
_FEW = 20  # fewer patches than this are not enough to follow
_HOLD = 0.7  # correlation at which a patch counts as found again
_STILL = 0.02  # picture widths that the scene moves in two seconds when the camera only sways
_GROWS = 0.02  # a second, of the picture: 0.03 to 0.3 on real walks looking ahead, about 0 looking sideways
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
    ahead: bool | None = Field(
        default=None,
        description="Whether the camera moved about where it looked, by how the picture grew over four seconds; "
        "None when it was followed for less than two",
    )
    width: int
    height: int


@dataclass(frozen=True)
class Pick:
    """A chosen frame, not decoded at full size yet."""

    pts: int
    t: float
    sharpness: float
    segment: int
    overlap: float | None
    ahead: bool | None = None


@dataclass
class Survey:
    """What one pass over a video found: one entry for each frame looked at."""

    pts: np.ndarray
    t: np.ndarray
    sharpness: np.ndarray
    segment: np.ndarray  # -1 where nothing could be followed
    zoom: np.ndarray  # how the picture had grown until then (logarithm), across and down
    shift: np.ndarray  # and moved, in picture widths
    size: np.ndarray  # of the picture, in picture widths
    blank: int  # frames without anything to follow

    def overlap(self, i: int, j: int) -> float:
        """Share of frame i that frame j still shows, by the movement of the scene as a whole."""
        half = self.size / 2
        grown, moved = half * np.exp(self.zoom[j] - self.zoom[i]), self.shift[j] - self.shift[i]
        seen = np.minimum(moved + grown, half) - np.maximum(moved - grown, -half)
        return float(np.prod(np.clip(seen, 0, None) / (2 * grown)))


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
    """One small picture on its way through the survey."""

    def __init__(self, raw: bytes, shape: tuple[int, int]):
        luma = np.frombuffer(raw, np.uint8).reshape(shape).astype(np.float32)
        self.sharpness = quality.sharpness(luma)
        h, w = (n // 3 * 3 for n in shape)
        self.levels = quality.pyramid(luma[:h, :w].reshape(h // 3, 3, w // 3, 3).mean((1, 3)))
        self.points = quality.corners(self.levels[0])


def _link(a: _Look, b: _Look) -> np.ndarray | None:
    """Zoom (logarithm) and shift, in picture widths, from a to b; None when too little is found again.

    Fitted to the scene as a whole, so that people and cars that pass near by do not count as movement.
    """
    if len(a.points) < _FEW:
        return None
    shape = a.levels[0].shape
    for start in (
        lambda: 0.0,
        lambda: 2 * quality.slide(a.levels[1], b.levels[1]),
    ):  # the latter in quick turns
        there, score = quality.follow(a.levels, b.levels, a.points, start())
        held = (score > _HOLD) & quality.inside(there, shape)
        if held.sum() >= max(8, 0.3 * len(there)):
            break
    else:
        return None
    centre = np.array(shape[::-1]) / 2
    (scale, shift), _ = quality.fit(a.points[held] - centre, there[held] - centre)
    return np.stack([np.log(np.maximum(scale, 0.1)), shift / shape[1]])


def _filters(path: Path) -> list[str]:
    field_order = _probe(path, "-select_streams", "V:0", "-show_entries", "stream=field_order")
    order = (field_order.get("streams") or [{}])[0].get("field_order")
    return ["yadif"] if order in ("tt", "bb", "tb", "bt") else []


def survey(
    path: str | Path, info: VideoInfo | None = None, *, start: float | None = None, end: float | None = None
) -> Survey:
    """Measure sharpness and camera movement between `start` and `end` seconds."""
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
    looks: deque[_Look] = deque()  # those after the last one that could be followed
    waiting: deque[tuple] = deque()  # a look and its link to the one before, measured ahead in parallel
    sharpness: list[float] = []
    segment: list[int] = []
    motion: list[np.ndarray] = []
    last, current, blank = None, -1, 0

    def place(look: _Look, link: np.ndarray | None) -> None:
        """Put the next look into the segment that it continues, or begin a new one."""
        nonlocal last, current, blank
        sharpness.append(look.sharpness)
        segment.append(-1)
        motion.append(np.zeros((2, 2)))
        looks.append(look)
        if last is not None:
            if len(looks) > 1:
                link = _link(last, look)
            if link is not None:
                segment[-1], motion[-1], last = current, link, look
                looks.clear()
                return
            if len(looks) < _RATE // 2:
                return  # a blurred frame or a passer-by may be in the way, so look a little further
        # Sight is lost for good: begin again at the first of these that shows anything.
        last, again = None, list(looks)
        looks.clear()
        while again and last is None:
            first = again.pop(0)
            if len(first.points) >= _FEW:
                last, current = first, current + 1
                segment[-len(again) - 1] = current
            else:
                blank += 1
        for _ in again:
            for kept in (sharpness, segment, motion):
                kept.pop()
        for look in again:
            place(look, None if look is not again[0] else _link(last, look))

    with tempfile.TemporaryFile() as log, ThreadPoolExecutor(_WORKERS) as pool:
        with _spawn(_decode(path, window, chain, "info"), log) as process:
            try:
                before = None
                while len(raw := process.stdout.read(w * h)) == w * h:
                    look = pool.submit(_Look, raw, (h, w))
                    link = before and pool.submit(lambda a, b: _link(a.result(), b.result()), before, look)
                    before = look
                    waiting.append((look, link))
                    if len(waiting) > 2 * _WORKERS:
                        look, link = waiting.popleft()
                        place(look.result(), link and link.result())
                for look, link in waiting:
                    place(look.result(), link and link.result())
            finally:
                process.stdout.close()
        log.seek(0)
        text = log.read()
    base = re.search(rb"config in time_base: (\d+)/(\d+)", text)
    stamps = [int(x) for x in re.findall(rb"\] n: *\d+ pts: *(-?\d+)", text)]
    if not segment or not base:
        raise AgentMapError(f"cannot decode video {path.name}: {_reason(text)}")
    pts = np.array(stamps[: len(segment)])
    origin = float(_probe(path, "-show_entries", "format=start_time")["format"].get("start_time") or 0)
    zoom, shift = np.cumsum(motion, axis=0).transpose(1, 0, 2)
    return Survey(
        pts=pts,
        t=np.round(pts * int(base[1]) / int(base[2]) - origin, 6),
        sharpness=np.array(sharpness).round(3),
        segment=np.array(segment),
        zoom=zoom,
        shift=shift,
        size=np.array([1.0, h / w]),
        blank=blank,
    )


def choose(surveys: list[Survey], most: int | None = None) -> list[list[Pick]]:
    """The frames to keep of each video: one for every `EVERY` seconds of movement and enough to overlap, or as
    many fewer, equally spread, as make no more than `most` together."""
    runs = [[_Run(s, n) for n in range(s.segment.max() + 1)] for s in surveys]

    def spaced(every: float) -> list[list[Pick]]:
        return [[pick for run in video for pick in run.picks(every)] for video in runs]

    found = spaced(EVERY)
    if most is None or sum(map(len, found)) <= most:
        return found
    low, high = EVERY, EVERY * 2
    while sum(map(len, spaced(high))) > most and high < 1e5:
        low, high = high, high * 2
    for _ in range(12):
        middle = (low + high) / 2
        low, high = (middle, high) if sum(map(len, spaced(middle))) > most else (low, middle)
    found = spaced(high)
    if (total := sum(map(len, found))) > most:  # more segments than places
        kept = set(np.linspace(0, total - 1, most).round().astype(int))
        place = iter(range(total))
        found = [[pick for pick in video if next(place) in kept] for video in found]
    return found


class _Run:
    """One segment of a survey, with a clock that stops while the camera stands still."""

    def __init__(self, survey: Survey, segment: int):
        self.survey = survey
        self.at = np.flatnonzero(survey.segment == segment)
        t, zoom, shift = survey.t[self.at], survey.zoom[self.at], survey.shift[self.at]

        def change(reach_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """What changed from `reach_s` before each look to as long after it, and the seconds between."""
            a = np.searchsorted(t, t - reach_s - 0.01)
            b = np.searchsorted(t, t + reach_s + 0.01) - 1
            return zoom[b] - zoom[a], shift[b] - shift[a], t[b] - t[a]

        grown, moved, _ = change(1)
        moving = (np.abs(moved) + np.abs(grown) * survey.size / 2).max(1) > _STILL
        self.clock = np.cumsum(np.diff(t, prepend=t[0]) * moving)
        # Moving at an angle to where the camera looks, the picture slides by about 0.7 tan(angle) of its growth.
        # Growing twice as fast as it slides means less than some 35 degrees. While turning this says no as well.
        grown, moved, seconds = change(2)
        growth, slid = (
            grown.mean(1) / np.maximum(seconds, 0.1),
            np.abs(moved[:, 0]) / np.maximum(seconds, 0.1),
        )
        ahead = (growth > _GROWS) & (growth > 2 * slid)
        self.ahead = [bool(x) if s > 1.95 else None for x, s in zip(ahead, seconds, strict=True)]

    def picks(self, every: float) -> list[Pick]:
        sharpness = self.survey.sharpness[self.at]
        slots = max(1, round(self.clock[-1] / every))
        width = self.clock[-1] / slots
        chosen = []
        for middle in (np.arange(slots) + 0.5) * width:
            off = np.abs(self.clock - middle)
            near = np.flatnonzero(off <= max(width / 3, off.min()))
            # Uneven gaps cost more than a little sharpness gains, so only visible blur is a reason to move.
            near = near[sharpness[near] >= 0.85 * sharpness[near].max()]
            chosen.append(int(near[off[near].argmin()]))
        chosen = sorted(set(chosen))
        # Where frames must be few, the overlap asked for falls as well, or quick turns would take them all.
        least = OVERLAP * min(1.0, EVERY / every)
        i = 1
        while i < len(chosen):
            a, b = chosen[i - 1 : i + 1]
            if b - a > 1 and self._overlap(a, b) < least:
                chosen.insert(i, (a + b) // 2)
            else:
                i += 1
        usual = np.median(sharpness)
        for i in reversed(range(1, len(chosen) - 1)):
            if sharpness[chosen[i]] < 0.6 * usual and self._overlap(chosen[i - 1], chosen[i + 1]) > OVERLAP:
                del chosen[i]
        s, picks = self.survey, []
        for i, n in enumerate(chosen):
            at = self.at[n]
            overlap = round(self._overlap(chosen[i - 1], n), 2) if i else None
            picks.append(
                Pick(
                    pts=int(s.pts[at]),
                    t=float(s.t[at]),
                    sharpness=float(s.sharpness[at]),
                    segment=int(s.segment[at]),
                    overlap=overlap,
                    ahead=self.ahead[n],
                )
            )
        return picks

    def _overlap(self, a: int, b: int) -> float:
        return self.survey.overlap(self.at[a], self.at[b])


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
                        ahead=pick.ahead,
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

    They are `EVERY` seconds of movement apart, closer where the picture changes fast, and further apart when
    that makes more than `max_frames`. Each frame's `overlap` says how much it shares with the one before.
    """
    path, out = Path(path), Path(out_dir)
    info = probe(path)
    [picks] = choose([survey(path, info, start=start, end=end)], max_frames)
    return write(path, info, picks, lambda p: out / f"{round(p.t * 1000):09d}.jpg")
