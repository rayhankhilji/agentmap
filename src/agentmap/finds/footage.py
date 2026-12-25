"""Take in what a person filmed or photographed: a video, some photos, or a folder with both.

The files stay where they are and as they are. The workspace gets upright copies in ordinary colours, without
the camera's metadata block, and records that say when and where each was taken as far as the files tell.
"""

from __future__ import annotations

import hashlib
import io
import re
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps
from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, Camera, Gap, LatLon, License, Projection, Provenance, View, Workspace

from . import frames, geotags, licenses, quality

PHOTOS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".heic", ".heif", ".avif", ".bmp"}
VIDEOS = {
    ".mp4",
    ".mov",
    ".m4v",
    ".webm",
    ".mkv",
    ".avi",
    ".mts",
    ".m2ts",
    ".ts",
    ".3gp",
    ".ogv",
    ".mpg",
    ".mpeg",
}
_ELSEWHERE = {
    **dict.fromkeys((".insv", ".insp", ".360"), "raw 360 camera file; export it as equirectangular first"),
    **dict.fromkeys((".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf"), "raw photo; export it as JPEG first"),
}
# Bits two fingerprints may differ in for the pictures to be compared closely. A tenth cropped off costs up to 20.
_ALIKE = 24
_REVISION = 6  # raise when the same files would now give other views
CLOCK_DOUBT_S = 2.0  # how far the clock of a camera is taken to be off from the clock of a GPX track


class Source(BaseModel):
    """One file that was used."""

    id: str
    file: str = Field(description="Name without its folder")
    kind: str = Field(description="'photo' or 'video'")
    captured_at: datetime | None = None
    duration_s: float | None = None
    start_location: LatLon | None = Field(
        default=None,
        description="Where a video began, when the file says only that. Not where its frames are",
    )


class Segment(BaseModel):
    """A run of views, as places in `Footage.view_ids`, both ends included."""

    first: int
    last: int
    source_id: str | None = Field(default=None, description="The video; None for photos")
    continuous: bool = Field(description="Whether each view was seen to overlap the one before")


class Rejected(BaseModel):
    file: str
    why: str


class Footage(BaseModel):
    id: str
    view_ids: list[str] = Field(description="As filmed")
    segments: list[Segment]
    sources: list[Source]
    duration_s: float = Field(description="Length of all videos together")
    dropped: dict[str, int] = Field(description="Reason and number of pictures left out")
    rejected: list[Rejected] = Field(description="Files that could not be used")
    gaps: list[Gap]


@dataclass
class _Photo:
    id: str
    path: Path
    tags: geotags.PhotoTags
    sharpness: float
    pixels: int
    print: str
    small: np.ndarray
    equirectangular: bool


@dataclass
class _Video:
    id: str
    path: Path
    info: frames.VideoInfo
    track: geotags.Track | None
    survey: frames.Survey


def import_footage(
    ws: Workspace,
    source: str | Path | Iterable[str | Path],
    *,
    track: str | Path | geotags.Track | None = None,
    max_views: int = 300,
    clock_offset_s: float | None = None,
    license: str | License | Provenance = "private",
) -> Footage:
    """Turn a video, photos or a folder into ordered, deduplicated `View`s and one `Footage` record.

    `track` is a GPX file recorded at the same time; a single GPX file inside the folder is found by itself.
    `clock_offset_s` is added to the times in the files to get UTC. Photos that carry a time without a zone can
    only be placed on a track when it is given. `license` is "private" for the person's own material.

    The same files and options give the same ids; a repeated import returns the existing record.
    """
    paths, notes = _collect(source)
    if track is None and len(loggers := [p for p in paths if p.suffix.lower() == ".gpx"]) == 1:
        track = loggers[0]
    rejected: list[Rejected] = []
    dropped: Counter[str] = Counter(notes)
    media: dict[str, Path] = {}
    for path in paths:
        kind = path.suffix.lower()
        if kind in _ELSEWHERE:
            rejected.append(Rejected(file=path.name, why=_ELSEWHERE[kind]))
        elif kind in PHOTOS | VIDEOS:
            try:
                id = _content_id(path)
            except OSError as e:
                rejected.append(Rejected(file=path.name, why=f"cannot be opened: {e.strerror}"))
                continue
            if id in media:
                dropped["identical file"] += 1
            media.setdefault(id, path)
    if not media:
        why = "; ".join(f"{r.file}: {r.why}" for r in rejected[:5])
        raise AgentMapError("no photo or video found" + (f" ({why})" if why else ""))

    origin = _origin(license)
    log = geotags.gpx(track) if isinstance(track, str | Path) else track
    times = "" if log is None else hashlib.sha256(log.times.tobytes() + log.points.tobytes()).hexdigest()
    options = (_REVISION, sorted(media), times, max_views, clock_offset_s, origin.model_dump_json())
    footage_id = f"footage-{hashlib.sha256(repr(options).encode()).hexdigest()[:12]}"
    done = next((f for f in ws.all("footage", Footage) if f.id == footage_id), None)
    if done and all(ws.path(_file(v)).exists() for v in done.view_ids):
        return done

    photos = _read_photos({i: p for i, p in media.items() if p.suffix.lower() in PHOTOS}, rejected, dropped)
    videos = _read_videos(
        {i: p for i, p in media.items() if p.suffix.lower() in VIDEOS}, list(photos), rejected, dropped
    )
    picks = _within_budget(photos, videos, max_views, dropped)

    clock = timedelta(seconds=clock_offset_s or 0)
    entries: list[tuple[View, tuple[str | None, int]]] = []  # each view with the run it belongs to
    for item in _in_order(photos, videos):
        if isinstance(item, _Photo):
            made = _photo_view(ws, item, origin, log, clock, clock_offset_s is not None)
            if isinstance(made, Rejected):
                rejected.append(made)
            else:
                entries.append((made, (None, 0)))
        else:
            entries += _frame_views(ws, item, picks[item.id], origin, log, clock, clock_offset_s is not None)
    if not entries:
        why = "; ".join(f"{r.file}: {r.why}" for r in rejected[:5])
        raise AgentMapError(f"nothing usable in this footage ({why or 'no picture shows any detail'})")

    segments: list[Segment] = []
    before = None
    for order, (view, run) in enumerate(entries):
        if run != before:
            segments.append(Segment(first=order, last=order, source_id=run[0], continuous=run[0] is not None))
        before, segments[-1].last = run, order
        view.extra |= {"footage_id": footage_id, "order": order, "segment": len(segments) - 1}
        # The names under which the street area knows the same facts.
        view.extra |= {"sequence": view.extra.get("video_id", footage_id), "index": order}
        if view.camera.hfov:
            view.extra["density"] = round(view.width / view.camera.hfov, 1)
    views = [view for view, _ in entries]
    footage = Footage(
        id=footage_id,
        view_ids=[v.id for v in views],
        segments=segments,
        sources=[_describe(item, clock) for item in _in_order(photos, videos)],
        duration_s=round(sum(v.info.duration_s for v in videos), 3),
        dropped={k: n for k, n in dropped.items() if n},
        rejected=rejected,
        gaps=_stays_here(views, videos) + _gaps(views, videos, segments, log, dropped),
    )
    ws.put("views", *views)
    ws.put("footage", footage)
    return footage


# Finding and reading the files --------------------------------------------------------------------------------


def _collect(source: str | Path | Iterable[str | Path]) -> tuple[list[Path], Counter[str]]:
    given = [source] if isinstance(source, str | Path) else list(source)
    paths: list[Path] = []
    for item in map(Path, given):
        if item.is_dir():
            found = (p for p in item.rglob("*") if p.is_file())
            paths += [p for p in found if not any(x.startswith(".") for x in p.relative_to(item).parts)]
        elif item.is_file():
            paths.append(item)
        else:
            raise AgentMapError(f"no such file or folder: {item}")

    def natural(path: Path) -> list:
        return [(0, int(x), "") if x.isdigit() else (1, 0, x) for x in re.split(r"(\d+)", path.stem.lower())]

    paths = sorted(dict.fromkeys(p.resolve() for p in paths), key=lambda p: (natural(p), str(p)))
    # Sidecar files that cameras and phones put beside pictures are no loss; anything else is worth a count.
    quiet = {".gpx", ".srt", ".aae", ".xmp", ".thm", ".lrv", ".json", ".txt", ".wav", ".ini", ".db"}
    other = sum(p.suffix.lower() not in quiet | PHOTOS | VIDEOS | set(_ELSEWHERE) for p in paths)
    return paths, Counter({"not a photo or video": other})


def _content_id(path: Path) -> str:
    """From the size and three samples, so that long videos need not be read through."""
    size, sample = path.stat().st_size, 1 << 20
    digest = hashlib.sha256(str(size).encode())
    with path.open("rb") as f:
        for at in (0, size // 2, max(0, size - sample)):
            f.seek(at)
            digest.update(f.read(sample))
    return digest.hexdigest()[:16]


def _heif() -> bool:
    """Teach Pillow to read HEIC if a decoder is installed."""
    for name in ("pi_heif", "pillow_heif"):
        try:
            __import__(name).register_heif_opener()
            return True
        except ImportError:
            continue
    return False


def _read_photo(id: str, path: Path) -> _Photo | Rejected:
    if path.suffix.lower() in (".heic", ".heif") and not _heif():
        why = "HEIC photos need the package pi-heif (pip install pi-heif), or export them as JPEG"
        return Rejected(file=path.name, why=why)
    try:
        with Image.open(path) as image:
            tags, pixels = geotags.photo_tags(image), image.width * image.height
            xmp = image.info.get("xmp") or image.info.get("XML:com.adobe.xmp") or b""
            xmp = xmp if isinstance(xmp, bytes) else str(xmp).encode()
            image.draft("RGB", (2 * quality.SHARP_SIZE, 2 * quality.SHARP_SIZE))
            upright = ImageOps.exif_transpose(image).convert("RGB")
    except Exception as e:  # odd files break decoders in every imaginable way; none may stop the import
        return Rejected(file=path.name, why=f"cannot be read as a picture ({type(e).__name__})")
    return _Photo(
        id=id,
        path=path,
        tags=tags,
        sharpness=quality.assess(upright).sharpness,
        pixels=pixels,
        print=quality.fingerprint(upright),
        small=quality.gray(upright, quality.TRACK_SIZE),
        equirectangular=b"equirectangular" in xmp,
    )


def _read_photos(files: dict[str, Path], rejected: list[Rejected], dropped: Counter[str]) -> list[_Photo]:
    with ThreadPoolExecutor(4) as pool:
        read = list(pool.map(_read_photo, files.keys(), files.values()))
    rejected += [r for r in read if isinstance(r, Rejected)]
    kept: list[_Photo] = []
    for photo in read:
        if isinstance(photo, Rejected):
            continue
        for i, other in enumerate(kept):
            if quality.hamming(photo.print, other.print) > _ALIKE:
                continue
            if quality.near_duplicate(photo.small, other.small):
                dropped["same picture again"] += 1

                def worth(p: _Photo) -> tuple:
                    return p.tags.camera.position is not None, p.pixels, p.sharpness

                kept[i] = max(other, photo, key=worth)
                break
        else:
            kept.append(photo)
    return kept


def _read_videos(
    files: dict[str, Path], photos: list[_Photo], rejected: list[Rejected], dropped: Counter[str]
) -> list[_Video]:
    stills = {(p.path.parent, p.path.stem.lower()) for p in photos}
    videos = []
    for id, path in files.items():
        try:
            info = frames.probe(path)
            if info.duration_s < 4 and (path.parent, path.stem.lower()) in stills:
                dropped["moving part of a live photo"] += 1
                continue
            found = frames.survey(path, info)
        except AgentMapError as e:
            rejected.append(Rejected(file=path.name, why=str(e)))
            continue
        try:
            track = frames.video_track(path, info)
        except Exception:  # damaged telemetry must not cost the pictures
            track = None
        dropped["frame that adds nothing"] += len(found.t) - len(frames.choose([found])[0]) - found.blank
        dropped["frame without detail"] += found.blank
        videos.append(_Video(id, path, info, track, found))
    return videos


def _within_budget(
    photos: list[_Photo], videos: list[_Video], most: int, dropped: Counter[str]
) -> dict[str, list[frames.Pick]]:
    """Cut photos and frames down to `most`; whoever filmed and photographed keeps at least half of each."""
    surveys = [v.survey for v in videos]
    picks = frames.choose(surveys, max(most - len(photos), most // 2))
    taken = sum(map(len, picks))
    if len(photos) > (spare := most - taken):
        dropped["over max_views"] += len(photos) - spare
        photos[:] = [photos[round(i)] for i in np.linspace(0, len(photos) - 1, spare)]
    dropped["over max_views"] += sum(map(len, frames.choose(surveys))) - taken
    return {v.id: found for v, found in zip(videos, picks, strict=True)}


# Making the records -------------------------------------------------------------------------------------------


def _origin(license: str | License | Provenance) -> Provenance:
    if isinstance(license, Provenance):
        return license
    if license == "private":
        license = License(id="LicenseRef-user-provided")
    elif isinstance(license, str):
        license = licenses.parse(license)
    return Provenance(source="footage", license=license)


def _in_order(photos: list[_Photo], videos: list[_Video]) -> list[_Photo | _Video]:
    """By time when every item has a comparable one, otherwise by file name, which cameras count upwards."""
    items: list[_Photo | _Video] = [*photos, *videos]
    exact = [p.tags.taken_at if isinstance(p, _Photo) else _started(p, timedelta()) for p in items]
    local = [
        p.tags.taken_local or p.tags.taken_at if isinstance(p, _Photo) else p.info.created_local
        for p in items
    ]
    for times in (exact, [t.replace(tzinfo=None) if t else None for t in local]):
        if all(times):
            return [item for _, item in sorted(zip(times, items, strict=True), key=lambda x: x[0])]
    names = _collect([p.path for p in items])[0]
    return sorted(items, key=lambda p: names.index(p.path))


def _started(video: _Video, clock: timedelta) -> datetime | None:
    if video.track and video.track.starts_at:
        return video.track.starts_at
    if video.info.created:
        return video.info.created + clock
    return None


def _file(view_id: str) -> str:
    return f"files/finds/footage/{view_id.removeprefix('footage:')}.jpg"


def _place(
    camera: Camera,
    inside: geotags.Fix | None,
    log: geotags.Fix | None,
    altitudes: tuple[str | None, str | None],
) -> dict[str, str]:
    """Put the better of two fixes on the camera; returns what to say about it."""
    known = [
        (f, s, a) for f, s, a in zip((inside, log), ("embedded_track", "gpx"), altitudes, strict=True) if f
    ]
    if not known:
        return {}
    fix, source, altitude = min(known, key=lambda x: x[0].error_m)
    camera.position, camera.position_error_m = fix.at, fix.error_m
    said = {"position_source": "interpolated" if fix.gap_s > 2 else source}
    if fix.at.alt is not None:
        said["altitude_is"] = altitude or "not_stated"
    return said


def _photo_view(
    ws: Workspace,
    photo: _Photo,
    origin: Provenance,
    log: geotags.Track | None,
    clock: timedelta,
    clock_known: bool,
) -> View | Rejected:
    id = f"footage:{photo.id}"
    try:
        with Image.open(photo.path) as image:
            picture = _srgb(ImageOps.exif_transpose(image))
            data = io.BytesIO()
            picture.save(data, "JPEG", quality=95)
    except Exception as e:
        return Rejected(file=photo.path.name, why=f"is damaged ({type(e).__name__})")
    ws.write("finds", _file(id).removeprefix("files/finds/"), data.getvalue())

    tags, camera = photo.tags, photo.tags.camera.model_copy()
    when = tags.taken_at + clock if tags.taken_at else None
    if when is None and tags.taken_local and clock_known:
        when = tags.taken_local.replace(tzinfo=UTC) + clock
    extra = {"file": photo.path.name, "sharpness": photo.sharpness, **_device(tags.make, tags.model)}
    if camera.position:
        extra["position_source"] = "exif"
        if tags.altitude_is:
            extra["altitude_is"] = tags.altitude_is
    elif log and when:
        extra |= _place(camera, None, log.at(when.timestamp(), CLOCK_DOUBT_S), (None, log.altitude_is))
    if when is None and tags.taken_local:
        extra["captured_local"] = tags.taken_local.isoformat()  # the zone is not recorded
    if tags.heading_magnetic is not None:
        extra["heading_magnetic"] = tags.heading_magnetic
    if camera.heading is not None:
        extra["heading_source"] = "device"
    if photo.equirectangular:
        camera.projection, camera.hfov = Projection.EQUIRECTANGULAR, 360.0
    return View(
        id=id,
        camera=camera,
        provenance=origin.model_copy(update={"captured_at": when or origin.captured_at}),
        width=picture.width,
        height=picture.height,
        path=_file(id),
        extra=extra,
    )


def _device(make: str | None, model: str | None) -> dict[str, str]:
    """The kind of camera, so that pictures through one lens can be solved together. Never a serial number."""
    name = (
        model if make and model and model.lower().startswith(make.lower()) else " ".join(_names(make, model))
    )
    return {"camera_model": name} if name else {}


def _srgb(image: Image.Image) -> Image.Image:
    """Phones store wide colours with a profile; without converting, they would look dull everywhere else."""
    profile = image.info.get("icc_profile")
    if profile and image.mode in ("RGB", "CMYK", "L"):
        try:
            given = ImageCms.ImageCmsProfile(io.BytesIO(profile))
            return ImageCms.profileToProfile(image, given, ImageCms.createProfile("sRGB"), outputMode="RGB")
        except ImageCms.PyCMSError:
            pass
    return image.convert("RGB")


def _frame_views(
    ws: Workspace,
    video: _Video,
    picks: list[frames.Pick],
    origin: Provenance,
    log: geotags.Track | None,
    clock: timedelta,
    clock_known: bool,
) -> list[tuple[View, tuple[str, int]]]:
    def id(t: float) -> str:
        return f"footage:{video.id}-{round(t * 1000):08d}"

    written = frames.write(video.path, video.info, picks, lambda p: ws.path(_file(id(p.t))))
    began = _started(video, clock)
    if began is None and video.info.created_local and clock_known:
        began = video.info.created_local.replace(tzinfo=UTC) + clock
    # Files keep the start in whole seconds, rounded down: half a second later is the best guess on a track.
    by_gps = bool(video.track and video.track.starts_at)
    slack = 0.0 if began is None or began.microsecond or by_gps else 0.5
    doubt = 0.0 if by_gps else CLOCK_DOUBT_S + slack
    made = []
    for frame in written:
        when = began + timedelta(seconds=frame.t) if began else None
        round_shot = video.info.equirectangular
        camera = Camera(
            projection=Projection.EQUIRECTANGULAR if round_shot else Projection.PERSPECTIVE,
            hfov=360 if round_shot else None,
        )
        inside, outside = video.track, log
        extra = {"video_id": video.id, "file": video.path.name, "t": frame.t, "sharpness": frame.sharpness}
        extra |= _device(video.info.make, video.info.model)
        if frame.overlap is not None:
            extra["overlap"] = frame.overlap
        extra |= _place(
            camera,
            inside.at(frame.t) if inside else None,
            outside.at(when.timestamp() + slack, doubt) if outside and when else None,
            (inside and inside.altitude_is, outside and outside.altitude_is),
        )
        if inside and (heading := inside.heading(frame.t)) is not None:
            camera.heading, extra["heading_source"] = heading, "device"
        else:
            course = inside.course(frame.t) if inside else None
            if course is None and outside and when:
                course = outside.course(when.timestamp() + slack)
            if course is not None:
                extra["travel_direction"] = round(course, 1)
                if frame.ahead:  # whoever films a facade in passing looks elsewhere
                    camera.heading, extra["heading_source"] = round(course, 1), "travel_direction"
        view = View(
            id=id(frame.t),
            camera=camera,
            provenance=origin.model_copy(update={"captured_at": when or origin.captured_at}),
            width=frame.width,
            height=frame.height,
            path=_file(id(frame.t)),
            extra=extra,
        )
        made.append((view, (video.id, frame.segment)))
    return made


def _describe(item: _Photo | _Video, clock: timedelta) -> Source:
    if isinstance(item, _Photo):
        when = item.tags.taken_at
        return Source(
            id=item.id, file=item.path.name, kind="photo", captured_at=when + clock if when else None
        )
    return Source(
        id=item.id,
        file=item.path.name,
        kind="video",
        captured_at=_started(item, clock),
        duration_s=item.info.duration_s,
        start_location=item.info.location,
    )


def _stays_here(views: list[View], videos: list[_Video]) -> list[Gap]:
    """The rule for the United Arab Emirates, wherever a picture or the start of a video says it was there."""
    places = [v.camera.position for v in views if v.camera.position]
    places += [v.info.location for v in videos if v.info.location]
    if not places:
        return []
    from agentmap.atlas.left_out import LEFT_OUT, country_of

    there = country_of([p.lon for p in places], [p.lat for p in places]) == list(LEFT_OUT).index("ARE")
    if not there.any():
        return []
    why = (
        "Footage from the United Arab Emirates stays on this machine and cannot be shared through Agent Map."
    )
    return [Gap(what="sharing this footage", why=why)]


def _gaps(
    views: list[View],
    videos: list[_Video],
    segments: list[Segment],
    log: geotags.Track | None,
    dropped: Counter[str],
) -> list[Gap]:
    gaps = []
    looked = "GPX track" if log else None

    def missing(chosen: list[View]) -> int:
        return sum(v.camera.position is None for v in chosen)

    photos = [v for v in views if "video_id" not in v.extra]
    if n := missing(photos):
        why = "no GPS in the files; messaging apps and some export settings remove it"
        if log and any("captured_local" in v.extra for v in photos):
            why += "; their time has no zone, so the track needs clock_offset_s"
        gaps.append(
            Gap(what=f"position of {n} of {len(photos)} photos", why=why, tried=_names("EXIF", looked))
        )
    for video in videos:
        mine = [v for v in views if v.extra.get("video_id") == video.id]
        name, info = video.path.name, video.info
        if n := missing(mine):
            if video.track:
                why = "the recorded track does not cover these moments"
            elif info.telemetry == "gopro":
                why = "the camera recorded telemetry, but never had a GPS fix"
            elif info.location:
                why = "the file only says where recording started"
            else:
                why = "the file contains no position"
            if log and not _started(video, timedelta()):
                why += "; it states no time with a zone, so the track needs clock_offset_s"
            gaps.append(
                Gap(
                    what=f"position of {n} of {len(mine)} frames of {name}",
                    why=why,
                    where=info.location,
                    tried=_names("embedded track", "subtitle file", looked),
                )
            )
        if n := sum(v.extra.get("heading_source") != "device" for v in mine):
            guided = sum(v.extra.get("heading_source") == "travel_direction" for v in mine)
            aside = sum("travel_direction" in v.extra for v in mine) - guided
            why = "the file records no camera direction"
            if guided:
                why += f"; {guided} carry the direction of travel, because the picture grows as when looking ahead"
            if aside:
                why += f"; {aside} were taken moving, but turning or looking elsewhere than ahead"
            gaps.append(Gap(what=f"camera direction of {n} of {len(mine)} frames of {name}", why=why))
        if any(v.extra.get("position_source") in ("gpx", "interpolated") for v in mine) and not video.track:
            why = f"the clock of the camera was not checked; the errors allow for {CLOCK_DOUBT_S:.0f} s, not more"
            if info.make != "Apple":
                why += ", and some phones write the end of recording as its time"
            gaps.append(Gap(what=f"certainty of the positions of {name}", why=why))
        parts = sum(s.source_id == video.id for s in segments)
        if parts > 1:
            why = f"nothing could be followed across {parts - 1} moments: cuts, darkness or very fast turns"
            gaps.append(Gap(what=f"connection between the {parts} segments of {name}", why=why))
    if dropped["over max_views"]:
        shares = [v.extra["overlap"] for v in views if "overlap" in v.extra]
        why = f"max_views left out {dropped['over max_views']} useful pictures"
        if shares:
            why += f"; neighbouring frames now share {np.median(shares):.0%} at the median"
        gaps.append(Gap(what="closer spacing", why=why))
    return gaps


def _names(*names: str | None) -> list[str]:
    return [n for n in names if n]
