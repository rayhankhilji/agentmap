"""Cover faces and number plates in a picture, flat or 360, so that it cannot be undone. Nobody is identified.

Two detectors run on an ordinary processor through onnxruntime: YuNet for faces, a D-FINE-S for plates.
With `careful=True` a third, RF-DETR, finds whole people, and the head end of everyone without a found face is
covered too. The files (about 41 MB, careful 176 MB) are fetched once from their authors' pages, checked against
their sha256 and kept with a licence text. Another model needs its entry in `_FILES` and its own `_faces_in`,
`_plates_in` or `_people_in`.

What the models learned from, with the licences as their publishers state them:

* Faces (MIT): WIDER FACE, whose pictures are under CC BY-NC-ND 4.0.
* Plates (Apache-2.0, https://huggingface.co/Porameht/thai-license-plate-dfine-s, code D-FINE and transformers,
  both Apache-2.0): the COCO model ustc-community/dfine-small-coco (Apache-2.0), trained further on
  - CCPD, Chinese plates: MIT;
  - "license-plate-object-detection" by keremberke, a Roboflow export: CC BY 4.0;
  - "License Plate" by training-101 on Roboflow Universe, Thai plates: CC BY 4.0;
  - Thai plates of that set pasted onto CCPD pictures;
  - Open Images V7, signs and buildings without vehicles: boxes CC BY 4.0, pictures CC BY 2.0.
  That the two Roboflow sets are under CC BY 4.0 rests on the word of those who uploaded them, nothing more.
  The author publishes weights without a graph. `plates.onnx.xz` beside this module is that graph, exported here
  with transformers; it holds no weights and reads them from the author's file.
* People (Apache-2.0): COCO.

What comes out of the cover cannot be turned back into what went in. A face becomes at most 3 x 3 numbers per
colour, each the average of a ninth of the padded box in 16 steps: 27 coarse values, mostly skin, hair and light.
A plate becomes one such colour, because a mosaic of a plate can be matched against every possible number. The
blur is made from those values alone and the original pixels are not mixed in. Nothing else is kept: no copy,
no crop, no position, no metadata, no embedded thumbnail.

Detectors miss things. `Blurred` says what ran and how much was covered, never that nothing is left.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import lzma
import math
import os
import threading
import time
import uuid
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field

from agentmap.core import AgentMapError
from agentmap.core.http import cache_dir, download
from agentmap.core.picture import forget
from agentmap.core.picture import picture as shared_picture

Picture = str | Path | Image.Image

VERSION = "blur 3 (yunet-2026may, d-fine-s-plates)"
VERSION_CAREFUL = "blur 3 careful (yunet-2026may, d-fine-s-plates, rf-detr-medium)"

_RAW = "https://raw.githubusercontent.com"
_ZOO_AT = "opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7"
_ZOO, _ZOO_TEXT = f"https://media.githubusercontent.com/media/{_ZOO_AT}", f"{_RAW}/{_ZOO_AT}"


class _File(NamedTuple):
    url: str
    sha256: str
    licence: str  # address of the text its publisher gives
    licence_sha256: str
    graph: str = ""  # file beside this module, if the weights come without one


_FILES = {
    "faces": _File(
        f"{_ZOO}/models/face_detection_yunet/face_detection_yunet_2026may.onnx",
        "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
        f"{_ZOO_TEXT}/models/face_detection_yunet/LICENSE",
        "c83b8120c50ccbd4c4f96edf53141bdd566ebb8f8e9227e415326aa1b1aba958",
    ),
    "plates": _File(
        "https://huggingface.co/Porameht/thai-license-plate-dfine-s/resolve/"
        "c82e0d62c9516b8eabe1aff1bcad97e56152335f/stage_b/best/model.safetensors",
        "bb03f84cff3e4e58e4eb1b9b565ccb31f2c04108fc9d1ac35f78b8d0c8e6cff9",
        # The author names Apache-2.0 without its text; this copy comes with the code the model is made of.
        f"{_RAW}/Peterande/D-FINE/c09540b2475cc6eff45b1e1322bbb28eea19bb26/LICENSE",
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        "plates.onnx.xz",
    ),
    "people": _File(
        "https://github.com/ankandrew/open-image-models/releases/download/assets/rf-detr-medium-576-coco.onnx",
        "6a740726ea074cb8bcf0fab34c7b3e8e80a13939d8557d4fe50a59b35f2455ca",
        f"{_RAW}/roboflow/rf-detr/f1c43b16346af081dad9b861e6dbb4ac2a2a09cc/LICENSE",
        "8cabf52c61130fc97a7e5da5e3685ccf44841c0c53d6f881189369b136603cca",
    ),
}

# Chosen on one half of the measuring pictures. A false hit costs its area, so small
# boxes pass at a low score and large ones need a higher one. A box over _LARGEST at one scale is left to the
# smaller scale, where the same thing is easier to recognise: doorways look like faces when enlarged.
_FACE_SMALL, _FACE_LARGE, _FACE_HUGE = 0.25, 0.4, 0.5  # huge: over a quarter of the picture's height
_FACE_LEAST = 0.05  # what `Below` can go down to
_TALLEST_FACE = (
    0.15  # of the part given by `Below`: 45 cm of 3 m, where weak large hits are doors and windows
)
_LARGE = 48  # pixels of the picture
_PLATE_SCORES = ((48, 0.05), (100, 0.1), (math.inf, 0.25))  # up to this width, at least this score
_LARGEST, _LARGEST_PLATE = 80, 160  # pixels at the scale searched
_TALLEST_PLATE = 2.5  # times its width: 333 measured ones reach 2.25, single letters of a sign more
_PERSON = 0.4
_PAD_FACE, _PAD_PLATE = 0.3, 0.25  # share of the box added on each side
_TILE, _OVERLAP = 640, 64
_FACE_TILE = 2560


_DETECTING = 200 * 2**20  # bytes the detectors take while they run
_one_at_a_time = (
    threading.Lock()
)  # taken after the picture is open, so nobody waits for room while holding it
_loading = threading.Lock()


class Blurred(BaseModel):
    """A covered picture and what was done. `faces` and `plates` count covers, false ones included."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    picture: Image.Image = Field(description="RGB, upright, without metadata", exclude=True, repr=False)
    faces: int = Field(description="Regions covered as faces or heads")
    plates: int = Field(description="Regions covered as number plates")
    version: str = Field(description="Detectors that ran. They miss some faces and plates")
    seconds: float


class _Box(NamedTuple):
    left: float
    top: float
    right: float
    bottom: float
    score: float


def prepare() -> None:
    """Fetch and load the two usual detectors, so that the first picture need not wait for them. Never fails."""
    for name in ("faces", "plates"):
        with contextlib.suppress(Exception):  # the first picture will say it
            _session(name)


def release() -> None:
    """Give the memory of the detectors back to the system, once a picture in work is done; the next picture loads
    them again. Also drops the pictures that `core.picture` keeps for the next reader."""
    with _one_at_a_time, _loading:
        _load.cache_clear()
    forget()  # without it the C library keeps on to what is free


class Below(NamedTuple):
    """A flat picture's part from a row down to its lower edge, where people pass and less certainty is enough."""

    row: int  # of the picture as covered, so after `width`
    score: float = 0.1  # 0.05 to 1; elsewhere a small face needs 0.25, a large one 0.4 to 0.5
    people_from: int = (
        0  # `careful` heads and plates are looked for only from this row down, faces everywhere
    )


def blur(
    picture: Picture,
    *,
    panorama: bool | None = None,
    careful: bool = False,
    width: int | None = None,
    below: Below | None = None,
) -> Blurred:
    """The picture with every detected face and number plate covered.

    `panorama` says that it is a full 360 x 180 degree picture; left out, any picture exactly twice as wide as high
    and at least 2000 pixels wide is taken for one. `careful` also covers the heads of people whose face was not
    found, for one more large model and about four times the time. `width` is how many pixels across are enough: a
    larger JPEG file is then opened at a half or a quarter of its size. `below` covers more in the lower part of a
    flat picture, such as the first 3 m of a front: whatever reaches its row, has its score as a face
    and is no taller than 0.15 of that part.
    """
    start = time.perf_counter()
    if isinstance(picture, Image.Image):
        image, icc = _open(picture)
        with _one_at_a_time:
            return _blurred(image, icc, panorama, careful, start, below)
    try:
        with Image.open(picture) as f:
            icc = f.info.get("icc_profile")
            room = f.width * f.height * 6 + _DETECTING
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        raise AgentMapError(f"cannot read {Path(picture).name}: {e}") from e
    with shared_picture(picture, width, room=room) as opened, _one_at_a_time:
        return _blurred(np.array(opened), icc, panorama, careful, start, below)


def _blurred(
    image: np.ndarray,
    icc: bytes | None,
    panorama: bool | None,
    careful: bool,
    start: float,
    below: Below | None = None,
) -> Blurred:
    height, width = image.shape[:2]
    if panorama is None:
        panorama = width >= 2000 and abs(width - 2 * height) <= 2
    out = image.copy()
    if panorama and below:
        raise AgentMapError("`below` is for flat pictures")
    if panorama:
        faces, plates = _panorama(image, out, careful)
    else:
        found_faces, found_plates = _detect(image, careful, below)
        for box in found_faces:
            _cover(image, out, box, 3)
        for box in found_plates:
            _cover(image, out, box, 1)
        faces, plates = len(found_faces), len(found_plates)
    result = Image.fromarray(out)
    if icc:  # without its colour profile the same numbers would show other colours
        result.info["icc_profile"] = icc
    return Blurred(
        picture=result,
        faces=faces,
        plates=plates,
        version=VERSION_CAREFUL if careful else VERSION,
        seconds=round(time.perf_counter() - start, 3),
    )


def blur_file(
    source: str | Path,
    target: str | Path,
    *,
    panorama: bool | None = None,
    careful: bool = False,
    width: int | None = None,
    below: Below | None = None,
) -> Blurred:
    """`blur()` from file to file; the two may be the same. The target appears complete and covered, or not at all.

    Metadata is dropped, place and direction included: read what you need from the source first.
    """
    target = Path(target)
    formats = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
    kind = formats.get(target.suffix.lower())
    if kind is None:
        raise AgentMapError(f"cannot write {target.name}: use .jpg, .png or .webp")
    result = blur(source, panorama=panorama, careful=careful, width=width, below=below)
    part = target.with_name(f".{uuid.uuid4().hex}{target.suffix}")  # holds covered pixels only
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        options = {} if kind == "PNG" else {"quality": 92}
        result.picture.save(part, kind, icc_profile=result.picture.info.get("icc_profile"), **options)
        os.replace(part, target)
    except OSError as e:
        raise AgentMapError(f"cannot write {target.name}: {e}") from e
    finally:
        part.unlink(missing_ok=True)
    return result


def _open(picture: Image.Image) -> tuple[np.ndarray, bytes | None]:
    try:
        image = ImageOps.exif_transpose(picture)
        return np.array(image.convert("RGB")), image.info.get("icc_profile")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        raise AgentMapError(f"cannot read the picture: {e}") from e


# Detection. Every function takes RGB bytes and answers in pixels of what it was given.


def _needed(module: str):
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise AgentMapError("covering faces needs the extra: pip install 'agentmap[finds]'") from e


def _session(name: str):
    with _loading:  # two threads would load the same model twice
        return _load(name)


@cache
def _load(name: str):
    onnxruntime, _ = _needed("onnxruntime"), _needed("cv2")
    file = _FILES[name]
    weights = cache_dir() / "models" / "blur" / f"{file.sha256[:16]}{Path(file.url).suffix}"
    path, text = weights.with_suffix(".onnx"), weights.with_suffix(".LICENSE.txt")
    if not weights.exists():
        _fetch(name, file.licence, text, file.licence_sha256)
        _fetch(name, file.url, weights, file.sha256)
    _check(name, weights, file.sha256)
    if not text.exists():  # weights from an earlier version, which work without a network
        with contextlib.suppress(AgentMapError):
            _fetch(name, file.licence, text, file.licence_sha256)
    if file.graph:
        part = path.with_name(f".{uuid.uuid4().hex}.onnx")
        part.write_bytes(lzma.decompress(Path(__file__).with_name(file.graph).read_bytes()))
        os.replace(part, path)
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    # As many threads as processors this process may use; more, or threads that wait busily, take twice as long.
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    options.intra_op_num_threads = min(4, usable)
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    # Otherwise the memory of the largest picture so far is kept for good.
    options.enable_cpu_mem_arena = options.enable_mem_pattern = False
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def _fetch(name: str, url: str, path: Path, expected: str) -> None:
    download(url, path, max_bytes=200_000_000)
    _check(name, path, expected)


def _check(name: str, path: Path, expected: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        path.unlink()
        raise AgentMapError(f"the model for {name} is not the expected file; it was deleted")


def _detect(image: np.ndarray, careful: bool, below: Below | None = None) -> tuple[list[_Box], list[_Box]]:
    """Padded boxes to cover: faces and heads, plates."""
    found = _faces(image, below)
    faces = [_padded(b, _PAD_FACE) for b in found]
    top = min(max(0, below.people_from), image.shape[0] - 1) if below else 0
    part = image[top:]

    def fits(b: _Box) -> bool:
        """Nobody and no plate at street level fills a quarter of a front; a white van seen from close by does."""
        return not below or (b.right - b.left) * (b.bottom - b.top) <= 0.25 * part.shape[0] * part.shape[1]

    if careful:
        # A weak hit beside someone, let in by `below`, must not take the cover from their head.
        sure = [_moved(f, -top) for f in found if f.score >= _usual(f, image.shape[0])]
        faces += [_moved(b, top) for b in _heads(_people(part), sure) if fits(b)]
    return faces, [_moved(_padded(b, _PAD_PLATE), top) for b in _plates(part) if fits(b)]


def _moved(box: _Box, down: float) -> _Box:
    return box._replace(top=box.top + down, bottom=box.bottom + down)


def _faces(image: np.ndarray, below: Below | None = None) -> list[_Box]:
    """Faces at three scales: half size for large ones, full size, and enlarged up to twice for small ones."""
    long = max(image.shape[:2])
    scales = {min(0.5, 640 / long), 1.0, min(2.0, max(1.0, 2560 / long))}
    if long > 2560:  # the step from half a screen to full size would be too large
        scales.add(1280 / long)
    boxes = []
    smallest = min(scales)
    for scale in scales:
        for box in _yunet(image, scale):
            tall = box.bottom - box.top
            if scale > smallest and tall * scale > _LARGEST:
                continue
            enough = _usual(box, image.shape[0])
            if below and box.bottom > below.row and tall <= _TALLEST_FACE * (image.shape[0] - below.row):
                enough = min(enough, below.score)
            if box.score >= enough:
                boxes.append(box)
    return _distinct(boxes)


def _usual(box: _Box, height: int) -> float:
    """The score a face of this size needs in a picture of this height."""
    tall = box.bottom - box.top
    huge = tall > max(_LARGE, 0.25 * height)
    return _FACE_HUGE if huge else _FACE_LARGE if tall > _LARGE else _FACE_SMALL


def _yunet(image: np.ndarray, scale: float) -> list[_Box]:
    """Faces in the picture brought to a scale, in parts if it is then very large, which keeps memory low."""
    cv2 = _needed("cv2")
    size = [max(1, round(n * scale)) for n in image.shape[1::-1]]
    scaled = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    boxes = []
    for top in _starts(scaled.shape[0], _FACE_TILE, 2 * _LARGEST):
        for left in _starts(scaled.shape[1], _FACE_TILE, 2 * _LARGEST):
            part = scaled[top : top + _FACE_TILE, left : left + _FACE_TILE]
            for x0, y0, x1, y1, score in _faces_in(part):
                places = (x0 + left, y0 + top, x1 + left, y1 + top)
                boxes.append(_Box(*(v / scale for v in places), score))
    return boxes


def _faces_in(part: np.ndarray) -> list[_Box]:
    """Whatever has at least the lowest score anyone may ask for; `_faces` chooses."""
    height, width = (math.ceil(n / 32) * 32 for n in part.shape[:2])
    pixels = np.full((1, 3, height, width), 114, np.float32)
    pixels[0, :, : part.shape[0], : part.shape[1]] = part[:, :, ::-1].transpose(2, 0, 1)
    session = _session("faces")
    out = dict(
        zip([o.name for o in session.get_outputs()], session.run(None, {"input": pixels}), strict=True)
    )
    boxes = []
    for stride in (8, 16, 32):
        kind, thing = (np.clip(out[f"{n}_{stride}"][0, :, 0], 0, 1) for n in ("cls", "obj"))
        score = np.sqrt(kind * thing)
        at = np.flatnonzero(score >= _FACE_LEAST)
        x, y, w, h = out[f"bbox_{stride}"][0, at].T
        x, y = (at % (width // stride) + x) * stride, (at // (width // stride) + y) * stride
        w, h = np.exp(w) * stride / 2, np.exp(h) * stride / 2
        boxes += map(_Box._make, np.stack([x - w, y - h, x + w, y + h, score[at]], 1).tolist())
    return boxes


def _plates(image: np.ndarray) -> list[_Box]:
    """Plates in the whole picture, for large ones, and in tiles near full size, for the others."""
    cv2 = _needed("cv2")
    shrink = cv2.INTER_AREA if max(image.shape[:2]) > _TILE else cv2.INTER_LINEAR
    small = cv2.resize(image, (_TILE, _TILE), interpolation=shrink)
    across, down = image.shape[1] / _TILE, image.shape[0] / _TILE
    found = [
        _Box(x0 * across, y0 * down, x1 * across, y1 * down, s) for x0, y0, x1, y1, s in _plates_in(small)
    ]
    scale = _tile_scale(*image.shape[:2])
    size = [max(1, round(n * scale)) for n in image.shape[1::-1]]
    scaled = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    for top in _starts(scaled.shape[0]):
        for left in _starts(scaled.shape[1]):
            part = scaled[top : top + _TILE, left : left + _TILE]
            tile = np.full((_TILE, _TILE, 3), 114, np.uint8)
            tile[: part.shape[0], : part.shape[1]] = part
            for x0, y0, x1, y1, score in _plates_in(tile):
                if x1 - x0 <= _LARGEST_PLATE:
                    places = (x0 + left, y0 + top, x1 + left, y1 + top)
                    found.append(_Box(*(v / scale for v in places), score))
    return _distinct([b for b in found if _is_plate(b)])


def _is_plate(box: _Box) -> bool:
    wide, tall = box.right - box.left, box.bottom - box.top
    return tall <= _TALLEST_PLATE * wide and box.score >= next(s for w, s in _PLATE_SCORES if wide <= w)


def _plates_in(tile: np.ndarray) -> list[_Box]:
    """Every plate the model sees in a square of _TILE a side, whatever its score."""
    tensor = tile.transpose(2, 0, 1)[None].astype(np.float32) / 255
    scores, places = _session("plates").run(None, {"images": tensor})
    score = 1 / (1 + np.exp(-scores[0, :, 0]))
    middle, half = places[0, :, :2], places[0, :, 2:] / 2
    edges = np.concatenate([middle - half, middle + half], 1) * _TILE
    return [_Box(*e, s) for e, s in zip(edges.tolist(), score.tolist(), strict=True)]


def _tile_scale(height: int, width: int) -> float:
    """The largest scale from 0.85 to 1.25 that needs the fewest tiles."""
    fits = [(n * (_TILE - _OVERLAP) + _OVERLAP) / side for side in (height, width) for n in range(1, 100)]
    scales = [0.85, *(s for s in fits if 0.85 < s < 1.25), 1.25]

    def tiles(scale: float) -> int:
        return len(_starts(round(height * scale))) * len(_starts(round(width * scale)))

    return min(scales, key=lambda s: (tiles(s), -s))


def _starts(length: int, tile: int = _TILE, overlap: int = _OVERLAP) -> list[int]:
    """Where tiles begin that cover a length, evenly, overlapping by at least `overlap`."""
    if length <= tile:
        return [0]
    count = math.ceil((length - overlap) / (tile - overlap))
    return [round(i * (length - tile) / (count - 1)) for i in range(count)]


def _people(image: np.ndarray) -> list[_Box]:
    boxes = []
    height, width = image.shape[:2]
    for tile in {960, max(height, width)}:
        for top in _starts(height, tile, 160):
            for left in _starts(width, tile, 160):
                for x0, y0, x1, y1, score in _people_in(image[top : top + tile, left : left + tile]):
                    if score >= _PERSON:
                        boxes.append(_Box(x0 + left, y0 + top, x1 + left, y1 + top, score))
    return _distinct(boxes)


def _people_in(part: np.ndarray) -> list[_Box]:
    cv2 = _needed("cv2")

    mean, spread = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
    pixels = cv2.resize(part, (576, 576), interpolation=cv2.INTER_AREA)
    tensor = ((pixels / np.float32(255) - mean) / spread).transpose(2, 0, 1)[None]
    places, scores = _session("people").run(None, {"input": tensor.astype(np.float32)})
    score = 1 / (1 + np.exp(-scores[0, :, 1]))
    height, width = part.shape[:2]
    middle, half = places[0, :, :2], places[0, :, 2:] / 2
    edges = np.concatenate([middle - half, middle + half], 1) * [width, height, width, height]
    return [_Box(*e, s) for e, s in zip(edges.tolist(), score.tolist(), strict=True)]


def _heads(people: list[_Box], faces: list[_Box]) -> list[_Box]:
    """The head end of each person in whose upper part no face was found."""
    heads = []
    for p in people:
        wide, tall = p.right - p.left, p.bottom - p.top
        # Standing, a head is a seventh of the height; sitting or cut off by the picture's edge, up to half.
        head = min(tall, max(0.2 * tall, min(0.5 * tall, 0.6 * wide)))
        middles = [((f.left + f.right) / 2, (f.top + f.bottom) / 2) for f in faces]
        if not any(p.left <= x <= p.right and p.top <= y <= p.top + head for x, y in middles):
            heads.append(_Box(p.left, p.top - 0.03 * tall, p.right, p.top + head, p.score))
    return heads


def _padded(box: _Box, share: float) -> _Box:
    """The box and a margin: a share of each side, and never less than 2 pixels."""
    x, y = max(2, share * (box.right - box.left)), max(2, share * (box.bottom - box.top))
    return _Box(box.left - x, box.top - y, box.right + x, box.bottom + y, box.score)


def _distinct(boxes: list[_Box]) -> list[_Box]:
    """Without boxes that repeat a better one. Boxes that only touch or nest loosely all stay."""
    kept: list[_Box] = []
    for b in sorted(boxes, key=lambda b: -b.score):
        for k in kept:
            both = max(0, min(b.right, k.right) - max(b.left, k.left)) * max(
                0, min(b.bottom, k.bottom) - max(b.top, k.top)
            )
            one = (b.right - b.left) * (b.bottom - b.top) + (k.right - k.left) * (k.bottom - k.top) - both
            if both > 0.5 * one:
                break
        else:
            kept.append(b)
    return kept


# Covering. Averages come from `image`, which stays as it was, and go into `out`.


def _averages(pixels: np.ndarray, cells: int) -> np.ndarray:
    """At most cells x cells average colours in 16 steps, each over at least 8 x 8 pixels where there are as many."""
    rows, columns = (max(1, min(cells, n // 8)) for n in pixels.shape[:2])
    means = [
        [part.mean((0, 1)) for part in np.array_split(row, columns, 1)]
        for row in np.array_split(pixels, rows)
    ]
    return (np.array(means) // 16 * 16 + 8).astype(np.float32)


def _smooth(colours: np.ndarray, across: np.ndarray, down: np.ndarray) -> np.ndarray:
    """The colours of a cover at places in it, 0 to 1 from edge to edge: a soft passage from cell to cell."""
    rows, columns = colours.shape[:2]
    y, x = np.clip(down * rows - 0.5, 0, rows - 1), np.clip(across * columns - 0.5, 0, columns - 1)
    y0, x0 = y.astype(int), x.astype(int)
    y1, x1 = np.minimum(y0 + 1, rows - 1), np.minimum(x0 + 1, columns - 1)
    fy, fx = (y - y0)[..., None], (x - x0)[..., None]
    above = colours[y0, x0] * (1 - fx) + colours[y0, x1] * fx
    below = colours[y1, x0] * (1 - fx) + colours[y1, x1] * fx
    return np.round(above * (1 - fy) + below * fy).astype(np.uint8)


def _cover(image: np.ndarray, out: np.ndarray, box: _Box, cells: int) -> None:
    height, width = image.shape[:2]
    left, top = max(0, math.floor(box.left)), max(0, math.floor(box.top))
    right, bottom = min(width, math.ceil(box.right)), min(height, math.ceil(box.bottom))
    if left >= right or top >= bottom:
        return
    colours = _averages(image[top:bottom, left:right], cells)
    down, across = np.mgrid[top:bottom, left:right] + 0.5
    out[top:bottom, left:right] = _smooth(
        colours, (across - left) / (right - left), (down - top) / (bottom - top)
    )


# Panoramas. Flat views that overlap are searched, and each box is covered in the panorama itself.


class _View(NamedTuple):
    """A square flat picture taken inside the panorama. Angles in radians, `half` is the tangent of half its field."""

    yaw: float
    pitch: float
    half: float
    size: int


def _views(width: int) -> list[_View]:
    """Six around, four up, four down and one to the ground, as sharp in their middle as the panorama."""
    rings = [(6, 0, 40, 0), (4, 55, 40, 45), (4, -55, 40, 45), (1, -90, 40, 0)]
    views = []
    for count, pitch, half, turn in rings:
        tangent = math.tan(math.radians(half))
        size = max(64, round(2 * tangent * width / (2 * math.pi)))
        for i in range(count):
            views.append(_View(math.radians(turn + 360 * i / count), math.radians(pitch), tangent, size))
    return views


def _directions(view: _View, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude of places in a view."""
    right, up = (2 * x / view.size - 1) * view.half, (1 - 2 * y / view.size) * view.half
    ahead = math.cos(view.pitch) - up * math.sin(view.pitch)
    height = math.sin(view.pitch) + up * math.cos(view.pitch)
    return view.yaw + np.arctan2(right, ahead), np.arctan2(height, np.hypot(right, ahead))


def _places(view: _View, longitude: np.ndarray, latitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of `_directions`; not a number for what lies behind the view."""
    turn = longitude - view.yaw
    flat = np.cos(latitude) * np.cos(turn)
    depth = flat * math.cos(view.pitch) + np.sin(latitude) * math.sin(view.pitch)
    depth = np.where(depth > 1e-6, depth, np.nan)
    right = np.cos(latitude) * np.sin(turn) / depth
    up = (np.sin(latitude) * math.cos(view.pitch) - flat * math.sin(view.pitch)) / depth
    return (right / view.half + 1) * view.size / 2, (1 - up / view.half) * view.size / 2


def _render(image: np.ndarray, view: _View) -> np.ndarray:
    cv2 = _needed("cv2")

    height, width = image.shape[:2]
    y, x = np.mgrid[: view.size, : view.size] + 0.5
    longitude, latitude = _directions(view, x, y)
    across = np.mod(longitude / (2 * math.pi) + 0.5, 1) * width - 0.5
    down = np.clip((0.5 - latitude / math.pi) * height - 0.5, 0, height - 1)
    # One column more on each side, so that the seam is as smooth as the rest.
    wide = np.concatenate([image[:, -1:], image, image[:, :1]], 1)
    if max(wide.shape) >= 32767:
        raise AgentMapError("panoramas over 32,000 pixels wide are not supported")
    return cv2.remap(wide, (across + 1).astype(np.float32), down.astype(np.float32), cv2.INTER_LINEAR)


def _panorama(image: np.ndarray, out: np.ndarray, careful: bool) -> tuple[int, int]:
    seen: tuple[list, list] = ([], [])
    for view in _views(image.shape[1]):
        flat = _render(image, view)
        for boxes, cells, known in zip(_detect(flat, careful), (3, 1), seen, strict=True):
            for box in boxes:
                _cover_round(out, flat, view, box, cells)
                longitude, latitude = _directions(
                    view, np.float64((box.left + box.right) / 2), np.float64((box.top + box.bottom) / 2)
                )
                size = 2 * view.half / view.size * min(box.right - box.left, box.bottom - box.top)
                known.append((float(longitude), float(latitude), size))
    return _count(seen[0]), _count(seen[1])


def _count(seen: list[tuple[float, float, float]]) -> int:
    """How many different directions: neighbouring views see the same face."""
    kept: list[tuple[float, float, float]] = []
    for a in seen:
        for b in kept:
            cosine = math.sin(a[1]) * math.sin(b[1]) + math.cos(a[1]) * math.cos(b[1]) * math.cos(a[0] - b[0])
            if math.acos(max(-1, min(1, cosine))) < max(a[2], b[2]) / 2:
                break
        else:
            kept.append(a)
    return len(kept)


def _cover_round(out: np.ndarray, flat: np.ndarray, view: _View, box: _Box, cells: int) -> None:
    """Cover a box of a view in the panorama, across the seam and around the poles if it lies there."""
    height, width = out.shape[:2]
    # What sticks out of the view is still covered, as far as a flat picture can reach.
    left, top = max(-view.size, box.left), max(-view.size, box.top)
    right, bottom = min(2 * view.size, box.right), min(2 * view.size, box.bottom)
    inside = flat[
        max(0, math.floor(top)) : max(0, math.ceil(bottom)),
        max(0, math.floor(left)) : max(0, math.ceil(right)),
    ]
    if not inside.size:
        return
    colours = _averages(inside, cells)
    y, x = np.meshgrid(np.linspace(top, bottom, 17), np.linspace(left, right, 17), indexing="ij")
    longitude, latitude = _directions(view, x, y)
    middle = _directions(view, np.float64((left + right) / 2), np.float64((top + bottom) / 2))[0]
    turns = np.mod(longitude - middle + math.pi, 2 * math.pi) - math.pi
    first, last = turns.min(), turns.max()
    low, high = latitude.min(), latitude.max()
    for pole in (-math.pi / 2, math.pi / 2):
        px, py = _places(view, np.float64(0), np.float64(pole))
        if left <= px <= right and top <= py <= bottom:
            first, last = -math.pi, math.pi
            low, high = min(low, pole), max(high, pole)
    rows = np.arange(
        max(0, math.floor((0.5 - high / math.pi) * height) - 1),
        min(height, math.ceil((0.5 - low / math.pi) * height) + 1),
    )
    begin = math.floor(((middle + first) / (2 * math.pi) + 0.5) * width) - 1
    columns = np.arange(begin, begin + min(width, math.ceil((last - first) / (2 * math.pi) * width) + 3))
    lon = ((columns + 0.5) / width - 0.5) * 2 * math.pi
    lat = (0.5 - (rows + 0.5) / height) * math.pi
    px, py = _places(view, lon[None], lat[:, None])
    hit = (px >= left) & (px <= right) & (py >= top) & (py <= bottom)
    r, c = np.nonzero(hit)
    across, down = (px[hit] - left) / (right - left), (py[hit] - top) / (bottom - top)
    out[rows[r], columns[c] % width] = _smooth(colours, across, down)
