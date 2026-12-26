"""Open a large picture without filling the memory.

    with picture(path, width=4096) as image:
        part = image.crop(...)

A survey panorama has 75 million pixels: 300 MB unpacked, and tools look at dozens of them in several threads. Here
the threads share one copy of a picture, a JPEG is unpacked at a half, a quarter or an eighth if that is enough, and
all pictures open in this process stay within `BUDGET` bytes together, or less if the process already holds much
else. Who comes later waits.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import os
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from .types import AgentMapError

BUDGET = 736 * 2**20  # two survey panoramas at full size, and drawing a view from each
PROCESS = 1200 * 2**20  # pictures and everything else; a call may take 1.5 GB
IDLE = 300 * 2**20  # kept at most for the next caller when nobody looks at them; less in a process that is full
LONGEST_WAIT_S = 60  # then it goes on without a place: slow is better than two threads waiting for each other
Image.MAX_IMAGE_PIXELS = 400_000_000  # Pillow warns above this, and refuses twice as much


@dataclass(eq=False)
class _Shared:
    cost: int
    users: int = 0
    image: Image.Image | None = None
    error: BaseException | None = None
    ready: threading.Event = field(default_factory=threading.Event)


_known: dict[tuple, _Shared] = {}  # the least recently used first
_rooms = [0]  # what the blocks that run now said they need
_changed = threading.Condition()
_mine = threading.local()


@contextlib.contextmanager
def picture(path: str | Path, width: int | None = None, *, room: int = 0) -> Iterator[Image.Image]:
    """The picture as RGB, upright, and at least `width` pixels wide if the file is; without `width` at full size.

    `room` is what the block itself will need, in bytes: it counts towards the budget as well.
    It is shared: do not change it, and do not use it after the block. A crop or a resized copy is yours.
    """
    key, shared = _take(Path(path), width, room)
    try:
        yield shared.image
    finally:
        _leave(key, shared, room)


def _take(path: Path, width: int | None, room: int) -> tuple[tuple, _Shared]:
    try:
        with Image.open(path) as opened:
            turned = opened.getexif().get(0x0112, 1) in (5, 6, 7, 8)
            size = opened.size
            if width and opened.format == "JPEG":
                share = width / size[1 if turned else 0]
                if share < 1:
                    opened.draft("RGB", (max(1, round(size[0] * share)), max(1, round(size[1] * share))))
            stat = path.stat()
            key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size, opened.size)
            shared, first = _join(key, opened.width * opened.height * 4, room)
            try:
                if first:
                    try:
                        shared.image = _unpack(opened)
                    except BaseException as e:
                        shared.error = e
                        raise
                    finally:
                        shared.ready.set()
                shared.ready.wait()
                if shared.error:
                    raise shared.error
            except BaseException:
                _leave(key, shared, room)
                raise
            return key, shared
    except FileNotFoundError as e:
        raise AgentMapError(f"there is no picture at {path}") from e
    except (OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise AgentMapError(f"the picture {path.name} could not be read: {e}") from e


def forget() -> None:
    """Drop the pictures nobody is looking at, and give memory that is free back to the system."""
    with _changed:
        _drop(0)
    if libc := _glibc():
        gc.collect()
        libc.malloc_trim(0)


def keep_no_spare_memory() -> None:
    """For our own processes, at their start: large blocks go back to the system as soon as they are freed.

    By itself the C library of Linux learns to keep them, and then holds up to twice as much as is in use. Arrow keeps
    some 400 MB in a pool of its own unless told, before it is imported, to use the system's.
    """
    os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
    if libc := _glibc():
        libc.mallopt(-3, 4 * 2**20)  # M_MMAP_THRESHOLD


def _glibc() -> ctypes.CDLL | None:
    if sys.platform != "linux":
        return None
    try:
        libc = ctypes.CDLL(None)
        return libc if hasattr(libc, "malloc_trim") and hasattr(libc, "mallopt") else None
    except OSError:
        return None


def _unpack(opened: Image.Image) -> Image.Image:
    opened.load()
    image = opened if opened.mode == "RGB" else opened.convert("RGB")
    ImageOps.exif_transpose(image, in_place=True)  # without in_place even an upright picture is copied
    if image is opened:  # the caller's `with` closes the file; the pixels stay
        image = Image.Image()._new(opened.im)
    return image


def _budget() -> int:
    """What pictures and the work on them may take now, beside what else this process holds."""
    import psutil

    pictures = sum(s.cost for s in _known.values() if s.image)
    return max(0, min(BUDGET, PROCESS - (psutil.Process().memory_info().rss - pictures)))


def _join(key: tuple, cost: int, room: int) -> tuple[_Shared, bool]:
    held = getattr(_mine, "held", 0)
    until = time.monotonic() + LONGEST_WAIT_S
    with _changed:
        while True:
            budget = _budget()
            more = room + (0 if key in _known else cost)
            _drop(budget - more - _rooms[0], but=key)
            used = _rooms[0] + sum(s.cost for s in _known.values())
            # What is larger than the budget goes alone. A thread that already holds a picture never waits.
            busy = _rooms[0] or any(s.users for s in _known.values())
            if not busy or used + more <= budget or held or time.monotonic() > until:
                break
            _changed.wait(1)
        first = key not in _known
        shared = _known[key] = _known.pop(key, None) or _Shared(cost)
        shared.users += 1
        _rooms[0] += room
    _mine.held = held + 1
    return shared, first


def _leave(key: tuple, shared: _Shared, room: int) -> None:
    _mine.held -= 1
    with _changed:
        shared.users -= 1
        _rooms[0] -= room
        if shared.error and _known.get(key) is shared:
            del _known[key]
        everything = sum(s.cost for s in _known.values())
        looked_at = sum(s.cost for s in _known.values() if s.users)
        # The work that comes next needs the memory more than the next caller needs the picture.
        spare = max(0, min(IDLE, _budget() - _rooms[0] - looked_at))
        if everything - looked_at > spare:
            _drop(looked_at + spare)
        _changed.notify_all()


def _drop(to: int, but: tuple | None = None) -> None:
    """Forget pictures nobody looks at, the oldest first, until all together have `to` bytes."""
    used = sum(s.cost for s in _known.values())
    for key in [k for k, s in _known.items() if not s.users and k != but]:
        if used <= to:
            return
        gone = _known.pop(key)
        used -= gone.cost
        if gone.image:
            gone.image.close()  # a caller's variable would keep the pixels alive long after its block
