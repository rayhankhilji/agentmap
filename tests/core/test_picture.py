import os
import subprocess
import sys
import threading
import time

import pytest
from PIL import Image

from agentmap.core import AgentMapError
from agentmap.core import picture as module
from agentmap.core.picture import picture


@pytest.fixture(autouse=True)
def whatever_other_tests_left_in_this_process(monkeypatch):
    monkeypatch.setattr(module, "PROCESS", 2**50)


@pytest.fixture(autouse=True)
def empty():
    yield
    module.forget()
    assert not module._known


@pytest.fixture
def photo(tmp_path):
    def photo(name="a.jpg", size=(800, 400), turned=None, mode="RGB"):
        image = Image.new(mode, size)
        image.paste(Image.new(mode, (size[0] // 2, size[1]), 255 if mode == "L" else (250, 0, 0)))
        exif = Image.Exif()
        if turned:
            exif[0x0112] = turned
        image.save(tmp_path / name, exif=exif)
        return tmp_path / name

    return photo


def test_at_least_as_wide_as_asked(photo):
    path = photo()
    for width, given in [(None, 800), (800, 800), (401, 800), (400, 400), (150, 200), (10, 100), (5000, 800)]:
        with picture(path, width) as image:
            assert image.size == (given, given // 2) and image.mode == "RGB"
            assert image.getpixel((0, 0))[0] > 200 > 50 > image.getpixel((given - 1, 0))[0]


def test_upright(photo):
    with picture(photo(turned=6), 200) as image:  # stored lying, shown standing
        assert image.size == (200, 400)
        assert image.getpixel((100, 5))[0] > 200


@pytest.mark.parametrize("name, mode", [("a.png", "RGB"), ("b.png", "L"), ("c.jpg", "L")])
def test_other_kinds(photo, name, mode):
    with picture(photo(name, mode=mode), 100) as image:
        assert image.mode == "RGB" and image.width >= 100


def test_threads_share_one_copy(photo, monkeypatch):
    path, unpacked, seen = photo(), [], []
    real = module._unpack
    monkeypatch.setattr(module, "_unpack", lambda o: (unpacked.append(1), time.sleep(0.1), real(o))[-1])

    def look():
        with picture(path) as image:
            seen.append(id(image.im))

    threads = [threading.Thread(target=look) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(unpacked) == 1 and len(set(seen)) == 1 and len(seen) == 8


def test_all_together_stay_within_the_budget(photo, monkeypatch):
    monkeypatch.setattr(module, "BUDGET", 2 * 800 * 400 * 4)
    paths, most, lock = [photo(f"{i}.jpg") for i in range(8)], [0], threading.Lock()

    def look(path):
        with picture(path):
            with lock:
                most[0] = max(most[0], sum(s.cost for s in module._known.values()))
            time.sleep(0.02)

    threads = [threading.Thread(target=look, args=(p,)) for p in paths]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert not any(t.is_alive() for t in threads) and most[0] == module.BUDGET


def test_room_for_the_work_counts(photo, monkeypatch):
    monkeypatch.setattr(module, "BUDGET", 3 * 800 * 400 * 4)
    path, running, most = photo(), [0], [0]
    lock = threading.Lock()

    def look():
        with picture(path, room=800 * 400 * 4):
            with lock:
                running[0] += 1
                most[0] = max(most[0], running[0])
            time.sleep(0.02)
            with lock:
                running[0] -= 1

    threads = [threading.Thread(target=look) for _ in range(8)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert most[0] == 2 and module._rooms == [0]


def test_one_that_is_too_large_goes_alone_and_a_holder_never_waits(photo, monkeypatch):
    monkeypatch.setattr(module, "BUDGET", 1000)
    with picture(photo("a.jpg")) as a, picture(photo("b.jpg")) as b:
        assert a.size == b.size


def test_damaged_and_missing(photo, tmp_path):
    path = photo()
    path.write_bytes(path.read_bytes()[:900])
    for _ in range(2):
        with pytest.raises(AgentMapError, match="a.jpg could not be read"), picture(path):
            pass
    with pytest.raises(AgentMapError, match="no picture at"), picture(tmp_path / "none.jpg"):
        pass


def test_an_error_of_the_caller_stays_theirs(photo):
    with pytest.raises(ValueError, match="mine"), picture(photo()):
        raise ValueError("mine")
    with pytest.raises(OSError, match="disk full"), picture(photo()):
        raise OSError("disk full")


def test_a_process_that_holds_much_leaves_less_for_pictures(monkeypatch):
    assert module._budget() == module.BUDGET
    monkeypatch.setattr(module, "PROCESS", 0)
    assert module._budget() == 0  # then one at a time


def test_arrow_gives_memory_back():
    pytest.importorskip("pyarrow")
    code = "from agentmap.core import picture; picture.keep_no_spare_memory(); import pyarrow; print(pyarrow.default_memory_pool().backend_name)"
    env = {k: v for k, v in os.environ.items() if k != "ARROW_DEFAULT_MEMORY_POOL"}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert done.stdout.strip() == "system", done.stderr


def test_a_full_process_keeps_no_picture_nobody_looks_at(photo, monkeypatch):
    path = photo()
    with picture(path):
        pass
    assert module._known  # there is room: the next caller finds it open
    monkeypatch.setattr(module, "PROCESS", 0)
    with picture(path):
        assert module._known
    assert not module._known
