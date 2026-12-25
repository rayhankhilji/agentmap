from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from agentmap.core import AgentMapError
from agentmap.finds.quality import assess, fingerprint, hamming, near_duplicate


def town(seed: int = 1, size: tuple[int, int] = (1600, 900), shift: int = 0) -> Image.Image:
    """Far and near houses with windows; `shift` moves only the near row, as a step to the side would."""
    rng = np.random.default_rng(seed)
    w, h = size
    image = Image.new("RGB", size, (170, 195, 225))
    draw = ImageDraw.Draw(image)
    for near in (0, 1):
        x = -200 - (shift if near else 0)
        while x < w + 200:
            wide, tall = int(rng.integers(90, 220)), int(h * rng.uniform(0.35, 0.6) * (1 - 0.35 * near))
            draw.rectangle((x, h - tall, x + wide, h), fill=tuple(int(c) for c in rng.integers(60, 230, 3)))
            for wx in range(x + 12, x + wide - 24, 34):
                for wy in range(h - tall + 14, h - 20, 46):
                    shade = int(rng.integers(20, 90))
                    draw.rectangle((wx, wy, wx + 16, wy + 26), fill=(shade, shade, shade + 20))
            x += wide + int(rng.integers(0, 60)) * (1 + 3 * near)
    return image


def jpeg(image: Image.Image, quality: int) -> Image.Image:
    data = io.BytesIO()
    image.save(data, "JPEG", quality=quality)
    return Image.open(io.BytesIO(data.getvalue()))


def test_the_same_shot_is_recognised_after_what_apps_do_to_it():
    photo = town()
    w, h = photo.size
    for changed in (
        photo.resize((w // 3, h // 3)),
        jpeg(photo, 30),
        photo.crop((w // 20, h // 20, w - w // 20, h - h // 20)),
        photo.crop((0, 0, w - w // 12, h)),
        photo.point(lambda v: min(255, int(v * 1.2))),
    ):
        assert near_duplicate(photo, changed)
        assert near_duplicate(changed, photo)


def test_a_new_viewpoint_is_not_a_duplicate():
    wide = town(size=(2000, 900))
    photo = wide.crop((0, 0, 1600, 900))
    assert not near_duplicate(photo, town(size=(2000, 900), shift=40).crop((0, 0, 1600, 900)))  # parallax
    assert not near_duplicate(photo, wide.crop((160, 0, 1760, 900)))  # the camera turned by a tenth
    assert not near_duplicate(photo, town(seed=2))


def test_fingerprints_tell_pictures_apart():
    photo = town()
    assert len(fingerprint(photo)) == 16
    assert hamming(fingerprint(photo), fingerprint(jpeg(photo.resize((640, 360)), 40))) <= 6
    assert hamming(fingerprint(photo), fingerprint(town(seed=5))) > 12


def test_sharpness_follows_blur_and_not_resolution():
    photo = town(size=(1920, 1080))
    values = [assess(photo.filter(ImageFilter.GaussianBlur(r))).sharpness for r in (0, 2, 4, 8)]
    assert values == sorted(values, reverse=True) and values[0] > values[-1] + 0.3
    assert assess(photo).sharpness == pytest.approx(assess(photo.resize((960, 540))).sharpness, abs=0.1)
    smeared = Image.fromarray(np.mean([np.roll(np.asarray(photo), i, 1) for i in range(24)], 0).astype("u1"))
    assert assess(smeared).sharpness < 0.7 * values[0]  # motion blur, in one direction only


def test_exposure_and_empty_pictures():
    half = Image.new("RGB", (400, 400), "white")
    half.paste("black", (0, 0, 400, 200))
    q = assess(half)
    assert (q.brightness, q.clipped_dark, q.clipped_light) == pytest.approx((0.5, 0.5, 0.5), abs=0.01)
    assert assess(Image.new("RGB", (400, 400), "gray")).sharpness == 0
    assert near_duplicate(Image.new("RGB", (400, 400), "gray"), Image.new("RGB", (300, 300), "gray"))


def test_a_damaged_file_gives_a_clear_error(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"\xff\xd8 not a picture")
    with pytest.raises(AgentMapError, match="bad.jpg"):
        assess(bad)
