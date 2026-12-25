import numpy as np
from PIL import Image

from agentmap.finds.tools import footage_views


def test_photos_become_ordered_views_with_a_sheet(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTMAP_HOME", str(tmp_path / "ws"))
    folder = tmp_path / "in"
    folder.mkdir()
    for i in range(3):
        noise = np.random.default_rng(i).integers(0, 255, (24, 32, 3), np.uint8)
        Image.fromarray(noise).resize((640, 480), Image.Resampling.NEAREST).save(folder / f"{i}.jpg")
    got = footage_views([str(folder)])
    assert (got.count, got.placed, got.aimed) == (3, 0, 0)
    assert [v.extra["file"] for v in got.views] == ["0.jpg", "1.jpg", "2.jpg"]
    assert (tmp_path / "ws" / got.preview).exists() and got.gaps
