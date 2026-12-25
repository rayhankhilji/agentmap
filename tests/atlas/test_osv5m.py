import io
import zipfile

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("pyarrow")

from agentmap import atlas
from agentmap.atlas import build
from agentmap.atlas.sources import osv5m
from agentmap.core import AgentMapError


def table(ids, time=1_547_559_856_000):
    n = len(ids)
    return pa.table(
        {"id": ids, "latitude": [35.51] * n, "longitude": [24.02] * n, "captured_at": [time] * n}
        | {"sequence": ["1qOCfogkQ5uE4ZvEf_4n2A"] * n, "creator_username": ["one", None, "two"][:n]}
    )


def test_a_zip_directory_is_read_without_the_pictures():
    real = io.BytesIO()
    with zipfile.ZipFile(real, "w") as z:
        z.writestr("04/7.jpg", b"y" * 90_000)
        z.writestr("04/345.jpg", b"x" * 345)
        z.writestr("04/readme.txt", b"no picture")
    assert osv5m.members(real) == {7: 90_000, 345: 345}
    with pytest.raises(AgentMapError, match="no directory"):
        osv5m.members(io.BytesIO(b"\0" * 70_000))


def test_rows_name_their_zip_and_unknown_stays_unknown(tmp_path):
    where = {"id": np.array([5, 9]), "zip": np.array([4, 97]), "bytes": np.array([60_000, 70_000])}
    rows, kinds, missing = osv5m.normalize(table([9, 5, 7]), where, "train")
    assert missing == 1
    (tmp_path / "osv5m" / "pieces").mkdir(parents=True)
    build.spool(rows, kinds, tmp_path / "osv5m" / "pieces", "0")
    build.join(
        tmp_path / "osv5m" / "pieces", tmp_path / "osv5m", {"source": "osv5m", "names": ["int", "text"]}, 0
    )
    a = atlas.open(tmp_path)
    views = {v.provenance.source_id: v for v in a.near(35.51, 24.02, 50, copies=True).views()}
    assert set(views) == {"5", "9"}
    v = views["9"]
    assert v.remote_url == osv5m.BASE + "images/train/97.zip#9.jpg"
    assert v.camera.heading is None and v.camera.hfov is None and v.width is None
    assert v.extra["sequence"] == "1qOCfogkQ5uE4ZvEf_4n2A"
    assert v.provenance.license.share_alike and v.provenance.license.attribution == "one"
    assert len(a.seeing(35.51, 24.02, 50)) == 0  # without a heading nothing can be said


def test_a_changed_list_is_refused():
    where = {"id": np.array([5]), "zip": np.array([4]), "bytes": np.array([1])}
    with pytest.raises(AgentMapError, match="not what the list promised"):
        osv5m.normalize(table([5], time=1_547_559_856), where, "train")
