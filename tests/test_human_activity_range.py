import io
from types import SimpleNamespace

import numpy as np
import pytest

from data.empirical.human_activity.range_reader import BoundedRangeReader
from data.empirical.human_activity import ajile_range_probe as probe

URL = "https://dandiarchive.s3.amazonaws.com/example"
DATA = b"0123456789abcdef"


class Response(io.BytesIO):
    def __init__(self, a, b, *, status=206, etag='"stable"'):
        super().__init__(DATA[a:b+1])
        self.status = status
        self.headers = {"Content-Range": f"bytes {a}-{b}/{len(DATA)}",
                        "Content-Length": str(b-a+1), "ETag": etag}
    def geturl(self):
        return URL


class Opener:
    def __init__(self, status=206, change=False):
        self.calls = []
        self.status = status
        self.change = change
    def open(self, request, timeout):
        a, b = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        self.calls.append((a, b, request.get_header("If-match")))
        return Response(a, b, status=self.status, etag='"changed"' if self.change and len(self.calls)>1 else '"stable"')


def test_range_cache_seek_and_budget():
    opener = Opener()
    with BoundedRangeReader(URL, len(DATA), opener=opener, block_bytes=4, max_transfer=8) as r:
        r.seek(1)
        assert r.read(5) == DATA[1:6]
        assert r.accounting()["reserved_transfer_bytes"] == 8
        r.seek(0)
        assert r.read(4) == DATA[:4]
        assert len(opener.calls) == 2 and opener.calls[1][2] == '"stable"'
        r.seek(8)
        with pytest.raises(ValueError, match="budget"):
            r.read(1)
        assert len(opener.calls) == 2


def test_reject_full_body_and_changed_object():
    with BoundedRangeReader(URL, len(DATA), opener=Opener(status=200), block_bytes=4) as r:
        with pytest.raises(ValueError, match="exact pinned"):
            r.read(1)
        assert r.transferred == 0
    with BoundedRangeReader(URL, len(DATA), opener=Opener(change=True), block_bytes=4) as r:
        assert r.read(4) == DATA[:4]
        with pytest.raises(ValueError, match="ETag"):
            r.read(1)


def test_window_missing_and_zero_are_distinct():
    s = probe.window_stats(np.array([[0.,1.,np.nan],[np.inf,2.,0.]]))
    assert s["finite_positions"] == 4 and s["zero_positions"] == 2
    assert s["nan_positions"] == s["inf_positions"] == 1


def test_hdf5_neural_allowlist_and_timing(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "x.h5", "w") as f:
        data = f.create_dataset(probe.ROOT + "/data", data=np.ones((2000, 2)))
        data.attrs["unit"] = "volts"
        data.attrs["conversion"] = 1e-6
        tm = f.create_dataset(probe.ROOT + "/starting_time", data=0.)
        tm.attrs["rate"] = 500.
        f.create_dataset("general/subject/age", data=25)
        r = probe.inspect(f)
        assert len(r["sampled_windows"]) == 3 and r["finite_positions"] == 3000
        assert all(np.isclose(w["rms_volts"],1e-6) for w in r["sampled_windows"])
        with pytest.raises(ValueError, match="allowlist"):
            probe.dataset(f, "/general/subject/age")
