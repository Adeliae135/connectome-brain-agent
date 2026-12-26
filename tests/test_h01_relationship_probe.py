import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import pytest

from data.microconnectome.h01_relationship_probe import choose_pair, decode_multi, locate, Reader


def test_multi_chunk_extent_and_unique_ids():
    dt = np.dtype([("xyz", "<f4", (6,)), ("type", "<u4")])
    records = np.zeros(2, dtype=dt)
    records["xyz"][1] = 1
    records["type"] = [1, 2]
    payload = struct.pack("<Q", 2) + records.tobytes() + struct.pack("<2Q", 10, 20)
    decoded = decode_multi(payload)
    assert decoded[10] == ((0.,)*6, 1)
    assert decoded[20] == ((1.,)*6, 2)
    with pytest.raises(ValueError, match="extent"):
        decode_multi(payload[:-1])
    with pytest.raises(ValueError, match="QC"):
        decode_multi(payload[:-8] + struct.pack("<Q", 10))


def test_delta_index_and_transfer_bound():
    data = np.array([[10, 5], [0, 8], [4, 6]], dtype="<u8").tobytes()
    assert locate(data, 15, 16) == (28, 6)
    with pytest.raises(KeyError):
        locate(data, 12, 16)
    with pytest.raises(ValueError):
        locate(data[:-1], 10, 16)
    r = Reader(None, {}, offline=True)
    with pytest.raises(ValueError, match="bound"):
        r.account(2**21)


def test_selection_is_structural_and_deterministic():
    a = np.array([[1, 11, 100, 200], [2, 12, 100, 300]], dtype=np.int64)
    b = np.array([[3, 13, 200, 300]], dtype=np.int64)
    cells = {100: (1, "PYRAMIDAL", "L2"), 200: (2, "INTERNEURON", "L2"), 300: (3,"PYRAMIDAL","L2")}
    assert choose_pair(a,b,cells) == ((100,200),1,3,["PYRAMIDAL","INTERNEURON"])


def test_actual_aggregate_identity():
    p = Path(__file__).parents[1] / "data/empirical/h01/h01_relationship_summary.json"
    raw = p.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "0b38c6319a22f2bb0aeda9ed6eeee83fdadcd8a7c2f09c9adcfe42b0ea5d8de4"
    d = json.loads(raw)
    assert d["intersection_counts"] == {"A→B": 2, "B→A": 0}
    assert d["prior_A_to_B_multiplicity"] == 1
    assert len(d["byid_sample_checks"]) == 2
    assert all(x["geometry_code_and_endpoints_exact"] for x in d["byid_sample_checks"])
    assert d["bytes_transferred"] == 95063 and not d["physiological_sign_qualified"]
