import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from data.microconnectome.h01_two_shard import analyze, unique_sites


def test_two_shards_preserve_annotation_and_segment_multiplicities():
    a = np.array([[1, 11, 100, 200], [2, 12, 100, 0]], dtype=np.int64)
    b = np.array([[3, 13, 100, 200], [4, 14, 200, 300]], dtype=np.int64)
    cells = {100: (1, "PYRAMIDAL", "L2"), 200: (2, "INTERNEURON", "L2"), 300: (3, "PYRAMIDAL", "L2")}
    report = analyze(a, b, cells)
    assert report["unique_site_pairs"] == 4
    assert report["site_pair_overlap"] == 0
    assert report["overlapping_directed_segment_pairs"] == 1
    assert report["union"]["valid_endpoint_annotations"] == 3
    assert report["union"]["directed_pairs"] == 2
    assert report["union"]["named_multiplicity"] == 3
    assert report["union"]["named_participating"] == 3
    assert report["union"]["named_largest_weak"] == 3
    assert report["union"]["named_largest_strong"] == 1


def test_reject_duplicate_or_invalid_site_ids():
    a = np.array([[1, 11, 100, 200], [2, 12, 200, 300]], dtype=np.int64)
    with pytest.raises(ValueError, match="within shard"):
        unique_sites(np.concatenate((a, a)))
    with pytest.raises(ValueError, match="cross-shard"):
        analyze(a, a, {})
    bad = a.copy()
    bad[0, 0] = 0
    with pytest.raises(ValueError, match="invalid"):
        unique_sites(bad)


def test_pinned_two_shard_aggregate():
    path = Path(__file__).parents[1] / "data/empirical/h01/h01_two_shard_summary.json"
    b = path.read_bytes()
    assert hashlib.sha256(b).hexdigest() == "8b2c070575e57b948614c673680771174bddd140510e831047a9f603460d2889"
    d = json.loads(b)
    e = d["evidence"]
    assert not d["complete_connectome"] and not d["physiological_sign_qualified"]
    assert e["unique_site_pairs"] == 1996929 and e["site_pair_overlap"] == 0
    assert e["union"]["valid_endpoint_annotations"] == 1925616
    assert e["union"]["segment_vertices"] == 3133443
    assert e["union"]["directed_pairs"] == 1924608
    assert e["union"]["named_participating"] == 1786
    assert e["union"]["named_largest_weak"] == 15
    assert e["union"]["named_largest_strong"] == 2
