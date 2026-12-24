import json

import numpy as np
from data.empirical.human_activity import sternberg_replication as rep
from data.empirical.human_activity import sternberg_heldout as baseline
from data.empirical.human_activity import sternberg_local_history as local


def fixture():
    start = np.arange(18, dtype=float) * 4
    stop = start + 4
    loads = np.tile([1, 2, 3], 6)
    maintenance = start + 1
    probe = start + 3
    units = [np.sort(np.concatenate([start + .1, start + 1.2, start[::2] + .3, start[::2] + 1.4]))]
    return units, start, stop, loads, maintenance, probe


def test_replication_matches_original_comparison_on_same_arrays():
    args = fixture()
    original_control = baseline.compare_arrays(*args)
    assert original_control["status"] == "compared"
    original_local = local.compare_arrays(*args, original_control)
    result = rep.compare_arrays(*args)
    assert result["status"] == "compared"
    for key in ("split", "heldout_unit_trial_pairs", "heldout_spike_count", "scores",
                "nonzero_history_slopes", "history_slopes_at_bound"):
        assert result[key] == original_local[key]


def test_insufficient_history_does_not_reselect_trials():
    units, start, stop, loads, maintenance, probe = fixture()
    maintenance[0] = start[0] + .5
    result = rep.compare_arrays(units, start, stop, loads, maintenance, probe)
    assert result["status"] == "insufficient_matched_prior_context"
    assert result["split"]["excluded_trials"] == 0
    assert not result["fitted"]


def test_frozen_manifest_and_no_source_overlap():
    manifest = json.loads(rep.MANIFEST.read_text(encoding="utf-8"))
    ids, hashes, _ = rep.discovery.previous_assets()
    assert manifest["raw_bytes_downloaded"] == 0
    assert len(manifest["assets"]) == 2 and manifest["planned_bytes"] == 127423640
    assert sum(p["bytes"] for p in manifest["assets"]) == manifest["planned_bytes"]
    assert all(p["asset_id"] not in ids and p["sha256"] not in hashes for p in manifest["assets"])
