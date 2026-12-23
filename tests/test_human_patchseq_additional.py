from types import SimpleNamespace
import json
import numpy as np
import pytest

from data.empirical.human_patchseq import additional_release as release

def row(group, name, size):
    return {"path": f"sub-{group}/{name}.nwb", "size": size, "asset_id": name}

def test_selection_deterministic_distinct_and_bounded():
    rows = [row(i, f"large{i}", 80_000_000) for i in range(5)]
    rows += [row(0, "smaller", 20_000_000), row(6, "oversize", 80_000_001)]
    chosen = release.select_assets(rows)
    assert chosen == release.select_assets(list(reversed(rows)))
    assert len({r["path"].split("/")[0] for r in chosen}) == len(chosen)
    assert len(chosen) <= 4
    assert sum(r["size"] for r in chosen) <= 240_000_000
    assert not any(r["asset_id"] in {"large0", "oversize"} for r in chosen)

def series(kind, number, electrode, data=None, rate=1000, start=0):
    obj = type(kind, (), {})()
    obj.sweep_number = number
    obj.electrode = electrode
    obj.stimulus_description = "test"
    obj.rate = rate
    obj.starting_time = start
    obj.unit = "volts" if kind == "CurrentClampSeries" else "amperes"
    obj.data = np.zeros(500) if data is None else data
    obj.conversion = 1
    obj.offset = 0
    return obj

def sample():
    electrode = object()
    current = np.zeros(500)
    current[100:400] = 20e-12
    r = series("CurrentClampSeries", 1, electrode)
    s = series("CurrentClampStimulusSeries", 1, electrode, current)
    aux = type("TimeSeries", (), {})()
    return SimpleNamespace(subject=SimpleNamespace(species="Homo sapiens"),
                           acquisition={"r": r}, stimulus={"s": s, "aux": aux})

def test_auxiliary_not_interpreted_valid_clamp_is_classified():
    result = release.inspect_nwb(sample())
    assert result["current_clamp_pairs"] == 1
    assert result["stimulus_auxiliary"] == {"TimeSeries": 1}
    assert result["candidate_count"] == 1
    assert result["paired_samples"] == 500

def test_length_mismatch_counted_not_verified():
    nwb = sample()
    electrode = object()
    nwb.acquisition["r2"] = series("CurrentClampSeries", 2, electrode)
    nwb.stimulus["s2"] = series("CurrentClampStimulusSeries", 2, electrode, np.zeros(499))
    result = release.inspect_nwb(nwb)
    assert result["clamp_pair_inventory"] == 2
    assert result["current_clamp_pairs"] == 1
    assert result["rejected_pair_counts"] == {"ValueError: response and stimulus lengths differ": 1}

@pytest.mark.parametrize("mutation", ["duplicate", "missing", "unexpected", "mouse"])
def test_fail_closed_inventory(mutation):
    nwb = sample()
    if mutation == "duplicate":
        nwb.acquisition["r2"] = nwb.acquisition["r"]
    elif mutation == "missing":
        del nwb.stimulus["s"]
    elif mutation == "unexpected":
        nwb.acquisition["extra"] = type("OtherClampSeries", (), {})()
    else:
        nwb.subject.species = "Mus musculus"
    with pytest.raises(ValueError):
        release.inspect_nwb(nwb)

def test_release_policy_rejects_tampered_pin_before_network():
    cohort = json.loads(release.COHORT.read_text())
    cohort["assets"][0]["bytes"] = 80_000_001
    with pytest.raises(ValueError, match="invalid pin"):
        release.resolve_release(cohort)
