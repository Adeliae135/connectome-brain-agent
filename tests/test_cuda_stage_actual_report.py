"""Offline integrity and accounting of the actual bounded CUDA profiles."""
import hashlib
import json
import math
import statistics
from pathlib import Path

import pytest

REPORTS = (
    (4096, 15019, "32c2b47146a0c2794a6c2d8be25804e03861cebd6ccbed8b704a1cf31a18dde9", "4k"),
    (65536, 240299, "2b3c605ea569cd5550937d527fdf61e2022ee80aaf499983810546ef020019eb", "65k"),
)

@pytest.mark.parametrize("neurons,spikes,digest,tag", REPORTS)
def test_actual_stage_report(neurons, spikes, digest, tag):
    p = Path(__file__).resolve().parents[1] / "evaluation/results" / f"native_cuda_stage_{tag}_qc.json"
    raw = p.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    r = json.loads(raw)
    assert (r["neurons"], r["edges"], r["steps"], r["cuda_device"], r["dtype"]) == (neurons, 16*neurons, 32, "Tesla T4", "float32")
    assert r["rewarded_steps_0_based"] == [5, 13, 21, 29]
    assert r["observed_spikes_per_run"] == spikes
    assert r["bitwise_profiled_and_unprofiled_outputs_and_checkpoint"] is True
    assert r["bitwise_split_checkpoint_continuation"] is True
    assert len(r["profiled_rows"]) == 3
    assert len(r["unprofiled_full_simulate_wall_us"]) == 3
    assert statistics.median(r["unprofiled_full_simulate_wall_us"]) == r["unprofiled_full_simulate_median_wall_us"]
    for row in r["profiled_rows"]:
        assert row["kernel_count"] == 132 and row["steps"] == 32
        assert {k: v["launches"] for k, v in row["stages"].items()} == {"integrate_step":32, "emit_project":32, "update_edge":32, "advance_post_history":32, "apply_budget":4}
        assert math.isclose(sum(v["total_us"] for v in row["stages"].values()), row["device_kernel_total_us"], abs_tol=1e-8)
        assert math.isclose(row["device_kernel_total_us"]+row["inter_kernel_gap_total_us"], row["first_start_to_last_end_us"], abs_tol=1e-8)
        for s in row["stages"].values():
            assert math.isclose(s["total_us"]/row["first_start_to_last_end_us"], s["fraction_of_native_window"], abs_tol=1e-12)
