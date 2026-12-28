"""CPU-only archive guard for a completed synthetic numerical abstention; no model or waveform access."""
import argparse
import json
import math
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def keys(v, names):
    require(isinstance(v, dict) and set(v) == set(names.split()), "unexpected or missing fields")


def number(v, lo, hi):
    require(type(v) in (int, float) and math.isfinite(v) and lo <= v <= hi, "invalid bounded finite number")


def integer(v, lo, hi):
    require(type(v) is int and lo <= v <= hi, "invalid bounded integer")


def close(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)


def validate(a):
    keys(a, "schema scope fixture_scope workload previous_native_compiled new_finer_streamed_compiled ratios guard synthetic_selection claims")
    require(a["schema"] == "finer_streamed_stochastic_synthetic_resource_and_numerical_negative_aggregate_v1", "wrong schema")
    require(a["scope"] == "synthetic_artificial_input_only_no_actual_fit", "wrong experiment scope")
    require(a["fixture_scope"] == "same_fixed_artificial_current_reference_and_seed_schedule_distinct_time_grids_and_Brownian_discretizations", "paired-grid identity misclaimed")
    z = a["workload"]
    require(z == {"duration_s": 27.27, "source_dt_ms": .02, "folds": 4, "grid_candidates": 9, "lanes_per_fold": 52,
                  "positive_noise_draws_per_fold": 8, "waveform_paths": 32, "waveform_epoch_comparisons": 96,
                  "paired_finer_paths": 8, "full_forecast_draws": 16, "future_forecast_draws": 32,
                  "primary_steps": 2727000, "finer_steps": 5454000}, "frozen workload changed")
    total_ms = 1000 * z["duration_s"]
    prev = a["previous_native_compiled"]
    cur = a["new_finer_streamed_compiled"]
    resource_keys = "primary_dt_ms finer_dt_ms wall_s CPU_s peak_RSS_KiB wall_cap_s CPU_cap_s RSS_cap_KiB resource_pass full_stages"
    for d, dt, fine, extra in [(prev, .02, .01, ""), (cur, .01, .005, " worker_wall_s")]:
        keys(d, resource_keys + extra)
        require(d["primary_dt_ms"] == dt and d["finer_dt_ms"] == fine, "time grid changed")
        require(d["wall_cap_s"] == d["CPU_cap_s"] == 120 and d["RSS_cap_KiB"] == 131072
                and d["resource_pass"] is True and d["full_stages"] == 8, "resource gate or stage completeness changed")
        number(d["wall_s"], 0, 120)
        number(d["CPU_s"], 0, 120)
        require(d["wall_s"] > 0 and d["CPU_s"] > 0, "resource measurement not positive")
        integer(d["peak_RSS_KiB"], 1, 131072)
        require(close(round(total_ms / dt) * dt, total_ms) and close(round(total_ms / fine) * fine, total_ms),
                "nonintegral simulation duration")
        require(close(round(z["source_dt_ms"] / dt) * dt, z["source_dt_ms"])
                and close(round(z["source_dt_ms"] / fine) * fine, z["source_dt_ms"]), "unaligned source time grid")
    number(cur["worker_wall_s"], 0, cur["wall_s"])
    require(cur["worker_wall_s"] > 0, "invalid internal wall time")
    require((round(total_ms / cur["primary_dt_ms"]), round(total_ms / cur["finer_dt_ms"])) ==
            (z["primary_steps"], z["finer_steps"]), "incorrect measured grid step counts")
    ratio = a["ratios"]
    keys(ratio, "new_over_previous_wall new_over_previous_CPU peak_RSS_reduction_fraction primary_step_multiplier same_dt_kernel_speedup_claim hardware_only_claim cross_grid_same_Brownian_paths_claim")
    require(close(ratio["new_over_previous_wall"], cur["wall_s"] / prev["wall_s"])
            and close(ratio["new_over_previous_CPU"], cur["CPU_s"] / prev["CPU_s"])
            and close(ratio["peak_RSS_reduction_fraction"], 1 - cur["peak_RSS_KiB"] / prev["peak_RSS_KiB"])
            and close(ratio["primary_step_multiplier"], prev["primary_dt_ms"] / cur["primary_dt_ms"]),
            "computed wall/CPU/resource/step ratios differ")
    require(all(ratio[k] is False for k in ["same_dt_kernel_speedup_claim", "hardware_only_claim", "cross_grid_same_Brownian_paths_claim"]),
            "cross-grid comparison claim not supported")
    g = a["guard"]
    keys(g, "previous_coarse_paired_pass previous_native_paired_pass paired_total paired_pass count_pass first_pass event_F1_pass voltage_pass first_max_ms event_match_window_ms event_F1_required voltage_RMSE_limit_mV mean_per_path_F1 pooled_event_F1 first_abs_range_ms voltage_RMSE_range_mV path_aggregate_results")
    require((g["previous_coarse_paired_pass"], g["previous_native_paired_pass"], g["paired_total"]) == (0, 2, 8), "historical comparisons changed")
    require((g["first_max_ms"], g["event_match_window_ms"], g["event_F1_required"], g["voltage_RMSE_limit_mV"]) == (.1, .1, 1., .5), "strict guard tolerance altered")
    rows = g["path_aggregate_results"]
    require(isinstance(rows, list) and len(rows) == g["paired_total"], "missing numerical paths")
    for ordinal, p in enumerate(rows, 1):
        keys(p, "path_ordinal primary_count finer_count matched_events conditional_first_abs_ms event_f1_0_1ms masked_voltage_RMSE_mV masked_voltage_coverage compared_samples valid_samples count_pass first_pass event_pass voltage_pass failures pass")
        require(p["path_ordinal"] == ordinal, "path ordinal missing or changed")
        integer(p["primary_count"], 1, z["primary_steps"])
        integer(p["finer_count"], 1, z["finer_steps"])
        integer(p["matched_events"], 0, min(p["primary_count"], p["finer_count"]))
        integer(p["compared_samples"], z["primary_steps"] + 1, z["primary_steps"] + 1)
        integer(p["valid_samples"], 1, p["compared_samples"])
        number(p["event_f1_0_1ms"], 0, 1)
        number(p["conditional_first_abs_ms"], 0, total_ms)
        number(p["masked_voltage_RMSE_mV"], 0, 10000)
        number(p["masked_voltage_coverage"], 0, 1)
        require(close(p["event_f1_0_1ms"], 2 * p["matched_events"] / (p["primary_count"] + p["finer_count"])),
                "event F1 incompatible with integer matches")
        require(close(p["masked_voltage_coverage"], p["valid_samples"] / p["compared_samples"]), "mask sample coverage mismatch")
        ticks = p["conditional_first_abs_ms"] / cur["finer_dt_ms"]
        require(close(ticks, round(ticks)), "first-event error not on known fine time grid")
        outcomes = {"count": p["primary_count"] == p["finer_count"],
                    "first_event": p["conditional_first_abs_ms"] <= g["first_max_ms"],
                    "event_F1": p["event_f1_0_1ms"] == g["event_F1_required"],
                    "voltage": p["masked_voltage_RMSE_mV"] <= g["voltage_RMSE_limit_mV"]}
        require(all(p[k] is v for k, v in zip(["count_pass", "first_pass", "event_pass", "voltage_pass"], outcomes.values())),
                "per-path gate mismatch")
        require(p["failures"] == [k for k, v in outcomes.items() if not v] and p["pass"] is all(outcomes.values()),
                "per-path outcome or failures mismatch")
    for k, tag in [("paired_pass", "pass"), ("count_pass", "count_pass"), ("first_pass", "first_pass"),
                   ("event_F1_pass", "event_pass"), ("voltage_pass", "voltage_pass")]:
        require(g[k] == sum(x[tag] for x in rows), "aggregate gate count mismatch")
    require((g["paired_pass"], g["count_pass"], g["first_pass"], g["event_F1_pass"], g["voltage_pass"]) == (5, 8, 8, 5, 8),
            "historical numerical abstention changed")
    require(close(g["mean_per_path_F1"], sum(x["event_f1_0_1ms"] for x in rows) / len(rows)), "mean F1 mismatch")
    require(close(g["pooled_event_F1"], 2 * sum(x["matched_events"] for x in rows) /
                  sum(x["primary_count"] + x["finer_count"] for x in rows)), "pooled event F1 mismatch")
    for k, tag in [("first_abs_range_ms", "conditional_first_abs_ms"), ("voltage_RMSE_range_mV", "masked_voltage_RMSE_mV")]:
        require(g[k] == [min(x[tag] for x in rows), max(x[tag] for x in rows)], "computed range mismatch")
    require(a["synthetic_selection"] == {"eligible_candidates": 0, "synthetic_candidate_selected": False,
                 "fixed_workload_pair_is_selected": False, "waveform_comp_count": 96,
                 "waveform_all_draw_voltage_guard": False, "prior_point_gate_unchanged": True},
            "artificial candidate selection or waveform gate changed")
    require(a["claims"] == {"full_resource_feasibility": True, "strict_numerical_qualification": False,
             "actual_fit": False, "source_or_observed_waveform_values_read": 0, "holdout_response_values_read": 0,
             "model_promotion": False, "no_source_identity_or_raw": True, "one_attempt_consumed": True, "no_fallback_or_rerun": True},
            "unsupported qualification/data-access/promotion/attempt claim")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("receipt", type=Path)
    q = p.parse_args()
    validate(json.loads(q.receipt.read_text(encoding="utf-8")))
    print("PASS: finer-streamed synthetic resource/numerical negative archive")
