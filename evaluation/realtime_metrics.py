"""Device-independent real-time benchmark accounting."""
from __future__ import annotations

import math


def realtime_metrics(seconds,steps,neurons,dt_ms):
    if (not math.isfinite(seconds) or seconds<=0 or type(steps) is not int or steps<=0
            or type(neurons) is not int or neurons<=0 or not math.isfinite(dt_ms) or dt_ms<=0):
        raise ValueError("invalid timing or workload")
    simulated_seconds=steps*dt_ms/1000
    return {"wall_ms_per_step":1000*seconds/steps,"steps_per_second":steps/seconds,
            "neuron_steps_per_second":neurons*steps/seconds,
            "simulated_seconds":simulated_seconds,"realtime_fraction":simulated_seconds/seconds,
            "required_speedup_to_realtime":seconds/simulated_seconds,
            "target_steps_per_second":1000/dt_ms}


def edge_activity_metrics(potential_events,edges,steps,spikes,neurons):
    if any(type(x) is not int for x in (potential_events,edges,steps,spikes,neurons)) or edges<=0 or steps<=0 or neurons<=0:
        raise ValueError("invalid workload activity")
    if not 0<=potential_events<=edges*steps or not 0<=spikes<=neurons*steps:
        raise ValueError("activity exceeds possible visits")
    return {"potential_outgoing_edge_events":potential_events,"dense_edge_visits":edges*steps,
            "potential_outgoing_event_fraction":potential_events/(edges*steps),
            "spikes":spikes,"spike_fraction":spikes/(neurons*steps)}
