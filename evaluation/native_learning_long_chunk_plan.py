"""Bounded like-for-like learning chunk-length experiment."""
from core.delayed_pair_stdp import MAX_PLASTICITY_ELEMENTS

NEURONS=65536
STEPS=256
REPEATS=5
METHOD_CHUNKS={"compiled128":128,"active64":64,"active128":128}


def conditions():
    return {"neurons":NEURONS,"steps":STEPS,"edges":NEURONS*16,
            "activity_regime":"stress","learning":"competitive","method_chunks":dict(METHOD_CHUNKS)}


def planning_bytes(neurons,steps,chunk,edges,delay):
    if (neurons,steps,edges,delay)!=(NEURONS,STEPS,NEURONS*16,4) or chunk not in (64,128):
        raise ValueError("outside bounded long learning chunk plan")
    if steps%chunk or chunk>=steps:
        raise ValueError("at least one restored boundary required")
    elements=3*edges+neurons+delay*neurons
    return {"native_state_elements":elements,"native_state_limit":MAX_PLASTICITY_ELEMENTS,
            "state_allowed":elements<=MAX_PLASTICITY_ELEMENTS,
            "host_estimate_bytes":neurons*steps*12+neurons*chunk*17*4+edges*256+512*1024**2,
            "device_estimate_bytes":neurons*steps*8+neurons*chunk*17*4+edges*192+512*1024**2}


def expected_counts():
    return {k:{"steps":(REPEATS+1)*STEPS,"chunks":(REPEATS+1)*(STEPS//c)}
            for k,c in METHOD_CHUNKS.items() if k.startswith("active")}
