"""Bounded like-for-like learning chunk-length experiment."""
from core.delayed_pair_stdp import MAX_PLASTICITY_ELEMENTS

NEURONS=65536
LARGE_NEURONS=131072
STEPS=256
REPEATS=5
METHOD_CHUNKS={"compiled128":128,"active64":64,"active128":128}
EXTENDED_STEPS=512
EXTENDED_METHOD_CHUNKS={"compiled256":256,"active128":128,"active256":256}
LONGER_STEPS=1024
LONGER_METHOD_CHUNKS={"compiled512":512,"active256":256,"active512":512}


def methods_for_steps(steps):
    if steps==STEPS:return dict(METHOD_CHUNKS)
    if steps==EXTENDED_STEPS:return dict(EXTENDED_METHOD_CHUNKS)
    if steps==LONGER_STEPS:return dict(LONGER_METHOD_CHUNKS)
    raise ValueError("outside bounded long learning chunk horizon")


def conditions(steps=STEPS,neurons=NEURONS):
    if neurons!=NEURONS and not (neurons==LARGE_NEURONS and steps in (EXTENDED_STEPS,LONGER_STEPS)):
        raise ValueError("outside bounded learning size/horizon")
    return {"neurons":neurons,"steps":steps,"edges":neurons*16,
            "activity_regime":"stress","learning":"competitive","method_chunks":methods_for_steps(steps)}


def planning_bytes(neurons,steps,chunk,edges,delay):
    if ((neurons!=NEURONS and not (neurons==LARGE_NEURONS and steps in (EXTENDED_STEPS,LONGER_STEPS)))
            or (edges,delay)!=(neurons*16,4) or steps not in (STEPS,EXTENDED_STEPS,LONGER_STEPS)
            or chunk not in methods_for_steps(steps).values()):
        raise ValueError("outside bounded long learning chunk plan")
    if steps%chunk or chunk>=steps:
        raise ValueError("at least one restored boundary required")
    elements=3*edges+neurons+delay*neurons
    return {"native_state_elements":elements,"native_state_limit":MAX_PLASTICITY_ELEMENTS,
            "state_allowed":elements<=MAX_PLASTICITY_ELEMENTS,
            "host_estimate_bytes":neurons*steps*12+neurons*chunk*17*4+edges*256+512*1024**2,
            "device_estimate_bytes":neurons*steps*8+neurons*chunk*17*4+edges*192+512*1024**2}


def expected_counts(steps=STEPS):
    return {k:{"steps":(REPEATS+1)*steps,"chunks":(REPEATS+1)*(steps//c)}
            for k,c in methods_for_steps(steps).items() if k.startswith("active")}
