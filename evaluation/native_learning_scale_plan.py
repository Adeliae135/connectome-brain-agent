"""Dependency-light checked native-learning scale plan."""
from core.delayed_pair_stdp import MAX_PLASTICITY_ELEMENTS

SIZES=(65536,131072)
STEPS=128
CHUNKS=(16,64)
REPEATS=5


def conditions(neurons=None,chunk=None):
    """Select a bounded, nonempty shard while retaining the original default matrix."""
    if neurons is not None and neurons not in SIZES:
        raise ValueError("outside bounded matched native learning plan")
    if chunk is not None and chunk not in CHUNKS:
        raise ValueError("outside bounded matched native learning plan")
    return [{"neurons":n,"steps":STEPS,"chunk":c,"activity_regime":"stress","learning":"competitive"}
            for n in SIZES for c in CHUNKS
            if (neurons is None or n==neurons) and (chunk is None or c==chunk)]


def planning_bytes(n,steps,chunk,edges,delay):
    if n not in SIZES or steps!=STEPS or chunk not in CHUNKS or edges!=n*16 or delay!=4:
        raise ValueError("outside bounded matched native learning plan")
    elements=3*edges+n+delay*n
    # Estimate explicit drives, trace/checkpoint staging and compiler/native
    # graph/layout copies conservatively; measured free memory gates allocation.
    host=n*steps*12+n*chunk*17*4+edges*256+512*1024**2
    device=n*steps*8+n*chunk*17*4+edges*192+512*1024**2
    return {"native_state_elements":elements,"native_state_limit":MAX_PLASTICITY_ELEMENTS,
            "state_allowed":elements<=MAX_PLASTICITY_ELEMENTS,
            "host_estimate_bytes":host,"device_estimate_bytes":device}
