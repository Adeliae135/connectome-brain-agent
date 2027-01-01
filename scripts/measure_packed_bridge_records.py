"""Synthetic retained object sizes, not process RSS, throughput, capacity or peak."""
import json
import platform
from sys import getsizeof

from scripts import procedural_block_overlay as local
from scripts import procedural_bridge_manifest as bridge
from scripts.packed_bridge_reader import PackedBridgeReader


def measure():
    layout = local.BlockLayout(130, 129, 1, 2, 19)
    manifest = bridge.BridgeManifest(layout,(bridge.BridgeRule(0,1,False,1,1),))
    initial = bridge.BridgedWeightState.initial(manifest)
    cases = []
    for total in (0,2,64,256):
        half = total // 2
        updates = tuple((layout.pack(0,0,i,0),0x80000000) for i in range(half)) + tuple(
            (manifest.pack(0,0,i,0),1) for i in range(half))
        state = initial.apply(1,updates)
        raw = state.checkpoint()
        ordinary = bridge.BridgedWeightState.restore(raw,manifest,1)
        reader = PackedBridgeReader(raw,manifest,1)
        keys = tuple(k for k, _ in updates)
        known = tuple(v for _,v in updates)
        assert ordinary.gather_bits(keys) == reader.gather_bits(keys) == known
        containers = (ordinary.local.overrides,ordinary.bridge_overrides,
                      *ordinary.local.overrides,*ordinary.bridge_overrides)
        # Count each object identity once (the empty tuples may be shared).
        old = sum(getsizeof(a) for a in {id(a):a for a in containers}.values())
        new = sum(map(getsizeof,(reader,reader.raw,reader._admitted_seal,reader.step)))
        cases.append(dict(overrides=total,frame_bytes=len(raw),ordinary_distinct_tuple_shell_bytes=old,
                          reader_charged_bytes=new,lower_bound_minus_charged=old-new,
                          retrieved_changed_words_checked=len(known)))
    return dict(python=platform.python_version(),implementation=platform.python_implementation(),
                architecture=platform.machine(),cases=cases)


if __name__ == "__main__":
    print(json.dumps(measure(),indent=2))
