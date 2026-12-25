import pytest
from evaluation.native_metal_tiled_horizon import N,STEPS,CHUNKS,TILE,planning_tiled,expected_calls

def test_tiled_ledger_and_admission():
    p=planning_tiled(N,STEPS,CHUNKS,TILE)
    assert p["native_state_elements"]==3473408 and p["native_state_limit"]==10000000
    assert p["old_required_bytes"]==3724541952 and p["required_bytes"]==3288334336
    assert p["floor_bytes"]==3*1024**3 and p["extra_headroom_bytes"]==64*1024**2
    assert p["ledger"]=={"full_drive_reserve":603979776,"native_trace_reserve":855638016,
        "reference_trace_reserve":285212672,"edge_reserve":268435456,"fixed_reserve":1073741824}
    assert expected_calls(STEPS,192,6)=={"steps":4608,"chunks":24,"last_dispatches":601}
    assert expected_calls(STEPS,384,6)=={"steps":4608,"chunks":12,"last_dispatches":1201}
    assert planning_tiled(N,1024,(256,512),TILE)["required_bytes"]==3640655872
    assert planning_tiled(N,512,(128,256),64)["required_bytes"]==3288334336
    with pytest.raises(ValueError):planning_tiled(N,STEPS,CHUNKS,65)
