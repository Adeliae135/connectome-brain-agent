from evaluation.native_metal_horizon1024 import N,STEPS,CHUNKS,CASE,planning,expected_calls

def test_bounded_horizon1024_plan():
    assert (N,STEPS,CHUNKS,CASE)==(32768,1024,(256,512),"long-32k-1024")
    p=planning(N,STEPS,CHUNKS)
    assert p["native_state_elements"]==1736704 and p["native_state_limit"]==10000000
    assert p["required_bytes"]==3288334336 and p["state_allowed"]
    assert expected_calls(STEPS,256,6)=={"steps":6144,"chunks":24,"last_dispatches":801}
    assert expected_calls(STEPS,512,6)=={"steps":6144,"chunks":12,"last_dispatches":1601}
    # The larger 65K condition is not silently admitted to this free run.
    assert planning(65536,STEPS,CHUNKS)["required_bytes"]>4*1024**3
