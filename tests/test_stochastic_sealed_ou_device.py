"""Tiny fabricated CPU integrity/oracle checks and one explicit device gate.

The CPU path checks seals and an independent scalar oracle only; it never
pretends to run the accelerator component on CPU.
"""
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import math
import os
import random
import struct
from types import SimpleNamespace

import pytest
import torch

from core.dynamics import stochastic_normal_innovations as normals
from core.dynamics import stochastic_sealed_ou_device as d


N = 3
T = 6
IDS = (7, 2, 0)
# Invented u32 words only, no provider invocation. Unused lanes are also bound.
BLOCKS = (
    (0, 0, 1, 2), (0x7fffffff, 0x80000000, 3, 4),
    (0xffffffff, 0, 5, 6), (0x7fffffff, 0x40000000, 7, 8),
    (0x243f6a88, 0x85a308d3, 9, 10), (0, 0x80000000, 11, 12),
    (0x13198a2e, 0x03707344, 13, 14), (0x7fffffff, 0, 15, 16),
    (0xffffffff, 0x80000000, 17, 18), (0x12345678, 0x87654321, 19, 20),
    (0x7fffffff, 0xc0000000, 21, 22), (0x6a09e667, 0xbb67ae85, 23, 24),
    (0x01020304, 0x05060708, 25, 26), (0xffffffff, 7, 27, 28),
    (0x7fffffff, 0x80000000, 29, 30), (0, 0x40000000, 31, 32),
    (0x12345678, 0x87654321, 33, 34), (0x7fffffff, 0, 35, 36),
)
DRIVE = (-0.0, 0.0, 1.0, -0.0, 2.0, -3.0, 0.0, -0.0, 4.0,
         5.0, 0.0, -0.0, -6.0, 7.0, 8.0, -0.0, 0.0, 9.0)
F = struct.Struct("<f")


def f32(x):
    return F.unpack(F.pack(x))[0]


def pack(values):
    return b"".join(F.pack(v) for v in values)


def unpack(raw):
    return tuple(v for (v,) in F.iter_unpack(raw))


def identity(start=0, steps=T):
    return normals.WordTileIdentity((0x12345678, 0x9abcdef0), 71, 9,
                                    "a"*64, IDS, start, steps)


def make_tile(start=0, steps=T):
    i = identity(start, steps)
    p = b"".join(struct.pack("<4I", *v) for v in BLOCKS[start*N:(start+steps)*N])
    # These expected pins and labels are self-pinned only for fabricated tests.
    w = normals.word_tile_sha256(i, p)
    pv = normals.capture_host_math_identity(implementation_sha256="b"*64,
                                            libm_receipt_sha256="c"*64)
    tile = normals.transform_word_tile(i, p, expected_word_sha256=w, provenance=pv)
    return tile, i, w, tile.seal_sha256


def coefficients(dyadic=True):
    if dyadic:
        # Engineered dt/tau=ln(2), a=1/2, b=1/4 after binary32 rounding.
        return d.make_ou_coefficients(dt_ms=1.0, tau_ms=1/math.log(2),
                                      stationary_std_pA=.25/math.sqrt(.75))
    return d.make_ou_coefficients(dt_ms=.5, tau_ms=2.0, stationary_std_pA=1.0)


def args_for(spec, coeff, use_drive=True):
    t, i, w, z = spec
    args = dict(expected_identity=i, expected_word_sha256=w,
                expected_normal_sha256=z, coefficients=coeff,
                expected_coefficient_sha256=coeff.seal_sha256)
    if use_drive:
        p = pack(DRIVE[i.start_tick*N:(i.start_tick+i.steps)*N])
        args.update(drive_le=p, expected_drive_sha256=sha256(p).hexdigest())
    return t, args


def oracle(draws, coefficient_bytes, width, drive=None, initial=None, start=0):
    """Independent rounded scalar oracle; no production torch recurrence."""
    z = unpack(draws)
    a, b = unpack(coefficient_bytes)
    u = None if drive is None else unpack(drive)
    eta = [0.0]*width if initial is None else list(initial)
    left, applied = [], []
    for step in range(len(z)//width):
        left.extend(eta)
        if u is not None:
            for lane, e in enumerate(eta):
                v = u[step*width+lane]
                applied.append(v if (start+step == 0 or e == 0.0) else f32(v+e))
        eta = [f32(f32(a*e)+f32(b*z[step*width+lane])) for lane, e in enumerate(eta)]
    return pack(left), pack(applied) if u is not None else None, pack(eta)


def bomb(*args, **kwargs):
    raise AssertionError("unexpected accelerator resolution, regeneration or RNG")


def test_known_scalar_dyadic_oracle_and_zero_drive_sign():
    # Independently fixed sample values: final [1/2, +0] after two ticks.
    left, applied, end = oracle(pack((4.,-4.,0.,2.)), pack((.5,.25)), 2,
                                drive=pack((-0.,0.,2.,-2.)))
    assert left == pack((0.,0.,1.,-1.))
    assert applied == pack((-0.,0.,3.,-3.))
    assert end == pack((.5,0.))
    _, applied, _ = oracle(pack((0.,0.)), pack((.5,.25)), 2,
                           drive=pack((-0.,0.)), initial=(0.,-0.), start=3)
    assert applied == pack((-0.,0.))


def test_host_coefficient_exact_bits_and_immutable_record():
    a = coefficients()
    assert a.coefficient_bytes_le == pack((.5,.25))
    assert d._verify_coefficients(a, a.seal_sha256) == pack((.5,.25))
    b = coefficients(False)
    want = pack((math.exp(-.25), math.sqrt(-math.expm1(-.5))))
    assert b.coefficient_bytes_le == want
    with pytest.raises(FrozenInstanceError):
        a.seal_sha256 = "f"*64
    with pytest.raises(d.DevicePilotError, match="coefficient_seal_mismatch"):
        d._verify_coefficients(replace(a, coefficient_bytes_le=pack((.25,.25))), a.seal_sha256)


@pytest.mark.parametrize("kwargs",[
    dict(dt_ms=1.,tau_ms=2.,stationary_std_pA=0.),
    dict(dt_ms=True,tau_ms=2.,stationary_std_pA=1.),
    dict(dt_ms=1.,tau_ms=float("inf"),stationary_std_pA=1.),
    dict(dt_ms=1e-300,tau_ms=1e300,stationary_std_pA=1.),
    dict(dt_ms=1e-12,tau_ms=1.,stationary_std_pA=1.),
    dict(dt_ms=1.,tau_ms=1.,stationary_std_pA=1e100),
])
def test_unrepresentable_or_nonpositive_coefficients(kwargs):
    with pytest.raises(d.DevicePilotError):
        d.make_ou_coefficients(**kwargs)


def test_host_prepare_exact_seals_and_no_generation_or_device(monkeypatch):
    spec = make_tile()
    c = coefficients()
    t, args = args_for(spec,c)
    monkeypatch.setattr(d,"_select_device",bomb)
    monkeypatch.setattr(d,"_transfer",bomb)
    monkeypatch.setattr(normals,"transform_word_tile",bomb)
    monkeypatch.setattr(normals,"_normal_from_pair",bomb)
    monkeypatch.setattr(torch,"randn",bomb)
    state = random.getstate()
    p = d.prepare_sealed_ou_tile(t,**args)
    assert p.draws_le is t.draws_le and len(p.draws_le)==T*N*4
    assert p.normal_sha256==t.seal_sha256 and p.word_sha256==t.source_word_sha256
    assert p.coefficient_bytes_le == pack((.5,.25))
    assert p.drive_le==pack(DRIVE) and p.drive_sha256==sha256(p.drive_le).hexdigest()
    assert random.getstate()==state


def test_owned_cpu_decode_only_preserves_all_supplied_bits():
    raw=pack((-0.,0.,-1.25,2.5,1e-10,6.75))
    cpu=d._cpu_from_le(raw,(2,1,3))
    assert cpu.device.type=="cpu" and cpu.dtype==torch.float32 and cpu.is_contiguous()
    assert d._f32_cpu_le(cpu)==raw
    cpu.reshape(-1)[0]=3.
    assert raw==pack((-0.,0.,-1.25,2.5,1e-10,6.75))
    with pytest.raises(d.DevicePilotError,match="host_decode|transfer_payload"):
        d._cpu_from_le(raw[:-1],(2,1,3))


def test_independent_scalar_full_and_split_same_sealed_host_input():
    c=coefficients()
    full,i,w,s=make_tile()
    a,_,_,_=make_tile(0,2)
    b,_,_,_=make_tile(2,T-2)
    assert a.draws_le+b.draws_le==full.draws_le
    l,u,e=oracle(full.draws_le,c.coefficient_bytes_le,N,drive=pack(DRIVE))
    l1,u1,e1=oracle(a.draws_le,c.coefficient_bytes_le,N,drive=pack(DRIVE[:2*N]))
    l2,u2,e2=oracle(b.draws_le,c.coefficient_bytes_le,N,
                    drive=pack(DRIVE[2*N:]),initial=unpack(e1),start=2)
    assert l==l1+l2 and u==u1+u2 and e==e2
    assert l[:4*N]==pack((0.,0.,0.)) and u[:4*N]==pack(DRIVE[:N])


def test_bad_seals_identity_shape_disabled_and_drive_refuse_before_device(monkeypatch):
    t,args=args_for(make_tile(),coefficients())
    monkeypatch.setattr(d,"_select_device",bomb)
    monkeypatch.setattr(d,"_transfer",bomb)
    bads=(
        {"expected_word_sha256":"d"*64},
        {"expected_normal_sha256":"d"*64},
        {"expected_identity":replace(args["expected_identity"],logical_ordinals=(2,7,0))},
        {"expected_identity":replace(args["expected_identity"],steps=d.MAX_TICKS+1)},
        {"expected_identity":replace(args["expected_identity"],enabled=False)},
        {"expected_coefficient_sha256":"f"*64},
        {"drive_le":args["drive_le"][:-1]},
        {"drive_le":pack((float("nan"),)+DRIVE[1:])},
        {"expected_drive_sha256":"f"*64},
        {"drive_le":None},
    )
    for change in bads:
        with pytest.raises(d.DevicePilotError):
            d.run_sealed_ou_device_tile(t,device_name="mps",**{**args,**change})


@pytest.mark.parametrize("name",["cpu","cuda","cuda:00","cuda:-1","mps:0","cuda:1000",True,None])
def test_no_implicit_device_or_cpu_fallback(name,monkeypatch):
    t,args=args_for(make_tile(),coefficients())
    monkeypatch.setattr(d,"_select_device",bomb)
    monkeypatch.setattr(d,"_transfer",bomb)
    with pytest.raises(d.DevicePilotError,match="explicit_accelerator_required"):
        d.run_sealed_ou_device_tile(t,device_name=name,**args)


def test_unavailable_explicit_backend_refuses_never_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(d.DevicePilotError,match="cuda_unavailable"):
        d._select_device("cuda:0")
    monkeypatch.setattr(d.platform,"system",lambda:"Darwin")
    monkeypatch.setattr(d.platform,"machine",lambda:"arm64")
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK","1")
    monkeypatch.setenv("PYTORCH_MPS_FAST_MATH","0")
    with pytest.raises(d.DevicePilotError,match="mps_strict_environment"):
        d._select_device("mps")
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK","0")
    monkeypatch.setattr(torch.backends,"mps",SimpleNamespace(is_built=lambda:True,
                                                             is_available=lambda:False),raising=False)
    with pytest.raises(d.DevicePilotError,match="mps_unavailable"):
        d._select_device("mps")


def test_continuation_metadata_requires_external_exact_boundary_before_device(monkeypatch):
    coeff=coefficients()
    t,args=args_for(make_tile(2,4),coeff)
    monkeypatch.setattr(d,"_select_device",bomb)
    monkeypatch.setattr(d,"_transfer",bomb)
    with pytest.raises(d.DevicePilotError):
        d.run_sealed_ou_device_tile(t,device_name="mps",**args)
    p=d.prepare_sealed_ou_tile(t,**args)
    # Fabricated impossible device state only, never passed to recurrence.
    wrong=d.DeviceOUState("mps",p.stream_sha256,coeff.seal_sha256,3,
                           torch.zeros((1,N),dtype=torch.float32,device="cpu"),"d"*64)
    with pytest.raises(d.DevicePilotError,match="continuation_state_identity"):
        d.run_sealed_ou_device_tile(t,device_name="mps",initial_state=wrong,
                                     expected_initial_state_sha256="d"*64,**args)


def bits(t):
    # Independent tiny hardware-result D2H integrity inspection.
    return pack(t.detach().cpu().contiguous().reshape(-1).tolist())


def assert_accelerator_trace(trace, target, steps):
    for x,shape in ((trace.eta_left_pA,(steps,1,N)),
                    (trace.applied_drive_pA,(steps,1,N)),
                    (trace.final_state.eta_pA,(1,N))):
        assert x.dtype==torch.float32 and tuple(x.shape)==shape and x.is_contiguous()
        if target=="mps":
            assert x.device.type=="mps" and x.device.index in (None,0)
        else:
            assert x.device.type=="cuda" and x.device.index==0


def test_explicit_tiny_hardware_supplied_noise_parity(monkeypatch):
    target=os.environ.get("CONNECTOME_SEALED_OU_DEVICE")
    if target is None:
        pytest.skip("explicit tiny MPS or CUDA opt-in required")
    assert target in ("mps","cuda:0"), "unsupported explicit hardware opt-in"
    # Generate independently sealed, fixed fabricated host bytes BEFORE traps.
    full, first, rest = make_tile(), make_tile(0,2), make_tile(2,4)
    c, other=coefficients(), coefficients(False)
    t, full_args=args_for(full,c)
    t1, first_args=args_for(first,c)
    t2, rest_args=args_for(rest,c)
    _, other_args=args_for(full,other)
    for name in ("rand","randn","rand_like","randn_like","Generator"):
        monkeypatch.setattr(torch,name,bomb)
    for name in ("transform_word_tile","_normal_from_pair","open_uniform_u32"):
        monkeypatch.setattr(normals,name,bomb)
    before=random.getstate()
    r=d.run_sealed_ou_device_tile(t,device_name=target,**full_args)
    r1=d.run_sealed_ou_device_tile(t1,device_name=target,**first_args)
    eta1=bits(r1.final_state.eta_pA)
    r2=d.run_sealed_ou_device_tile(t2,device_name=target,initial_state=r1.final_state,
                                   expected_initial_state_sha256=r1.final_state.state_sha256,
                                   **rest_args)
    for v,steps in ((r,T),(r1,2),(r2,4)):
        assert_accelerator_trace(v,target,steps)
    l,u,e=oracle(t.draws_le,c.coefficient_bytes_le,N,drive=full_args["drive_le"])
    assert (bits(r.eta_left_pA),bits(r.applied_drive_pA),bits(r.final_state.eta_pA))==(l,u,e)
    assert bits(r1.eta_left_pA)+bits(r2.eta_left_pA)==l
    assert bits(r1.applied_drive_pA)+bits(r2.applied_drive_pA)==u
    assert bits(r2.final_state.eta_pA)==e and bits(r1.final_state.eta_pA)==eta1
    assert r.final_state.state_sha256==r2.final_state.state_sha256 and r.final_state.next_tick==T
    assert r.input_normal_sha256==t.seal_sha256 and r.input_draw_sha256==sha256(t.draws_le).hexdigest()
    assert bits(r.applied_drive_pA)[:4*N]==pack(DRIVE[:N])  # genesis signed zero
    q=d.run_sealed_ou_device_tile(t,device_name=target,**other_args)
    assert_accelerator_trace(q,target,T)
    l,u,e=oracle(t.draws_le,other.coefficient_bytes_le,N,drive=other_args["drive_le"])
    assert (bits(q.eta_left_pA),bits(q.applied_drive_pA),bits(q.final_state.eta_pA))==(l,u,e)
    # Explicit later zero-lane signed-zero test on the real device only.
    dev=d._select_device(target)
    z=d._transfer(pack((0.,-0.,1.)),(1,3),dev)
    inp=d._transfer(pack((-0.,0.,2.)),(1,3),dev)
    out=d._apply_drive(inp,z,genesis=False)
    d._sync(dev)
    assert bits(out)==pack((-0.,0.,3.))
    bad=replace(r1.final_state,eta_pA=r1.final_state.eta_pA+1.)
    with pytest.raises(d.DevicePilotError,match="continuation_state_bytes"):
        d.run_sealed_ou_device_tile(t2,device_name=target,initial_state=bad,
                                     expected_initial_state_sha256=r1.final_state.state_sha256,
                                     **rest_args)
    assert bits(r1.final_state.eta_pA)==eta1 and random.getstate()==before
