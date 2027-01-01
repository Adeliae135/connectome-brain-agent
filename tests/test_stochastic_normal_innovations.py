"""Manufactured word pairs, exact seals and bounded host-transform checks.

No provider import, global random draws, OU/runtime integration or GPU use.
"""
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import random
import struct

import pytest

from core.dynamics import stochastic_normal_innovations as n


def identity(ids=(0,), start=0, steps=1, enabled=True):
    return n.WordTileIdentity((0x12345678,0x9abcdef0), 17, 0,
                              "a"*64, ids, start, steps, enabled)


def provenance():
    # Fabricated digest labels only! Actual callers need reviewed receipts.
    return n.capture_host_math_identity(implementation_sha256="b"*64,
                                        libm_receipt_sha256="c"*64)


def words(blocks):
    return b"".join(struct.pack("<4I",*x) for x in blocks)


def transform(i,p,pv=None):
    # Self-pin ONLY the fixed manufactured input in this unit-test helper.
    expected=n.word_tile_sha256(i,p)
    return n.transform_word_tile(i,p,expected_word_sha256=expected,
                                 provenance=provenance() if pv is None else pv)


def floats(tile):
    return tuple(v for (v,) in struct.iter_unpack("<f",tile.draws_le))


def test_uniform_endpoints_and_exact_midpoints():
    assert n.open_uniform_u32(0)==2.0**-33
    assert n.open_uniform_u32(n.MAX_U32)==1.0-2.0**-33
    assert n.open_uniform_u32(0x7fffffff)==0.5-2.0**-33
    assert n.open_uniform_u32(0x80000000)==0.5+2.0**-33
    assert 0.0<n.open_uniform_u32(0)<n.open_uniform_u32(n.MAX_U32)<1.0


@pytest.mark.parametrize("bad",[True,False,-1,2**32,0.0,"0",None])
def test_uniform_rejects_invalid_words(bad):
    with pytest.raises(n.InnovationError,match="uniform_word"):
        n.open_uniform_u32(bad)


# Independent analytic limiting values, not computed using the transform.
# With midpoint e=2^-33:
#  u0=1/2-e => sqrt(-2log(u0)) differs from sqrt(2log2) by <3e-10;
#  u0=e => sqrt(66log2);
#  u0=1-e => radius differs from 2^-16 by <1e-15.
# At u1=e or 1/2+e the absolute cosine differs from 1 by <1e-18.
# Decimal constants below have excess precision relative to fixed FP32
# allowances, which cover midpoint displacement and one FP32 ULP near
# the reference. They do not claim a correctly rounded host libm.
@pytest.mark.parametrize("w0,w1,target,tol",[
    (0x7fffffff,0,1.1774100225154747,2.0**-23),
    (0x7fffffff,0x80000000,-1.1774100225154747,2.0**-23),
    (0,0,6.763705635,2.0**-21),
    (0,0x80000000,-6.763705635,2.0**-21),
    (0xffffffff,0,2.0**-16,2.0**-38),
    (0xffffffff,0x80000000,-2.0**-16,2.0**-38),
])
def test_independent_analytic_normal_oracles(w0,w1,target,tol):
    t=transform(identity(),words(((w0,w1,0,0),)))
    z,=floats(t)
    assert abs(z-target)<=tol


def test_quarter_turn_signs_and_small_magnitude():
    # theta=pi/2+2*pi*2^-33 and 3pi/2+2*pi*2^-33 respectively;
    # with radius near sqrt(2ln2), magnitudes lie between 7e-10 and 1e-9.
    t=transform(identity(ids=(0,1)),words(((0x7fffffff,0x40000000,0,0),
                                          (0x7fffffff,0xc0000000,0,0))))
    negative,positive=floats(t)
    assert -1e-9<negative<-7e-10
    assert 7e-10<positive<1e-9


def test_unused_word_lanes_do_not_change_draw_but_bind_input():
    i=identity()
    a=transform(i,words(((0x243f6a88,0x85a308d3,0,0),)))
    b=transform(i,words(((0x243f6a88,0x85a308d3,n.MAX_U32,91),)))
    assert a.draws_le==b.draws_le
    assert a.draws_sha256==b.draws_sha256
    assert a.source_word_sha256!=b.source_word_sha256
    assert a.seal_sha256!=b.seal_sha256


# Fixed fabricated LE word blocks indexed in (tick, ordinal) order.
BLOCKS=((0,0,1,2),(0xffffffff,3,4,5),
        (0x7fffffff,0x40000000,6,7),(0x7fffffff,0xc0000000,8,9),
        (0x243f6a88,0x85a308d3,10,11),(0x13198a2e,0x03707344,12,13))
START=(1<<32)-1


def test_time_partition_and_logical_reorder_exact_draw_bytes():
    i=identity(ids=(7,1),start=START,steps=3)
    full=transform(i,words(BLOCKS))
    first=transform(replace(i,steps=1),words(BLOCKS[:2]))
    rest=transform(replace(i,start_tick=START+1,steps=2),words(BLOCKS[2:]))
    assert first.draws_le+rest.draws_le==full.draws_le
    rev=transform(replace(i,logical_ordinals=(1,7)),
                  words(tuple(BLOCKS[j] for j in (1,0,3,2,5,4))))
    expected=b"".join(full.draws_le[4*j:4*j+4] for j in (1,0,3,2,5,4))
    assert rev.draws_le==expected
    subset=transform(replace(i,logical_ordinals=(1,)),words(BLOCKS[1::2]))
    assert subset.draws_le==b"".join(full.draws_le[4*j:4*j+4] for j in (1,3,5))
    assert full.seal_sha256!=rev.seal_sha256  # identity has different column order


def test_exact_sealed_identity_payload_and_consumer_no_regeneration(monkeypatch):
    i=identity(ids=(0,3))
    p=words(BLOCKS[:2])
    t=transform(i,p)
    assert type(t.draws_le) is bytes and len(t.draws_le)==8
    assert t.draws_sha256==sha256(t.draws_le).hexdigest()
    assert len(t.seal_sha256)==64 and t.identity==i
    assert t.source_word_sha256==n.word_tile_sha256(i,p)
    assert t.provenance.implementation_sha256=="b"*64
    assert t.provenance.libm_receipt_sha256=="c"*64
    def bomb(*args,**kwargs):
        raise AssertionError("consumer regenerated or probed the generator host")
    monkeypatch.setattr(n,"_normal_from_pair",bomb)
    monkeypatch.setattr(n,"_host_context",bomb)
    monkeypatch.setattr(n,"bytearray",bomb,raising=False)
    assert n.verify_normal_tile(t,expected_identity=i,
                                expected_word_sha256=t.source_word_sha256,
                                expected_normal_sha256=t.seal_sha256) is t.draws_le


def test_verify_rejects_mutated_output_and_provenance():
    i=identity()
    t=transform(i,words(BLOCKS[:1]))
    def verify(x,expected=i,source=t.source_word_sha256,seal=t.seal_sha256):
        return n.verify_normal_tile(x,expected_identity=expected,
                                    expected_word_sha256=source,expected_normal_sha256=seal)
    for changed in (
        replace(t,draws_le=struct.pack("<f",1.0)),
        replace(t,draws_sha256="d"*64),
        replace(t,seal_sha256="d"*64),
        replace(t,source_word_sha256="d"*64),
        replace(t,identity=replace(i,trial_id=i.trial_id+1)),
        replace(t,provenance=replace(t.provenance,libm_receipt_sha256="d"*64)),
        replace(t,provenance=replace(t.provenance,implementation_sha256="d"*64)),
    ):
        with pytest.raises(n.InnovationError):
            verify(changed)
    with pytest.raises(n.InnovationError,match="nonfinite_normal_payload"):
        verify(replace(t,draws_le=struct.pack("<f",float("nan"))))
    with pytest.raises(n.InnovationError,match="nonfinite_normal_payload"):
        verify(replace(t,draws_le=struct.pack("<f",8.0)))
    for expected,source,seal in (
        (replace(i,roster_sha256="d"*64),t.source_word_sha256,t.seal_sha256),
        (i,"d"*64,t.seal_sha256),(i,t.source_word_sha256,"d"*64),
    ):
        with pytest.raises(n.InnovationError):
            verify(t,expected,source,seal)


def test_independent_word_tile_seal_known_answer():
    # Independent canonical JSON/length-prefix/LE payload SHA-256 fixture.
    # No transform or Philox execution is needed to derive this literal.
    assert n.word_tile_sha256(identity(),words(((0,0,1,2),))) == (
        "c35a2a0ef2fded086566fe62d4107cf019b686e2bf75a707ecd7d17280f2c6fd"
    )


def test_identity_fields_bind_input_seal():
    i=identity(ids=(0,3),start=11)
    p=words(BLOCKS[:2])
    original=n.word_tile_sha256(i,p)
    changes=({"key":(0,0)},{"trial_id":18},{"draw_domain":1},
             {"roster_sha256":"d"*64},{"logical_ordinals":(3,0)},{"start_tick":12})
    for field in changes:
        assert n.word_tile_sha256(replace(i,**field),p)!=original
    assert n.word_tile_sha256(i,words(BLOCKS[1::-1]))!=original


def test_input_freeze_mismatch_refuses_before_host_or_math(monkeypatch):
    i=identity()
    p=words(BLOCKS[:1])
    expected=n.word_tile_sha256(i,p)
    pv=provenance()
    def bomb(*args,**kwargs):
        raise AssertionError("unsealed input reached generation")
    monkeypatch.setattr(n,"_normal_from_pair",bomb)
    monkeypatch.setattr(n,"_host_context",bomb)
    monkeypatch.setattr(n,"bytearray",bomb,raising=False)
    for bad_i,bad_p,expected_hash in (
        (replace(i,trial_id=18),p,expected),
        (i,words(BLOCKS[1:2]),expected),
        (i,p,"d"*64),
        (i,p,"wrong"),
        (i,bytearray(p),expected),
        (i,p[:-1],expected),
        (i,None,expected),
    ):
        with pytest.raises(n.InnovationError):
            n.transform_word_tile(bad_i,bad_p,expected_word_sha256=expected_hash,provenance=pv)


def test_host_provenance_must_match_at_generation(monkeypatch):
    i=identity()
    p=words(BLOCKS[:1])
    pv=provenance()
    expected=n.word_tile_sha256(i,p)
    wrong=replace(pv,observed_context=("different",)+pv.observed_context[1:])
    def bomb(*args,**kwargs):
        raise AssertionError("incompatible host reached generation")
    monkeypatch.setattr(n,"_normal_from_pair",bomb)
    monkeypatch.setattr(n,"bytearray",bomb,raising=False)
    with pytest.raises(n.InnovationError,match="host_math_context_mismatch"):
        n.transform_word_tile(i,p,expected_word_sha256=expected,provenance=wrong)
    with pytest.raises(n.InnovationError,match="host_math_identity_type"):
        n.transform_word_tile(i,p,expected_word_sha256=expected,provenance=None)
    with pytest.raises(n.InnovationError,match="implementation_sha256"):
        n.HostMathIdentity("bad",pv.libm_receipt_sha256,pv.observed_context)
    with pytest.raises(n.InnovationError,match="host_math_context_shape"):
        n.HostMathIdentity(pv.implementation_sha256,pv.libm_receipt_sha256,("too-short",))


@pytest.mark.parametrize("change",[
    {"key":[0,0]},{"key":(0,)},{"key":(True,0)},{"key":(0,2**32)},
    {"trial_id":True},{"trial_id":2**32},{"draw_domain":False},{"draw_domain":2**12},
    {"roster_sha256":"bad"},{"logical_ordinals":[0]},{"logical_ordinals":()},
    {"logical_ordinals":(1,1)},{"logical_ordinals":(True,)},
    {"logical_ordinals":(2**20,)},{"start_tick":True},{"start_tick":-1},
    {"steps":False},{"steps":0},{"steps":n.MAX_TILE_BLOCKS+1},
    {"logical_ordinals":(0,1),"steps":n.MAX_TILE_BLOCKS//2+1},
    {"start_tick":n.MAX_U64,"steps":1},{"enabled":1},
])
def test_strict_identity_types_and_bounds(change):
    with pytest.raises(n.InnovationError):
        replace(identity(),**change)


def test_identity_frozen_and_use_time_revalidated():
    i=identity()
    with pytest.raises(FrozenInstanceError):
        i.trial_id=0
    object.__setattr__(i,"draw_domain",n.MAX_DRAW_DOMAIN+1)
    with pytest.raises(n.InnovationError,match="draw_domain"):
        n.word_tile_sha256(i,words(BLOCKS[:1]))


def test_last_boundary_and_disabled_maximum():
    i=identity(start=n.MAX_U64-1)
    assert len(transform(i,words(BLOCKS[:1])).draws_le)==4
    disabled=identity(ids=(0,1),steps=n.MAX_TILE_BLOCKS//2,enabled=False)
    seal=n.word_tile_sha256(disabled,None)
    assert n.transform_word_tile(disabled,None,expected_word_sha256=seal,provenance=None) is None


def test_disabled_exact_seal_no_word_output_host_or_math(monkeypatch):
    i=identity(enabled=False)
    seal=n.word_tile_sha256(i,None)
    pv=provenance()
    def bomb(*args,**kwargs):
        raise AssertionError("disabled request entered math or output allocation")
    monkeypatch.setattr(n,"_normal_from_pair",bomb)
    monkeypatch.setattr(n,"_host_context",bomb)
    monkeypatch.setattr(n,"bytearray",bomb,raising=False)
    assert n.transform_word_tile(i,None,expected_word_sha256=seal,provenance=None) is None
    with pytest.raises(n.InnovationError,match="disabled_word_payload"):
        n.transform_word_tile(i,b"",expected_word_sha256=seal,provenance=None)
    with pytest.raises(n.InnovationError,match="word_tile_seal_mismatch"):
        n.transform_word_tile(i,None,expected_word_sha256="d"*64,provenance=None)
    with pytest.raises(n.InnovationError,match="disabled_math_provenance"):
        n.transform_word_tile(i,None,expected_word_sha256=seal,provenance=pv)


def test_no_global_rng_and_repeatable_same_host_bytes():
    state=random.getstate()
    i=identity(ids=(5,2),steps=3)
    p=words(BLOCKS)
    pv=provenance()
    a=transform(i,p,pv)
    b=transform(i,p,pv)
    assert a==b
    assert random.getstate()==state
