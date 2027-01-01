"""Pure source-level known-answer and address/partition contract checks."""
from dataclasses import FrozenInstanceError
import random
import struct

import pytest

from core.dynamics import stochastic_innovation_words as w


# Values from Random123 tests/kat_vectors at exact upstream commit
# 9545ff6413f258be2f04c1d319d99aaef7521150, blob
# cafa286d803793aa8c13e91ba17fc31c9ecbbe69 (philox4x32, 10 rounds).
KATS = (
    ((0,0,0,0), (0,0), (0x6627e8d5,0xe169c58d,0xbc57ac4c,0x9b00dbd8)),
    ((0xffffffff,)*4, (0xffffffff,)*2, (0x408f276d,0x41c83b0e,0xa20bc7c6,0x6d5451fd)),
    ((0x243f6a88,0x85a308d3,0x13198a2e,0x03707344), (0xa4093822,0x299f31d0),
     (0xd16cfe09,0x94fdcceb,0x5001e420,0x24126ea1)),
)


@pytest.mark.parametrize("ctr,key,expected",KATS)
def test_random123_pinned_known_answers(ctr,key,expected):
    assert w.philox4x32_10(ctr,key)==expected
    assert all(type(x) is int and 0<=x<=w.MAX_U32 for x in expected)


def test_packed_address_and_key_known_answers():
    assert w.key_from_u64(0)==(0,0)
    assert w.key_from_u64(w.MAX_U64)==(w.MAX_U32,w.MAX_U32)
    key=w.key_from_u64(0x299f31d0a4093822)
    assert key==(0xa4093822,0x299f31d0)
    ctr=w.counter_words(logical_ordinal=0xf6a88,trial_id=0x85a308d3,
                        absolute_tick=0x0370734413198a2e,draw_domain=0x243)
    assert ctr==KATS[2][0]
    spec=w.InnovationWordSpec(key,0x85a308d3,0x243)
    assert w.words_at(spec,0xf6a88,0x0370734413198a2e)==KATS[2][2]
    assert w.counter_words(logical_ordinal=w.MAX_ORDINAL,trial_id=w.MAX_U32,
                           absolute_tick=w.MAX_U64,draw_domain=w.MAX_DRAW_DOMAIN)==KATS[1][0]
    top=w.InnovationWordSpec(KATS[1][1],w.MAX_U32,w.MAX_DRAW_DOMAIN)
    assert w.words_at(top,w.MAX_ORDINAL,w.MAX_U64)==KATS[1][2]


def test_carry_and_domain_address_nonoverlap():
    addresses=set()
    for trial in (0,1,w.MAX_U32):
        for domain in (0,1,w.MAX_DRAW_DOMAIN):
            for ordinal in (0,1,w.MAX_ORDINAL):
                for tick in ((1<<32)-1,1<<32,(1<<32)+1):
                    c=w.counter_words(logical_ordinal=ordinal,trial_id=trial,
                                      absolute_tick=tick,draw_domain=domain)
                    assert (c[0]&w.MAX_ORDINAL,c[0]>>20,c[1])==(ordinal,domain,trial)
                    assert (c[2],c[3])==(tick&w.MAX_U32,tick>>32)
                    assert c not in addresses
                    addresses.add(c)
    assert len(addresses)==81
    # This tests nonoverlapping COUNTERS, not statistical independence or a
    # false claim that every individual random 32-bit word must differ.


def unpack_by_address(raw,ids,start,steps):
    assert type(raw) is bytes and len(raw)==16*len(ids)*steps
    return {(t,i):struct.unpack_from("<4I",raw,16*(local*len(ids)+col))
            for local,t in enumerate(range(start,start+steps)) for col,i in enumerate(ids)}


def test_little_endian_exact_known_payload():
    spec=w.InnovationWordSpec((0,0),0,0)
    actual=w.tile_words_le(spec,(0,),0,1)
    assert type(actual) is bytes
    assert actual==bytes.fromhex("d5e827668dc569e14cac57bcd8db009b")
    assert actual==struct.pack("<4I",*KATS[0][2])


def test_time_partitions_and_random_access_cross_u32_tick():
    spec=w.InnovationWordSpec((0x1f049a3c,0xb04271ee),97,12)
    ids=(7,1,w.MAX_ORDINAL,0,17)
    start=(1<<32)-2
    all_words=w.tile_words_le(spec,ids,start,7)
    pieces=(w.tile_words_le(spec,ids,start,2),
            w.tile_words_le(spec,ids,start+2,1),
            w.tile_words_le(spec,ids,start+3,4))
    assert b"".join(pieces)==all_words
    observed=unpack_by_address(all_words,ids,start,7)
    assert observed=={(t,i):w.words_at(spec,i,t) for t in range(start,start+7) for i in ids}


def test_logical_reorder_and_ordinal_partition():
    spec=w.InnovationWordSpec((11,19),123,2)
    canonical=(0,4,11,w.MAX_ORDINAL)
    shuffled=(11,w.MAX_ORDINAL,0,4)
    start=23
    expected=unpack_by_address(w.tile_words_le(spec,canonical,start,3),canonical,start,3)
    reordered=unpack_by_address(w.tile_words_le(spec,shuffled,start,3),shuffled,start,3)
    assert reordered==expected
    a,b=(11,0),(w.MAX_ORDINAL,4)
    parts={**unpack_by_address(w.tile_words_le(spec,a,start,3),a,start,3),
           **unpack_by_address(w.tile_words_le(spec,b,start,3),b,start,3)}
    assert parts==expected


def test_trial_domain_scheduling_replay_and_global_rng_unchanged():
    before=random.getstate()
    first=w.InnovationWordSpec((91,71),3,9)
    other=w.InnovationWordSpec((91,71),2,9)
    domain=w.InnovationWordSpec((91,71),3,10)
    ids=(1,5)
    expected=w.tile_words_le(first,ids,19,2)
    middle=w.tile_words_le(other,ids,19,2)
    extra=w.tile_words_le(domain,ids,19,2)
    assert w.tile_words_le(domain,ids,19,2)==extra
    assert w.tile_words_le(other,ids,19,2)==middle
    assert w.tile_words_le(first,ids,19,2)==expected
    assert random.getstate()==before


@pytest.mark.parametrize("bad",[True,False,0.0,"0",None])
def test_exact_types_for_raw_addresses(bad):
    with pytest.raises(TypeError):
        w.key_from_u64(bad)
    for field in ("logical_ordinal","trial_id","absolute_tick","draw_domain"):
        args=dict(logical_ordinal=0,trial_id=0,absolute_tick=0,draw_domain=0)
        args[field]=bad
        with pytest.raises(TypeError):
            w.counter_words(**args)


@pytest.mark.parametrize("field,limit",[
    ("logical_ordinal",w.MAX_ORDINAL),("trial_id",w.MAX_U32),
    ("absolute_tick",w.MAX_U64),("draw_domain",w.MAX_DRAW_DOMAIN)])
def test_address_bounds(field,limit):
    for bad in (-1,limit+1):
        args=dict(logical_ordinal=0,trial_id=0,absolute_tick=0,draw_domain=0)
        args[field]=bad
        with pytest.raises(ValueError):
            w.counter_words(**args)


@pytest.mark.parametrize("bad",[-1,w.MAX_U64+1])
def test_key_seed_bounds(bad):
    with pytest.raises(ValueError):
        w.key_from_u64(bad)


@pytest.mark.parametrize("ctr,key,error",[
    ([0,0,0,0],(0,0),TypeError),((0,0,0,0),[0,0],TypeError),
    ((0,0,0),(0,0),ValueError),((0,0,0,0),(0,),ValueError),
    ((True,0,0,0),(0,0),TypeError),((0,0,0,0),(0,False),TypeError),
    ((-1,0,0,0),(0,0),ValueError),((0,0,0,0),(0,w.MAX_U32+1),ValueError)])
def test_invalid_raw_limbs(ctr,key,error):
    with pytest.raises(error):
        w.philox4x32_10(ctr,key)


@pytest.mark.parametrize("key,trial,domain,enabled,error",[
    ([0,0],0,0,True,TypeError),((0,),0,0,True,ValueError),
    ((0,True),0,0,True,TypeError),((0,-1),0,0,True,ValueError),
    ((0,0),True,0,True,TypeError),((0,0),w.MAX_U32+1,0,True,ValueError),
    ((0,0),0,False,True,TypeError),((0,0),0,w.MAX_DRAW_DOMAIN+1,True,ValueError),
    ((0,0),0,0,1,TypeError),((0,0),0,0,None,TypeError)])
def test_invalid_spec_fields(key,trial,domain,enabled,error):
    with pytest.raises(error):
        w.InnovationWordSpec(key,trial,domain,enabled)


def test_frozen_spec_and_use_time_revalidation(monkeypatch):
    spec=w.InnovationWordSpec((0,0),0,0)
    with pytest.raises(FrozenInstanceError):
        spec.trial_id=1
    object.__setattr__(spec,"draw_domain",w.MAX_DRAW_DOMAIN+1)
    def bomb(*args,**kwargs):
        raise AssertionError("invalid spec reached word generation")
    monkeypatch.setattr(w,"_rounds",bomb)
    with pytest.raises(ValueError):
        w.words_at(spec,0,0)
    with pytest.raises(ValueError):
        w.tile_words_le(spec,(0,),0,1)
    with pytest.raises(TypeError):
        w.words_at(None,0,0)


@pytest.mark.parametrize("ids,start,steps,error",[
    ([0],0,1,TypeError),((),0,1,ValueError),((0,0),0,1,ValueError),
    ((True,),0,1,TypeError),((-1,),0,1,ValueError),
    ((w.MAX_ORDINAL+1,),0,1,ValueError),((0,),True,1,TypeError),
    ((0,),-1,1,ValueError),((0,),0,True,TypeError),((0,),0,0,ValueError),
    ((0,),0,w.MAX_TILE_BLOCKS+1,ValueError),
    ((0,1),0,w.MAX_TILE_BLOCKS//2+1,ValueError),
    ((0,),w.MAX_U64,1,ValueError),((0,),w.MAX_U64-1,2,ValueError)])
def test_invalid_tile_requests_precede_generation(monkeypatch,ids,start,steps,error):
    spec=w.InnovationWordSpec((0,0),0,0)
    def bomb(*args,**kwargs):
        raise AssertionError("invalid request reached word allocation/generation")
    monkeypatch.setattr(w,"_rounds",bomb)
    monkeypatch.setattr(w,"bytearray",bomb,raising=False)
    with pytest.raises(error):
        w.tile_words_le(spec,ids,start,steps)


def test_last_representable_next_boundary():
    spec=w.InnovationWordSpec((0,0),0,0)
    last=w.MAX_U64-1
    assert w.tile_words_le(spec,(0,),last,1)==struct.pack("<4I",*w.words_at(spec,0,last))


def test_disabled_validates_without_generation_or_word_buffer(monkeypatch):
    def bomb(*args,**kwargs):
        raise AssertionError("disabled source allocated or drew words")
    monkeypatch.setattr(w,"_rounds",bomb)
    monkeypatch.setattr(w,"bytearray",bomb,raising=False)
    spec=w.InnovationWordSpec((31,41),7,0,False)
    assert w.words_at(spec,0,0) is None
    assert w.tile_words_le(spec,(0,1),17,2) is None
    assert w.tile_words_le(spec,(0,1),0,w.MAX_TILE_BLOCKS//2) is None
    with pytest.raises(ValueError):
        w.words_at(spec,w.MAX_ORDINAL+1,0)
    with pytest.raises(ValueError):
        w.tile_words_le(spec,(0,),w.MAX_U64,1)
    with pytest.raises(ValueError):
        w.tile_words_le(spec,(0,0),0,1)
