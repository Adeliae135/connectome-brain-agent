"""Prospective scalar synthetic receptor-response unit tests.

All values are artificial engineering fixtures, not measurements or
physiology defaults. No receptor density table, external data, native
solver, training, backend or live runtime invoked. Not executed in
source preparation.
"""
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import math

import pytest

from core.dynamics.receptor_synaptic_dynamics import (
    ChannelState, EvidenceOrigin, GabaBEffectorKinetics, IonotropicKinetics,
    NMDACoagonistAssumption, NMDAVoltageBlock, ParameterGroup, ParameterRecord,
    Receptor, ReceptorArrival, ReceptorChannel, ReceptorConfiguration,
    SynapticCoupling, advance_receptors, build_synthetic_parameter_record,
    initial_receptor_state,
)


def rec(r, g, fields):
    return build_synthetic_parameter_record('nonphysiological.fixture.'+r.name+'.'+g.name,
                                            r, g, fields)


def ion(r, d, q):
    return IonotropicKinetics(r, d, q, rec(r, ParameterGroup.IONOTROPIC_KINETICS,
                              {'drive_decay_ms': d, 'response_decay_ms': q}))


def gaba_b(d, q):
    return GabaBEffectorKinetics(d, q, rec(Receptor.GABA_B,
        ParameterGroup.METABOTROPIC_EFFECTOR_KINETICS,
        {'signal_decay_ms': d, 'effector_decay_ms': q}))


def coupling(r, g, e):
    return SynapticCoupling(r, g, e, rec(r, ParameterGroup.SYNAPTIC_COUPLING,
        {'conductance_ns_per_release_unit': g, 'reversal_mv': e}))


def block(mg):
    # Deliberately artificial chosen block constants, never claimed fitted.
    a=NMDACoagonistAssumption.AVAILABLE_FOR_PROXY
    fields={'magnesium_mm': mg, 'scale_per_mm': 2.0, 'slope_per_mv': 0.25,
            'reference_mv': -4.0, 'coagonist_assumption': a.value}
    return NMDAVoltageBlock(mg, 2.0, 0.25, -4.0, a,
                            rec(Receptor.NMDA, ParameterGroup.NMDA_VOLTAGE_BLOCK, fields))


def channel(r, d=2.0, q=2.0, g=4.0, e=0.0, mg=1.0):
    kinetics=gaba_b(d,q) if r is Receptor.GABA_B else ion(r,d,q)
    return ReceptorChannel(r, kinetics, coupling(r,g,e),
                           block(mg) if r is Receptor.NMDA else None)


def single(c):
    return ReceptorConfiguration((c,))


def arrivals(config, values):
    return tuple(ReceptorArrival(c.receptor, x) for c,x in zip(config.channels,values))


def step(config, state, values, dt=1.0, voltage=-10.0):
    return advance_receptors(config,state,arrivals(config,values),
                             dt_ms=dt,postsynaptic_mv=voltage)


def expected_response(initial_drive, dt, tau_drive, tau_response):
    # Independent direct closed-form expression for moderate fixture ratios.
    a=dt/tau_drive
    b=dt/tau_response
    if a==b:
        return initial_drive*b*math.exp(-b)
    return initial_drive*b*(math.exp(-a)-math.exp(-b))/(b-a)


def test_exact_equal_time_constant_impulse_and_current_units():
    config=single(channel(Receptor.AMPA))
    initial=initial_receptor_state(config)
    out=step(config,initial,(2.0,))
    expected_drive=2.0*math.exp(-0.5)
    expected_y=math.exp(-0.5)
    assert math.isclose(out.state.channels[0].drive,expected_drive,rel_tol=1e-14)
    assert math.isclose(out.state.channels[0].response,expected_y,rel_tol=1e-14)
    current=out.currents[0]
    assert current.gate_multiplier==1.0
    assert math.isclose(current.effective_conductance_ns,4.0*expected_y,rel_tol=1e-14)
    assert math.isclose(current.current_pa,40.0*expected_y,rel_tol=1e-14)
    assert out.total_current_pa==current.current_pa
    assert out.state.step_index==1 and out.state.elapsed_ms==1.0
    assert initial.channels==(ChannelState(Receptor.AMPA,0.0,0.0),)


def test_unequal_and_nearly_equal_time_constants_split_interval_consistency():
    for td,tr in ((2.0,5.0),(5.0,2.0),(2.0,2.00000000001)):
        config=single(channel(Receptor.KAINATE,td,tr))
        init=initial_receptor_state(config)
        full=step(config,init,(1.0,),dt=3.0)
        first=step(config,init,(1.0,),dt=1.0)
        split=step(config,first.state,(0.0,),dt=2.0)
        a,b=full.state.channels[0],split.state.channels[0]
        assert math.isclose(a.drive,b.drive,rel_tol=1e-13)
        assert math.isclose(a.response,b.response,rel_tol=1e-13)
        assert full.state.elapsed_ms==split.state.elapsed_ms==3.0
        if abs(td-tr)>1.0:
            assert math.isclose(a.response,expected_response(1.0,3.0,td,tr),rel_tol=1e-13)


def test_distinct_per_channel_state_and_explicit_zero_arrivals():
    config=ReceptorConfiguration((channel(Receptor.AMPA,1.0,2.0),
        channel(Receptor.NMDA,2.0,3.0),channel(Receptor.KAINATE,3.0,4.0),
        channel(Receptor.GABA_A,4.0,5.0),channel(Receptor.GABA_B,5.0,6.0)))
    initial=initial_receptor_state(config)
    out=step(config,initial,(1.0,0.0,3.0,0.0,2.0))
    for state,c,x,td,tr in zip(out.state.channels,config.channels,
                              (1.0,0.0,3.0,0.0,2.0),(1.0,2.0,3.0,4.0,5.0),(2.0,3.0,4.0,5.0,6.0)):
        assert state.receptor is c.receptor
        assert math.isclose(state.response,expected_response(x,1.0,td,tr),rel_tol=1e-13,abs_tol=1e-15)
    assert out.currents[1].current_pa==0.0 and out.currents[3].current_pa==0.0
    assert out.total_current_pa==math.fsum(x.current_pa for x in out.currents)
    assert all(x.response==0.0 for x in initial.channels)


def test_nmda_explicit_voltage_magnesium_relation_and_no_ligand_activation():
    config=single(channel(Receptor.NMDA,e=20.0))
    state=initial_receptor_state(config)
    low=step(config,state,(1.0,),voltage=-8.0)
    high=step(config,state,(1.0,),voltage=0.0)
    # Same kinetics and ungated conductance, different voltage sample.
    assert low.state.channels==high.state.channels
    assert low.currents[0].ungated_conductance_ns==high.currents[0].ungated_conductance_ns
    expected_low=1.0/(1.0+2.0*math.exp(1.0))
    expected_high=1.0/(1.0+2.0*math.exp(-1.0))
    assert math.isclose(low.currents[0].gate_multiplier,expected_low,rel_tol=1e-14)
    assert math.isclose(high.currents[0].gate_multiplier,expected_high,rel_tol=1e-14)
    assert low.currents[0].effective_conductance_ns<high.currents[0].effective_conductance_ns
    assert math.isclose(high.currents[0].current_pa,
                        high.currents[0].effective_conductance_ns*20.0,rel_tol=1e-14)
    empty=step(config,state,(0.0,),voltage=100.0)
    assert empty.state.channels[0].response==empty.currents[0].effective_conductance_ns==0.0
    assert empty.currents[0].current_pa==0.0


def test_explicit_zero_magnesium_is_unblocked_without_default_parameters():
    config=single(channel(Receptor.NMDA,mg=0.0))
    initial=initial_receptor_state(config)
    for v in (-100.0,10.0):
        row=step(config,initial,(1.0,),voltage=v).currents[0]
        assert row.gate_multiplier==1.0
        assert row.ungated_conductance_ns==row.effective_conductance_ns


def test_nmda_requires_block_and_explicit_coagonist_non_nmda_rejects_gate():
    nmda=channel(Receptor.NMDA)
    with pytest.raises(ValueError,match='explicit NMDA voltage block'):
        initial_receptor_state(single(replace(nmda,voltage_block=None)))
    with pytest.raises(ValueError,match='coagonist availability assumption'):
        initial_receptor_state(single(replace(nmda,voltage_block=replace(nmda.voltage_block,
                                                                          coagonist_assumption=None))))
    with pytest.raises(ValueError,match='unsupported receptor voltage block'):
        initial_receptor_state(single(replace(channel(Receptor.AMPA),voltage_block=block(1.0))))


def test_gaba_b_requires_distinct_metabotropic_effector_contract():
    c=channel(Receptor.GABA_B,d=4.0,q=9.0,e=-20.0)
    config=single(c)
    result=step(config,initial_receptor_state(config),(2.0,),voltage=-10.0)
    assert math.isclose(result.state.channels[0].response,expected_response(2.0,1.0,4.0,9.0),
                        rel_tol=1e-13)
    assert result.currents[0].current_pa<0.0
    with pytest.raises(ValueError,match='requires metabotropic effector'):
        initial_receptor_state(single(replace(c,kinetics=ion(Receptor.AMPA,4.0,9.0))))
    with pytest.raises(ValueError,match='matched ionotropic kinetics'):
        initial_receptor_state(single(replace(channel(Receptor.GABA_A),kinetics=gaba_b(4.0,9.0))))


def test_gaba_a_current_sign_uses_explicit_reversal_not_receptor_polarity():
    c=channel(Receptor.GABA_A,e=-5.0)
    config=single(c); init=initial_receptor_state(config)
    inward=step(config,init,(1.0,),voltage=-10.0).currents[0]
    outward=step(config,init,(1.0,),voltage=0.0).currents[0]
    equilibrium=step(config,init,(1.0,),voltage=-5.0).currents[0]
    assert inward.effective_conductance_ns==outward.effective_conductance_ns
    assert inward.current_pa>0.0 and inward.current_pa==-outward.current_pa
    assert equilibrium.current_pa==0.0


def test_exact_record_payload_and_density_or_empirical_origins_never_admitted():
    c=channel(Receptor.AMPA)
    # Independent literal canonical provenance bytes, not builder-derived.
    expected=(b'{"fields":{"drive_decay_ms":{"float_hex":"0x1.0000000000000p+1"},'
              b'"response_decay_ms":{"float_hex":"0x1.0000000000000p+1"}},'
              b'"group":"ionotropic-kinetics","origin":"synthetic-engineering",'
              b'"receptor":"AMPA","record_id":"nonphysiological.fixture.AMPA.IONOTROPIC_KINETICS",'
              b'"schema":"synthetic-receptor-parameter-record-v1"}')
    assert c.kinetics.record.payload==expected
    assert c.kinetics.record.sha256_hex==sha256(expected).hexdigest()
    for origin in (EvidenceOrigin.RECEPTOR_BINDING_DENSITY,EvidenceOrigin.EMPIRICAL_PARAMETER_RECORD):
        forged=replace(c.kinetics.record,origin=origin)
        with pytest.raises(ValueError,match='no density or empirical admission'):
            initial_receptor_state(single(replace(c,kinetics=replace(c.kinetics,record=forged))))
    with pytest.raises(ValueError,match='kinetic parameter provenance required'):
        initial_receptor_state(single(replace(c,kinetics=replace(c.kinetics,record=None))))
    with pytest.raises(ValueError,match='coupling parameter provenance required'):
        initial_receptor_state(single(replace(c,coupling=replace(c.coupling,record=None))))
    with pytest.raises(ValueError,match='record bytes/digest mismatch'):
        initial_receptor_state(single(replace(c,kinetics=replace(c.kinetics,drive_decay_ms=3.0))))
    changed=expected.replace(b'AMPA',b'FAKE',1)
    forged=ParameterRecord(EvidenceOrigin.SYNTHETIC_ENGINEERING,c.kinetics.record.record_id,
                           changed,sha256(changed).hexdigest())
    with pytest.raises(ValueError,match='record bytes/digest mismatch'):
        initial_receptor_state(single(replace(c,kinetics=replace(c.kinetics,record=forged))))


def test_invalid_parameter_values_and_mismatched_channel_contracts_refused():
    c=channel(Receptor.AMPA)
    for value in (0.0,-1.0,float('inf'),float('nan'),True,1):
        with pytest.raises(ValueError,match='positive drive decay'):
            initial_receptor_state(single(replace(c,kinetics=replace(c.kinetics,drive_decay_ms=value))))
    with pytest.raises(ValueError,match='nonnegative conductance'):
        initial_receptor_state(single(replace(c,coupling=replace(c.coupling,conductance_ns_per_release_unit=-1.0))))
    with pytest.raises(ValueError,match='matched receptor coupling'):
        initial_receptor_state(single(replace(c,coupling=coupling(Receptor.GABA_A,1.0,0.0))))
    with pytest.raises(ValueError,match='unique canonical receptor channel order'):
        initial_receptor_state(ReceptorConfiguration((c,c)))
    with pytest.raises(ValueError,match='unique canonical receptor channel order'):
        initial_receptor_state(ReceptorConfiguration((channel(Receptor.GABA_A),c)))


def test_wrong_state_scope_genesis_or_arrival_roster_rejected_without_mutation():
    config=ReceptorConfiguration((channel(Receptor.AMPA),channel(Receptor.GABA_A)))
    initial=initial_receptor_state(config)
    wrong=ReceptorConfiguration((channel(Receptor.AMPA,g=5.0),channel(Receptor.GABA_A)))
    with pytest.raises(ValueError,match='state scope'):
        step(wrong,initial,(0.0,0.0))
    with pytest.raises(ValueError,match='zero receptor genesis'):
        step(config,replace(initial,channels=(ChannelState(Receptor.AMPA,1.0,0.0),
                                               initial.channels[1])),(0.0,0.0))
    with pytest.raises(ValueError,match='arrival roster'):
        step(config,initial,(1.0,))
    with pytest.raises(ValueError,match='ordered receptor arrival identity'):
        advance_receptors(config,initial,(ReceptorArrival(Receptor.GABA_A,1.0),
                                          ReceptorArrival(Receptor.AMPA,0.0)),
                          dt_ms=1.0,postsynaptic_mv=0.0)
    for invalid in (-1.0,float('nan'),float('inf'),True,1):
        with pytest.raises(ValueError,match='nonnegative receptor release units'):
            step(config,initial,(invalid,0.0))
    assert initial.channels==(ChannelState(Receptor.AMPA,0.0,0.0),ChannelState(Receptor.GABA_A,0.0,0.0))
    with pytest.raises(FrozenInstanceError):
        initial.channels[0].response=1.0


def test_invalid_dt_voltage_and_overflow_fail_before_publication():
    config=single(channel(Receptor.AMPA,g=1e308))
    state=initial_receptor_state(config)
    for dt in (0.0,-1.0,float('nan'),float('inf'),True,1):
        with pytest.raises(ValueError,match='positive receptor dt'):
            step(config,state,(1.0,),dt=dt)
    for voltage in (float('nan'),float('inf'),True,1):
        with pytest.raises(ValueError,match='postsynaptic sample'):
            step(config,state,(1.0,),voltage=voltage)
    with pytest.raises(ValueError,match='finite receptor current'):
        step(config,state,(1.0,),voltage=-100.0)
    assert state.step_index==0 and state.channels[0].response==0.0


def test_returned_state_is_owned_and_coupling_changes_readout_not_kinetics():
    c1=single(channel(Receptor.AMPA,g=1.0))
    c2=single(channel(Receptor.AMPA,g=3.0))
    u,v=initial_receptor_state(c1),initial_receptor_state(c2)
    a=step(c1,u,(1.0,))
    b=step(c2,v,(1.0,))
    assert a.state is not u and a.state.channels[0] is not u.channels[0]
    assert a.state.channels==b.state.channels
    assert math.isclose(b.currents[0].effective_conductance_ns,
                        3.0*a.currents[0].effective_conductance_ns,rel_tol=1e-14)
    assert a.state.configuration_fingerprint!=b.state.configuration_fingerprint
    zero=single(channel(Receptor.AMPA,g=0.0))
    z=step(zero,initial_receptor_state(zero),(1.0,))
    assert z.state.channels[0].response>0.0 and z.total_current_pa==0.0
