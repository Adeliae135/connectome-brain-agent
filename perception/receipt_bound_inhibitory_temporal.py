"""Manufactured closed excitatory/interneuron feedback temporal circuit.

Explicit reference-only configuration; no runtime/default registration,
simulator, learning authority, empirical neuron assignment or tuning.
"""
from hashlib import sha256

import torch

from core.connectivity.sparse_connectivity import SparseConnectivity
from core.dynamics.adaptive_dynamics import AdExParameters,ConductanceSynapseParameters
from core.dynamics.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.plasticity.eligibility_traces import ThreeFactorSTDPParameters
from perception.receipt_bound_spiking_temporal import NEURON_IDS,N

SYNTHETIC_SOURCE_SHA256=sha256(b'manufactured-closed-inhibitory-temporal-v1').hexdigest()
PROFILES=('closed','recurrence-cut','inhibitory-cut','feedforward')


def manufactured_feedback_configuration(profile='closed'):
    """Exact preregistered 8-neuron, 12-edge CPU FP32 engineering graph.

    The same #659 context/readout neuron ordering is retained. Unlike
    its external inhibitory input, neuron 7 now receives endogenous
    relay spikes (2/3 -> 7, E, delay 8) and supplies negative feedback
    to the relays (7 -> 2/3, I, delay 16). No external drive to node 7
    in the declared fixture. The actual causal effect remains a test
    hypothesis; this is not a fitted human E/I circuit.

    Matched controls: zero excitatory return edges; zero inhibitory
    feedback weights; or reroute the interneuron to the output cells
    (endogenous feedforward inhibition, no closed inhibitory loop).
    No caller-provided numerical parameters.
    """
    if type(profile) is not str or profile not in PROFILES:
        raise ValueError('unknown manufactured feedback profile')
    weights_return=0. if profile=='recurrence-cut' else 100.
    weights_inhibitory=0. if profile=='inhibitory-cut' else 100.
    inhibitory_targets=[5,6] if profile=='feedforward' else [2,3]
    neurons=HeterogeneousAdExConfiguration(NEURON_IDS,tuple(
        AdExParameters(capacitance_pF=10.,exponential_threshold_mV=0.) for _ in NEURON_IDS))
    graph=SparseConnectivity(
        torch.tensor([0,1,2,3,0,1,4,4,2,3,7,7],dtype=torch.int64,device='cpu'),
        torch.tensor([2,3,0,1,5,6,5,6,7,7,*inhibitory_targets],dtype=torch.int64,device='cpu'),
        torch.tensor([100.,100.,weights_return,weights_return,30.,30.,30.,30.,
                      100.,100.,weights_inhibitory,weights_inhibitory],
                     dtype=torch.float32,device='cpu'),
        torch.tensor([False]*10+[True,True],dtype=torch.bool,device='cpu'),N,N)
    return HeterogeneousCircuitConfiguration(
        neurons,graph,(1,1,7,7,1,1,1,1,8,8,16,16),
        .2,substeps=1,
        # -120 mV is deliberate nonphysiological engineering geometry
        # for the balanced-current/suppression witness; not a human
        # receptor or membrane parameter estimate.
        conductance=ConductanceSynapseParameters(
            inhibitory_reversal_mV=-120.,excitatory_decay_ms=.1,inhibitory_decay_ms=.1),
        provenance_fingerprint=SYNTHETIC_SOURCE_SHA256,
        plasticity_parameters=ThreeFactorSTDPParameters(
            a_plus=.1,a_minus=.12,tau_eligibility_ms=10.,weight_max=200.))
