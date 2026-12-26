"""Exact two-substep specialization; no change to the biological model."""
from evaluation.metal_block_weight_palette_dictionary_sell_circuit import (
    MetalBlockWeightPaletteDictionarySellCircuit,
    block_weight_palette_dictionary_shader_source,
)

# CfC motivates reducing temporal integration overhead. AdEx is nonlinear,
# and replacing the Euler integration by a closed form changes its dynamics.
# Here only specialize the known two-substep case, retaining FP32 operation
# order, clamp, reset, adaptation and spike semantics.
LOOP = """    bool emitted=false;
    for (int sub=0;sub<subs;++sub) {
        float exponent=clamp((v-threshold)/slope,-50.0f,20.0f);
        float exponential=(leak*slope)*precise::exp(exponent);
        float dv=(((-leak*(v-rest)+exponential)-w)+current+total)/capacitance;
        float dw=(coupling*(v-rest)-w)/tau;
        float candidate=v+dt*dv;
        w=w+dt*dw;
        bool crossing=!emitted && candidate>=cutoff;
        v=(emitted||crossing)?reset:candidate;
        if(crossing) w=w+adapt;
        emitted=emitted||crossing;
    }"""
BODY=LOOP.split("    for (int sub=0;sub<subs;++sub) {\n",1)[1].rsplit("\n    }",1)[0]
TWO = """    bool emitted=false;
    if (subs==2) {
        {
""" + BODY + """
        }
        {
""" + BODY + """
        }
    } else {
""" + LOOP.split("    bool emitted=false;\n",1)[1] + """
    }"""

def temporal_two_step_shader_source():
    source=block_weight_palette_dictionary_shader_source()
    if source.count(LOOP)!=1:
        raise RuntimeError("verified temporal integration anchor changed")
    return source.replace(LOOP,TWO)

class MetalTemporalTwoStepSellCircuit(MetalBlockWeightPaletteDictionarySellCircuit):
    """Experimental exact two-step specialization, generic path unchanged."""
    @staticmethod
    def _shader_source():
        return temporal_two_step_shader_source()
