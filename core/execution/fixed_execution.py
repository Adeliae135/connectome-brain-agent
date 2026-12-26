"""Explicit full-trace fixed circuit backend selection; reference stays default."""
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit

_PROFILES = ("reference", "metal-packed", "metal-intrinsic", "metal-block-palette", "metal-split-palette")


def prepare_fixed_circuit(config, *, profile="reference"):
    """Return a fixed-weight prepared circuit with its canonical checkpoint API.

    Native profiles preserve full FP32 analog/spike traces. They require actual
    precise MPS, a square recurrent graph, four delays and their own checked
    layout domains; no CPU fallback or automatic selection is performed.
    Dictionary profiles reject unsupported/non-compressible layouts. The
    measured speed improvements apply only to the recorded synthetic workloads.
    The split profile requires <=65,536 sources and <=256 local weight IDs;
    the recorded robust gain was in low-activity 65K inference only.
    """
    if not isinstance(profile, str) or profile not in _PROFILES:
        raise ValueError("unknown prepared fixed profile")
    if config.plasticity_parameters is not None:
        raise ValueError("prepared circuit supports fixed weights only")
    if profile == "reference":
        return PreparedFixedCircuit(config)
    if config.connectivity.n_pre != config.connectivity.n_post:
        raise ValueError("native Metal fixed requires a recurrent square circuit")
    # Do not import native modules when the reference profile is selected.
    if profile == "metal-packed":
        from evaluation.metal_packed_group_end_flag_sell_circuit import MetalPackedGroupEndFlagSellCircuit
        return MetalPackedGroupEndFlagSellCircuit(config)
    if profile == "metal-intrinsic":
        from evaluation.metal_intrinsic_dictionary_sell_circuit import MetalIntrinsicDictionarySellCircuit
        return MetalIntrinsicDictionarySellCircuit(config)
    if profile == "metal-block-palette":
        from evaluation.metal_block_weight_palette_dictionary_sell_circuit import MetalBlockWeightPaletteDictionarySellCircuit
        return MetalBlockWeightPaletteDictionarySellCircuit(config)
    from evaluation.metal_split_palette_key_sell_circuit import MetalSplitPaletteKeySellCircuit
    return MetalSplitPaletteKeySellCircuit(config)
