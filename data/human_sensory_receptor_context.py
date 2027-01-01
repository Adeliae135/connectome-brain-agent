"""Native S2 metadata classification only; never a circuit or atlas crosswalk."""

from dataclasses import dataclass


SOURCE_NAMESPACE = "zilles-palomero-gallagher-2017-s2"
SOURCE_DOI = "10.3389/fnana.2017.00078"
SOURCE_SPECIES = "human"


@dataclass(frozen=True)
class NativeSensoryArea:
    native_label: str
    modality: str
    tier: str


# These labels retain the article's native cyto/receptorarchitectonic scope.
# They are not regional coordinates, hemispheres, model IDs or an atlas mapping.
NATIVE_SENSORY_AREAS = (
    NativeSensoryArea("V1", "visual", "primary_core"),
    NativeSensoryArea("V2d", "visual", "early_secondary"),
    NativeSensoryArea("V2v", "visual", "early_secondary"),
    NativeSensoryArea("V3A", "visual", "early_unimodal_dorsal"),
    NativeSensoryArea("V3d", "visual", "early_unimodal_dorsal"),
    NativeSensoryArea("V3v", "visual", "early_unimodal_ventral"),
    NativeSensoryArea("V4v", "visual", "early_unimodal_ventral"),
    NativeSensoryArea("FG1", "visual", "higher_visual"),
    NativeSensoryArea("FG2", "visual", "higher_visual"),
    NativeSensoryArea("41", "auditory", "primary_core"),
    NativeSensoryArea("42", "auditory", "early_secondary"),
    NativeSensoryArea("3b", "somatosensory", "primary_core"),
    NativeSensoryArea("3a", "somatosensory", "primary_s1_other"),
    NativeSensoryArea("1", "somatosensory", "primary_s1_other"),
    NativeSensoryArea("2", "somatosensory", "primary_s1_other"),
    NativeSensoryArea("5L", "somatosensory", "higher_unimodal"),
    NativeSensoryArea("5M", "somatosensory", "higher_unimodal"),
)

# Known source areas not eligible in this narrowly scoped sensory lookup.
# In particular the multimodal temporal areas are not unimodal auditory cortex.
HELD_NATIVE_AREAS = (
    "37B", "37L", "37M", "20", "21", "22", "36", "38", "PGa", "PGp", "PFt",
    "PFm", "24", "32", "23", "31", "4", "6", "8", "9", "10L", "10M", "11",
    "44", "45", "46", "47",
)


@dataclass(frozen=True)
class NativeAssay:
    exact_label: str
    transmitter_family: str
    binding_site: str


# Assays are separately listed exactly as printed. Family is descriptive only.
# No E/I sign, conductance, affinity, kinetic or exclusive synapse class.
NATIVE_ASSAYS = (
    NativeAssay("AMPA", "glutamate", "AMPA receptor assay"),
    NativeAssay("NMDA", "glutamate", "NMDA receptor assay"),
    NativeAssay("kainate", "glutamate", "kainate receptor assay"),
    NativeAssay("GABAᴀ", "GABA", "GABA-A receptor assay"),
    NativeAssay("GABAᴀ/BZ", "GABA", "GABA-A benzodiazepine binding-site assay"),
    NativeAssay("GABAᴃ", "GABA", "GABA-B receptor assay"),
    NativeAssay("M₁", "acetylcholine", "muscarinic M1 receptor assay"),
    NativeAssay("M₂", "acetylcholine", "muscarinic M2 receptor assay"),
    NativeAssay("M₃", "acetylcholine", "muscarinic M3 receptor assay"),
    NativeAssay("α₄β₂", "acetylcholine", "nicotinic alpha4beta2 receptor assay"),
    NativeAssay("α₁", "noradrenaline", "alpha1 adrenoceptor assay"),
    NativeAssay("α₂", "noradrenaline", "alpha2 adrenoceptor assay"),
    NativeAssay("5-HT₁ᴀ", "serotonin", "5-HT1A receptor assay"),
    NativeAssay("5-HT₂", "serotonin", "5-HT2 receptor assay"),
    NativeAssay("D₁", "dopamine", "D1 receptor assay"),
)


@dataclass(frozen=True)
class NativeStratum:
    exact_label: str
    layer_extent: str
    whole_depth_summary: bool


NATIVE_STRATA = (
    NativeStratum("supragranular", "I-III", False),
    NativeStratum("granular", "IV", False),
    NativeStratum("infragranular", "V-VI", False),
    NativeStratum("all_layers", "I-VI whole-depth summary", True),
)


@dataclass(frozen=True)
class DescriptiveNativeKey:
    source_namespace: str
    source_doi: str
    species: str
    area: NativeSensoryArea
    assay: NativeAssay
    stratum: NativeStratum
    density_unit: str = "fmol/mg protein"


def describe_native_sensory_key(*, source_namespace: str, species: str,
                                native_area: str, printed_assay: str,
                                printed_stratum: str) -> DescriptiveNativeKey:
    """Describe a native label tuple, not admit density values or map a circuit.

    Exact built-in strings only; source-scoped names are not aliases. An
    eligible key says where a descriptive source value may exist, not that
    the caller has proved provenance. Density admission must separately use
    the independently reviewed exact-byte S2 loader. No density is read here.
    """
    fields = (source_namespace, species, native_area, printed_assay, printed_stratum)
    if any(type(field) is not str for field in fields):
        raise TypeError("native S2 key fields must be built-in strings")
    if source_namespace != SOURCE_NAMESPACE or species != SOURCE_SPECIES:
        raise ValueError("foreign species or source namespace")
    area = next((tag for tag in NATIVE_SENSORY_AREAS if tag.native_label == native_area), None)
    if area is None:
        if native_area in HELD_NATIVE_AREAS:
            raise ValueError("known S2 area is outside this sensory eligibility scope")
        raise ValueError("unrecognized exact native S2 area")
    assay = next((tag for tag in NATIVE_ASSAYS if tag.exact_label == printed_assay), None)
    if assay is None:
        raise ValueError("unrecognized exact printed S2 assay")
    stratum = next((tag for tag in NATIVE_STRATA if tag.exact_label == printed_stratum), None)
    if stratum is None:
        raise ValueError("unrecognized exact printed S2 stratum")
    return DescriptiveNativeKey(SOURCE_NAMESPACE, SOURCE_DOI, SOURCE_SPECIES, area, assay, stratum)
