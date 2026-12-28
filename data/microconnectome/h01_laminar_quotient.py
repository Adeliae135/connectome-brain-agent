"""Evidence-only H01 soma-layer quotient from the exact published aggregate.

No raw source access, topology completion, physiological parameters, runtime
activation or population size assignment. Each fold stays separate. The existing
anatomical spec is an evidence view of aggregate bins, never a neural circuit.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

from core.anatomy.biological_circuit import (
    BiologicalCircuitSpec, BrainRegion, CellPopulation, CellPolarity,
    CircuitConnection, ConnectionEvidence, CorticalLayer, EvidenceClass, Species,
)

BASE = "ab96882583715d6a64ab287bed8bf6e92ebd5933"
LAYER_REPORT = "data/empirical/h01/h01_disjoint_soma_layer_summary.json"
SPATIAL_REPORT = "data/empirical/h01/h01_previous_soma_spatial_summary.json"
INTAKE_REPORT = "data/empirical/h01/h01_anatomical_intake_summary.json"
LAYER_SHA = "6591fd38b9816df2612539adb3d366af3d914642be2fa090500c1677e0ec20ae"
SPATIAL_SHA = "bdaeafa70dec4f911862c78d160c46c71f053d17a873f551787bf8250bbe7d87"
INTAKE_SHA = "5bd04238556917e75854fff8260d0054f976bc0d6e21b6cee9efb58e699459b0"
PINS = (
    (LAYER_REPORT, "5d1dcc13e5a7cf2f7da05485766662bb9503e5d5", LAYER_SHA),
    (SPATIAL_REPORT, "f4fd486ea1e509370120ce325cd8d0ad24dff75a", SPATIAL_SHA),
    (INTAKE_REPORT, "502c07919a24d86c6799b5523632764c195daac7", INTAKE_SHA),
    ("core/anatomy/biological_circuit.py", "42393748b940546dc21b9c0085007673620d11de", None),
    ("core/anatomy/biological_circuit_compiler.py", "74e906f0d1098a0f7ea418cbac6b89dbed8ee7fd", None),
)
FINE = ("L1", "L2", "L3", "L4", "L5", "L6")
COARSE = (CorticalLayer.L1, CorticalLayer.L2_3, CorticalLayer.L4,
          CorticalLayer.L5, CorticalLayer.L6)
COARSEN = (0, 1, 1, 2, 3, 4)
COVERAGE = ("both_known", "pre_only_known", "post_only_known", "neither_known")
DATASET = "h01-c3"
VERSION = "soma-20210601+synapse-export-20210729"

class Refusal(ValueError):
    pass

def _require(ok: bool, message: str) -> None:
    if not ok:
        raise Refusal(message)

def _count(x: Any) -> int:
    _require(type(x) is int and x >= 0, "expected nonnegative integer count")
    return x

def _vector(x: Any, n: int) -> tuple[int, ...]:
    _require(type(x) is list and len(x) == n, "unexpected vector extent")
    return tuple(_count(y) for y in x)

def _matrix(x: Any, n: int) -> tuple[tuple[int, ...], ...]:
    _require(type(x) is list and len(x) == n, "unexpected matrix extent")
    return tuple(_vector(y,n) for y in x)

def _total(m):
    return sum(sum(row) for row in m)

def _coarse_vector(v):
    out = [0] * 5
    for i, x in enumerate(v):
        out[COARSEN[i]] += x
    _require(sum(out) == sum(v), "layer count conservation failed")
    return tuple(out)

def _coarse_matrix(m):
    out = [[0]*5 for _ in range(5)]
    for i,row in enumerate(m):
        for j,x in enumerate(row):
            out[COARSEN[i]][COARSEN[j]] += x
    result=tuple(tuple(row) for row in out)
    _require(_total(result)==_total(m), "projection count conservation failed")
    return result

def _git_blob(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()

def _unique_json(data: bytes):
    def unique(pairs):
        d={}
        for k,v in pairs:
            _require(k not in d, "duplicate JSON member")
            d[k]=v
        return d
    return json.loads(data, object_pairs_hook=unique)

def _read_pinned(root: Path) -> dict[str, bytes]:
    out={}
    for path,blob,digest in PINS:
        b=(root/path).read_bytes()
        _require(_git_blob(b)==blob, "source Git blob mismatch: "+path)
        if digest is not None:
            _require(hashlib.sha256(b).hexdigest()==digest, "source SHA256 mismatch: "+path)
        out[path]=b
    return out

@dataclass(frozen=True)
class FoldLedger:
    fold: str
    participating_segments: int
    unassigned_layer_segments: int
    fine_segments: tuple[int,...]
    coarse_segments: tuple[int,...]
    fine_directions: tuple[tuple[int,...],...]
    fine_records: tuple[tuple[int,...],...]
    coarse_directions: tuple[tuple[int,...],...]
    coarse_records: tuple[tuple[int,...],...]
    layer_coverage: tuple[tuple[str,int,int],...]
    total_directions: int
    total_records: int
    evidence_spec: BiologicalCircuitSpec

    def summary(self):
        return {
            "fold":self.fold, "fine_axis":FINE,
            "coarse_axis":tuple(x.value for x in COARSE),
            "explicit_source_to_schema_index":COARSEN,
            "participating_segments":self.participating_segments,
            "unassigned_layer_segments":self.unassigned_layer_segments,
            "fine_segments":self.fine_segments,"coarse_segments":self.coarse_segments,
            "fine_directions":self.fine_directions,"fine_records":self.fine_records,
            "coarse_directions":self.coarse_directions,"coarse_records":self.coarse_records,
            "layer_coverage":self.layer_coverage,
            "total_directions":self.total_directions,"total_records":self.total_records,
            "positive_coarse_bins":len(self.evidence_spec.connections),
            "not_observed_coarse_bins":25-len(self.evidence_spec.connections),
            "aggregate_layer_bucket_records":len(self.evidence_spec.populations),
            "physiology_readiness":"blocked_missing_physiology_and_population_sizes",
            "missing_probability_weight_delay_and_synapse_count":len(self.evidence_spec.connections),
            "unknown_population_polarity_and_cell_class":len(self.evidence_spec.populations),
            "population_sizes_assigned":False,
            "runtime_activated":False,"activity_validation":False,"model_promotion":False,
        }

def _evidence(fold, detail, description):
    return ConnectionEvidence(
        evidence_class=EvidenceClass.DERIVED,species=Species.HUMAN,
        description=description,dataset_id=DATASET,dataset_version=VERSION,
        record_id=f"{LAYER_REPORT}#fold={fold};{detail}",
        transformation="Public source soma-layer aggregate; explicit L2+L3 quotient; counts retained in separate ledger, no neuron-level or physiological mapping.",
    )

def _fold(name, report):
    _require(name in ("A","B"), "unexpected fold")
    f=report["folds"][name]
    seg=_vector(f["segments_by_source_soma_layer_L1_to_L6"],6)
    unknown=_count(f["segments_without_single_source_soma_layer"])
    participants=_count(f["participating_segments"])
    _require(sum(seg)+unknown==participants, "participant count mismatch")
    _require(set(f["segments_by_named_morphology"])=={"PYRAMIDAL","INTERNEURON"} and
             sum(_count(v) for v in f["segments_by_named_morphology"].values())==participants,
             "named morphology count mismatch")
    dm=_matrix(f["directions_matrix_pre_rows_post_columns_L1_to_L6"],6)
    rm=_matrix(f["records_matrix_pre_rows_post_columns_L1_to_L6"],6)
    for i in range(6):
        for j in range(6):
            d,r=dm[i][j],rm[i][j]
            _require(r>=d and (d!=0 or r==0), "direction/record multiplicity mismatch")
            _require(d==0 or (seg[i]>0 and seg[j]>0), "observed direction has unrepresented layer")
    cov=f["layer_coverage"]
    _require(set(cov)==set(COVERAGE), "unexpected layer coverage categories")
    coverage=tuple((n,_count(cov[n]["directions"]),_count(cov[n]["records"])) for n in COVERAGE)
    _require(all(r>=d and (d!=0 or r==0) for _,d,r in coverage),"coverage multiplicity mismatch")
    _require(coverage[0][1:]==(_total(dm),_total(rm)),"labeled matrix/coverage mismatch")
    td,tr=_count(f["directed_segment_pairs"]),_count(f["site_pair_records"])
    _require(sum(d for _,d,_ in coverage)==td and sum(r for _,_,r in coverage)==tr,
             "full within-fold denominator mismatch")
    _require(unknown>0 or all(d==0 for _,d,_ in coverage[1:]),"unknown layer coverage without unknown participants")
    cs,cd,cr=_coarse_vector(seg),_coarse_matrix(dm),_coarse_matrix(rm)
    region=BrainRegion(f"h01-fold-{name}",Species.HUMAN,
                       "Partial H01 human cortical source sample; atlas area unassigned",region_type="partial_source_sample")
    populations=[]
    for i,layer in enumerate(COARSE):
        if cs[i]==0:
            continue
        populations.append(CellPopulation(
            population_id=f"h01-{name}-{layer.value}",species=Species.HUMAN,
            brain_region_id=region.region_id,cell_class="unknown",
            polarity=CellPolarity.UNKNOWN,cortical_area=None,cortical_layer=layer,
            evidence=(_evidence(name,f"source-soma-layer-bucket={layer.value}",
              "Aggregate bucket of source-labeled segmentation participants, not validated individual cells or population size."),)))
    connections=[]
    for i,src in enumerate(COARSE):
        for j,dst in enumerate(COARSE):
            if cd[i][j]==0:
                continue
            _require(cs[i]>0 and cs[j]>0,"quotient evidence has unrepresented layer")
            connections.append(CircuitConnection(
                connection_id=f"h01-{name}:{src.value}->{dst.value}",
                pre_population_id=f"h01-{name}-{src.value}",
                post_population_id=f"h01-{name}-{dst.value}",
                evidence=(_evidence(name,f"source-soma-layer-bin={src.value}->{dst.value}",
                  "Positive raw-export directed segmentation-pair aggregate; not cross-index corroborated or a physiological edge. A population self-bin is not a neuronal self-loop."),),
                synapse_count=None,connection_probability=None,weight_nS=None,
                delay_ms=None,synapse_class=None,receptor_class=None))
    spec=BiologicalCircuitSpec(f"h01-source-layer-evidence-{name}",Species.HUMAN,
        (region,),tuple(populations),tuple(connections),dataset_manifest=(DATASET,))
    return FoldLedger(name,participants,unknown,seg,cs,dm,rm,cd,cr,coverage,td,tr,spec)

def _build_from_validated_aggregate(report, spatial, intake):
    # Internal structural validation; public entry point first checks exact bytes.
    _require(report["kind"]=="h01_disjoint_soma_layer_intake_v2", "unexpected aggregate kind")
    _require(set(report["folds"])=={"A","B"},"fold extent mismatch")
    _require(_count(report["between_fold_vertex_overlap"])==0 and
             _count(report["all_excluded_vertex_overlap_in_folds"])==0 and
             _count(report["previous_vertex_overlap_in_folds"])==0 and
             _count(report["duplicate_raw_site_pairs"])==0,"disjointness/duplicate gate")
    q=report["qualification"]
    for key in ("atlas_region_assigned","complete_cell_identity_established",
                "independent_specimen_replication","model_promotion",
                "old_aggregate_promoted","physiological_sign_weight_or_delay_assigned",
                "runtime_activated","synapse_layer_assigned"):
        _require(q[key] is False,"source qualification changed")
    _require(type(q["raw_site_pairs_independently_matched_in_relationship_indexes_for_this_study"]) is int and
             q["raw_site_pairs_independently_matched_in_relationship_indexes_for_this_study"]==0,
             "index corroboration scope mismatch")
    _require(spatial["previous_report_replay_sha256"]==LAYER_SHA and
             spatial["both_folds_support_conditional_residual_excess"] is False and
             spatial["qualification"]["physical_distances_verified"] is False and
             spatial["qualification"]["region_registered"] is False,
             "spatial qualification cannot be promoted")
    for x in spatial["folds"].values():
        _require(x["match_coverage_passed"] is False,"spatial match coverage changed")
    _require(intake["qualification"]["runtime_activated"] is False and
             intake["qualification"]["physiological_parameters_assigned"] is False,
             "prior intake promotion changed")
    folds=tuple(_fold(n,report) for n in ("A","B"))
    excluded=tuple((name,_count(report[name]["directed_segment_pairs"]),
                      _count(report[name]["site_pair_records"]),
                      _count(report[name]["participating_segments"]))
                   for name in ("old_component_excluded","other_tied_maximum_excluded","cross_fold_excluded"))
    union=report["named_raw_union"]
    _require(sum(x.total_directions for x in folds)+sum(x[1] for x in excluded)==_count(union["directed_segment_pairs"]) and
             sum(x.total_records for x in folds)+sum(x[2] for x in excluded)==_count(union["site_pair_records"]),
             "raw-union directional/record denominator mismatch")
    # Cross-fold incident vertex totals may overlap within-fold vertices, never sum them.
    return folds,excluded

def build_verified(root: Path):
    root=Path(root).resolve()
    files=_read_pinned(root)
    _require(Path(inspect.getfile(BiologicalCircuitSpec)).resolve()==
             (root/"core/anatomy/biological_circuit.py").resolve(),
             "imported anatomical schema does not match pinned checkout")
    report,spatial,intake=(_unique_json(files[p]) for p in (LAYER_REPORT,SPATIAL_REPORT,INTAKE_REPORT))
    return _build_from_validated_aggregate(report,spatial,intake)

def summarize_verified(root: Path):
    folds,excluded=build_verified(root)
    return {
        "kind":"h01_laminar_aggregate_evidence_quotient_v1",
        "audited_main":BASE,
        "source_pins":[{"path":p,"git_blob":b,"sha256":s} for p,b,s in PINS],
        "folds":[f.summary() for f in folds],
        "excluded_coverage_order":["filter","directed_pairs","site_pair_records","incident_segments"],
        "excluded_coverage":excluded,
        "totals":{
            "within_fold_directed_pairs":sum(f.total_directions for f in folds),
            "within_fold_site_pair_records":sum(f.total_records for f in folds),
            "known_layer_directed_pairs":sum(_total(f.fine_directions) for f in folds),
            "known_layer_site_pair_records":sum(_total(f.fine_records) for f in folds),
            "unknown_endpoint_layer_directed_pairs":sum(f.total_directions-_total(f.fine_directions) for f in folds),
            "unknown_endpoint_layer_site_pair_records":sum(f.total_records-_total(f.fine_records) for f in folds),
        },
        "qualification":{
            "source_level_structural_evidence_only":True,
            "raw_source_replayed":False,
            "cross_index_confirmation_established_for_these_folds":False,
            "atlas_area_or_coordinate_registration_established":False,
            "distance_adjusted_layer_excess_established":False,
            "independent_specimen_replication":False,
            "population_sizes_assigned":False,
            "physiological_parameters_assigned":False,
            "activity_validation":False,"runtime_activated":False,"model_promotion":False,
            "absence_in_zero_bins_established":False,
        },
        "boundary":"Aggregate soma-layer bins only. Unknown-layer coverage is unlocalized. Cross-fold incident vertices may overlap. Neither a layer self-bin nor a layer cycle is a neuronal self-loop or biological recurrence.",
    }

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root",type=Path,default=Path(__file__).resolve().parents[2])
    args=parser.parse_args()
    print(json.dumps(summarize_verified(args.repo_root),sort_keys=True,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
