"""Private anatomical intake of verified H01 relationships; no runtime activation.

Preserve topology as typed, evidence-linked structural hypotheses. A slot
represents a selected segmentation vertex, not an identified complete cell or
a learned/physiologically parameterized neural population. Output aggregates
only: no slot maps, per-edge IDs, raw geometry, or private spec fingerprints.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path

from core.anatomy import biological_circuit as bio
from data.microconnectome import h01_recurrent_topology as topology

BASE_COMMIT = "66e8703a3bd9d405bd8e67f5dd9decb13b59eb78"
SCHEMA_BLOB = "42393748b940546dc21b9c0085007673620d11de"
COMPILER_BLOB = "74e906f0d1098a0f7ea418cbac6b89dbed8ee7fd"
TOPOLOGY_BLOB = "402c3e3231aaa83451e334c1aadc2b6b53c68bd9"
RECONCILIATION_BLOB = "116949eba882f5e3fb05773e3f46163b4a06b46e"
TOPOLOGY_REPORT = Path(topology.__file__).parents[1]/"empirical/h01/h01_recurrent_topology_summary.json"
TOPOLOGY_REPORT_SHA256 = "0002f36ebb62f844efc661f4407ce548d385f8d2c668fa0af754224e51c29407"
DATASET = "H01_C3"
RELEASE = "20210729"
REGION = "h01-c3-partial-human-cortical-sample"
REQUIRED_NUMERIC = ("connection_probability","weight_nS","delay_ms")


def git_blob(path):
    data=path.read_text(encoding="utf-8").encode()
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()


def load_verified_report():
    # Pin the public code and aggregate evidence from exact base commit.
    paths=((Path(bio.__file__),SCHEMA_BLOB),
           (Path(bio.__file__).with_name("biological_circuit_compiler.py"),COMPILER_BLOB),
           (Path(topology.__file__),TOPOLOGY_BLOB),
           (Path(topology.rec.__file__),RECONCILIATION_BLOB))
    if any(git_blob(path)!=digest for path,digest in paths):
        raise ValueError("frozen anatomy, compiler or topology source differs")
    text=TOPOLOGY_REPORT.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest()!=TOPOLOGY_REPORT_SHA256:
        raise ValueError("merged topology report differs")
    return json.loads(text)


def replay_pinned(paths,somas,info,local,previous):
    expected=load_verified_report()
    # Reuses #528, which recomputes the component and all source/receipt/geometry
    # evidence exactly against #525 and retains unknowns.
    n,known,unknown,discrepant,strict,strict_ids,counts=topology.replay(paths,somas,info,local,previous)
    coverage=topology.validate_partition(n,known,unknown,discrepant,strict,strict_ids)
    if (expected["kind"]!="h01_observed_structural_pulse_v1"
            or expected["source_reconciliation_sha256"]!=topology.PROOF_SHA256
            or expected["coverage"]!=coverage
            or expected["cross_index_relationships_only"]!=topology.propagate(n,set(known))
            or expected["strict_raw_centroid_and_index_corroboration"]!=topology.propagate(n,strict)
            or expected["source_receipts_replayed"]!=counts["relationship_coverage"]
            or any(expected["qualification"][k] is not False for k in
                   ("complete_network","physiological_sign_or_weight_qualified",
                    "anatomical_missingness_imputed","model_promotion"))):
        raise ValueError("verified replay does not reproduce #528 topology report")
    return n,known,unknown,discrepant,strict,strict_ids,coverage


def derived(record,description,transformation):
    return bio.ConnectionEvidence(bio.EvidenceClass.DERIVED,bio.Species.HUMAN,description,
                                  DATASET,RELEASE,record,transformation)


def slot(i):
    return f"private-slot-{i:02d}"


def _private_spec(n,pairs,*,strict_geometry=False):
    """Internal data structure only. Never serialize or publish its records."""
    if (not 2<=n<=topology.rec.MAX_VERTICES or
            any(type(i) is not int or type(j) is not int or not 0<=i<n or not 0<=j<n for i,j in pairs)):
        raise ValueError("invalid private structural scope")
    region=bio.BrainRegion(REGION,bio.Species.HUMAN,
             "H01 C3 partial human cortical sample; area and layer unassigned",
             region_type="partial_cortical_sample")
    populations=tuple(bio.CellPopulation(slot(i),bio.Species.HUMAN,REGION,"segmentation_vertex",
                      bio.CellPolarity.UNKNOWN,evidence=(derived(f"private-component-slot:{i}",
                       "Segmentation vertex in source-pinned selected component; not a complete cell.",
                       "Exact two-shard, soma linkage and cached relationship reconciliation #525; #528 replay."),))
                      for i in range(n))
    connections=[]
    for i,j in sorted(set(pairs)):
        rid=f"private-ordered-slot:{i}:{j}"
        evidence=[derived(rid,"Exact matching annotation ID/geometry/display-code across expected relationship lists.",
                          "Cross-index structural intersection, reproduced #525/#528; no physiological mapping.")]
        if strict_geometry:
            evidence.append(derived(rid,"Additionally a unique original centroid is matched in both expected indexes.",
                            "Strict raw-centroid corroboration, not sign, conductance or a complete synapse identity map."))
        # Even synapse_count is unavailable as a biological value: the
        # matched annotation IDs were not a complete physiological inventory.
        connections.append(bio.CircuitConnection(f"private-edge-{i:02d}-{j:02d}",slot(i),slot(j),tuple(evidence)))
    return bio.BiologicalCircuitSpec("h01-strict-private-intake" if strict_geometry else "h01-cross-index-private-intake",
                                    bio.Species.HUMAN,(region,),populations,tuple(connections),
                                    dataset_manifest=(DATASET,))


def assert_private_structural_contract(spec,n,pairs,*,strict_geometry):
    if (spec.species is not bio.Species.HUMAN or len(spec.regions)!=1
            or spec.regions[0].region_id!=REGION or spec.regions[0].parent_region_id is not None
            or spec.regions[0].region_type!="partial_cortical_sample"
            or spec.regions[0].name!="H01 C3 partial human cortical sample; area and layer unassigned"
            or spec.dataset_manifest!=(DATASET,) or len(spec.populations)!=n or len(spec.connections)!=len(pairs)
            or {p.population_id for p in spec.populations}!={slot(i) for i in range(n)}
            or {(e.pre_population_id,e.post_population_id) for e in spec.connections}
               !={(slot(i),slot(j)) for i,j in pairs}):
        raise ValueError("structural scope changed during typed intake")
    for p in spec.populations:
        if (p.brain_region_id!=REGION or p.cell_class!="segmentation_vertex"
                or p.polarity is not bio.CellPolarity.UNKNOWN or p.cortical_area is not None
                or p.cortical_layer is not None or p.subtype is not None or p.projection_class is not None
                or p.morphology_model is not None):
            raise ValueError("unqualified population acquired a biological claim")
    for e in spec.connections:
        if (any(getattr(e,name) is not None for name in ("synapse_count",*REQUIRED_NUMERIC,"synapse_class","receptor_class"))
                or len(e.evidence)!=(2 if strict_geometry else 1)):
            raise ValueError("unqualified edge acquired a biological claim")
    for r in (*spec.populations,*spec.connections):
        if any(e.evidence_class is not bio.EvidenceClass.DERIVED or e.species is not bio.Species.HUMAN
               or e.dataset_id!=DATASET or e.dataset_version!=RELEASE
               or not e.record_id or not e.transformation for e in r.evidence) or not r.evidence:
            raise ValueError("unqualified source provenance")


def readiness(spec):
    """A non-executing gate mirroring the compiler's explicit required fields."""
    populations={p.population_id:p for p in spec.populations}
    missing={name:sum(getattr(e,name) is None for e in spec.connections) for name in REQUIRED_NUMERIC}
    missing["presynaptic_polarity"]=sum(populations[e.pre_population_id].polarity is bio.CellPolarity.UNKNOWN
                                      for e in spec.connections)
    incomplete=bool(not spec.connections or any(missing.values()))
    return {"status":"blocked_missing_physiology" if incomplete else "explicit_parameters_present_not_activated",
            "missing_edge_attributes":missing,"unknown_population_polarity":sum(p.polarity is bio.CellPolarity.UNKNOWN
                                                                               for p in spec.populations),
            "unqualified_synapse_counts":sum(e.synapse_count is None for e in spec.connections),
            "unassigned_cortical_area":sum(p.cortical_area is None for p in spec.populations),
            "unassigned_cortical_layer":sum(p.cortical_layer is None for p in spec.populations)}


def compiler_refusal(spec):
    """Optional CPU proof of the existing compiler's early rejection only.

    One abstract slot each is supplied exclusively to reach its parameter
    validation, not as a proposed biological population size. No values for
    physiological parameters are provided; never activate a runtime.
    """
    if importlib.util.find_spec("torch") is None:
        return "not_run_torch_unavailable"
    from core.anatomy.biological_circuit_compiler import compile_biological_circuit,CircuitCompilationError
    if readiness(spec)["status"]!="blocked_missing_physiology":
        raise ValueError("compile refusal requires structurally incomplete input")
    try:
        compile_biological_circuit(spec,population_sizes={p.population_id:1 for p in spec.populations},
                                   random_seed=0,device="cpu")
    except CircuitCompilationError as exc:
        if not str(exc).endswith("has no connection_probability"):
            raise ValueError("unexpected missing-field rejection") from None
        return "refused_missing_connection_probability"
    raise ValueError("compiler unexpectedly accepted unqualified structural input")


def summarize_arm(spec,n,pairs,*,strict_geometry,check_compiler=False):
    assert_private_structural_contract(spec,n,pairs,strict_geometry=strict_geometry)
    reordered=replace(spec,populations=tuple(reversed(spec.populations)),connections=tuple(reversed(spec.connections)))
    stable=spec.fingerprint==reordered.fingerprint
    gate=readiness(spec)
    if not stable or gate["status"]!="blocked_missing_physiology":
        raise ValueError("structural intake must be deterministic and blocked")
    # No IDs/fingerprints serialized: only canonical order invariance result.
    return {"represented_segmentation_vertices":len(spec.populations),
            "represented_verified_directed_pairs":len(spec.connections),
            "derived_population_evidence_records":sum(len(p.evidence) for p in spec.populations),
            "derived_relationship_evidence_records":sum(len(e.evidence) for e in spec.connections),
            "canonical_fingerprint_order_invariant":stable,
            "readiness":gate,"existing_compiler_refusal":compiler_refusal(spec) if check_compiler else "not_requested",
            "source_semantics":"human cortical sample; anatomical area/layer and cell identity unassigned"}


def run(paths,somas,info,local,previous,*,check_compiler=False):
    n,known,unknown,discrepant,strict,strict_ids,coverage=replay_pinned(paths,somas,info,local,previous)
    broad=_private_spec(n,set(known))
    exact=_private_spec(n,strict,strict_geometry=True)
    if {(e.pre_population_id,e.post_population_id) for e in exact.connections} - {
            (e.pre_population_id,e.post_population_id) for e in broad.connections}:
        raise ValueError("strict arm not a subset of observed cross-index arm")
    return {"kind":"h01_anatomical_structural_intake_v1","base_commit":BASE_COMMIT,
            "schema_git_blob":SCHEMA_BLOB,"compiler_git_blob":COMPILER_BLOB,
            "verified_topology_report_sha256":TOPOLOGY_REPORT_SHA256,
            "verified_source_reconciliation_sha256":topology.PROOF_SHA256,"coverage":coverage,
            "cross_index_structural_spec":summarize_arm(broad,n,set(known),strict_geometry=False,check_compiler=check_compiler),
            "strict_raw_centroid_structural_spec":summarize_arm(exact,n,strict,strict_geometry=True,check_compiler=check_compiler),
            "qualification":{"phenomenology":"structural intake only","complete_cells":False,
                             "complete_network":False,"physiological_parameters_assigned":False,
                             "unknown_edges_filled":False,"runtime_activated":False,"model_promotion":False}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("first","second","somas","info","local","previous","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--check-compiler",action="store_true",help="only check existing CPU compiler refusal; no runtime")
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError("refuse overwrite")
    result=run((a.first,a.second),a.somas,a.info,a.local,a.previous,check_compiler=a.check_compiler)
    with a.output.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
