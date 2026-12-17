"""CLI for importing bounded public connectomics exports."""
import argparse
import json
from pathlib import Path
from .pipeline import DatasetMetadata, build_connectome, load_atlas_mapping, load_records, normalize_records

def main():
    p=argparse.ArgumentParser(description="Build a provenance-aware microconnectome graph.")
    p.add_argument("--input",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--dataset-id",required=True)
    p.add_argument("--species",required=True)
    p.add_argument("--modality",required=True)
    p.add_argument("--scale",choices=["micro","meso","macro"],required=True)
    p.add_argument("--source-url",required=True)
    p.add_argument("--license",default="verify-source-license")
    p.add_argument("--citation",default="")
    p.add_argument("--sample",default="")
    p.add_argument("--release",default="")
    p.add_argument("--notes",default="")
    p.add_argument("--format",choices=["csv","json","jsonl","avro"])
    p.add_argument("--pre-field",default="pre_pt_root_id")
    p.add_argument("--post-field",default="post_pt_root_id")
    p.add_argument("--polarity-field")
    p.add_argument("--synapse-id-field")
    p.add_argument("--weight-field")
    p.add_argument("--atlas-map")
    p.add_argument("--polarity-map",help="JSON file mapping source labels to excitatory/inhibitory/unknown")
    a=p.parse_args()
    meta=DatasetMetadata(a.dataset_id,a.species,a.modality,a.scale,a.source_url,a.license,a.citation,a.sample,a.release,a.notes)
    records=load_records(a.input,a.format)
    mapping=json.loads(Path(a.polarity_map).read_text(encoding="utf-8")) if a.polarity_map else None
    synapses,nodes=normalize_records(records,meta,pre_field=a.pre_field,post_field=a.post_field,
        polarity_field=a.polarity_field,synapse_id_field=a.synapse_id_field,
        weight_field=a.weight_field,polarity_mapping=mapping)
    atlas=load_atlas_mapping(a.atlas_map) if a.atlas_map else None
    result=build_connectome(synapses,nodes,meta,a.output,atlas_mapping=atlas,input_path=a.input)
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
