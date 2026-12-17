"""CLI for importing bounded public connectomics exports."""
import argparse
import json
from pathlib import Path
from .pipeline import DatasetMetadata, load_atlas_mapping
from .streaming import build_connectome_streaming, iter_records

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
    p.add_argument("--pre-field",required=True)
    p.add_argument("--post-field",required=True)
    p.add_argument("--polarity-field")
    p.add_argument("--synapse-id-field")
    p.add_argument("--weight-field")
    p.add_argument("--atlas-map")
    p.add_argument("--polarity-map",help="JSON file mapping source labels to excitatory/inhibitory/unknown")
    p.add_argument("--export-sparse",action="store_true",help="Also export SciPy NPZ matrices; may require substantial RAM")
    p.add_argument("--batch-size",type=int,default=10000)
    a=p.parse_args()
    if a.batch_size<1: p.error("--batch-size must be positive")
    meta=DatasetMetadata(a.dataset_id,a.species,a.modality,a.scale,a.source_url,a.license,a.citation,a.sample,a.release,a.notes)
    mapping=json.loads(Path(a.polarity_map).read_text(encoding="utf-8")) if a.polarity_map else None
    atlas=load_atlas_mapping(a.atlas_map) if a.atlas_map else None
    result=build_connectome_streaming(
        iter_records(a.input,a.format),meta,a.output,pre_field=a.pre_field,post_field=a.post_field,
        polarity_field=a.polarity_field,synapse_id_field=a.synapse_id_field,
        weight_field=a.weight_field,polarity_mapping=mapping,atlas_mapping=atlas,
        input_path=a.input,export_sparse=a.export_sparse,batch_size=a.batch_size)
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
