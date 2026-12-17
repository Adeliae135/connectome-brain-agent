"""Import an atlas-level connectivity matrix without mislabelling it as synapses."""
import csv
import json
from pathlib import Path
import numpy as np

def import_region_matrix(matrix_path, labels_path, output_dir, *, dataset_id, species, modality, source_url, scale="macro"):
    if scale != "macro":
        raise ValueError("Region matrices are macro/meso data, not micro synapse graphs")
    matrix_path=Path(matrix_path); labels_path=Path(labels_path); out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    if matrix_path.suffix.lower()==".npy":
        matrix=np.load(matrix_path)
    else:
        matrix=np.loadtxt(matrix_path,delimiter=",",dtype=np.float32)
    with labels_path.open(encoding="utf-8-sig",newline="") as f:
        labels=list(csv.DictReader(f))
    if not labels:\n        raise ValueError("Atlas label file is empty")\n    if matrix.ndim!=2 or matrix.shape[0]!=matrix.shape[1] or matrix.shape[0]!=len(labels):
        raise ValueError("Matrix must be square and match the number of atlas label rows")
    if not np.isfinite(matrix).all():
        raise ValueError("Connectivity matrix contains NaN or infinite values")
    np.save(out/"region_connectivity.npy",matrix.astype(np.float32))
    (out/"region_index.json").write_text(json.dumps(
        {str(row["region_id"]):i for i,row in enumerate(labels)},indent=2),encoding="utf-8")
    with (out/"regions.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(labels[0].keys()))
        writer.writeheader(); writer.writerows(labels)
    manifest={"dataset_id":dataset_id,"species":species,"modality":modality,"scale":scale,
              "source_url":source_url,"region_count":len(labels),
              "limitations":["Region-level connectivity is not cell-level or synapse-level connectivity.",
                             "Directionality and sign must follow the source measurement protocol."]}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest
