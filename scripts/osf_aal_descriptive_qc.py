"""Report separately from the frozen failed exact-count semantic gate."""
import argparse,csv,hashlib,io,json
from decimal import Decimal
from pathlib import Path
from osf_aal_qc_actual import read_verified,labels,matrix,asym,MANIFEST_SHA256

def report(manifest_path,root):
    raw=manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MANIFEST_SHA256:
        raise ValueError("wrong frozen manifest")
    m=json.loads(raw)
    data=read_verified(root,m)
    labels(data['atlas_labels','AAL_regions.csv'])
    stats=[]; fmt=[]; distance=[]
    for k in sorted(k for k in data if k[0]=='normalized'):
        stem=k[1]
        x=matrix(data[k])
        stats.append({'dimension':len(x),'positions':len(x)**2,'nonzero':sum(v!=0 for row in x for v in row),'diagonal_nonzero':sum(x[i][i]!=0 for i in range(len(x))),'min':str(min(v for row in x for v in row)),'max':str(max(v for row in x for v in row)),'asymmetry':asym(x),'row_sum_min':str(min(sum(row) for row in x)),'row_sum_max':str(max(sum(row) for row in x))})
        rows=list(csv.reader(io.StringIO(data['counts',stem].decode('utf-8-sig'))))
        if len(rows)!=90 or any(len(row)!=90 for row in rows):
            raise ValueError("unexpected raw matrix shape")
        vals=[Decimal(v) for row in rows for v in row]
        finite=[v for v in vals if v.is_finite()]
        if not finite: raise ValueError("no finite raw values")
        fmt.append({'shape':[90,90],'values':len(vals),'nonfinite':len(vals)-len(finite),'negative':sum(v<0 for v in finite),'fractional':sum(v!=v.to_integral_value() for v in finite),'out_of_range':sum(v>2**63-1 for v in finite),'min':str(min(finite)),'max':str(max(finite))})
        errors=[abs(v-v.to_integral_value()) for v in finite]
        distance.append({'max_distance_to_integer':str(max(errors)),'fractional_above_1e-2':sum(e>Decimal('.01') for e in errors),'fractional_above_1e-1':sum(e>Decimal('.1') for e in errors),'fractional_gt_0':sum(e>0 for e in errors)})
    return {'rawcounts_descriptive':{'scope':'five source-verified raw Count matrices; numeric schema gate remains failed; no normalization or rounding','matrices':fmt,'integer_distance_diagnostic':distance},'normalized_only_descriptive':{'scope':'separate descriptive QC; exact source hashes, official atlas order, finite nonnegative 90x90 proportions in [0,1]; no rawcount equivalence, no biological validation','normalized_matrices':stats,'all_diagonals_zero':all(s['diagonal_nonzero']==0 for s in stats),'raw_count_gate_pass':False}}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(report(a.manifest,a.root),indent=2))
