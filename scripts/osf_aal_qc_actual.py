"""Prospective AAL tractography CSV integrity/QC; no network or raw publication.

Usage after authorized verified acquisition:
    python osf_aal_qc.py --manifest frozen.json --root /isolated/raw
Synthetic-only tests:
    python osf_aal_qc.py --test
"""
import argparse,csv,hashlib,io,json,math,re,unittest
from decimal import Decimal,InvalidOperation
from fractions import Fraction
from pathlib import Path

N=90
N_STREAM=5000
TOTAL=721570
MANIFEST_SHA256="eba194c35af0c72194357c670c8d4364e38caab9c5aa44a2d6b8fa720d83f43b"

def require(condition,message):
    if not condition:raise ValueError(message)

def verify_bytes(raw,pin):
    require(len(raw)==pin["size"],"source byte count mismatch")
    require(hashlib.sha256(raw).hexdigest()==pin["sha256"],"source SHA256 mismatch")
    require(hashlib.md5(raw,usedforsecurity=False).hexdigest()==pin["md5"],"source MD5 mismatch")
    return raw

def checked_manifest(m):
    require(m["source_id"]=="osf-yw5vf-human-aal-probabilistic-tractography","wrong source")
    require(m["license"]=="CC BY 4.0" and m["planned_total_bytes"]==TOTAL,"wrong source scope")
    require(len(m["files"])==11 and sum(f["size"] for f in m["files"])==TOTAL,"wrong file/byte cap")
    groups={}
    for f in m["files"]:
        require(type(f["size"]) is int and 0<f["size"]<=TOTAL and f["version"]==1,"invalid version/size")
        require(re.fullmatch("[a-f0-9]{64}",f["sha256"]) is not None
                and re.fullmatch("[a-f0-9]{32}",f["md5"]) is not None,"invalid file digest")
        group=f["group"];name=f["name"]
        if group=="normalized":
            match=re.fullmatch(r"(S00[1-5])\.csv",name);prefix="/structural_connectivity_matrices/"
        elif group=="counts":
            match=re.fullmatch(r"(S00[1-5])_rawcounts\.csv",name);prefix="/structural_connectivity_matrices_not_normalized/"
        elif group=="atlas_labels":
            match=re.fullmatch(r"(AAL_regions\.csv)",name);prefix="/"
        else:raise ValueError("unapproved data group")
        require(match is not None and f["path"]==prefix+name,"unapproved data path")
        require((group,match[1]) not in groups,"duplicate file identity")
        groups[group,match[1]]=f
    require(len(groups)==11 and len({f["file_id"] for f in groups.values()})==11,"incomplete or ambiguous pins")
    return groups

def read_verified(root,m):
    """All bytes must pass pins before any source content is parsed."""
    pins=checked_manifest(m);raws={}
    root=Path(root).resolve()
    for key,p in pins.items():
        path=(root/p["path"].lstrip("/")).resolve()
        require(root in path.parents,"file escapes isolated acquisition directory")
        with path.open("rb") as fp:raw=fp.read(p["size"]+1)
        raws[key]=verify_bytes(raw,p)
    return raws

def table(raw):
    try:text=raw.decode("utf-8-sig")
    except UnicodeDecodeError as e:raise ValueError("unsupported text encoding") from e
    # Article documents tab-separated matrices. Comma CSV is also admitted
    # only when a single consistent delimiter is present; no mixed guessing.
    require(not ("\t" in text and "," in text),"mixed table delimiters")
    delim="\t" if "\t" in text else ","
    try:rows=list(csv.reader(io.StringIO(text),delimiter=delim,strict=True))
    except csv.Error as e:raise ValueError("malformed text table") from e
    require(bool(rows) and all(rows) and all(len(r)==len(rows[0]) for r in rows),"ragged/empty rows")
    require(all(v.strip() for row in rows for v in row),"blank field")
    return rows

def matrix(raw,n=N,counts=False):
    rows=table(raw);require(len(rows)==n and len(rows[0])==n,"not expected square numeric matrix")
    def scalar(token):
        try:x=Decimal(token.strip())
        except InvalidOperation as e:raise ValueError("nonnumeric matrix field") from e
        require(x.is_finite() and x>=0,"invalid matrix value")
        # Bounded exact Decimal/Fraction arithmetic, fail closed on unsupported tokens.
        require(-40<=x.as_tuple().exponent<=40 and len(x.as_tuple().digits)<=80,"unsupported numeric precision")
        if counts:
            require(x<=2**63-1 and x==x.to_integral_value(),"noninteger or out-of-range streamline count")
            return int(x)
        require(x<=1,"per-target streamline proportion exceeds one")
        return x
    return [[scalar(v) for v in row] for row in rows]

def labels(raw,n=N):
    # The pinned AAL source declares this exact semicolon header.
    # Keep the old generic supported formats, but accept this separately
    # with strict explicit sequential source labels and no delimiter guess.
    text=raw.decode("utf-8-sig")
    if text.splitlines() and text.splitlines()[0]=="ROI number;ROI name":
        require("\t" not in text and "," not in text,"mixed AAL label delimiters")
        rows=list(csv.reader(io.StringIO(text),delimiter=";",strict=True))
        require(len(rows)==n+1 and rows[0]==["ROI number","ROI name"],"wrong AAL semicolon shape/header")
        require(all(len(row)==2 and row[0]==str(i) and row[1].strip() and re.search(r"[A-Za-z]",row[1])
                    for i,row in enumerate(rows[1:],1)),"noncanonical AAL source sequence")
        require(len({row[1] for row in rows[1:]})==n,"duplicate AAL names")
        return [tuple(row) for row in rows[1:]]
    rows=table(raw)
    # Source ordering is authoritative. Keep every record verbatim in table
    # order (CSV parsing only); no atlas remap or sorting. A simple optional
    # header is admitted only if every token is explicitly recognized.
    known={"index","id","roi","label","name","region","aal","aal_index","aal_id","aal_label","aal_name","region_name"}
    if len(rows)==n+1:
        require(all(x.strip().lower().replace(" ","_") in known for x in rows[0]),"unrecognized AAL header")
        rows=rows[1:]
    require(len(rows)==n,"not expected AAL row count")
    entries=[tuple(row) for row in rows]
    require(len(set(entries))==n,"duplicate AAL records")
    textual=[tuple(v for v in row if re.search(r"[A-Za-z]",v)) for row in rows]
    require(all(textual) and len(set(textual))==n,"missing/duplicate AAL textual designation")
    # Numeric source IDs may be atlas codes rather than positions. Preserve
    # those codes, do not fabricate sequential indices or validate anatomy.
    return entries

def asym(x):
    den=math.fsum((float(x[i][j])+float(x[j][i]))**2 for i in range(len(x)) for j in range(len(x)))
    num=math.fsum((float(x[i][j])-float(x[j][i]))**2 for i in range(len(x)) for j in range(len(x)))
    return math.sqrt(num/den) if den else None

def ceil(q):return -(-q.numerator//q.denominator)
def floor(q):return q.numerator//q.denominator

def row_denominator(probs,counts):
    """Test existence of a common 5000×positive-integer denominator.

    Use ±one last printed decimal unit per positive proportion, conservative
    for unknown rounding/truncation. The interval tests compatibility only;
    no claimed voxel count or proof of a streamline's biological direction.
    """
    require(len(probs)==len(counts),"mismatched row")
    lo,hi=1,None
    found=False
    for p,c in zip(probs,counts):
        require((p==0)==(c==0),"normalized/count zero-support mismatch")
        if c==0:continue
        found=True
        q=Fraction(p);unit=Fraction(10)**p.as_tuple().exponent
        high=min(Fraction(1),q+unit)
        low=max(Fraction(0),q-unit)
        lo=max(lo,ceil(Fraction(c,N_STREAM)/high))
        if low>0:
            bound=floor(Fraction(c,N_STREAM)/low)
            hi=bound if hi is None else min(hi,bound)
    if not found:return "all_zero_unidentifiable"
    require(hi is None or lo<=hi,"no common seed-voxel denominator within serialization interval")
    return "unique_candidate" if hi==lo else "multiple_candidates"

def validate_pair(p,c):
    n=len(p)
    require(len(c)==n and all(len(r)==n for r in p+c),"matrix shape mismatch")
    require(all(p[i][i]==0 and c[i][i]==0 for i in range(n)),"nonzero diagonal; no silent removal")
    rows={k:0 for k in ("all_zero_unidentifiable","unique_candidate","multiple_candidates")}
    for pr,cr in zip(p,c):rows[row_denominator(pr,cr)]+=1
    sums=[sum(row,Decimal(0)) for row in p]
    return {"rows":rows,"positive_entries":sum(v>0 for row in p for v in row),
            "normalized_asymmetry":asym(p),"count_asymmetry":asym(c),
            "normalized_min":float(min(v for row in p for v in row)),
            "normalized_max":float(max(v for row in p for v in row)),
            "row_sum_min":float(min(sums)),"row_sum_max":float(max(sums)),
            "rows_above_one":sum(v>1 for v in sums)}

def aggregate(stats):
    require(len(stats)==5,"incomplete pilot")
    def span(key):
        v=[s[key] for s in stats if s[key] is not None]
        return {"defined_count":len(v),"min":min(v) if v else None,"max":max(v) if v else None}
    return {"validated_pairs":len(stats),"source_order_label_records":N,
            "rows":{k:sum(s["rows"][k] for s in stats) for k in stats[0]["rows"]},
            "positive_entries":span("positive_entries"),"normalized_asymmetry":span("normalized_asymmetry"),
            "count_asymmetry":span("count_asymmetry"),"normalized_min":min(s["normalized_min"] for s in stats),
            "normalized_max":max(s["normalized_max"] for s in stats),
            "row_sum_min":min(s["row_sum_min"] for s in stats),"row_sum_max":max(s["row_sum_max"] for s in stats),
            "rows_above_one":sum(s["rows_above_one"] for s in stats),
            "shape_finite_nonnegative_range_diagonal_support_denominator_pass":True,
            "source_semantics":"row-seeded to column-visited streamline fraction; not axonal direction, synaptic weight, or causality",
            "atlas_order":"source label file order only; no independent anatomical localization",
            "clinical_or_demographic_records_read":0,"raw_matrices_published":False,"model_promotion":False}

def validate(root,manifest):
    raws=read_verified(root,manifest)
    # Validate exact source label table before interpreting any matrix index.
    labels(raws["atlas_labels","AAL_regions.csv"])
    stats=[]
    for stem in ("S001","S002","S003","S004","S005"):
        stats.append(validate_pair(matrix(raws["normalized",stem]),matrix(raws["counts",stem],counts=True)))
    return aggregate(stats)

class SyntheticQC(unittest.TestCase):
    def test_pinned_semicolon_labels(self):
        good=b"ROI number;ROI name\n1;Left Example\n2;Right Example\n"
        self.assertEqual(labels(good,n=2),[("1","Left Example"),("2","Right Example")])
        for bad in (good.replace(b"2;",b"1;"),good.replace(b";Right",b",Right"),good.replace(b"Right Example",b"Left Example")):
            with self.assertRaises(ValueError):labels(bad,n=2)

    def pair(self):
        # Row 1 denominator 5000, normalized row sum >1 is legitimate because
        # one streamline may visit multiple target ROIs. Row 2 all zero.
        p=matrix(b"0\t0.600000\t0.600000\n0\t0\t0\n0.100000\t0\t0\n",3)
        c=matrix(b"0\t3000\t3000\n0\t0\t0\n1000\t0\t0\n",3,True)
        return p,c
    def test_valid_mixed_zero_and_asymmetry(self):
        p,c=self.pair();out=validate_pair(p,c)
        self.assertEqual(out["rows"],{"all_zero_unidentifiable":1,"unique_candidate":2,"multiple_candidates":0})
        self.assertEqual(out["rows_above_one"],1)
        self.assertEqual(out["positive_entries"],3)
        self.assertGreater(out["normalized_asymmetry"],0)
        self.assertEqual(p[0][1],Decimal("0.600000"))
        self.assertEqual(p[1][0],Decimal(0))
    def test_zero_support_not_silently_repaired(self):
        p,c=self.pair();c[1][0]=1
        with self.assertRaises(ValueError):validate_pair(p,c)
    def test_incompatible_normalization(self):
        p,c=self.pair();c[0][2]=6000
        with self.assertRaises(ValueError):validate_pair(p,c)
    def test_mixed_precision_interval_and_unidentifiable(self):
        self.assertEqual(row_denominator([Decimal(0),Decimal("0.3333333333")],[0,5000]),"unique_candidate")
        self.assertEqual(row_denominator([Decimal(0),Decimal("0.1")],[0,5000]),"multiple_candidates")
        self.assertEqual(row_denominator([Decimal(0),Decimal("0")],[0,0]),"all_zero_unidentifiable")
    def test_range_shape_and_nonfinite(self):
        for bad in (b"0,1.01\n0,0\n",b"0,NaN\n0,0\n",b"0,-1\n0,0\n",b"0,0\n",b"0\t1,0\n0\t0\n"):
            with self.assertRaises(ValueError):matrix(bad,2)
        with self.assertRaises(ValueError):matrix(b"0,1.1\n0,0\n",2,True)
    def test_diagonal_not_silently_zeroed(self):
        p,c=self.pair();c[0][0]=1
        with self.assertRaises(ValueError):validate_pair(p,c)
    def test_label_order_and_unknown_header(self):
        self.assertEqual(labels(b"id\tname\n2002\tFrontal_B\n2001\tFrontal_A\n",2),
                         [("2002","Frontal_B"),("2001","Frontal_A")])
        for bad in (b"Header\tUnknown\n1\tA\n2\tB\n",b"1\tA\n2\tA\n",b"1\t2\n2\t3\n"):
            with self.assertRaises(ValueError):labels(bad,2)
    def test_digest_before_parse(self):
        raw=b"0\t0\n0\t0\n";pin={"size":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),
                               "md5":hashlib.md5(raw,usedforsecurity=False).hexdigest()}
        self.assertEqual(verify_bytes(raw,pin),raw)
        for corrupt in (raw+b"x",raw.replace(b"0",b"1",1)):
            with self.assertRaises(ValueError):verify_bytes(corrupt,pin)
    def test_aggregate_only_and_undefined_asymmetry(self):
        self.assertIsNone(asym([[0,0],[0,0]]))
        p,c=self.pair();out=aggregate([validate_pair(p,c)]*5)
        self.assertEqual(out["validated_pairs"],5)
        self.assertFalse(out["raw_matrices_published"])
        self.assertEqual(out["rows"]["all_zero_unidentifiable"],5)
        self.assertEqual(out["clinical_or_demographic_records_read"],0)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--test",action="store_true")
    parser.add_argument("--manifest",type=Path);parser.add_argument("--root",type=Path)
    args=parser.parse_args()
    if args.test:
        if args.manifest or args.root:raise SystemExit("synthetic-only tests use no files")
        unittest.main(argv=["osf_aal_qc"],verbosity=2)
    else:
        if not args.manifest or not args.root:raise SystemExit("require frozen manifest and isolated root")
        frozen=args.manifest.read_bytes()
        require(hashlib.sha256(frozen).hexdigest()==MANIFEST_SHA256,"frozen manifest digest mismatch")
        print(json.dumps(validate(args.root,json.loads(frozen)),sort_keys=True))
