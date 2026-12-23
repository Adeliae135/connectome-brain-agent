"""Bounded human DANDI Patch-seq pilot: acquisition, provenance and waveform inspection.

Never touches the separate mouse Allen acquisition path. This cohort has
already been inspected and is exploratory, not an independent fit/test split.
The public report contains only aggregate results and source asset/sweep IDs,
not raw voltages or clinical/demographic subject metadata.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler

import numpy as np

API = "https://api.dandiarchive.org/api"
ALLOWED_HOSTS = {"api.dandiarchive.org", "dandiarchive.s3.amazonaws.com"}
COHORT = Path(__file__).with_name("cohort.json")
MAX_ASSET_BYTES = 40_000_000
MAX_TOTAL_BYTES = 128_000_000
MAX_SAMPLES = 2_000_000
MAX_SWEEPS = 512
HUMAN_SPECIES_ID = "http://purl.obolibrary.org/obo/NCBITaxon_9606"
HUMAN_SPECIES = {"Homo sapiens", "Homo sapiens - Human"}

def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _safe_url(url, hosts=ALLOWED_HOSTS):
    p = urlsplit(url)
    _require(p.scheme == "https" and p.hostname in hosts and not p.username
             and not p.password and p.port in (None,443) and not p.fragment,
             "unexpected data service URL")
    return url


class _RestrictedRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _safe_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url):
    return build_opener(_RestrictedRedirect()).open(_safe_url(url), timeout=60)


def _read_json(url):
    _safe_url(url, {"api.dandiarchive.org"})
    with _open(url) as response:
        _safe_url(response.geturl(), {"api.dandiarchive.org"})
        payload = response.read(8_000_001)
    _require(len(payload) <= 8_000_000, "metadata response exceeds byte limit")
    data = json.loads(payload)
    _require(isinstance(data,dict), "expected object metadata")
    return data


def _is_open(metadata):
    return any(x.get("status") == "dandi:OpenAccess" for x in metadata.get("access", []))


def _validate_cohort(c):
    _require(c.get("dataset_id") == "000288" and c.get("version") == "0.260825.1705"
             and c.get("doi") == "10.48324/dandi.000288/0.260825.1705",
             "unexpected human pilot release")
    _require(c.get("license")=="spdx:CC-BY-4.0"
             and c.get("cohort_role")=="exploratory_protocol_inspection_only",
             "invalid license or cohort role")
    _require(c.get("selection_seed")=="20261223-human-patchseq"
             and c.get("max_asset_bytes")==MAX_ASSET_BYTES
             and c.get("max_total_bytes")==MAX_TOTAL_BYTES,
             "unexpected pilot selection policy")
    assets = c["assets"]
    _require(isinstance(assets,list) and len(assets)==4, "expected four pinned assets")
    for a in assets:
        _require(re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", a["asset_id"])
                 is not None and re.fullmatch(r"[0-9a-f]{64}",a["sha256"]) is not None,
                 "invalid asset id or SHA-256")
        _require(type(a["bytes"]) is int and 0<a["bytes"]<=MAX_ASSET_BYTES,
                 "asset exceeds budget")
    _require(len({a["asset_id"] for a in assets})==4
             and sum(a["bytes"] for a in assets)<=MAX_TOTAL_BYTES,
             "duplicate assets or total byte budget exceeded")


def select_assets(rows, seed):
    # Public subject-path groups are used only to prevent repeat donors.
    # No trace or participant demographic information enters selection.
    groups = {}
    for a in rows:
        path, size = a["path"], a["size"]
        if not path.endswith(".nwb") or type(size) is not int or not 0<size<=MAX_ASSET_BYTES:
            continue
        group = path.split("/",1)[0]
        _require(group.startswith("sub-") and "/" in path, "unexpected subject path grouping")
        groups.setdefault(group,[]).append(a)
    ranked=sorted(groups,key=lambda g:hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
    return [min(groups[g],key=lambda a:(a["size"],a["path"])) for g in ranked[:4]]


def resolve_release(cohort):
    _validate_cohort(cohort)
    root=f"{API}/dandisets/{cohort['dataset_id']}/versions/{cohort['version']}"
    version=_read_json(root+"/")
    _require(version.get("identifier")=="DANDI:000288" and version.get("version")==cohort["version"]
             and version.get("doi")==cohort["doi"] and version.get("publishedBy")
             and version.get("license")==[cohort["license"]] and _is_open(version),
             "release identity, publication, open access or license mismatch")
    summary=version["assetsSummary"]
    _require({x.get("identifier") for x in summary["species"]}=={HUMAN_SPECIES_ID},
             "expected exclusively human release")
    items=_read_json(root+"/assets/?page_size=100")
    _require(items.get("next") is None and items.get("count")==len(items["results"])==36,
             "pinned asset inventory incomplete or changed")
    selection=select_assets(items["results"],cohort["selection_seed"])
    _require([(a["asset_id"],a["size"]) for a in selection] ==
             [(a["asset_id"],a["bytes"]) for a in cohort["assets"]],
             "predeclared selection does not match published asset inventory")
    return version


def _file_digest(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def acquire_asset(asset, directory):
    # Re-verify each asset against provider metadata; use only public S3 data.
    meta=_read_json(f"{API}/assets/{asset['asset_id']}/")
    _require(_is_open(meta) and meta.get("contentSize")==asset["bytes"]
             and meta.get("digest",{}).get("dandi:sha2-256")==asset["sha256"]
             and meta.get("encodingFormat")=="application/x-nwb",
             "asset metadata or digest mismatch")
    urls=[u for u in meta["contentUrl"] if urlsplit(u).hostname=="dandiarchive.s3.amazonaws.com"]
    _require(len(urls)==1, "expected one public S3 content URL")
    url=_safe_url(urls[0],{"dandiarchive.s3.amazonaws.com"})
    path=directory/(asset["asset_id"]+".nwb")
    if path.exists():
        _require(path.is_file() and path.stat().st_size==asset["bytes"]
                 and _file_digest(path)==asset["sha256"], "existing NWB differs from pinned asset")
        return path
    part=path.with_suffix(".nwb.part")
    count=0
    digest=hashlib.sha256()
    # Exclusive temporary file: never overwrite an unverified cached asset.
    with part.open("xb") as out:
        try:
            with _open(url) as response:
                _safe_url(response.geturl(),{"dandiarchive.s3.amazonaws.com"})
                while True:
                    chunk=response.read(1024*1024)
                    if not chunk:
                        break
                    count+=len(chunk)
                    _require(count<=asset["bytes"],"download exceeds pinned asset size")
                    digest.update(chunk)
                    out.write(chunk)
            _require(count==asset["bytes"] and digest.hexdigest()==asset["sha256"],
                     "download size or SHA-256 mismatch")
        except BaseException:
            out.close()
            part.unlink(missing_ok=True)
            raise
    part.rename(path)
    return path


def _series_by_sweep(values):
    _require(len(values)<=MAX_SWEEPS,"too many sweeps in bounded pilot file")
    result={}
    for series in values:
        number=series.sweep_number
        _require(isinstance(number,(int,np.integer)) and not isinstance(number,(bool,np.bool_))
                 and number>=0 and int(number) not in result,"missing or duplicate sweep id")
        result[int(number)]=series
    return result


def physical(series):
    shape=series.data.shape
    _require(len(shape)==1 and 0<shape[0]<=MAX_SAMPLES,"invalid or oversized sweep shape")
    scale,offset=float(series.conversion),float(series.offset)
    _require(math.isfinite(scale) and scale!=0 and math.isfinite(offset),"invalid physical conversion")
    values=np.asarray(series.data[:],dtype=np.float64)*scale+offset
    _require(values.shape==shape and np.isfinite(values).all(),"nonfinite sweep")
    return values


def paired_arrays(response, stimulus):
    rt,st=type(response).__name__,type(stimulus).__name__
    pair=(rt,st,response.unit,stimulus.unit)
    _require(pair in {
        ("CurrentClampSeries","CurrentClampStimulusSeries","volts","amperes"),
        ("VoltageClampSeries","VoltageClampStimulusSeries","amperes","volts")},
        "mismatched clamp types or SI units")
    _require(response.sweep_number==stimulus.sweep_number
             and response.electrode is stimulus.electrode
             and response.stimulus_description==stimulus.stimulus_description,
             "mismatched sweep/electrode/protocol")
    rate=float(response.rate)
    start=float(response.starting_time)
    _require(math.isfinite(rate) and 0<rate<=1_000_000 and rate==float(stimulus.rate)
             and math.isfinite(start) and start==float(stimulus.starting_time),
             "mismatched time axes")
    a,b=physical(response),physical(stimulus)
    _require(a.shape==b.shape,"response and stimulus lengths differ")
    return a,b,rate,rt


def square_main_pulse(current_pA, rate):
    """Conservative waveform-only candidate, not official protocol labeling.

    Permit up to three preceding flat test pulses <=50 ms, with >=100 ms
    quiet baseline before/after the main >=200 ms rectangular step. The
    initial 2 ms establish the holding level, corroborated by those longer
    quiet intervals; early test pulses may begin after 5 ms. Reject
    ramps, multiple sustained steps and post-main excursions; preserve exact
    native sample indices and a measured holding-current baseline.
    """
    x=np.asarray(current_pA,dtype=np.float64)
    _require(x.ndim==1 and x.size>0 and np.isfinite(x).all()
             and math.isfinite(rate) and rate>0,"invalid current samples")
    edge=max(1,math.ceil(.002*rate))
    quiet=max(1,math.ceil(.100*rate))
    if x.size<2*quiet+math.ceil(.200*rate):
        return {"status":"too_short"}
    baseline=float(np.median(x[:edge]))
    active=np.abs(x-baseline)>1.
    if active[:edge].any():
        return {"status":"unstable_initial_baseline"}
    changes=np.flatnonzero(np.diff(active.astype(np.int8),prepend=0,append=0))
    if not len(changes):
        return {"status":"no_distinct_step"}
    runs=changes.reshape(-1,2)
    long=[(int(a),int(b)) for a,b in runs if b-a>=math.ceil(.200*rate)]
    if len(long)!=1:
        return {"status":"not_one_sustained_step"}
    start,end=long[0]
    other=[(int(a),int(b)) for a,b in runs if (int(a),int(b))!=(start,end)]
    if len(other)>3 or any(b>start or b-a>math.floor(.050*rate) for a,b in other):
        return {"status":"unqualified_secondary_excursions"}
    previous_end=max((b for a,b in other),default=0)
    if start-previous_end<quiet or x.size-end<quiet:
        return {"status":"insufficient_baseline"}
    for a,b in [(start,end),*other]:
        level=float(np.median(x[a:b]))
        if np.max(np.abs(x[a:b]-level))>1.:
            return {"status":"nonflat_step"}
    main=float(np.median(x[start:end]))
    return {"status":"candidate","start_sample":start,"end_sample_exclusive":end,
            "duration_s":(end-start)/rate,"holding_current_pA":baseline,
            "step_pA":main-baseline,"preceding_test_pulses":len(other)}


def inspect_file(path,asset):
    from pynwb import NWBHDF5IO
    _require(path.stat().st_size==asset["bytes"] and _file_digest(path)==asset["sha256"],
             "NWB checksum mismatch before read")
    counts=Counter()
    reasons=Counter()
    protocols=Counter()
    candidates=[]
    paired_samples=0
    with NWBHDF5IO(str(path),"r",load_namespaces=True) as io:
        nwb=io.read()
        _require(nwb.subject is not None and nwb.subject.species in HUMAN_SPECIES,
                 "expected explicitly human NWB specimen")
        responses=_series_by_sweep(list(nwb.acquisition.values()))
        stimuli=_series_by_sweep(list(nwb.stimulus.values()))
        _require(bool(responses) and responses.keys()==stimuli.keys(),"unpaired sweep inventory")
        for number in sorted(responses):
            response,stimulus=responses[number],stimuli[number]
            a,b,rate,kind=paired_arrays(response,stimulus)
            counts[kind]+=1
            paired_samples+=len(a)
            protocols[(kind,str(response.stimulus_description))]+=1
            if kind=="CurrentClampSeries":
                pulse=square_main_pulse(b*1e12,rate)
                reasons[pulse["status"]]+=1
                if pulse["status"]=="candidate":
                    candidates.append({"sweep_number":number,"rate_hz":rate,
                                       "samples":len(a),"protocol":str(response.stimulus_description),
                                       **pulse})
    return {"asset_id":asset["asset_id"],"bytes":asset["bytes"],"sha256":asset["sha256"],
            "species":"Homo sapiens","current_clamp_pairs":counts["CurrentClampSeries"],
            "voltage_clamp_pairs":counts["VoltageClampSeries"],"paired_samples":paired_samples,
            "candidate_count":len(candidates),"waveform_classification_counts":dict(reasons),
            "protocol_counts":[{"kind":k[0],"protocol":k[1],"count":v} for k,v in sorted(protocols.items())],
            "candidate_windows":candidates}


def run(directory):
    cohort=json.loads(COHORT.read_text(encoding="utf-8"))
    version=resolve_release(cohort)
    directory.mkdir(parents=True,exist_ok=True)
    results=[inspect_file(acquire_asset(a,directory),a) for a in cohort["assets"]]
    import pynwb
    fields=("bytes","current_clamp_pairs","voltage_clamp_pairs","paired_samples","candidate_count")
    return {"dataset_id":"DANDI:"+cohort["dataset_id"],"version":cohort["version"],
            "doi":cohort["doi"],"license":cohort["license"],"citation":version["citation"],
            "cohort_role":cohort["cohort_role"],"verified_at":datetime.now(timezone.utc).isoformat(),
            "pynwb":pynwb.__version__,"source_asset_count":36,"selected_distinct_subject_groups":4,
            "files":results,"totals":{k:sum(r[k] for r in results) for k in fields},
            "limitations":["Four exploratory cells, not an independent held-out cohort.",
                           "Waveform candidates are engineering classifications, not provider-verified Long Square labels.",
                           "No raw traces, transcriptomic/morphology data, or unrelated subject details in this report.",
                           "No fitted parameter or model promotion. New untouched donor groups required for independent evaluation."]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cache-dir",type=Path,help="Optional explicitly selected local NWB cache; defaults to temporary")
    args=parser.parse_args()
    if args.cache_dir is None:
        with tempfile.TemporaryDirectory(prefix="human-patchseq-") as d:
            report=run(Path(d))
    else:
        report=run(args.cache_dir)
    report_json=json.dumps(report,indent=2,allow_nan=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(report_json+"\n",encoding="utf-8")
    print(json.dumps({"dataset_id":report["dataset_id"],"version":report["version"],"totals":report["totals"]},indent=2))


if __name__=="__main__":
    main()
