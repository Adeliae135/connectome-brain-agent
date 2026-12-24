"""Audit the provider's official public synphys release manifest; no DB bytes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit,quote
from urllib.request import Request,build_opener,HTTPRedirectHandler
from urllib.error import HTTPError

from data.empirical.human_patchseq.acquire import _require

HOST="allen-synphys.s3-us-west-2.amazonaws.com"
BASE=f"https://{HOST}"
MANIFEST="https://raw.githubusercontent.com/AllenInstitute/aisynphys/download_urls/download_urls.json"
MAX_DATABASE_BYTES=240_000_000
MAX_METADATA_BYTES=1_000_000
PATTERN=re.compile(r"synphys_r(\d+\.\d+)(?:_(\d{4}-\d{2}-\d{2}))?_small\.sqlite")
ETAG=re.compile(r'"[0-9a-f]{32}(?:-[1-9]\d*)?"')


def safe_url(url,host):
    p=urlsplit(url)
    _require(p.scheme=="https" and p.hostname==host and p.port in (None,443)
             and not p.username and not p.password and not p.fragment and not p.query,
             "unexpected metadata URL")
    return url


class SameHost(HTTPRedirectHandler):
    def __init__(self,host):
        self.host=host
        super().__init__()

    def redirect_request(self,req,fp,code,msg,headers,newurl):
        safe_url(newurl,self.host)
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def read_manifest():
    with build_opener(SameHost("raw.githubusercontent.com")).open(
            safe_url(MANIFEST,"raw.githubusercontent.com"),timeout=45) as response:
        _require(response.geturl()==MANIFEST,"manifest URL changed")
        payload=response.read(MAX_METADATA_BYTES+1)
    _require(len(payload)<=MAX_METADATA_BYTES,"manifest exceeds byte limit")
    return json.loads(payload),hashlib.sha256(payload).hexdigest()


def small_versions(meta):
    _require(isinstance(meta,dict) and meta.get("default_url_path")==BASE,
             "unexpected official object prefix")
    records=meta["databases"]
    _require(isinstance(records,list) and 0<len(records)<=100,"unexpected release manifest size")
    versions=[]
    for row in records:
        key=row.get("file")
        _require(isinstance(key,str),"missing manifest filename")
        m=PATTERN.fullmatch(key)
        if m is None:
            continue
        schema=row.get("schema_version")
        _require(isinstance(schema,str) and schema.isdecimal(),"invalid database schema version")
        versions.append({"key":key,"release_version":m.group(1),"release_date":m.group(2),
                         "schema_version":schema})
    _require(len({v["key"] for v in versions})==len(versions),"duplicate database versions")
    return sorted(versions,key=lambda x:(tuple(map(int,x["release_version"].split("."))),
                  x["release_date"] or ""),reverse=True)


def head_metadata(pin):
    url=BASE+"/"+quote(pin["key"],safe="")
    with build_opener(SameHost(HOST)).open(Request(safe_url(url,HOST),method="HEAD"),timeout=45) as response:
        _require(response.geturl()==url and response.status==200
                 and response.headers.get("Content-Encoding","identity")=="identity",
                 "unexpected database HEAD metadata")
        size=int(response.headers.get("Content-Length","0"))
        etag=response.headers.get("ETag")
        modified=response.headers.get("Last-Modified")
        _require(size>0 and isinstance(etag,str) and ETAG.fullmatch(etag)
                 and isinstance(modified,str) and bool(modified),"missing database size/ETag/modified metadata")
        return {**pin,"bytes":size,"etag":etag,"last_modified":modified,"url":url}


def discover():
    meta,digest=read_manifest()
    versions=small_versions(meta)
    report={"source":"Allen Institute Synaptic Physiology public database",
            "bucket":"allen-synphys","region":"us-west-2",
            "license_scope":"Allen Institute Terms of Use: noncommercial research only",
            "license_url":"https://alleninstitute.org/legal/terms-of-use",
            "source_documentation":"https://aisynphys.readthedocs.io/en/current-release/database_access.html",
            "official_release_manifest":MANIFEST,"manifest_sha256":digest,
            "previous_unsigned_bucket_list_status":"http_403_forbidden",
            "small_database_versions":versions,"selected_database":None,
            "max_database_bytes":MAX_DATABASE_BYTES,"database_bytes_downloaded":0,
            "limitations":[
                "Provider ETag is an object identity validator and may be multipart, not an independently verified SHA-256.",
                "No retry of denied bucket listing, credentials, or alternate object host.",
                "Metadata only, no SQLite bytes, patient data, or synaptic records read.",
                "Future noncommercial research use only, attribution, aggregate output, separate species; no model weight promotion or commercial redistribution.",
            ]}
    if not versions:
        return {**report,"status":"no_published_small_database"}
    # Only the first published stable small candidate is checked; no access fallback.
    try:
        pin=head_metadata(versions[0])
    except HTTPError as exc:
        return {**report,"status":"published_object_metadata_unavailable","http_status":exc.code}
    if pin["bytes"]>MAX_DATABASE_BYTES:
        return {**report,"status":"latest_small_database_over_budget","latest_object_metadata":pin}
    return {**report,"status":"metadata_pin_ready","selected_database":pin}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    report=discover()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
