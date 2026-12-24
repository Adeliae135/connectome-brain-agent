"""Metadata-only selection of a public Allen synaptic physiology SQLite release."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from urllib.parse import urlencode,urlsplit,quote
from urllib.request import Request,build_opener,HTTPRedirectHandler
import xml.etree.ElementTree as ET

from data.empirical.human_patchseq.acquire import _require

HOST="allen-synphys.s3.us-west-2.amazonaws.com"
BASE=f"https://{HOST}"
MAX_DATABASE_BYTES=240_000_000
MAX_METADATA_BYTES=2_000_000
MAX_KEYS=1000
PATTERN=re.compile(r"(?:^|/)synphys_r(\d+(?:\.\d+)+)(?:_(\d{4}-\d{2}-\d{2}))?_small\.sqlite$")
ETAG=re.compile(r'"[0-9a-f]{32}(?:-[1-9]\d*)?"')
NS={"s":"http://s3.amazonaws.com/doc/2006-03-01/"}


def safe_url(url):
    p=urlsplit(url)
    _require(p.scheme=="https" and p.hostname==HOST and p.port in (None,443)
             and not p.username and not p.password and not p.fragment,"unexpected public S3 URL")
    return url


class NoOtherHost(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        safe_url(newurl)
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def opener():
    return build_opener(NoOtherHost())


def list_objects():
    url=BASE+"/?"+urlencode({"list-type":"2","max-keys":MAX_KEYS})
    with opener().open(safe_url(url),timeout=45) as response:
        safe_url(response.geturl())
        payload=response.read(MAX_METADATA_BYTES+1)
    _require(len(payload)<=MAX_METADATA_BYTES and b"<!DOCTYPE" not in payload.upper()
             and b"<!ENTITY" not in payload.upper(),"invalid inventory XML")
    root=ET.fromstring(payload)
    _require(root.findtext("s:Name",namespaces=NS)=="allen-synphys"
             and root.findtext("s:IsTruncated",namespaces=NS)=="false",
             "wrong or truncated public bucket listing")
    rows=[]
    for obj in root.findall("s:Contents",NS):
        rows.append({"key":obj.findtext("s:Key",namespaces=NS),
                     "bytes":int(obj.findtext("s:Size",namespaces=NS)),
                     "etag":obj.findtext("s:ETag",namespaces=NS),
                     "last_modified":obj.findtext("s:LastModified",namespaces=NS)})
    _require(len(rows)<=MAX_KEYS and len({r["key"] for r in rows})==len(rows),
             "inventory exceeds cap or contains duplicate keys")
    return rows


def small_versions(rows):
    files=[]
    for row in rows:
        key=row["key"]
        _require(isinstance(key,str) and len(key)<=1024,"unexpected bucket object key")
        m=PATTERN.search(key)
        if not m:
            continue
        _require(all(part not in ("",".","..") for part in key.split("/"))
                 and type(row["bytes"]) is int and row["bytes"]>0 and isinstance(row["etag"],str)
                 and ETAG.fullmatch(row["etag"]) and isinstance(row["last_modified"],str),
                 "invalid database listing metadata")
        files.append({**row,"release_version":m.group(1),"release_date":m.group(2)})
    return sorted(files,key=lambda x:(tuple(map(int,x["release_version"].split("."))),
                   x["release_date"] or "",x["last_modified"],x["key"]),reverse=True)


def select(rows):
    versions=small_versions(rows)
    # Use the latest bounded small release; never fetch a medium/full database.
    return versions,next((r for r in versions if r["bytes"]<=MAX_DATABASE_BYTES),None)


def head_matches(pin):
    url=BASE+"/"+quote(pin["key"],safe="/")
    with opener().open(Request(safe_url(url),method="HEAD"),timeout=45) as response:
        safe_url(response.geturl())
        _require(response.status==200 and response.headers.get("Content-Length")==str(pin["bytes"])
                 and response.headers.get("ETag")==pin["etag"]
                 and response.headers.get("Content-Encoding","identity")=="identity",
                 "database HEAD differs from public listing")


def discover():
    rows=list_objects()
    versions,pin=select(rows)
    if pin is not None:
        head_matches(pin)
    return {"source":"Allen Institute Synaptic Physiology public S3 database",
            "bucket":"allen-synphys","region":"us-west-2",
            "license_scope":"Allen Institute Terms of Use: noncommercial research only",
            "license_url":"https://alleninstitute.org/legal/terms-of-use",
            "source_documentation":"https://aisynphys.readthedocs.io/en/current-release/database_access.html",
            "listed_objects":len(rows),"small_database_versions":versions,"selected_database":pin,
            "max_database_bytes":MAX_DATABASE_BYTES,"database_bytes_downloaded":0,
            "status":"metadata_pin_ready" if pin else "no_bounded_small_database",
            "limitations":[
                "Provider ETag is an object identity validator and may be multipart, not an independently verified SHA-256.",
                "Metadata only, no SQLite bytes, patient data, or synaptic records read.",
                "Future noncommercial research use only, attribution, aggregate output, separate human and mouse; no model weight promotion or commercial redistribution.",
            ]}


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
