"""Audit a published Figshare replay-analysis dataset, metadata only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler

from data.empirical.human_patchseq.acquire import _require

ARTICLE = 24919590
VERSION = 1
DOI = "10.6084/m9.figshare.24919590.v1"
API = "https://api.figshare.com/v2"
URL = f"{API}/articles/{ARTICLE}/versions/{VERSION}"
MAX_ASSET = 80_000_000
MAX_TOTAL = 160_000_000
MAX_PINS = 3
MAX_FILES = 500
MD5 = re.compile(r"[0-9a-f]{32}")
SUFFIXES = {".mat", ".csv", ".tsv", ".json", ".npz", ".h5", ".hdf5", ".zip"}


def safe_api(url):
    p = urlsplit(url)
    _require(p.scheme == "https" and p.hostname == "api.figshare.com"
             and not p.username and not p.password and p.port in (None, 443)
             and not p.query and not p.fragment and p.path.startswith("/v2/articles/"),
             "unexpected Figshare metadata URL")
    return url


class MetadataRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        safe_api(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read_json(url):
    with build_opener(MetadataRedirect()).open(safe_api(url), timeout=45) as response:
        safe_api(response.geturl())
        payload = response.read(4_000_001)
    _require(len(payload) <= 4_000_000, "metadata response exceeds cap")
    return json.loads(payload)


def license_label(meta):
    lic = meta.get("license") or {}
    u = urlsplit(lic.get("url", ""))
    if u.scheme not in ("http", "https") or u.hostname != "creativecommons.org" or u.query or u.fragment:
        return None
    return {"/licenses/by/4.0": "CC-BY-4.0",
            "/publicdomain/zero/1.0": "CC0-1.0"}.get(u.path.rstrip("/"))


def normalize_files(files):
    _require(isinstance(files, list) and 0 < len(files) <= MAX_FILES, "invalid file inventory")
    output = []
    for item in files:
        fid, name, size = item.get("id"), item.get("name"), item.get("size")
        digest = item.get("computed_md5")
        supplied = item.get("supplied_md5")
        _require(type(fid) is int and fid > 0 and isinstance(name, str) and 0 < len(name) <= 255
                 and "/" not in name and chr(92) not in name and name not in (".", "..")
                 and all(ord(c) >= 32 for c in name) and type(size) is int and size > 0,
                 "invalid file identity, name or size")
        verified = isinstance(digest, str) and MD5.fullmatch(digest) is not None
        if supplied and supplied != digest:
            verified = False
        # No links/embedded external items. Only exact native file identity is recorded.
        if item.get("is_link_only") is not False:
            verified = False
        output.append({"file_id": fid, "name": name, "bytes": size,
                       "provider_md5": digest if verified else None,
                       "metadata_checksum_verified": verified})
    _require(len({x["file_id"] for x in output}) == len(output), "duplicate file identity")
    return sorted(output, key=lambda x: x["file_id"])


def select_files(files):
    def rank(p):
        name = p["name"].lower()
        relevant = any(k in name for k in ("rip", "replay", "swr", "neurofeedback", "decode"))
        return (not relevant, p["bytes"], p["file_id"])
    eligible = [p for p in files if p["metadata_checksum_verified"] and
                Path(p["name"]).suffix.lower() in SUFFIXES and p["bytes"] <= MAX_ASSET]
    selected, hashes, total = [], set(), 0
    for p in sorted(eligible, key=rank):
        if p["provider_md5"] in hashes or total + p["bytes"] > MAX_TOTAL:
            continue
        selected.append(p)
        hashes.add(p["provider_md5"])
        total += p["bytes"]
        if len(selected) == MAX_PINS:
            break
    return selected


def discover():
    meta = read_json(URL)
    report = {"article_id": ARTICLE, "version": VERSION, "doi": DOI,
              "raw_bytes_downloaded": 0, "max_asset_bytes": MAX_ASSET,
              "max_total_bytes": MAX_TOTAL, "max_pins": MAX_PINS, "pins": []}
    _require(isinstance(meta, dict), "expected public article version object")
    label = license_label(meta)
    if not (meta.get("id") == ARTICLE and meta.get("version") == VERSION
            and meta.get("doi", "").lower() == DOI and meta.get("published_date")
            and meta.get("is_public") is True and meta.get("is_embargoed") is False
            and meta.get("is_confidential") is False and meta.get("is_metadata_record") is False and label):
        return {**report, "status": "article_identity_license_or_access_unverified"}
    inventory = normalize_files(read_json(URL + "/files"))
    embedded = normalize_files(meta["files"])
    _require(inventory == embedded, "version file inventories differ")
    pins = select_files(inventory)
    return {**report, "license": label, "source_file_count": len(inventory),
            "source_bytes": sum(p["bytes"] for p in inventory), "inventory": inventory,
            "pins": pins, "planned_bytes": sum(p["bytes"] for p in pins),
            "status": "metadata_pins_ready" if pins else "no_bounded_verified_processed_files",
            "limitations": [
                "Author-processed data, not raw tetrode sample verification or a new replay event detector.",
                "Provider MD5 is an acquisition checksum, not a verified byte digest or cryptographic provenance.",
                "Selection based on metadata filename/size; actual format and scientific scope remain unverified.",
                "No archive extraction, data bytes, subjects or analyses accessed at this stage.",
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = discover()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
