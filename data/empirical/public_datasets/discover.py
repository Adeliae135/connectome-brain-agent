"""Bounded, metadata-only discovery of public DANDI neuroscience datasets.

This module queries public DANDI Archive read endpoints. It does not enumerate
or download asset payloads, fetch NWB/Zarr content, or modify the brain-data
registry. Reports are discovery evidence and must be reviewed before ingestion.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin, urlparse
from urllib.request import Request, urlopen

API_BASE = "https://api.dandiarchive.org/api/"
DEFAULT_QUERIES = (
    "connectome",
    "whole brain",
    "Neuropixels",
    "calcium imaging",
    "electrophysiology",
    "intracranial",
    "zebrafish",
    "Drosophila",
    "C. elegans",
    "human brain",
    "Patch-seq",
    "glia",
    "astrocytes",
    "optogenetics",
    "sensory coding",
    "motor planning",
    "hippocampal replay",
    "whole-brain imaging",
    "macaque",
    "microglia",
    "connectivity",
    "dendritic",
    "neurovascular",
    "working memory",
    "speech",
    "dopamine",
    "hippocampus",
    "motor cortex",
    "somatosensory",
    "olfaction",
    "visual cortex",
    "developmental",
    "cerebellum",
    "brainstem",
    "organoid",
    "primate",
    "rat",
    "zebrafish",
)
DEFAULT_DANDISET_IDS = (
    "000409",  # IBL Brain-wide Map
    "000402",  # MICrONS two-photon functional imaging
    "000363",  # Mesoscale Activity Map
    "001075",  # C. elegans neural signal propagation
    "000727",  # Drosophila locomotion
    "000055",  # AJILE12
    "001712",  # IBL Widefield
    "000728",  # Allen Visual Coding optical physiology
    "000026",  # Human brain cell census, Broca areas 44/45
    "000115",  # Rat hippocampal replay
    "000350",  # Zebrafish glia and behavioral-state switching
    "000559",  # Spontaneous behavior and striatal dopamine
    "000971",  # Dorsomedial striatal dopamine and compulsive behavior
    "000129",  # Macaque motor cortex reaching
    "000108",  # Human brain light-sheet tissue imaging
    "000015",  # Mouse motor cortex anticipatory activity
    "000013",  # Active touch, somatosensory layer 4
    "000010",  # Motor cortex planning and movement
    "000009",  # Frontal thalamocortical persistent activity
    "000007",  # Cortico-cerebellar motor planning loop
    "000006",  # Mouse ALM delay-response task
    "001687",  # Mouse whisker brainstem distance coding
    "001464",  # Human Patch-seq
    "001465",  # Macaque Patch-seq
    "001709",  # Allen OpenScope cross-species visual physiology
    "001568",  # Allen OpenScope cross-species electrophysiology
    "000337",  # Human neocortical Patch-seq
    "000288",  # Human Patch-seq
    "000228",  # Human Patch-seq
    "000209",  # Human Patch-seq
    "000142",  # Human neocortical Patch-seq
    "000769",  # Human Patch-seq
    "001625",  # Human Patch-seq
    "001933",  # Parkinsonian dopamine axon release sites
    "001754",  # Rat hippocampal place cells during space flight
    "001349",  # Developing mouse S1 GABAergic subnetworks
    "000624",  # Rat brainstem defensive facial reactions
    "001412",  # BRAIN CONNECTS LINC macaque and mouse
    "001847",  # Retrosplenial goal-directed sensorimotor transformation
    "000871",  # Predictive learning and somato-dendritic coupling
    "000020",  # Mouse visual cortex Patch-seq
    "000568",  # Hippocampal subthreshold dynamics by pulsed optogenetics
    "000981",  # C. elegans whole-brain chemosensory responses
    "000565",  # C. elegans neuroPAL and calcium imaging
    "000223",  # Paired spine calcium imaging and extracellular spiking
    "000465",  # Human multichannel intracranial brain mapping
    "000008",  # Mouse motor cortex transcriptomic cell types and physiology
    "000294",  # Single-neuron model fitting with patch clamp and HDMEA
    "001424",  # OpenScope predictive processing
    "001543",  # Neurovascular impulse response and neuromodulation
    "001172",  # Dual-color acetylcholine and calcium neocortical imaging
    "000044",  # Hippocampal sequence firing dynamics
    "001187",  # Human hippocampal persistent activity and memory formation
    "000043",  # Human, macaque and mouse L5 pyramidal physiology
    "000768",  # Non-human-primate Patch-seq
    "001753",  # Macaque Patch-seq BICAN/HMBA
    "001748",  # Mouse Patch-seq neuromodulation cohort
    "001534",  # Mouse Patch-seq neuromodulation cohort
    "001701",  # Entorhinal remote-location coding
    "001635",  # Stroke motor recovery circuits
    "000620",  # Macaque frontal multi-object working memory
    "000004",  # Human single-neuron declarative memory activity
    "000005",  # Thalamic and cortical somatosensory electrophysiology
    "000019",  # Human ECoG speech
    "000576",  # Human amygdala neurons and intracranial EEG
    "001453",  # Zebrafish and Danionella visuomotor circuits
    "001414",  # Astrocytic cAMP and cerebral blood flow
    "000674",  # Human and non-human-primate whole-brain volumetric imaging
    "000874",  # Infant brainstem multimodal imaging
    "001850",  # Brain organoid multimodal imaging
    "001751",  # Primate anterior insular microcircuits
    "000221",  # Midbrain-thalamus-cortex motor initiation
    "000296",  # Drosophila visual neural responses
    "000540",  # Behavioral state and motor output dynamics
    "001188",  # Long-term motor memory neural code
    "000978",  # Single-day W-track learning
    "000943",  # Grid-cell firing and path integration
    "000678",  # Pupil and movement during discrimination
)
USER_AGENT = "connectome-brain-agent-public-dataset-discovery/1.0"


class DandiAPIError(RuntimeError):
    """Raised when the public DANDI API returns unusable metadata."""


class DandiArchiveClient:
    """Small read-only DANDI API client with bounded pagination."""

    def __init__(
        self,
        *,
        base_url: str = API_BASE,
        timeout: float = 30.0,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.timeout = timeout
        self.opener = opener or urlopen
        parsed = urlparse(self.base_url)
        if parsed.scheme != "https" or parsed.hostname != "api.dandiarchive.org":
            raise ValueError("DANDI API base URL must use https://api.dandiarchive.org")

    def _get_json(self, url: str) -> Any:
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname != "api.dandiarchive.org":
            raise ValueError("Refusing to request a URL outside the official DANDI API")
        request = Request(url, headers={"Accept": "application/json", "User-Agent": USER_AGENT})
        try:
            with self.opener(request, timeout=self.timeout) as response:
                payload = response.read()
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise DandiAPIError(f"DANDI request failed for {url}: {exc}") from exc
        try:
            return json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DandiAPIError(f"DANDI returned invalid JSON for {url}") from exc

    @staticmethod
    def _results(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            values = payload.get("results")
            if isinstance(values, list):
                return [item for item in values if isinstance(item, dict)]
        return []

    def search_dandisets(
        self, query: str, *, max_pages: int = 2, page_size: int = 100
    ) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if max_pages < 1 or page_size < 1:
            raise ValueError("max_pages and page_size must be positive")
        found: list[dict[str, Any]] = []
        next_url: str | None = self.base_url + "dandisets/?" + urlencode(
            {"search": query, "page": 1, "page_size": page_size}
        )
        pages = 0
        while next_url and pages < max_pages:
            payload = self._get_json(next_url)
            found.extend(self._results(payload))
            pages += 1
            if isinstance(payload, dict) and payload.get("next"):
                next_url = urljoin(next_url, str(payload["next"]))
                parsed = urlparse(next_url)
                if parsed.hostname != "api.dandiarchive.org" or parsed.scheme != "https":
                    raise DandiAPIError("DANDI pagination returned an untrusted next URL")
            else:
                next_url = None
        return found

    def get_dandiset(self, dandiset_id: str) -> dict[str, Any]:
        identifier = str(dandiset_id).strip()
        if len(identifier) != 6 or not identifier.isdigit():
            raise ValueError(f"Invalid Dandiset identifier: {dandiset_id!r}")

        detail_url = urljoin(self.base_url, f"dandisets/{identifier}/")
        detail = self._get_json(detail_url)
        if not isinstance(detail, dict):
            raise DandiAPIError(f"DANDI detail for {identifier} was not an object")

        version = (
            detail.get("most_recent_published_version")
            or detail.get("most_recent_version")
            or detail.get("version")
        )
        if isinstance(version, dict):
            version = version.get("version")
        version_detail: dict[str, Any] = {}
        if version:
            version_url = urljoin(
                self.base_url, f"dandisets/{identifier}/versions/{version}/"
            )
            value = self._get_json(version_url)
            if isinstance(value, dict):
                version_detail = value
        else:
            versions_url = urljoin(self.base_url, f"dandisets/{identifier}/versions/")
            versions_payload = self._get_json(versions_url)
            versions = self._results(versions_payload)
            published = [
                item for item in versions
                if str(item.get("status", "")).lower() in {"published", "valid"}
            ]
            candidates = published or versions
            if candidates:
                selected = candidates[0]
                version = selected.get("version")
                if version:
                    version_url = urljoin(
                        self.base_url, f"dandisets/{identifier}/versions/{version}/"
                    )
                    value = self._get_json(version_url)
                    if isinstance(value, dict):
                        version_detail = value

        metadata = version_detail.get("metadata") or detail.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {}
        license_value = metadata.get("license") or detail.get("license")
        if isinstance(license_value, list):
            license_value = [str(item) for item in license_value]
        elif license_value is not None:
            license_value = str(license_value)

        return {
            "dandiset_id": identifier,
            "name": (
                metadata.get("name")
                or detail.get("name")
                or detail.get("identifier")
                or f"Dandiset {identifier}"
            ),
            "description": metadata.get("description") or detail.get("description"),
            "version": version,
            "version_status": version_detail.get("status"),
            "asset_count": (
                version_detail.get("asset_count")
                if version_detail.get("asset_count") is not None
                else detail.get("asset_count")
            ),
            "size": (
                version_detail.get("size")
                if version_detail.get("size") is not None
                else detail.get("size")
            ),
            "license": license_value,
            "species": metadata.get("species") or [],
            "study_target": metadata.get("studyTarget") or metadata.get("study_target"),
            "modified": version_detail.get("modified") or detail.get("modified"),
            "metadata_url": detail_url,
            "version_url": (
                urljoin(self.base_url, f"dandisets/{identifier}/versions/{version}/")
                if version else None
            ),
            "metadata_only": True,
            "asset_payloads_downloaded": False,
        }


def discover(
    client: DandiArchiveClient,
    *,
    queries: tuple[str, ...] = DEFAULT_QUERIES,
    dandiset_ids: tuple[str, ...] = DEFAULT_DANDISET_IDS,
    max_pages: int = 2,
    page_size: int = 100,
    max_candidates: int = 200,
) -> dict[str, Any]:
    """Search catalog metadata and resolve a bounded set of candidate records."""
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")
    candidates: dict[str, dict[str, Any]] = {
        str(identifier).zfill(6): {"identifier": str(identifier).zfill(6)}
        for identifier in dandiset_ids
    }
    query_counts: dict[str, int] = {}
    errors: list[dict[str, str]] = []

    for query in queries:
        try:
            rows = client.search_dandisets(query, max_pages=max_pages, page_size=page_size)
            query_counts[query] = len(rows)
            for row in rows:
                identifier = row.get("identifier") or row.get("dandiset_id")
                if identifier is not None:
                    candidates[str(identifier).zfill(6)] = row
        except (DandiAPIError, ValueError) as exc:
            errors.append({"source": "search", "query": query, "error": str(exc)})

    discovered_candidate_count = len(candidates)
    selected_ids = list(candidates)[:max_candidates]
    truncated_candidate_count = max(0, discovered_candidate_count - len(selected_ids))

    records: list[dict[str, Any]] = []
    for identifier in selected_ids:
        try:
            records.append(client.get_dandiset(identifier))
        except (DandiAPIError, ValueError) as exc:
            errors.append({"source": "dandiset", "dandiset_id": identifier, "error": str(exc)})

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "DANDI Archive public read API",
        "operation": "metadata_only_no_asset_download",
        "search_queries": list(queries),
        "query_result_counts": query_counts,
        "requested_seed_ids": list(dandiset_ids),
        "max_pages_per_query": max_pages,
        "page_size": page_size,
        "discovered_candidate_count": discovered_candidate_count,
        "candidate_limit": max_candidates,
        "truncated_candidate_count": truncated_candidate_count,
        "candidate_count": len(selected_ids),
        "resolved_count": len(records),
        "records": records,
        "errors": errors,
        "limitations": [
            "Search results depend on DANDI API indexing and query semantics; this is not a complete census.",
            "Asset files and NWB/Zarr payloads are not enumerated or downloaded.",
            "Asset counts, sizes, species and license fields may be absent or version-dependent.",
            "Verify each dataset version's license, consent, access restrictions and intended reuse before ingestion or model training.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Discover DANDI neuroscience datasets using bounded metadata-only API requests."
    )
    parser.add_argument("--query", action="append", dest="queries")
    parser.add_argument("--dandiset-id", action="append", dest="dandiset_ids")
    parser.add_argument("--max-pages", type=int, default=2)
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--max-candidates", type=int, default=200)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-search", action="store_true")
    args = parser.parse_args(argv)

    if args.max_pages < 1 or args.page_size < 1 or args.max_candidates < 1 or args.timeout <= 0:
        parser.error("--max-pages, --page-size, --max-candidates and --timeout must be positive")

    queries = tuple(args.queries) if args.queries else (() if args.skip_search else DEFAULT_QUERIES)
    dandiset_ids = tuple(args.dandiset_ids) if args.dandiset_ids else DEFAULT_DANDISET_IDS
    report = discover(
        DandiArchiveClient(timeout=args.timeout),
        queries=queries,
        dandiset_ids=dandiset_ids,
        max_pages=args.max_pages,
        page_size=args.page_size,
        max_candidates=args.max_candidates,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0 if report["resolved_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
