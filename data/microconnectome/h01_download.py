"""Resumable, integrity-checked downloader for the public H01 C3 GCS export.

The downloader lists only objects below the configured prefix. It never downloads
the full release unless the caller explicitly opts in with --all.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterator

GCS_API = "https://storage.googleapis.com/storage/v1"
DEFAULT_BUCKET = "h01-release"
DEFAULT_PREFIX = "data/20210729/c3/synapses/exported/"
CHUNK_SIZE = 8 * 1024 * 1024


class DownloadError(RuntimeError):
    """Raised when a GCS listing or object download cannot be completed."""


def _request(url: str, *, headers: dict[str, str] | None = None,
             timeout: int = 60, opener: Callable | None = None):
    request = urllib.request.Request(url, headers=headers or {})
    return (opener or urllib.request.urlopen)(request, timeout=timeout)


def _json_request(url: str, *, timeout: int, retries: int,
                  opener: Callable | None) -> dict[str, Any]:
    last_error = None
    for attempt in range(retries + 1):
        try:
            with _request(url, timeout=timeout, opener=opener) as response:
                value = json.loads(response.read().decode("utf-8"))
            if not isinstance(value, dict):
                raise DownloadError(f"Unexpected JSON response from {url}")
            return value
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(min(30.0, (2 ** attempt) + random.random()))
    raise DownloadError(f"GCS request failed after {retries + 1} attempts: {url}: {last_error}")


def iter_gcs_objects(*, bucket: str = DEFAULT_BUCKET, prefix: str = DEFAULT_PREFIX,
                     page_size: int = 1000, timeout: int = 60, retries: int = 5,
                     opener: Callable | None = None) -> Iterator[dict[str, Any]]:
    """Yield every object under prefix, following all GCS page tokens."""
    if not bucket or not prefix:
        raise ValueError("bucket and prefix must be non-empty")
    if not 1 <= page_size <= 1000:
        raise ValueError("page_size must be between 1 and 1000")
    token = None
    while True:
        params = {"prefix": prefix, "maxResults": str(page_size)}
        if token:
            params["pageToken"] = token
        url = f"{GCS_API}/b/{urllib.parse.quote(bucket, safe='')}/o?{urllib.parse.urlencode(params)}"
        payload = _json_request(url, timeout=timeout, retries=retries, opener=opener)
        items = payload.get("items", [])
        if not isinstance(items, list):
            raise DownloadError("GCS object listing returned a non-list items field")
        for item in items:
            name = item.get("name")
            if not isinstance(name, str) or not name.startswith(prefix) or name == prefix or name.endswith("/"):
                continue
            yield item
        token = payload.get("nextPageToken")
        if not token:
            break


def _safe_object_path(root: Path, prefix: str, object_name: str) -> Path:
    relative = object_name[len(prefix):] if object_name.startswith(prefix) else object_name
    posix = PurePosixPath(relative)
    if not relative or posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        raise DownloadError(f"Unsafe GCS object name: {object_name!r}")
    destination = root.joinpath(*posix.parts)
    resolved_root = root.resolve()
    if resolved_root not in destination.resolve().parents:
        raise DownloadError(f"Object path escapes destination: {object_name!r}")
    return destination


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _md5_matches(path: Path, expected: str | None) -> bool:
    if not expected:
        return True
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return base64.b64encode(digest.digest()).decode("ascii") == expected


def _download_once(item: dict[str, Any], destination: Path, *, bucket: str,
                   timeout: int, opener: Callable | None, resume: bool) -> None:
    name = item["name"]
    generation = item.get("generation")
    params = {"alt": "media"}
    if generation:
        params["generation"] = str(generation)
    url = (f"{GCS_API}/b/{urllib.parse.quote(bucket, safe='')}/o/"
           f"{urllib.parse.quote(name, safe='')}?{urllib.parse.urlencode(params)}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    offset = part.stat().st_size if resume and part.exists() else 0
    expected_size = int(item.get("size", -1))
    if expected_size >= 0 and offset >= expected_size:
        part.unlink(missing_ok=True)
        offset = 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with _request(url, headers=headers, timeout=timeout, opener=opener) as response:
        status = getattr(response, "status", response.getcode())
        if offset and status == 206:
            response_headers = getattr(response, "headers", None)
            content_range = response_headers.get("Content-Range") if response_headers else None
            if content_range:
                try:
                    range_start = int(content_range.split(" ", 1)[1].split("-", 1)[0])
                except (IndexError, ValueError):
                    raise DownloadError(f"Invalid Content-Range for resumed object {name}")
                if range_start != offset:
                    raise DownloadError(f"Unexpected Content-Range start for {name}: {range_start}, expected {offset}")
        elif offset:
            # Server ignored Range: discard partial data and restart from byte zero.
            offset = 0
            part.unlink(missing_ok=True)
        mode = "ab" if offset else "wb"
        with part.open(mode) as output:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
    expected_size = int(item.get("size", -1))
    actual_size = part.stat().st_size
    if expected_size >= 0 and actual_size != expected_size:
        raise DownloadError(f"Size mismatch for {name}: expected {expected_size}, got {actual_size}")
    if not _md5_matches(part, item.get("md5Hash")):
        raise DownloadError(f"GCS MD5 mismatch for {name}")
    os.replace(part, destination)


def download_object(item: dict[str, Any], destination: Path, *, bucket: str = DEFAULT_BUCKET,
                    timeout: int = 120, retries: int = 5, resume: bool = True,
                    opener: Callable | None = None) -> dict[str, Any]:
    """Download one object atomically, retaining .part on interrupted transfers."""
    destination = Path(destination)
    if destination.exists():
        size = int(item.get("size", -1))
        if (size < 0 or destination.stat().st_size == size) and _md5_matches(destination, item.get("md5Hash")):
            return {"status": "skipped", "path": str(destination),
                    "sha256": _sha256_file(destination), "size": destination.stat().st_size}
        destination.unlink()
    last_error = None
    for attempt in range(retries + 1):
        try:
            _download_once(item, destination, bucket=bucket, timeout=timeout,
                           opener=opener, resume=resume)
            return {"status": "downloaded", "path": str(destination),
                    "sha256": _sha256_file(destination), "size": destination.stat().st_size}
        except (urllib.error.URLError, TimeoutError, OSError, DownloadError) as exc:
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(min(30.0, (2 ** attempt) + random.random()))
    raise DownloadError(f"Could not download {item.get('name')}: {last_error}")


def download_h01_dataset(output_dir: str | Path, *, bucket: str = DEFAULT_BUCKET,
                         prefix: str = DEFAULT_PREFIX, max_shards: int | None = 1,
                         max_download_mb: float | None = 512, dry_run: bool = False,
                         resume: bool = True, timeout: int = 120, retries: int = 5,
                         opener: Callable | None = None) -> dict[str, Any]:
    """Download selected shards and write a provenance manifest."""
    root = Path(output_dir)
    objects = list(iter_gcs_objects(bucket=bucket, prefix=prefix, timeout=timeout,
                                    retries=retries, opener=opener))
    objects.sort(key=lambda value: value["name"])
    if max_shards is not None:
        objects = objects[:max_shards]
    total_bytes = sum(int(item.get("size", 0)) for item in objects)
    if max_download_mb is not None and total_bytes > max_download_mb * 1024 * 1024:
        raise DownloadError(
            f"Selected objects require {total_bytes / 1024 / 1024:.1f} MiB, "
            f"exceeding --max-download-mb {max_download_mb}. Raise the limit explicitly."
        )
    results = []
    for item in objects:
        target = _safe_object_path(root, prefix, item["name"])
        if dry_run:
            results.append({"status": "planned", "name": item["name"],
                            "size": int(item.get("size", 0)), "path": str(target)})
            continue
        result = download_object(item, target, bucket=bucket, timeout=timeout,
                                 retries=retries, resume=resume, opener=opener)
        result.update({"name": item["name"], "generation": item.get("generation"),
                       "gcs_md5": item.get("md5Hash"), "gcs_crc32c": item.get("crc32c")})
        results.append(result)
    manifest = {
        "schema_version": "1.0",
        "dataset_id": "h01-c3-human-cortex",
        "bucket": bucket,
        "prefix": prefix,
        "object_count": len(objects),
        "planned_bytes": total_bytes,
        "downloaded": sum(x["status"] == "downloaded" for x in results),
        "skipped_verified": sum(x["status"] == "skipped" for x in results),
        "dry_run": dry_run,
        "objects": results,
        "limitations": [
            "H01 C3 is an approximately 1 mm3 human tissue sample, not a whole-brain connectome.",
            "GCS CRC32C is recorded; local verification uses GCS MD5 when supplied and local SHA-256.",
            "A .part file is retained after interrupted transfers and resumed with HTTP Range when supported."
        ]
    }
    if not dry_run:
        root.mkdir(parents=True, exist_ok=True)
        (root / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safely download H01 C3 Avro shards from public GCS.")
    parser.add_argument("--output", required=True, help="Local destination directory")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--max-shards", type=int, default=1,
                        help="Maximum number of lexicographically first shards (default: 1)")
    parser.add_argument("--max-download-mb", type=float, default=512,
                        help="Maximum selected total size in MiB (default: 512)")
    parser.add_argument("--all", action="store_true",
                        help="Explicitly remove shard and size limits; may download a very large dataset")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args(argv)
    if args.max_shards < 1 and not args.all:
        parser.error("--max-shards must be positive")
    if args.max_download_mb <= 0 and not args.all:
        parser.error("--max-download-mb must be positive")
    result = download_h01_dataset(
        args.output, bucket=args.bucket, prefix=args.prefix,
        max_shards=None if args.all else args.max_shards,
        max_download_mb=None if args.all else args.max_download_mb,
        dry_run=args.dry_run, resume=not args.no_resume,
        timeout=args.timeout, retries=args.retries,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
