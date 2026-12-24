"""Read-only HTTP byte-range file object with hard public-source budgets."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import io
import operator
from urllib.request import Request, build_opener
from data.empirical.human_patchseq.acquire import _RestrictedRedirect, _safe_url, _require

HOSTS = {"dandiarchive.s3.amazonaws.com"}
BLOCK_BYTES = 256 * 1024
MAX_TRANSFER = 32 * 1024 * 1024
MAX_REQUESTS = 128
MAX_CACHE_BLOCKS = 16


class BoundedRangeReader(io.RawIOBase):
    def __init__(self, url, size, *, opener=None, block_bytes=BLOCK_BYTES,
                 max_transfer=MAX_TRANSFER, max_requests=MAX_REQUESTS):
        super().__init__()
        self.url = _safe_url(url, HOSTS)
        _require(type(size) is int and size > 0 and 0 < block_bytes <= BLOCK_BYTES
                 and 0 < max_transfer <= MAX_TRANSFER and 0 < max_requests <= MAX_REQUESTS,
                 "invalid byte range budget")
        self.size, self.block_bytes = size, block_bytes
        self.max_transfer, self.max_requests = max_transfer, max_requests
        self.opener = opener or build_opener(_RestrictedRedirect())
        self.pos = 0
        self.transferred = 0
        self.requests = 0
        self.etag = None
        self.cache = OrderedDict()
        self.ledger = hashlib.sha256()

    def readable(self):
        return True

    def seekable(self):
        return True

    def writable(self):
        return False

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        offset = operator.index(offset)
        if whence == io.SEEK_SET:
            pos = offset
        elif whence == io.SEEK_CUR:
            pos = self.pos + offset
        elif whence == io.SEEK_END:
            pos = self.size + offset
        else:
            raise ValueError("unsupported seek mode")
        _require(0 <= pos <= self.size, "seek outside pinned object")
        self.pos = pos
        return pos

    def _block(self, start):
        if start in self.cache:
            self.cache.move_to_end(start)
            return self.cache[start]
        stop = min(start + self.block_bytes, self.size)
        length = stop - start
        _require(length > 0 and self.transferred + length <= self.max_transfer
                 and self.requests < self.max_requests, "partial transfer budget exceeded")
        headers = {"Range": f"bytes={start}-{stop-1}", "Accept-Encoding": "identity"}
        if self.etag is not None:
            headers["If-Match"] = self.etag
        self.requests += 1
        with self.opener.open(Request(self.url, headers=headers), timeout=30) as response:
            _safe_url(response.geturl(), HOSTS)
            _require(response.status == 206
                     and response.headers.get("Content-Range") == f"bytes {start}-{stop-1}/{self.size}"
                     and response.headers.get("Content-Length") == str(length)
                     and response.headers.get("Content-Encoding", "identity") == "identity",
                     "server did not return exact pinned byte range")
            etag = response.headers.get("ETag")
            _require(isinstance(etag, str) and bool(etag)
                     and (self.etag is None or etag == self.etag), "source object ETag changed or missing")
            self.etag = etag
            # Reserve the entire validated response length before reading;
            # even a truncated/failing transfer consumes its budget.
            self.transferred += length
            data = response.read(length)
            _require(len(data) == length, "truncated range response")
        self.ledger.update(f"{start}:{stop}:{hashlib.sha256(data).hexdigest()}\n".encode())
        self.cache[start] = data
        if len(self.cache) > MAX_CACHE_BLOCKS:
            self.cache.popitem(last=False)
        return data

    def read(self, size=-1):
        _require(not self.closed, "range reader closed")
        size = operator.index(size)
        if size < 0:
            size = self.size - self.pos
        size = min(size, self.size - self.pos)
        _require(size <= self.max_transfer, "oversized single read")
        chunks = []
        end = self.pos + size
        while self.pos < end:
            block_start = self.pos // self.block_bytes * self.block_bytes
            data = self._block(block_start)
            offset = self.pos - block_start
            count = min(end - self.pos, len(data) - offset)
            _require(count > 0, "empty in-range read")
            chunks.append(data[offset:offset+count])
            self.pos += count
        return b"".join(chunks)

    def readinto(self, buffer):
        view = memoryview(buffer).cast("B")
        data = self.read(len(view))
        view[:len(data)] = data
        return len(data)

    def accounting(self):
        return {"reserved_transfer_bytes": self.transferred, "http_range_requests": self.requests,
                "max_transfer_bytes": self.max_transfer, "max_requests": self.max_requests,
                "range_ledger_sha256": self.ledger.hexdigest(),
                "whole_file_sha256_verified": False}
