"""Review-only bounded acquisition transport. No default network opener.

The caller must independently establish access authorization and prior-denial
status. This module cannot grant access, may not retry/refetch a denied source,
and performs no automatic retry, range/resume or alternate-host fallback.
Only synthetic injected responses have been exercised in this draft.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import ssl
import stat
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

from .acquire import _safe_url, _is_open, _RestrictedRedirect

API_HOST = "api.dandiarchive.org"
RAW_HOST = "dandiarchive.s3.amazonaws.com"
CHUNK = 1024 * 1024
MAX_METADATA = 8_000_000
RESERVE = 64 * 1024 * 1024
MAX_RETRY_AFTER = 2**31 - 1
ACCESS_CODES = {401,403,407,429,451}
REASON_CODES = frozenset(["access_not_authorized","cache_digest_or_size_mismatch","cache_directory_changed","cache_directory_not_private","cache_directory_unavailable","cache_file_changed_during_verification","cache_file_not_private_regular","cache_file_unavailable","cache_path_alias_not_allowed","commit_durability_unconfirmed","content_length_mismatch","final_cache_collision_no_overwrite","http_access_refusal_or_rate_limit","http_server_error","insufficient_free_disk","invalid_byte_budget","invalid_cache_name","invalid_expected_sha","invalid_metadata_json","invalid_metadata_schema","invalid_raw_chunk","invalid_timeout_budget","metadata_content_length_mismatch","metadata_content_url_mismatch","metadata_pin_mismatch","metadata_too_large_or_nonbytes","owned_partial_cleanup_unconfirmed","private_cache_platform_not_supported","raw_digest_mismatch","raw_size_exceeded","raw_size_mismatch","short_local_write","total_deadline_exceeded","unavailable_http_status","unexpected_content_encoding","unexpected_http_status","unexpected_partial_http_response","unresolved_partial_present_no_resume","unsafe_service_url"])
ORIGIN_CODES = {"local_gate","authorization_gate","identity_gate","integrity_gate",
                "transport_observation","http_response_observed"}
CACHE_RE = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\.nwb\Z")

class TransportGate(ValueError):
    """Only constant reason codes; never echo original exceptions/URLs."""
    def __init__(self, reason, origin="local_gate"):
        super().__init__(reason)
        self.reason=reason
        self.origin=origin

class ExplicitPolicyRefusal(PermissionError):
    """Adapter-level trusted policy refusal, not inferred from error text."""

def need(ok, reason, origin="local_gate"):
    if not ok:
        raise TransportGate(reason,origin)

@dataclass(frozen=True)
class Plan:
    metadata_url: str = field(repr=False)
    name: str = field(repr=False)
    expected_sha256: str = field(repr=False)
    expected_bytes: int
    remaining_cohort_bytes: int
    max_asset_bytes: int
    max_total_bytes: int
    access_state: str
    prior_refusal: bool
    # The grant is an externally checked prerequisite, never a tool permission.
    def verify(self):
        need(self.access_state in ("synthetic_fixture","fresh_authorized")
             and self.prior_refusal is False,"access_not_authorized","authorization_gate")
        need(isinstance(self.name,str) and CACHE_RE.fullmatch(self.name) is not None,
             "invalid_cache_name")
        need(isinstance(self.expected_sha256,str)
             and re.fullmatch(r"[0-9a-f]{64}",self.expected_sha256) is not None,
             "invalid_expected_sha")
        nums=(self.expected_bytes,self.remaining_cohort_bytes,self.max_asset_bytes,self.max_total_bytes)
        need(all(type(x) is int for x in nums)
             and 0<self.expected_bytes<=self.max_asset_bytes<=self.max_total_bytes
             and self.expected_bytes<=self.remaining_cohort_bytes<=self.max_total_bytes,
             "invalid_byte_budget")
        safe(self.metadata_url,API_HOST)

@dataclass
class Receipt:
    schema: str="bounded-transport-diagnostic-v1"
    stage: str="preflight"
    outcome: str="failed"
    reason: str="not_started"
    evidence_origin: str="none"
    metadata_http_status: int|None=None
    raw_http_status: int|None=None
    metadata_verified: bool=False
    metadata_request_started: bool=False
    raw_request_started: bool=False
    expected_bytes: int|None=None
    bytes_received: int=0
    digest_verified: bool=False
    cache_hit: bool=False
    cache_file_verified: bool=False
    atomic_commit_verified: bool=False
    complete_file_may_exist: bool=False
    retry_after_present: bool=False
    retry_after_seconds: int|None=None
    stop_scope: str="run"
    automatic_retry: bool=False
    automatic_resume: bool=False

    def public(self):
        # Fixed schema only. No URL, host, cache filename, source digest,
        # asset ID, raw header/body, exception text or personal identity.
        return asdict(self)

def safe(url, host):
    try:
        return _safe_url(url,{host})
    except (ValueError,TypeError,AttributeError):
        raise TransportGate("unsafe_service_url","identity_gate") from None

class StageRestrictedRedirect(_RestrictedRedirect):
    """Future opener must reject cross-stage redirects before issuing them."""
    def __init__(self,host):
        need(host in (API_HOST,RAW_HOST),"unsafe_service_url","identity_gate")
        self.host=host
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        safe(newurl,self.host)
        return super().redirect_request(req,fp,code,msg,headers,newurl)

def verified_status(response):
    n=getattr(response,"status",None)
    need(type(n) is int and 100<=n<=599,"unavailable_http_status","transport_observation")
    return n

def retry_after(header, now):
    if header is None:
        return False,None
    # Parse only standard seconds/date; no raw header value enters a receipt.
    if not isinstance(header,str) or len(header)>128:
        return True,None
    try:
        if re.fullmatch(r"[0-9]{1,10}",header.strip()):
            n=int(header.strip())
        else:
            dt=parsedate_to_datetime(header)
            if dt.tzinfo is None:
                return True,None
            n=max(0,math.ceil((dt.astimezone(timezone.utc)-now).total_seconds()))
        return True,n if 0<=n<=MAX_RETRY_AFTER else None
    except (ValueError,TypeError,OverflowError,AttributeError):
        return True,None

def mark_http(receipt,status,headers,now):
    if receipt.stage=="metadata":
        receipt.metadata_http_status=status
    elif receipt.stage=="raw":
        receipt.raw_http_status=status
    receipt.evidence_origin="http_response_observed"
    if status==200:
        return
    if status in ACCESS_CODES:
        receipt.reason="http_access_refusal_or_rate_limit"
        receipt.stop_scope="source"
    elif status==206:
        receipt.reason="unexpected_partial_http_response"
    elif 500<=status:
        receipt.reason="http_server_error"
    else:
        receipt.reason="unexpected_http_status"
    # Status alone cannot establish that provider, rather than intermediary,
    # generated it; no account, CAPTCHA or egress-policy diagnosis inferred.
    header=headers.get("Retry-After") if headers is not None else None
    receipt.retry_after_present,receipt.retry_after_seconds=retry_after(header,now)
    raise TransportGate(receipt.reason,receipt.evidence_origin)

def check_response(response,host,receipt,now):
    status=verified_status(response)
    mark_http(receipt,status,response.headers,now)
    safe(response.geturl(),host)
    need(response.headers.get("Content-Encoding","identity")=="identity",
         "unexpected_content_encoding","integrity_gate")

def metadata_to_url(meta,plan):
    try:
        ok=(isinstance(meta,dict) and _is_open(meta)
            and type(meta.get("contentSize")) is int
            and meta["contentSize"]==plan.expected_bytes
            and meta.get("digest",{}).get("dandi:sha2-256")==plan.expected_sha256
            and meta.get("encodingFormat")=="application/x-nwb"
            and isinstance(meta.get("contentUrl"),list))
        need(ok,"metadata_pin_mismatch","identity_gate")
        urls=[x for x in meta["contentUrl"] if isinstance(x,str)
              and urlsplit(x).hostname==RAW_HOST]
        need(len(urls)==1,"metadata_content_url_mismatch","identity_gate")
        return safe(urls[0],RAW_HOST)
    except (TypeError,AttributeError,KeyError,ValueError) as e:
        if isinstance(e,TransportGate):
            raise
        raise TransportGate("invalid_metadata_schema","identity_gate") from None

def classify_failure(receipt,error,now):
    receipt.outcome="failed"
    if receipt.stop_scope=="none":
        receipt.stop_scope="run"
    if isinstance(error,HTTPError):
        try:
            if type(error.code) is int and 100<=error.code<=599:
                try:
                    mark_http(receipt,error.code,error.headers,now)
                except TransportGate:
                    pass
                if error.code==200:
                    receipt.reason="unexpected_http_error_object"
            else:
                receipt.reason="unavailable_http_status"
                receipt.evidence_origin="transport_observation"
        finally:
            try:
                error.close()
            except OSError:
                pass
        return
    if isinstance(error,ExplicitPolicyRefusal):
        receipt.reason="explicit_access_policy_refusal"
        receipt.evidence_origin="explicit_policy_signal"
        receipt.stop_scope="source"
        return
    if isinstance(error,TransportGate):
        if isinstance(error.reason,str) and error.reason in REASON_CODES and isinstance(error.origin,str) and error.origin in ORIGIN_CODES:
            receipt.reason=error.reason
            receipt.evidence_origin=error.origin
            if error.origin=="authorization_gate":
                receipt.stop_scope="source"
        else:
            receipt.reason="unclassified_transport_or_local_error"
            receipt.evidence_origin="unattributed_error"
        return
    inner=error.reason if isinstance(error,URLError) else error
    if isinstance(inner,(TimeoutError,socket.timeout)):
        receipt.reason="transport_timeout"
    elif isinstance(inner,socket.gaierror):
        receipt.reason="dns_failure"
    elif isinstance(inner,ssl.SSLError):
        receipt.reason="tls_failure"
    elif isinstance(inner,PermissionError):
        receipt.reason=("local_permission_failure" if receipt.stage in
                        ("preflight","cache","cache_write","commit","verify") else
                        "permission_or_policy_origin_unverified")
    elif isinstance(inner,ConnectionError):
        receipt.reason="connection_failure"
    elif isinstance(error,OSError):
        receipt.reason=("local_io_failure" if receipt.stage in
                        ("preflight","cache","cache_write","commit","verify") else
                        "local_or_transport_os_error")
    else:
        receipt.reason="unclassified_transport_or_local_error"
    receipt.evidence_origin="unattributed_error"
    # Fail closed regardless of transience. No automatic retries.
    receipt.stop_scope="run"

def file_sha_fd(fd,expected_size):
    h=hashlib.sha256()
    count=0
    while True:
        block=os.read(fd,min(CHUNK,expected_size+1-count))
        if not block:
            need(count==expected_size,"cache_digest_or_size_mismatch","integrity_gate")
            return h.hexdigest()
        count+=len(block)
        need(count<=expected_size,"cache_digest_or_size_mismatch","integrity_gate")
        h.update(block)

class PrivateCache:
    """POSIX existing private directory only; nofollow, no-clobber, fsync."""
    def __init__(self,directory):
        self.directory=Path(directory)
        self.fd=None
    def __enter__(self):
        need(os.name=="posix" and hasattr(os,"O_NOFOLLOW")
             and hasattr(os,"O_DIRECTORY") and hasattr(os,"fstatvfs"),
             "private_cache_platform_not_supported")
        try:
            need(self.directory.resolve(strict=True)==self.directory.absolute(),
                 "cache_path_alias_not_allowed")
            s=self.directory.lstat()
            need(stat.S_ISDIR(s.st_mode) and not stat.S_ISLNK(s.st_mode)
                 and stat.S_IMODE(s.st_mode)==0o700 and s.st_uid==os.geteuid(),
                 "cache_directory_not_private")
            fd=os.open(self.directory,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
            try:
                q=os.fstat(fd)
                need((q.st_dev,q.st_ino)==(s.st_dev,s.st_ino)
                     and stat.S_IMODE(q.st_mode)==0o700 and q.st_uid==os.geteuid(),
                     "cache_directory_changed")
            except BaseException:
                os.close(fd)
                raise
            self.fd=fd
            return self
        except OSError:
            raise TransportGate("cache_directory_unavailable") from None
    def __exit__(self,*args):
        if self.fd is not None:
            os.close(self.fd)
            self.fd=None
    def preflight(self,remaining):
        v=os.fstatvfs(self.fd)
        need(v.f_bavail*v.f_frsize>=remaining+RESERVE,"insufficient_free_disk")
    def _open_regular(self,name):
        return os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=self.fd)
    def _verify(self,name,size,sha,allow_second_link=False):
        fd=self._open_regular(name)
        try:
            s=os.fstat(fd)
            need(stat.S_ISREG(s.st_mode) and stat.S_IMODE(s.st_mode)==0o600
                 and s.st_uid==os.geteuid()
                 and s.st_nlink==(2 if allow_second_link else 1),
                 "cache_file_not_private_regular")
            need(s.st_size==size and file_sha_fd(fd,size)==sha,"cache_digest_or_size_mismatch",
                 "integrity_gate")
            q=os.fstat(fd)
            need((s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)==
                 (q.st_dev,q.st_ino,q.st_size,q.st_mtime_ns,q.st_ctime_ns),
                 "cache_file_changed_during_verification","integrity_gate")
        finally:
            os.close(fd)
    def existing(self,name,size,sha):
        need(CACHE_RE.fullmatch(name) is not None,"invalid_cache_name")
        try:
            self._verify(name,size,sha)
            return True
        except FileNotFoundError:
            return False
        except OSError:
            raise TransportGate("cache_file_unavailable") from None
    def begin(self,name):
        need(CACHE_RE.fullmatch(name) is not None,"invalid_cache_name")
        return _Part(self,name)

class _Part:
    def __init__(self,cache,name):
        self.cache=cache
        self.final=name
        self.part="."+name+".part"
        self.stream=None
        self.owned=False
        self.published=False
    def __enter__(self):
        try:
            fd=os.open(self.part,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,
                       0o600,dir_fd=self.cache.fd)
        except FileExistsError:
            raise TransportGate("unresolved_partial_present_no_resume") from None
        self.owned=True
        try:
            os.fchmod(fd,0o600)
            self.stream=os.fdopen(fd,"wb")
            return self
        except BaseException:
            os.close(fd)
            os.unlink(self.part,dir_fd=self.cache.fd)
            self.owned=False
            raise
    def write(self,block):
        need(self.stream.write(block)==len(block),"short_local_write")
    def commit(self,size,sha):
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        self.stream=None
        self.cache._verify(self.part,size,sha)
        try:
            # Link is atomic, does not replace a final file on collision.
            os.link(self.part,self.final,src_dir_fd=self.cache.fd,dst_dir_fd=self.cache.fd,
                    follow_symlinks=False)
        except FileExistsError:
            raise TransportGate("final_cache_collision_no_overwrite") from None
        self.published=True
        self.cache._verify(self.final,size,sha,allow_second_link=True)
        try:
            os.fsync(self.cache.fd)
            os.unlink(self.part,dir_fd=self.cache.fd)
            self.owned=False
            os.fsync(self.cache.fd)
        except OSError:
            # Keep the verified complete link; no retry or overwrite.
            raise TransportGate("commit_durability_unconfirmed") from None
    def __exit__(self,*args):
        try:
            if self.stream is not None:
                self.stream.close()
                self.stream=None
        finally:
            if self.owned:
                # Only this transaction's exclusive partial. Never delete/
                # resume a stale prior partial or unlink a published file.
                try:
                    os.unlink(self.part,dir_fd=self.cache.fd)
                    self.owned=False
                except OSError:
                    raise TransportGate("owned_partial_cleanup_unconfirmed") from None

def acquire_once(plan,cache,opener,*,operation_timeout=60.0,total_timeout=300.0,
                 clock=time.monotonic,utcnow=lambda:datetime.now(timezone.utc)):
    """Dependency-injected single attempt; no default network and no retries.

    opener(url, timeout) must use StageRestrictedRedirect for the exact
    stage host and enforce its per-I/O timeout; only the injected synthetic
    opener is exercised here. Deadline checks bracket I/O; they cannot
    interrupt an already-blocking external implementation.
    """
    r=Receipt()
    txn=None
    try:
        plan.verify()
        r.expected_bytes=plan.expected_bytes
        need(type(operation_timeout) in (int,float) and math.isfinite(operation_timeout)
             and type(total_timeout) in (int,float) and math.isfinite(total_timeout)
             and 0<operation_timeout<=total_timeout<=1800,"invalid_timeout_budget")
        deadline=clock()+total_timeout
        def timeleft():
            left=deadline-clock()
            need(left>0,"total_deadline_exceeded","transport_observation")
            return min(operation_timeout,left)
        with cache:
            cache.preflight(plan.remaining_cohort_bytes)
            r.stage="metadata"
            timeout=timeleft()
            r.metadata_request_started=True
            with opener(plan.metadata_url,timeout) as resp:
                check_response(resp,API_HOST,r,utcnow())
                total=0
                chunks=[]
                length=resp.headers.get("Content-Length")
                if length is not None:
                    need(isinstance(length,str) and re.fullmatch(r"[0-9]{1,20}",length)
                         and int(length)<=MAX_METADATA,
                         "metadata_content_length_mismatch","identity_gate")
                while True:
                    timeleft()
                    request_bytes=min(CHUNK,MAX_METADATA+1-total)
                    block=resp.read(request_bytes)
                    timeleft()
                    need(type(block) is bytes and len(block)<=request_bytes,
                         "metadata_too_large_or_nonbytes","identity_gate")
                    if not block:
                        break
                    total+=len(block)
                    need(total<=MAX_METADATA,"metadata_too_large_or_nonbytes","identity_gate")
                    chunks.append(block)
                if length is not None:
                    need(int(length)==total,"metadata_content_length_mismatch","identity_gate")
            try:
                meta=json.loads(b"".join(chunks))
            except (ValueError,UnicodeError):
                raise TransportGate("invalid_metadata_json","identity_gate") from None
            raw_url=metadata_to_url(meta,plan)
            r.metadata_verified=True
            r.stage="cache"
            if cache.existing(plan.name,plan.expected_bytes,plan.expected_sha256):
                r.cache_hit=True
                r.cache_file_verified=True
                r.digest_verified=True
                r.complete_file_may_exist=True
                r.outcome="verified"
                r.reason="existing_private_cache_verified"
                r.evidence_origin="local_integrity"
                r.stop_scope="none"
                return r.public()
            txn=cache.begin(plan.name)
            with txn:
                r.stage="raw"
                timeout=timeleft()
                r.raw_request_started=True
                h=hashlib.sha256()
                with opener(raw_url,timeout) as resp:
                    check_response(resp,RAW_HOST,r,utcnow())
                    length=resp.headers.get("Content-Length")
                    if length is not None:
                        need(isinstance(length,str) and re.fullmatch(r"[0-9]{1,20}",length)
                             and int(length)==plan.expected_bytes,
                             "content_length_mismatch","integrity_gate")
                    while True:
                        timeleft()
                        request_bytes=min(CHUNK,plan.expected_bytes+1-r.bytes_received)
                        block=resp.read(request_bytes)
                        timeleft()
                        need(type(block) is bytes and len(block)<=request_bytes,
                             "invalid_raw_chunk","integrity_gate")
                        if not block:
                            break
                        r.bytes_received+=len(block)
                        need(r.bytes_received<=plan.expected_bytes,
                             "raw_size_exceeded","integrity_gate")
                        h.update(block)
                        r.stage="cache_write"
                        txn.write(block)
                        r.stage="raw"
                r.stage="verify"
                need(r.bytes_received==plan.expected_bytes,
                     "raw_size_mismatch","integrity_gate")
                need(h.hexdigest()==plan.expected_sha256,"raw_digest_mismatch","integrity_gate")
                r.digest_verified=True
                r.stage="commit"
                timeleft()
                txn.commit(plan.expected_bytes,plan.expected_sha256)
                r.atomic_commit_verified=True
                r.cache_file_verified=True
                r.complete_file_may_exist=True
        r.outcome="verified"
        r.reason="new_private_cache_verified"
        r.evidence_origin="local_integrity"
        r.stop_scope="none"
    except Exception as e:
        if txn is not None and txn.published:
            r.complete_file_may_exist=True
        classify_failure(r,e,utcnow())
    return r.public()
