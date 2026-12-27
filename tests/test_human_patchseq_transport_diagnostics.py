import hashlib
import io
import json
import os
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import stat
import tempfile
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import Request

from data.empirical.human_patchseq.transport_diagnostics import (
    ExplicitPolicyRefusal, Plan, PrivateCache, StageRestrictedRedirect, TransportGate, acquire_once,
    retry_after,
)

# Entirely invented fixture, never use a real asset or provider request.
METADATA="https://api.dandiarchive.org/api/synthetic-test-only"
RAW="https://dandiarchive.s3.amazonaws.com/synthetic-test-only"
NAME="00000000-0000-0000-0000-000000000000.nwb"
BODY=b"synthetic-fixture-bytes"
DIGEST=hashlib.sha256(BODY).hexdigest()
NOW=datetime(2026,12,27,tzinfo=timezone.utc)

def plan(**kw):
    p=Plan(METADATA,NAME,DIGEST,len(BODY),len(BODY),80_000_000,230_571_781,
           "synthetic_fixture",False)
    return replace(p,**kw)

def metadata_bytes(**kw):
    m={"access":[{"status":"dandi:OpenAccess"}],"contentSize":len(BODY),
       "digest":{"dandi:sha2-256":DIGEST},"encodingFormat":"application/x-nwb",
       "contentUrl":[RAW]}
    m.update(kw)
    return json.dumps(m).encode()

class Response:
    def __init__(self,body,url,status=200,headers=None):
        self.stream=io.BytesIO(body)
        self.url=url
        self.status=status
        self.headers=headers or {}
        self.reads=0
    def __enter__(self):
        return self
    def __exit__(self,*args):
        self.stream.close()
    def geturl(self):
        return self.url
    def read(self,n):
        self.reads+=1
        return self.stream.read(n)

class FakePart:
    def __init__(self,cache):
        self.cache=cache
        self.body=bytearray()
        self.published=False
    def __enter__(self):
        return self
    def __exit__(self,*args):
        if not self.published:
            self.body.clear()
        self.cache.part_closed=True
    def write(self,block):
        if self.cache.write_error:
            raise self.cache.write_error
        self.body.extend(block)
    def commit(self,size,sha):
        if self.cache.commit_error:
            self.published=self.cache.fail_after_publish
            raise self.cache.commit_error
        assert len(self.body)==size and hashlib.sha256(self.body).hexdigest()==sha
        self.published=True
        self.cache.committed=True

class FakeCache:
    def __init__(self,*,hit=False,preflight_error=None,existing_error=None,
                 begin_error=None,write_error=None,commit_error=None,
                 fail_after_publish=False):
        self.hit=hit; self.preflight_error=preflight_error
        self.existing_error=existing_error; self.begin_error=begin_error
        self.write_error=write_error; self.commit_error=commit_error
        self.fail_after_publish=fail_after_publish
        self.committed=False; self.part_closed=False; self.part=None
    def __enter__(self):
        return self
    def __exit__(self,*args):
        pass
    def preflight(self,n):
        assert n>=len(BODY)
        if self.preflight_error:
            raise self.preflight_error
    def existing(self,*args):
        if self.existing_error:
            raise self.existing_error
        return self.hit
    def begin(self,name):
        if self.begin_error:
            raise self.begin_error
        self.part=FakePart(self)
        return self.part

class FakeOpener:
    def __init__(self,*results):
        self.results=list(results)
        self.calls=[]
    def __call__(self,url,timeout):
        self.calls.append((url,timeout))
        if not self.results:
            raise AssertionError("unexpected retry")
        item=self.results.pop(0)
        if isinstance(item,Exception):
            raise item
        return item

def meta_response(**kw):
    return Response(metadata_bytes(**kw),METADATA)
def raw_response(body=BODY,**kw):
    return Response(body,RAW,**kw)
def run(p,c,o,**kw):
    return acquire_once(p,c,o,utcnow=lambda:NOW,**kw)

class TransportDiagnosticTests(unittest.TestCase):
    def test_success_stages_and_safe_receipt(self):
        c=FakeCache();o=FakeOpener(meta_response(),raw_response(headers={"Content-Length":str(len(BODY))}))
        r=run(plan(),c,o)
        self.assertEqual(r["outcome"],"verified")
        self.assertEqual((r["metadata_http_status"],r["raw_http_status"]),(200,200))
        self.assertTrue(r["metadata_verified"] and r["digest_verified"] and r["atomic_commit_verified"])
        self.assertTrue(c.committed and c.part_closed)
        self.assertEqual(r["bytes_received"],len(BODY))
        self.assertEqual([url for url,_ in o.calls],[METADATA,RAW])
        receipt=json.dumps(r)
        for secret in (METADATA,RAW,NAME,DIGEST,"synthetic-fixture-bytes"):
            self.assertNotIn(secret,receipt)
        self.assertFalse(r["automatic_retry"] or r["automatic_resume"])
    def test_metadata_denial_never_raw(self):
        resp=Response(b"do-not-read",METADATA,403,{"Retry-After":"120"})
        c=FakeCache();o=FakeOpener(resp)
        r=run(plan(),c,o)
        self.assertEqual((r["stage"],r["metadata_http_status"],r["raw_http_status"]),("metadata",403,None))
        self.assertEqual(r["retry_after_seconds"],120)
        self.assertEqual(r["stop_scope"],"source")
        self.assertFalse(r["raw_request_started"])
        self.assertEqual(resp.reads,0)
        self.assertEqual(len(o.calls),1)
    def test_raw_http_refusal_after_metadata_success(self):
        raw=raw_response(status=429,headers={"Retry-After":"Wed, 30 Dec 2026 00:00:00 GMT"})
        c=FakeCache();o=FakeOpener(meta_response(),raw)
        r=run(plan(),c,o)
        self.assertEqual((r["stage"],r["metadata_http_status"],r["raw_http_status"]),("raw",200,429))
        self.assertEqual(r["retry_after_seconds"],259200)
        self.assertEqual(r["evidence_origin"],"http_response_observed")
        self.assertEqual(raw.reads,0)
        self.assertTrue(c.part_closed)
        self.assertFalse(c.committed or r["automatic_retry"])
        self.assertEqual(len(o.calls),2)
    def test_http_error_exception_is_not_unattributed_network(self):
        body=io.BytesIO(b"private error body")
        e=HTTPError(RAW,403,"sensitive URL token",{"Retry-After":"bad secret"},body)
        c=FakeCache();o=FakeOpener(meta_response(),e)
        r=run(plan(),c,o)
        self.assertEqual(r["raw_http_status"],403)
        self.assertEqual(r["evidence_origin"],"http_response_observed")
        self.assertTrue(r["retry_after_present"])
        self.assertIsNone(r["retry_after_seconds"])
        self.assertTrue(body.closed)
        self.assertNotIn("secret",json.dumps(r))
    def test_explicit_policy_vs_unverified_permission(self):
        for e,reason,origin in (
            (ExplicitPolicyRefusal("private-detail"),"explicit_access_policy_refusal","explicit_policy_signal"),
            (URLError(PermissionError("private-detail")),"permission_or_policy_origin_unverified","unattributed_error"),
            (URLError(TimeoutError("private-detail")),"transport_timeout","unattributed_error"),
            (URLError(ConnectionError("private-detail")),"connection_failure","unattributed_error"),
        ):
            c=FakeCache();o=FakeOpener(meta_response(),e);r=run(plan(),c,o)
            self.assertEqual((r["metadata_http_status"],r["raw_http_status"]),(200,None))
            self.assertEqual((r["reason"],r["evidence_origin"]),(reason,origin))
            self.assertNotIn("private-detail",json.dumps(r))
            self.assertTrue(c.part_closed)
            self.assertFalse(c.committed)
            self.assertEqual(len(o.calls),2)
    def test_prior_refusal_and_disk_preflight_never_request(self):
        for p,c,reason in (
            (plan(prior_refusal=True),FakeCache(),"access_not_authorized"),
            (plan(access_state="unknown"),FakeCache(),"access_not_authorized"),
            (plan(),FakeCache(preflight_error=TransportGate("insufficient_free_disk")),"insufficient_free_disk"),
            (plan(expected_bytes=0),FakeCache(),"invalid_byte_budget"),
            (plan(metadata_url="https://example.invalid/not-authorized"),FakeCache(),"unsafe_service_url"),
        ):
            o=FakeOpener();r=run(p,c,o)
            self.assertEqual(r["reason"],reason)
            self.assertEqual(len(o.calls),0)
            self.assertFalse(r["metadata_request_started"] or r["raw_request_started"])
    def test_stage_redirect_rejects_cross_host_before_request(self):
        handler=StageRestrictedRedirect("api.dandiarchive.org")
        req=Request(METADATA)
        with self.assertRaisesRegex(TransportGate,"unsafe_service_url"):
            handler.redirect_request(req,None,302,"Found",{},RAW)
        redirect=handler.redirect_request(req,None,302,"Found",{},METADATA+"/same-host")
        self.assertEqual(redirect.full_url,METADATA+"/same-host")
    def test_identity_gate_and_no_alternate_host(self):
        for resp in (
            meta_response(access=[{"status":"dandi:EmbargoedAccess"}]),
            meta_response(contentSize=999),
            meta_response(contentUrl=[RAW,RAW]),
            meta_response(contentUrl=["https://example.invalid/file"]),
            Response(b"{malformed",METADATA),
            Response(metadata_bytes(),"https://example.invalid/redirect"),
        ):
            o=FakeOpener(resp);r=run(plan(),FakeCache(),o)
            self.assertEqual(r["outcome"],"failed")
            self.assertEqual(r["metadata_http_status"],200)
            self.assertFalse(r["metadata_verified"] or r["raw_request_started"])
            self.assertEqual(len(o.calls),1)
    def test_bounded_metadata_stream_and_truncation(self):
        class Chunked(Response):
            def read(self,n):
                return super().read(min(n,7))
        body=metadata_bytes()
        m=Chunked(body,METADATA,headers={"Content-Length":str(len(body))})
        r=run(plan(),FakeCache(),FakeOpener(m,raw_response()))
        self.assertEqual(r["outcome"],"verified")
        self.assertGreater(m.reads,1)
        o=FakeOpener(Response(body,METADATA,headers={"Content-Length":str(len(body)+1)}))
        r=run(plan(),FakeCache(),o)
        self.assertEqual(r["reason"],"metadata_content_length_mismatch")
        self.assertFalse(r["raw_request_started"])
    def test_raw_headers_and_no_range_resume(self):
        for response,reason in (
            (raw_response(status=206),"unexpected_partial_http_response"),
            (raw_response(headers={"Content-Length":"999"}),"content_length_mismatch"),
            (raw_response(headers={"Content-Encoding":"gzip"}),"unexpected_content_encoding"),
            (Response(BODY,"https://example.invalid/redirect"),"unsafe_service_url"),
        ):
            c=FakeCache();o=FakeOpener(meta_response(),response)
            r=run(plan(),c,o)
            self.assertEqual(r["reason"],reason)
            self.assertEqual(response.reads,0)
            self.assertFalse(c.committed or r["automatic_resume"])
    def test_bad_source_size_hash_cleanup_and_no_retry(self):
        for body,reason in ((BODY+b"x"*1000,"raw_size_exceeded"),(BODY[:-1],"raw_size_mismatch"),
                            (b"x"*len(BODY),"raw_digest_mismatch")):
            c=FakeCache();o=FakeOpener(meta_response(),raw_response(body))
            r=run(plan(),c,o)
            self.assertEqual(r["reason"],reason)
            self.assertFalse(r["digest_verified"] or c.committed)
            self.assertEqual(c.part.body,b"")
            self.assertLessEqual(r["bytes_received"],len(BODY)+1)
            self.assertEqual(len(o.calls),2)
    def test_policy_refusal_after_partial_never_resumes(self):
        class Midstream(Response):
            def read(self,n):
                if self.reads:
                    raise ExplicitPolicyRefusal("sensitive policy text")
                return super().read(min(n,5))
        c=FakeCache();o=FakeOpener(meta_response(),Midstream(BODY,RAW))
        r=run(plan(),c,o)
        self.assertEqual((r["metadata_http_status"],r["raw_http_status"]),(200,200))
        self.assertEqual(r["reason"],"explicit_access_policy_refusal")
        self.assertEqual(r["bytes_received"],5)
        self.assertEqual(c.part.body,b"")
        self.assertFalse(r["automatic_resume"] or c.committed)
        self.assertEqual(len(o.calls),2)
    def test_missing_http_status_not_invented(self):
        m=meta_response();m.status=None
        o=FakeOpener(m);r=run(plan(),FakeCache(),o)
        self.assertEqual(r["reason"],"unavailable_http_status")
        self.assertIsNone(r["metadata_http_status"])
        self.assertFalse(r["raw_request_started"])
    def test_local_cache_write_is_distinct_from_transport(self):
        c=FakeCache(write_error=OSError("private filename"))
        o=FakeOpener(meta_response(),raw_response())
        r=run(plan(),c,o)
        self.assertEqual((r["stage"],r["reason"]),("cache_write","local_io_failure"))
        self.assertEqual((r["metadata_http_status"],r["raw_http_status"]),(200,200))
        self.assertFalse(c.committed)
        self.assertNotIn("private filename",json.dumps(r))
    def test_cache_hit_and_stale_partial_no_refetch(self):
        c=FakeCache(hit=True);o=FakeOpener(meta_response());r=run(plan(),c,o)
        self.assertTrue(r["cache_hit"] and r["cache_file_verified"])
        self.assertFalse(r["atomic_commit_verified"] or r["raw_request_started"])
        self.assertEqual(len(o.calls),1)
        for c,reason in (
            (FakeCache(existing_error=TransportGate("cache_digest_or_size_mismatch")),"cache_digest_or_size_mismatch"),
            (FakeCache(begin_error=TransportGate("unresolved_partial_present_no_resume")),"unresolved_partial_present_no_resume"),
        ):
            o=FakeOpener(meta_response());r=run(plan(),c,o)
            self.assertEqual(r["reason"],reason)
            self.assertFalse(r["raw_request_started"])
            self.assertEqual(len(o.calls),1)
    def test_timeout_budget_and_retry_after_no_scheduling(self):
        counter=iter(range(100))
        o=FakeOpener(meta_response());r=run(plan(),FakeCache(),o,
                                          operation_timeout=.5,total_timeout=2,clock=lambda:next(counter))
        self.assertEqual(r["reason"],"total_deadline_exceeded")
        self.assertFalse(r["raw_request_started"] or r["automatic_retry"])
        self.assertEqual(retry_after("0",NOW),(True,0))
        self.assertEqual(retry_after(None,NOW),(False,None))
        self.assertEqual(retry_after("9999999999",NOW),(True,None))
        self.assertEqual(retry_after("bad",NOW),(True,None))
    def test_commit_collision_or_durability_failure_preserved(self):
        for reason,published in (("final_cache_collision_no_overwrite",False),
                                 ("commit_durability_unconfirmed",True)):
            c=FakeCache(commit_error=TransportGate(reason),fail_after_publish=published)
            o=FakeOpener(meta_response(),raw_response())
            r=run(plan(),c,o)
            self.assertEqual(r["stage"],"commit")
            self.assertEqual(r["reason"],reason)
            self.assertTrue(r["digest_verified"])
            self.assertEqual(r["complete_file_may_exist"],published)
            self.assertFalse(r["atomic_commit_verified"] or r["automatic_retry"])
    def test_untrusted_exception_text_never_reported(self):
        e=TransportGate("private-token-and-id","private-origin")
        o=FakeOpener(meta_response(),e);r=run(plan(),FakeCache(),o)
        self.assertEqual(r["reason"],"unclassified_transport_or_local_error")
        self.assertNotIn("private",json.dumps(r))

@unittest.skipUnless(os.name=="posix" and hasattr(os,"O_NOFOLLOW"),"POSIX private cache")
class PrivateCacheFilesystemTests(unittest.TestCase):
    # Canonicalize the trusted temporary fixture root (macOS may use /var -> /private/var).
    # The explicit alias and nested symlink rejection fixtures remain noncanonical.
    def test_private_real_transaction_and_cache_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d).resolve(strict=True);cache=PrivateCache(path)
            r=run(plan(),cache,FakeOpener(meta_response(),raw_response()))
            f=path/NAME
            self.assertEqual(r["outcome"],"verified")
            self.assertEqual(stat.S_IMODE(f.stat().st_mode),0o600)
            self.assertEqual(f.read_bytes(),BODY)
            self.assertFalse((path/("."+NAME+".part")).exists())
            r=run(plan(),PrivateCache(path),FakeOpener(meta_response()))
            self.assertTrue(r["cache_hit"])
    def test_insecure_directory_and_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d).resolve(strict=True);bad=path/"bad";bad.mkdir(mode=0o755)
            # Explicitly establish the insecure fixture even under a private umask.
            bad.chmod(0o755)
            o=FakeOpener();r=run(plan(),PrivateCache(bad),o)
            self.assertEqual(r["reason"],"cache_directory_not_private")
            self.assertEqual(len(o.calls),0)
            link=path/"alias";link.symlink_to(path,target_is_directory=True)
            o=FakeOpener();r=run(plan(),PrivateCache(link),o)
            self.assertEqual(r["reason"],"cache_path_alias_not_allowed")
            self.assertEqual(len(o.calls),0)
    def test_stale_partial_never_deleted_or_resumed(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d).resolve(strict=True);part=path/("."+NAME+".part")
            part.write_bytes(b"prior partial");part.chmod(0o600)
            o=FakeOpener(meta_response());r=run(plan(),PrivateCache(path),o)
            self.assertEqual(r["reason"],"unresolved_partial_present_no_resume")
            self.assertEqual(part.read_bytes(),b"prior partial")
            self.assertEqual(len(o.calls),1)
    def test_bad_existing_cache_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d).resolve(strict=True);f=path/NAME;f.write_bytes(b"bad");f.chmod(0o600)
            o=FakeOpener(meta_response());r=run(plan(),PrivateCache(path),o)
            self.assertEqual(r["reason"],"cache_digest_or_size_mismatch")
            self.assertEqual(f.read_bytes(),b"bad")
            self.assertEqual(len(o.calls),1)
    def test_symlink_cached_file_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d).resolve(strict=True);target=path/"target";target.write_bytes(BODY);target.chmod(0o600)
            (path/NAME).symlink_to(target)
            o=FakeOpener(meta_response());r=run(plan(),PrivateCache(path),o)
            self.assertEqual(r["reason"],"cache_file_unavailable")
            self.assertEqual(target.read_bytes(),BODY)
            self.assertEqual(len(o.calls),1)
    def test_final_collision_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d).resolve(strict=True)
            with PrivateCache(path) as c:
                with self.assertRaisesRegex(TransportGate,"final_cache_collision_no_overwrite"):
                    with c.begin(NAME) as txn:
                        txn.write(BODY)
                        final=path/NAME;final.write_bytes(b"other valid local owner")
                        final.chmod(0o600)
                        txn.commit(len(BODY),DIGEST)
                self.assertEqual((path/NAME).read_bytes(),b"other valid local owner")
                self.assertFalse((path/("."+NAME+".part")).exists())
    def test_denial_removes_only_owned_partial(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d).resolve(strict=True)
            r=run(plan(),PrivateCache(path),FakeOpener(meta_response(),HTTPError(RAW,403,"denied",{},io.BytesIO(b""))))
            self.assertEqual(r["raw_http_status"],403)
            self.assertFalse((path/("."+NAME+".part")).exists())
            self.assertFalse((path/NAME).exists())

if __name__=="__main__":
    unittest.main()
