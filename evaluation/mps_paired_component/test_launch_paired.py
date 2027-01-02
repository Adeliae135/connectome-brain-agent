"""Source-only launcher contract tests; no Torch, hardware, subprocess or network."""
from pathlib import Path
import unittest
import tempfile
import sys
import launch_paired as l

class Launch(unittest.TestCase):
    def fixture(self):
        sha="a"*40
        w=b"invented workflow test bytes"
        launch=b"invented launcher test bytes"
        a={"scope":l.SCOPE,"repo":l.REPO,"repo_id":l.REPO_ID,"event_sha":sha,
           "target_commit":l.TARGET,"ref":"refs/heads/main","workflow_path":l.WORKFLOW,
           "workflow_sha256":l.digest(w),"workflow_blob":l.blob(w),
           "launcher_sha256":l.digest(launch),"source_pins":l.PINS,
           "wheel_bytes":l.WHEEL_BYTES,"cpu_smoke_receipt_sha256":l.CPU_RECEIPT,
           "run_limit":1,"retry_allowed":False,"runner":"macos-15","job_timeout_minutes":8,
           "worker_timeout_seconds":45,"claim_nonce":"b"*64,"workflow_id":1234}
        return a,sha,w,launch

    def check(self,a,sha,w,launch):
        l.validate_admission(a,l.digest(l.canonical(a).encode("ascii")),sha,w,launch)

    def test_admission(self):
        self.check(*self.fixture())

    def test_wrong_claim_values(self):
        for key,value in (
            ("run_limit",True),("run_limit",2),("retry_allowed",0),
            ("repo_id",1),("workflow_id",True),("workflow_id",0),("event_sha","0"*40),
            ("target_commit","0"*40),("workflow_sha256","0"*64),("workflow_blob","0"*40),
            ("launcher_sha256","0"*64),("source_pins",{}),("wheel_bytes",1),
            ("claim_nonce","bad"),("cpu_smoke_receipt_sha256","0"*64),("runner","macos-15-large"),
            ("worker_timeout_seconds",46),("job_timeout_minutes",9),("extra_key",True)):
            a,sha,w,launch=self.fixture()
            a[key]=value
            with self.assertRaises(RuntimeError,msg=key):
                self.check(a,sha,w,launch)

    def test_missing_field_and_digest(self):
        a,sha,w,launch=self.fixture()
        with self.assertRaisesRegex(RuntimeError,"admission_digest"):
            l.validate_admission(a,"0"*64,sha,w,launch)
        del a["workflow_id"]
        with self.assertRaisesRegex(RuntimeError,"admission_fields"):
            self.check(a,sha,w,launch)

    def test_candidate_exact_surface(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve()
            for name in {*l.PINS,"launch_paired.py"}:
                (root/name).write_bytes(b"test")
            l.verify_candidate_surface(root)
            for name in ("__pycache__","paired_ou.pyc","math.py","source_pins","torch"):
                p=root/name
                if "." in name: p.write_bytes(b"")
                else: p.mkdir()
                with self.assertRaisesRegex(RuntimeError,"candidate_extra_or_missing"):
                    l.verify_candidate_surface(root)
                if p.is_dir(): p.rmdir()
                else: p.unlink()

    def test_checkout_import_surface(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve()
            (root/"core/dynamics").mkdir(parents=True)
            l.verify_checkout_import_surface(root)
            for name,is_dir in (("__pycache__",True),("core/dynamics/hidden.PYC",False),
                                ("Math.py",False),("source_pins.py",False),("torch",True),
                                ("random.so",False),("paired_ou.py",False)):
                p=root/name
                if is_dir: p.mkdir()
                else: p.write_bytes(b"")
                with self.assertRaises(RuntimeError,msg=name):
                    l.verify_checkout_import_surface(root)
                if is_dir: p.rmdir()
                else: p.unlink()

    def test_pinned_module_before_execution(self):
        name="adelie_manufactured_test_module"
        self.assertNotIn(name,sys.modules)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t).resolve()/"fixture.py"
            raw=b"VALUE=731\n"
            p.write_bytes(raw)
            with self.assertRaisesRegex(RuntimeError,"module_sha"):
                l.load_pinned_module(name,p,"0"*64)
            self.assertNotIn(name,sys.modules)
            try:
                m=l.load_pinned_module(name,p,l.digest(raw))
                self.assertEqual(m.VALUE,731)
                self.assertEqual(m.__spec__.origin,str(p))
                with self.assertRaisesRegex(RuntimeError,"preloaded_module"):
                    l.load_pinned_module(name,p,l.digest(raw))
                self.assertFalse((p.parent/"__pycache__").exists())
            finally:
                sys.modules.pop(name,None)

    def test_isolated_reference_roster(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve()
            original=root/"original"; original.mkdir()
            work=root/"work";work.mkdir()
            names=("core/__init__.py","core/dynamics/example.py","docs/info.md")
            raw=b"manufactured pin bytes"
            pins={name:(len(raw),l.digest(raw),l.blob(raw)) for name in names}
            for name in names:
                f=original/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(raw)
            # Other original checkout entries must not be copied.
            (original/"unrelated.py").write_bytes(b"unused")
            fake=SimpleNamespace(PINS=pins,verify_sources=lambda _:None)
            stage=l.pristine_reference_copy(original,work,fake)
            self.assertFalse((stage/"unrelated.py").exists())
            l.verify_pristine_reference(stage,fake)
            # All manifest keys remain POSIX even with a Windows host's
            # generic Path flavor; concrete filesystem paths stay native.
            from pathlib import PureWindowsPath
            from unittest.mock import patch
            with patch.object(l,"Path",PureWindowsPath):
                l.verify_pristine_reference(stage,fake)
            (stage/"core/dynamics/__pycache__").mkdir()
            with self.assertRaisesRegex(RuntimeError,"isolated_reference_extra_or_missing"):
                l.verify_pristine_reference(stage,fake)

    def test_lock(self):
        rows=l.lock_rows(Path(__file__).resolve().parent)
        self.assertEqual(len(rows),16)
        self.assertEqual(l.WHEEL_BYTES,143260952)

if __name__=="__main__":
    unittest.main()
