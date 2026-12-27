"""External gate is fail-closed and never accepts missing or changed source."""
import json
import hashlib
import subprocess
from pathlib import Path
import tempfile
import unittest
from evaluation.verify_native_metal_contiguous_budget_archive import (
    REPORT,MANIFEST,read_capture,verify_source,require_performance_selection,
)

class ExternalGateTest(unittest.TestCase):
    def test_pending_capture_is_not_validation(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaisesRegex(ValueError,"pending actual 65K"):
                read_capture(Path(t))

    def test_negative_capture_cannot_qualify_even_if_otherwise_complete(self):
        with self.assertRaisesRegex(ValueError,"unqualified"):
            require_performance_selection({"selection":{"selected":"base","qualified":False,
                                                       "min_gain":1.05,"min_wins":4}})
        with self.assertRaisesRegex(ValueError,"unqualified"):
            require_performance_selection({"selection":{"selected":"contiguous","qualified":True,
                                                       "min_gain":1.00,"min_wins":1}})
        # This helper is only the final criterion; actual validate_report
        # must still recompute all timing, accuracy and memory proof.
        require_performance_selection({"selection":{"selected":"contiguous","qualified":True,
                                                    "min_gain":1.05,"min_wins":4}})

    def test_capture_digest_and_provenance_and_source_tree(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            def git(*args):
                return subprocess.check_output(["git",*args],cwd=root,text=True).strip()
            def put(name,text):
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
            def commit(msg):
                git("add","--all");git("commit","-qm",msg)
            git("init","-q");git("config","user.name","Local fixture")
            git("config","user.email","fixture@example.invalid")
            put("evaluation/subject.py","original checked executable\n");commit("measured")
            source={"commit":git("rev-parse","HEAD"),"tree":git("rev-parse","HEAD^{tree}")}
            raw=b'{"fixture":"not actual report"}'
            clean=dict(source,status_porcelain="")
            capture={"before_checkout":dict(clean),"after_checkout":dict(clean),"exit_code":0,
                     "status_argv":["git","status","--porcelain=v1","--untracked-files=all","--ignore-submodules=none"],
                     "observed_actual_mps":True,"fallback":"0","fast_math":"0",
                     "provider":"test fixture","hardware":"test fixture","external_output":"/tmp/report.json",
                     "argv":["python","-m","evaluation.native_metal_contiguous_budget_benchmark",
                             "--neurons","65536","--output","/tmp/report.json"]}
            manifest={"schema":"native_metal_contiguous_budget_external_capture_v1","source":source,
                      "capture":capture,"report":{"path":REPORT,"bytes":len(raw),
                                                "sha256":hashlib.sha256(raw).hexdigest()}}
            put(REPORT,raw.decode());put(MANIFEST,json.dumps(manifest));commit("reviewed evidence pair")
            # Source/digest gate only; this artificial report would not
            # pass the original actual 65K schema/FP32 validator.
            self.assertEqual(read_capture(root)[1],{"fixture":"not actual report"})
            verify_source(root,source)
            put(REPORT,raw.decode()+"\n")
            with self.assertRaisesRegex(ValueError,"digest"):
                read_capture(root)
            with self.assertRaisesRegex(ValueError,"not clean"):
                verify_source(root,source)
            git("checkout","--",REPORT)
            manifest["capture"]["after_checkout"]["status_porcelain"]="modified"
            put(MANIFEST,json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,"incomplete"):
                read_capture(root)
            git("checkout","--",MANIFEST)
            put("evaluation/another.py","unmeasured change\n");commit("unmeasured")
            with self.assertRaisesRegex(ValueError,"beyond exact evidence pair"):
                verify_source(root,source)
            with self.assertRaisesRegex(ValueError,"tree mismatch"):
                verify_source(root,dict(source,tree="0"*40))
