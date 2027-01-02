"""Dependency-free candidate contract checks; never masquerade as Torch smoke."""
import unittest
import tempfile
import pathlib
from unittest.mock import patch
import math
import paired_ou as p

class Contract(unittest.TestCase):
    def test_word_fixture(self):
        self.assertEqual(len(p.words()),16*8*16)
        self.assertEqual(p.words(),p.words(0,5)+p.words(5,11))
        self.assertEqual(len(set(p.words()[i:i+16] for i in range(0,len(p.words()),16))),128)
    def test_drive_fixture(self):
        self.assertEqual(p.drive(),p.drive(0,5)+p.drive(5,11))
        self.assertEqual(p.drive()[:4],p.F.pack(-0.))
    def test_bad_ranges(self):
        for fn in (p.words,p.drive):
            for x,y in ((True,1),(-1,1),(0,0),(15,2),(0,17)):
                with self.assertRaises(RuntimeError): fn(x,y)
    def test_oracle(self):
        z=p.pack([4.]*128); c=p.pack([.5,.25]); u=p.pack([-0.]*128)
        l,d,e=p.oracle(z,c,u)
        self.assertEqual(l[:32],p.pack([0.]*8))
        self.assertEqual(d[:32],p.pack([-0.]*8))
        self.assertEqual(l[32:64],p.pack([1.]*8))
        self.assertEqual(e,p.pack([2.-2.**-15]*8))
    def test_oracle_shape_finite(self):
        for z in (b"",p.pack([math.nan]*128)):
            with self.assertRaises(RuntimeError): p.oracle(z,p.pack([.5,.25]),p.drive())
    def test_pair_ratio(self):
        # Ratio median differs from median arm ratio in deliberately varied pairs.
        pairs=[dict(order="CPU_MPS" if i%2==0 else "MPS_CPU",
                    cpu_ns=20 if i<8 else 1000,mps_ns=10 if i<4 else 100)
               for i in range(12)]
        s=p.summary(pairs)
        self.assertEqual(s["paired_cpu_over_mps"]["median"],2.)
        self.assertNotEqual(s["paired_cpu_over_mps"]["median"],
                            s["cpu_per_call_ns"]["median"]/s["mps_per_call_ns"]["median"])
    def test_pair_denials(self):
        good=[dict(order="CPU_MPS" if i%2==0 else "MPS_CPU",cpu_ns=10,mps_ns=20)
              for i in range(12)]
        for bad in (good[:-1],good+[good[0]], [dict(good[0],cpu_ns=True)]+good[1:],
                    [dict(good[0],mps_ns=0)]+good[1:], [dict(good[0],order="MPS_CPU")]+good[1:]):
            with self.assertRaises(RuntimeError): p.summary(bad)
    def test_resource_missing_collection_and_worker_denial(self):
        import builtins
        import runpy
        orig=builtins.__import__
        def without_resource(name,*args,**kwargs):
            if name=="resource":
                raise ModuleNotFoundError("manufactured missing resource",name="resource")
            return orig(name,*args,**kwargs)
        # A Windows-like import environment can load all pure contracts.
        with patch("builtins.__import__",side_effect=without_resource):
            ns=runpy.run_path(str(pathlib.Path(p.__file__).resolve()),
                              run_name="paired_ou_no_resource_fixture")
            self.assertEqual(ns["T"],16)
            with patch.object(p.sys,"platform","win32"):
                with self.assertRaisesRegex(RuntimeError,"rss_unsupported_platform"):
                    ns["rss"]()
            # Missing resource on a supported worker is HOLD, never zero RSS.
            with patch.object(p.sys,"platform","darwin"):
                with self.assertRaisesRegex(RuntimeError,"rss_resource_unavailable"):
                    ns["rss"]()
    def test_rss_units_and_unsupported_worker(self):
        from types import SimpleNamespace
        fake=SimpleNamespace(RUSAGE_SELF=0,
                             getrusage=lambda _:SimpleNamespace(ru_maxrss=1234))
        with patch.dict(p.sys.modules,{"resource":fake}):
            with patch.object(p.sys,"platform","darwin"):
                self.assertEqual(p.rss(),1234)
            with patch.object(p.sys,"platform","linux"):
                self.assertEqual(p.rss(),1234*1024)
            with patch.object(p.sys,"platform","win32"):
                with self.assertRaisesRegex(RuntimeError,"rss_unsupported_platform"):
                    p.rss()
    def test_budget(self):
        with patch.object(p,"rss",return_value=1):
            b=p.Budget(); b.guard("cpu",256)
            with self.assertRaises(RuntimeError): b.guard("cpu",1)
        with patch.object(p,"rss",return_value=p.RSS_CAP+1):
            with self.assertRaises(RuntimeError): p.Budget().guard()
    def test_receipt_cap(self):
        with patch.object(p,"rss",return_value=1):
            b=p.Budget()
            self.assertIn("worker_wall_ns",p.bounded_receipt({"status":"TEST"},b))
            with self.assertRaises(RuntimeError):
                p.bounded_receipt({"oversize":"a"*16384},b)
    def test_explicit_import_roles(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp).resolve()
            expected={"core":"core/__init__.py","core.dynamics":"core/dynamics/__init__.py",
                      "core.dynamics.stochastic_normal_innovations":"core/dynamics/stochastic_normal_innovations.py",
                      "core.dynamics.stochastic_sealed_ou_device":"core/dynamics/stochastic_sealed_ou_device.py"}
            modules={mod:SimpleNamespace(__file__=str(root/name)) for mod,name in expected.items()}
            p.verify_imports(root,modules)
            for mod in modules:
                missing={k:v for k,v in modules.items() if k!=mod}
                with self.assertRaisesRegex(RuntimeError,"missing_expected_import:"):
                    p.verify_imports(root,missing)
            unexpected=dict(modules,**{"core.dynamics.stochastic_innovation_words":None})
            with self.assertRaisesRegex(RuntimeError,"unexpected_word_generator_import"):
                p.verify_imports(root,unexpected)
            # A module at a different pinned source filename is still wrong.
            wrong=dict(modules,**{"core.dynamics":modules["core"]})
            with self.assertRaisesRegex(RuntimeError,"import_origin:core.dynamics"):
                p.verify_imports(root,wrong)
    def test_source_denial(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError): p.verify_sources(tmp)
    def test_cpu_cli_no_hardware(self):
        with patch.object(p.sys,"argv",["paired_ou.py","--mps","/tmp"]):
            with self.assertRaisesRegex(RuntimeError,"cpu_only_cli"): p.main()

if __name__=="__main__": unittest.main()
