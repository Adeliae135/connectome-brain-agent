"""Synthetic-only tests of the second-stage first-event experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import sys
from unittest.mock import patch

import numpy as np

from data.empirical.human_patchseq import l1_first_event_experiment as e


def observation(key, sweep, first=None, duration=1000.):
    times = np.arange(0,duration,.1)
    return e.m.ActiveObservation(sweep,key,0.,-69.,times,np.full(len(times),-69.),
                                 np.array([] if first is None else [first]))


def synthetic_nwb(levels, *, malformed_electrode=False, species="Homo sapiens"):
    electrode = object()
    response_type = type("CurrentClampSeries",(),{})
    stimulus_type = type("CurrentClampStimulusSeries",(),{})
    acq,stim = {},{}
    for i,(key,spike,duration) in enumerate(levels):
        hz = 10000
        start = 1000
        end = start+int(duration*10)
        v=np.full(end+1000,-.065)
        a=np.zeros_like(v)
        a[start:end]=key*1e-15
        if spike:
            v[start+1000:start+1002]=[-.02,.025]
        for ty,arr,unit,group in ((response_type,v,"volts",acq),(stimulus_type,a,"amperes",stim)):
            r=ty()
            r.sweep_number=i
            r.electrode=object() if malformed_electrode and i==0 and ty is response_type else electrode
            r.stimulus_description="synthetic"
            r.rate=hz
            r.starting_time=0.
            r.data=arr
            r.unit=unit
            r.conversion=1.
            r.offset=0.
            group[str(i)]=r
    return SimpleNamespace(acquisition=acq,stimulus=stim,subject=SimpleNamespace(species=species),
                           icephys_electrodes={"single":electrode})


class FirstEventExperimentTest(unittest.TestCase):
    def fixture(self):
        keys = [(5000,False,1000),(10000,False,1000),(10000,False,1000),
                (15000,True,1000),(20000,True,1000),(20000,True,1000),
                (25000,True,1000),(30000,True,1000),(35000,True,900)]
        nwb = synthetic_nwb(keys)
        e.require_one_recording_electrode(nwb)
        inventory,neg,pos,active,rows=e.frozen.inspect_nwb(nwb)
        self.assertEqual(len(rows),8)
        self.assertEqual(inventory["candidate_count"],9)
        self.assertEqual(active[-1]["status"],"non_1s_active_scope")
        asset={"asset_id":"synthetic-only","bytes":3,"sha256":"a"*64}
        return asset,{"source_status":"verified","source_inventory":inventory},(neg,pos,active,rows)

    def passive(self):
        return {"status":"exploratory_criteria_pass","fit":dict(zip(e.prior.PASSIVE_KEYS,e.m.PASSIVE))}

    def test_exact_manifest_then_metadata_before_acquisition(self):
        pins=json.loads(e.COHORT.read_text())
        with patch.object(e.discovery,"discover",return_value=pins):
            self.assertEqual(e.resolve_manifest(),pins)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            with patch.object(e.discovery,"discover",return_value={}),patch.object(e,"acquire_asset",side_effect=AssertionError("raw opened")):
                with self.assertRaisesRegex(ValueError,"immutable metadata"):
                    e.run(p/"cache",p/"lock",p/"report")
            self.assertFalse((p/"cache").exists())
            changed=p/"changed.json"
            changed.write_text(json.dumps(pins))
            with patch.object(e,"COHORT",changed),patch.object(e.discovery,"discover",side_effect=AssertionError("metadata fetched")):
                with self.assertRaisesRegex(ValueError,"frozen manifest"):
                    e.resolve_manifest()

    def test_local_integrity_refuses_mismatch_before_reader(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/"synthetic.nwb"
            f.write_bytes(b"123")
            base={"asset_id":"synthetic","bytes":3,"sha256":hashlib.sha256(b"123").hexdigest()}
            for a in ({**base,"bytes":5},{**base,"sha256":"0"*64},{**base,"asset_id":"wrong"}):
                with self.assertRaisesRegex(ValueError,"pinned file integrity"):
                    e.inspect_file(f,a)
            symlink=Path(t)/"symlink.nwb"
            try:
                symlink.symlink_to(f)
            except OSError:
                return # Windows runner may not permit creating symlinks.
            with self.assertRaisesRegex(ValueError,"pinned file integrity"):
                e.inspect_file(symlink,{**base,"asset_id":"symlink"})

    def test_verified_synthetic_file_reader_and_identity_rejection(self):
        nwb=synthetic_nwb([(10000,True,1000)])
        class MockIO:
            def __init__(self,*args,**kwargs): pass
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def read(self): return nwb
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/"synth.nwb"
            f.write_bytes(b"synthetic not real NWB")
            a={"asset_id":"synth","bytes":f.stat().st_size,"sha256":hashlib.sha256(f.read_bytes()).hexdigest()}
            with patch.dict(sys.modules,{"pynwb":SimpleNamespace(NWBHDF5IO=MockIO)}):
                source,inspected=e.inspect_file(f,a)
                self.assertEqual(source["source_status"],"verified")
                self.assertEqual(len(inspected[-1]),1)
                nwb.icephys_electrodes["another"]=object()
                source,inspected=e.inspect_file(f,a)
                self.assertEqual(source,{"source_status":"invalid_or_unattested_source"})
                self.assertIsNone(inspected)

    def test_existing_qc_single_electrode_species_and_duration(self):
        self.fixture()
        for bad in (synthetic_nwb([(10000,False,1000)],malformed_electrode=True),):
            with self.assertRaisesRegex(ValueError,"single recording electrode"):
                e.require_one_recording_electrode(bad)
        with self.assertRaisesRegex(ValueError,"expected human"):
            e.frozen.inspect_nwb(synthetic_nwb([(10000,False,1000)],species="mouse"))
        nwb=synthetic_nwb([(10000,False,1000)])
        nwb.icephys_electrodes["second"]=object()
        with self.assertRaisesRegex(ValueError,"single recording electrode"):
            e.require_one_recording_electrode(nwb)
        with self.assertRaisesRegex(ValueError,"incomplete 1 s"):
            e.first_observation(observation(10000,0,duration=900))
        self.assertIsNone(e.first_observation(observation(10000,0)).first_ms)
        self.assertEqual(e.first_observation(observation(10000,0,17.)).first_ms,17.)

    def test_qc_locked_split_keeps_rejected_level(self):
        a,source,inspected=self.fixture()
        neg,pos,active,rows=inspected
        # 10 pA is a heldout level; removing its accepted repeats must not
        # move the neighboring levels or turn missing observations into silence.
        for record in active:
            if record["step_pA"]==10.:
                record["status"]="unstable_voltage_baseline"
        rows=[r for r in rows if r.level_key!=10000]
        with patch.object(e,"evaluate_cell",return_value=self.passive()),patch.object(e.voltage,"fit_voltage",side_effect=AssertionError("must not train")):
            lock=e.prepare_cell(a,source,(neg,pos,active,rows))
        self.assertEqual(lock["status"],"insufficient_quality_after_locked_split")
        self.assertEqual(lock["missing_heldout_levels_pA"],[10.])
        self.assertEqual(lock["split_levels_pA"]["heldout"],[10.,25.])

    def test_train_only_and_lock_no_heldout_data(self):
        a,source,inspected=self.fixture()
        neg,pos,active,rows=inspected

        class HeldOnly:
            def __init__(self,r):
                for k in ("level_key","sweep_number","holding_pA","initial_mV"):
                    setattr(self,k,getattr(r,k))
            @property
            def spikes_ms(self): raise AssertionError("heldout spikes before forecast lock")
            @property
            def response_mV(self): raise AssertionError("heldout response before forecast lock")
            @property
            def sample_times_ms(self): raise AssertionError("heldout samples before forecast lock")

        preflight=e.raw.active_preflight(active,"exploratory_criteria_pass")
        held_levels={e.current_key(k) for k in preflight["split_levels_pA"]["heldout"]}
        blinded=[HeldOnly(r) if r.level_key in held_levels else r for r in rows]
        def fitter(train,*,train_levels,passive):
            self.assertFalse(any(r.level_key in held_levels for r in train))
            self.assertEqual({r.level_key for r in train},set(train_levels))
            return e.m.DEFAULT.copy(),1.,2.
        with patch.object(e,"evaluate_cell",return_value=self.passive()) as passive_call,patch.object(e.voltage,"fit_voltage",side_effect=fitter):
            lock=e.prepare_cell(a,source,(neg,pos,active,blinded))
        self.assertEqual(passive_call.call_args.args[2],[])
        self.assertEqual(lock["status"],"forecast_locked")
        self.assertEqual(lock["heldout_sweeps"],3)
        self.assertEqual(len(lock["forecast_records"]),3)
        self.assertNotIn("observed_qualified_spikes",str(lock))
        # The same frozen predictions must score with original deterministic
        # criteria, never refit as heldout values become available.
        with patch.object(e.voltage,"fit_voltage",side_effect=AssertionError("must not refit")):
            report,dist=e.score_cell(lock,source,inspected)
        self.assertNotIn("forecast_records",report)
        self.assertEqual(report["deterministic_fit"]["status"],"exploratory_active_fail")
        self.assertEqual(report["deterministic_fit"]["criteria_sweeps"],3)
        self.assertEqual(dist["heldout_sweeps"],3)
        self.assertEqual(report["deterministic_fit"]["missed_spiking_sweeps"],1)
        with self.assertRaisesRegex(ValueError,"source QC or inventory changed"):
            e.score_cell(lock,{**source,"source_inventory":{}},inspected)

    def test_missing_or_duplicate_locked_rows(self):
        a=observation(10000,1)
        b=observation(20000,2)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            e.locked_rows((10000,),(20000,),[a,b,b])
        with self.assertRaisesRegex(ValueError,"missing locked"):
            e.locked_rows((10000,),(20000,),[a])

    def test_all_forecasts_written_before_any_scoring_and_complete_reporting(self):
        pins=json.loads(e.COHORT.read_text())
        prepared=[]
        scored=[]
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            lock_path,out=p/"lock.json",p/"report.json"
            def prepare(a,s,rows):
                self.assertFalse(lock_path.exists())
                prepared.append(a["asset_id"])
                return {**a,"status":"not_eligible_source"}
            def score(l,s,r):
                self.assertEqual(len(prepared),5)
                self.assertTrue(lock_path.exists())
                self.assertEqual(len(json.loads(lock_path.read_text())["cells"]),5)
                scored.append(l["asset_id"])
                return l,None
            with patch.object(e,"resolve_manifest",return_value=pins),patch.object(e,"acquire_asset",return_value=Path("mock")) as fetch,patch.object(e,"inspect_file",return_value=({},None)),patch.object(e,"prepare_cell",side_effect=prepare),patch.object(e,"score_cell",side_effect=score):
                report=e.run(p/"cache",lock_path,out)
                self.assertEqual(len(prepared),5)
                self.assertEqual(scored,prepared)
                self.assertEqual(fetch.call_count,5)
                self.assertEqual(report["summary"]["pinned_files"],5)
                self.assertEqual(report["summary"]["scopes"]["dense_near_onset"]["decision"],"insufficient")
                self.assertFalse(report["model_promotion"])
                self.assertEqual(report["forecast_archive_sha256"],hashlib.sha256(lock_path.read_bytes()).hexdigest())
                with self.assertRaisesRegex(ValueError,"refuse overwrite"):
                    e.run(p/"cache",lock_path,out)
                self.assertEqual(fetch.call_count,5)

    def test_actual_locked_synthetic_result_round_trip(self):
        pins=json.loads(e.COHORT.read_text())
        asset,source,inspected=self.fixture()
        first=pins["assets"][0]["asset_id"]
        events=[]
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            audit,out=p/"lock.json",p/"result.json"
            def inspect(path,a):
                events.append((a["asset_id"],audit.exists()))
                if a["asset_id"]==first:
                    return source,inspected
                return {"source_status":"invalid_or_unattested_source"},None
            with patch.object(e,"resolve_manifest",return_value=pins),patch.object(e,"acquire_asset",return_value=Path("synthetic")),patch.object(e,"inspect_file",side_effect=inspect),patch.object(e,"evaluate_cell",return_value=self.passive()),patch.object(e.voltage,"fit_voltage",return_value=(e.m.DEFAULT.copy(),1.,2.)):
                result=e.run(p/"cache",audit,out)
            self.assertEqual(events,[(a["asset_id"],False) for a in pins["assets"]]+[(first,True)])
            self.assertEqual(result["cells"][0]["status"],"compared")
            self.assertTrue(all(c["status"]=="not_eligible_source" for c in result["cells"][1:]))
            self.assertNotIn("forecast_records",out.read_text())
            self.assertIn("forecast_records",audit.read_text())
            self.assertEqual(result["summary"]["qc_or_identity_ineligible_files"],4)
            self.assertFalse(result["model_promotion"])

    def test_frozen_archive_rejects_incomplete_methods(self):
        data=[{"sweep_number":0,"level_key":10000,"status":"forecast","forecasts":{},
               "dense_near_onset_training_bracket":False}]
        with self.assertRaisesRegex(ValueError,"incomplete frozen forecasts"):
            e.restore_predictions(data)

    def test_cli_refuses_before_publication_confirmation(self):
        with patch("sys.argv",["prog","--forecast-lock","tmp","--output","report"]),patch.object(e,"run",side_effect=AssertionError("must not run")):
            with self.assertRaises(SystemExit):
                e.main()


if __name__=="__main__":
    unittest.main()
