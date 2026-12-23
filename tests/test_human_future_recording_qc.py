import unittest
from unittest.mock import patch
import numpy as np
from data.empirical.human_patchseq import future_recording_qc as q
from data.empirical.human_patchseq import discover_future_human_cohort as d


class FutureRecordingQCTest(unittest.TestCase):
    def make(self):
        v=np.full(1300,-65.)
        i=np.zeros(1300);i[150:1150]=40.
        pulse={"status":"candidate","start_sample":150,"end_sample_exclusive":1150,"step_pA":40.}
        return v,i,pulse

    def test_zero_flatline_with_failed_recovery(self):
        v,i,p=self.make()
        v[400:1250]=0.
        obs,status,evidence=q.prospective_active_observation(v,i,1000.,p,1)
        self.assertIsNone(obs)
        self.assertEqual(status,"suspected_zero_flatline_through_recovery")
        self.assertTrue(evidence["flagged"])

    def test_transient_zero_or_nonzero_plateau_retained(self):
        v,i,p=self.make()
        v[400:1150]=0.
        self.assertFalse(q.recording_dropout_signature(v,1000.,p)["flagged"])
        v[400:1250]=-10.
        self.assertFalse(q.recording_dropout_signature(v,1000.,p)["flagged"])

    def test_variable_near_zero_not_flagged(self):
        v,i,p=self.make()
        v[400:1250]=np.linspace(-.02,.02,850)
        self.assertFalse(q.recording_dropout_signature(v,1000.,p)["flagged"])

    def test_normal_sweep_passes_original_qualification(self):
        v,i,p=self.make()
        v[150:1150]=-50.
        obs,status,evidence=q.prospective_active_observation(v,i,1000.,p,1)
        self.assertEqual(status,"accepted");self.assertEqual(len(obs.spikes_ms),0)
        self.assertFalse(evidence["flagged"])

    def test_prior_rejection_preserved(self):
        v,i,p=self.make()
        v[50:150]=-20.
        obs,status,evidence=q.prospective_active_observation(v,i,1000.,p,1)
        self.assertIsNone(obs)
        self.assertEqual(status,"baseline_suprathreshold")
        self.assertIsNone(evidence)


class MetadataOnlyTest(unittest.TestCase):
    def test_selection_same_order_with_distinct_groups(self):
        rows=[{"asset_id":str(i),"path":f"sub-{i}/a.nwb","size":20_000_000} for i in range(8)]
        rows.append({"asset_id":"small","path":"sub-1/b.nwb","size":1_000_000})
        a=d.select_assets(rows)
        self.assertEqual(a,d.select_assets(list(reversed(rows))))
        self.assertEqual(len(a),6);self.assertLessEqual(sum(x["size"] for x in a),d.MAX_TOTAL_BYTES)
        self.assertEqual(len({x["path"].split("/")[0] for x in a}),6)
        self.assertNotIn("1",[x["asset_id"] for x in a])

    def test_metadata_only_discovery_and_reject_restricted(self):
        dataset={"identifier":d.DATASET,"most_recent_published_version":{"version":"0.251015.1600"}}
        rows=[{"asset_id":f"00000000-0000-0000-0000-{i:012d}","path":f"sub-{i}/a.nwb","size":10_000_000} for i in range(6)]
        version={"identifier":"DANDI:"+d.DATASET,"version":"0.251015.1600",
                 "doi":f"10.48324/dandi.{d.DATASET}/0.251015.1600","publishedBy":True,
                 "access":[{"status":"dandi:OpenAccess"}],"license":[d.LICENSE],
                 "assetsSummary":{"numberOfFiles":6,"numberOfSubjects":6,"species":[{"identifier":d.HUMAN_SPECIES_ID}]}}
        def read(url):
            if "/assets/?" in url:
                return {"count":6,"next":None,"results":rows}
            if "/versions/" in url:
                return version
            if "/assets/" in url:
                return {"access":[{"status":"dandi:OpenAccess"}],"contentSize":10000000,
                        "encodingFormat":"application/x-nwb","digest":{"dandi:sha2-256":"a"*64}}
            return dataset
        with patch.object(d,"_read_json",side_effect=read) as call:
            m=d.discover()
        self.assertEqual(m["raw_bytes_downloaded"],0)
        self.assertEqual(m["selected_groups"],6);self.assertEqual(m["planned_bytes"],60_000_000)
        self.assertTrue(all(c.args[0].startswith(d.API) for c in call.call_args_list))
        version["access"]=[{"status":"dandi:EmbargoedAccess"}]
        with patch.object(d,"_read_json",side_effect=read):
            with self.assertRaises(ValueError):
                d.discover()

    def test_forbid_unexpected_pagination_host(self):
        root=d.API+"/dandisets/001625/versions/0.251015.1600"
        d.validate_next(root+"/assets/?page_size=100&page=2",root,2)
        with self.assertRaises(ValueError):
            d.validate_next("https://example.com/assets/?page=2&page_size=100",root,2)


if __name__=="__main__":
    unittest.main()
