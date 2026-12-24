import unittest
import json
from pathlib import Path
from unittest.mock import patch

from data.empirical.human_patchseq import discover_cortical_long_square as d


def row(group,n,size=100):
    return {"path":f"sub-{group}/file-{n}.nwb","asset_id":f"{n:08d}-0000-0000-0000-000000000000","size":size}


class CorticalMetadataTest(unittest.TestCase):
    def test_prior_scope(self):
        i,h=d.prior_assets()
        self.assertEqual((len(i),len(h)),(50,50))

    def test_rank_deterministic_distinct_and_bounded(self):
        rows=[row(i,i) for i in range(1,10)]+[row(1,20,1),row(2,21,d.MAX_ASSET_BYTES+1)]
        a,g,excluded=d.rank_assets(rows,{rows[0]["asset_id"]})
        b,_,_=d.rank_assets(list(reversed(rows)),{rows[0]["asset_id"]})
        self.assertEqual(a,b)
        self.assertEqual((g,excluded),(8,1))
        self.assertEqual(len(a),6)
        self.assertTrue(all(not r["path"].startswith("sub-1/") for r in a))
        self.assertLessEqual(sum(r["size"] for r in a),d.MAX_TOTAL_BYTES)

    def test_total_budget_and_overlap(self):
        rows=[row(i,i,29_000_000) for i in range(1,10)]
        a,_,_=d.rank_assets(rows,set())
        self.assertEqual(len(a),2)
        with self.assertRaises(ValueError):
            d.rank_assets(rows+rows[:1],set())

    def test_metadata_only_and_digest_overlap(self):
        rows=[row(i,i) for i in range(1,7)]
        chosen,_,_=d.rank_assets(rows,set())
        ids,hashes=d.prior_assets()
        def meta(url):
            r=next(x for x in chosen if x["asset_id"] in url)
            digest=next(iter(hashes)) if r==chosen[0] else "f"*56+r["asset_id"][:8]
            return {"path":r["path"],"contentSize":r["size"],"encodingFormat":"application/x-nwb",
                    "access":[{"status":"dandi:OpenAccess"}],"digest":{"dandi:sha2-256":digest}}
        with patch.object(d,"release_inventory",return_value=("spdx:CC0-1.0",6,rows)),patch.object(d,"_read_json",side_effect=meta):
            r=d.discover()
        self.assertEqual(r["status"],"metadata_pins_ready")
        self.assertEqual(r["overlap_rejections"],1)
        self.assertEqual(r["selected_groups"],5)
        self.assertEqual(r["raw_bytes_downloaded"],0)
        self.assertFalse(r["model_promotion"])
        self.assertTrue(all(set(a)=={"asset_id","bytes","sha256"} for a in r["assets"]))

    def test_no_partial_pins_on_unverified_metadata(self):
        rows=[row(i,i) for i in range(1,7)]
        with patch.object(d,"release_inventory",return_value=("spdx:CC0-1.0",6,rows)),patch.object(d,"_read_json",return_value={}):
            r=d.discover()
        self.assertEqual(r["status"],"source_metadata_unavailable_or_unverified")
        self.assertEqual(r["assets"],[])
        self.assertEqual(r["raw_bytes_downloaded"],0)

    def test_preserved_noise_metadata_negative(self):
        r=json.loads(Path("data/empirical/allen_cell_types/human_noise_metadata_qc.json").read_text())
        self.assertEqual((r["population_human_specimens"],r["screened"],r["eligible_l1"],r["eligible_non_l1"]),(413,32,0,0))
        sweeps=[s for c in r["results"] for v in c["noise_sweeps"].values() for s in v]
        self.assertEqual(len(sweeps),102)
        self.assertTrue(all(s["qc_state"] is None for s in sweeps))
        self.assertEqual(r["selected"],[])

    def test_release_inventory_summary_mismatch_is_explicit(self):
        meta={"identifier":"DANDI:000293","version":d.VERSION,"doi":d.DOI,"publishedBy":{"schemaKey":"PublishActivity"},
              "access":[{"status":"dandi:OpenAccess"}],"license":["spdx:CC0-1.0"],
              "assetsSummary":{"numberOfFiles":121,"numberOfSubjects":None,
                               "species":[{"name":"Homo sapiens"}]}}
        with patch.object(d,"_read_json",return_value=meta) as api:
            r=d.discover()
        self.assertEqual(api.call_count,1)
        self.assertEqual(r["release_summary"],{"source_files_reported":121,"source_groups_reported":None,
            "species_entries":1,"exact_human_species_entries":0,"species_name_human_entries":1})
        self.assertEqual(r["assets"],[])

    def test_release_identity_and_access_fail_before_inventory(self):
        with patch.object(d,"_read_json",return_value={"identifier":"DANDI:000293"}) as api:
            r=d.discover()
        self.assertEqual(api.call_count,1)
        self.assertEqual(r["assets"],[])

if __name__=="__main__":
    unittest.main()
