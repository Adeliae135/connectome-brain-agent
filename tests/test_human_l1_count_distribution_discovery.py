import unittest
from unittest.mock import patch

from data.empirical.human_patchseq import discover_l1_count_distribution as d


def row(group, num, size=10):
    return {"path": f"sub-{group}/file-{num}.nwb", "asset_id": f"{num:08d}-0000-0000-0000-000000000000", "size":size}


class CountDistributionDiscoveryTest(unittest.TestCase):
    def test_prior_path_groups_and_largest_bounded(self):
        rows = [row(1,1),row(1,2,20),row(2,3),row(2,4,20),
                row(3,5),row(3,6,30),row(3,7,d.MAX_ASSET_BYTES+1),row(4,8)]
        chosen, excluded, eligible = d.rank_assets(rows,{rows[0]["asset_id"],rows[2]["asset_id"]})
        self.assertEqual({r["asset_id"] for r in chosen},{rows[5]["asset_id"],rows[7]["asset_id"]})
        self.assertEqual((excluded,eligible),(2,2))

    def test_seeded_budget_and_order(self):
        rows=[row(i,i,79_000_000) for i in range(1,10)]
        a,_,_=d.rank_assets(rows,set())
        b,_,_=d.rank_assets(list(reversed(rows)),set())
        self.assertEqual(a,b)
        self.assertEqual(len(a),3)
        self.assertLessEqual(sum(r["size"] for r in a),d.MAX_TOTAL_BYTES)

    def test_missing_or_ambiguous_prior_fails(self):
        rows=[row(1,1),row(1,2),row(2,3)]
        with self.assertRaisesRegex(ValueError,"missing"):
            d.rank_assets(rows,{"missing"})
        with self.assertRaisesRegex(ValueError,"not distinct"):
            d.rank_assets(rows,{rows[0]["asset_id"],rows[1]["asset_id"]})
        with self.assertRaisesRegex(ValueError,"duplicate"):
            d.rank_assets(rows+[rows[0]],set())

    def test_exact_prior_scope(self):
        l1=d.prior_l1_assets()
        ids,hashes=d.previous_assets()
        self.assertEqual(len(l1),22)
        self.assertEqual(len(ids),len(hashes),39)
        self.assertTrue(l1<=ids)

    def test_metadata_overlap_and_no_trace_claim(self):
        known=d.prior_l1_assets()
        prior_ids,prior_hashes=d.previous_assets()
        rows=[{"path":f"sub-{i}/old.nwb","asset_id":a,"size":1} for i,a in enumerate(sorted(known))]
        rows.extend(row(30+i,30+i,20) for i in range(4))
        selected,_,_=d.rank_assets(rows,known)
        def meta(url):
            a=next(x for x in selected if x["asset_id"] in url)
            digest=next(iter(prior_hashes)) if a==selected[0] else "f"*56+a["asset_id"][:8]
            return {"access":[{"status":"dandi:OpenAccess"}],"path":a["path"],"contentSize":a["size"],
                    "encodingFormat":"application/x-nwb","digest":{"dandi:sha2-256":digest}}
        with patch.object(d,"release_inventory",return_value=({},rows)),patch.object(d,"_read_json",side_effect=meta):
            r=d.discover()
        self.assertEqual(r["overlap_rejections"],1)
        self.assertEqual(r["selected_groups"],3)
        self.assertEqual(r["raw_bytes_downloaded"],0)
        self.assertEqual(r["status"],"metadata_pins_ready")


if __name__ == "__main__":
    unittest.main()
