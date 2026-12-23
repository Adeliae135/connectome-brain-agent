import unittest
from unittest.mock import patch

from data.empirical.human_patchseq import discover_000636 as d


def row(group, specimen, size=10, aid=None):
    return {"path": f"sub-{group}/sub-{group}_ses-{specimen}_icephys.nwb",
            "size": size, "asset_id": aid or f"{specimen:08d}-0000-0000-0000-000000000000"}


class MetadataSelectionTest(unittest.TestCase):
    def test_exact_author_filter(self):
        raw = b"specimen_id,condition,Has_ephys,Cortical_layer,other\n1,acute,TRUE,1,unused\n2,culture,TRUE,1,unused\n3,acute,FALSE,2,unused\n4,acute,TRUE,2,unused\n5,acute,TRUE,3,unused\n"
        self.assertEqual(d.parse_table(raw), ({"1": "1", "4": "2"}, 5))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            d.parse_table(raw+b"1,acute,TRUE,1,unused\n")

    def test_exact_path_match_and_ambiguity(self):
        rows = [row(1, 10), row(2, 20), row(3, 20), row(4, 30),
                {"path":"sub-5/sub-6_ses-50_icephys.nwb","size":8,"asset_id":"x"}]
        matched, unmatched, ambiguous = d.match_rows(rows, {"10":"1","20":"2","50":"2"})
        self.assertEqual([x[2] for x in matched], ["10"])
        self.assertEqual((unmatched, ambiguous), (1, 1))

    def test_rank_l1_priority_and_largest_bounded_l2(self):
        rows = [row(1, 10, 12), row(1, 11, 25), row(2, 12, 10),
                row(2, 13, 15), row(3, 14, d.MAX_ASSET_BYTES+1)]
        matched, _, _ = d.match_rows(rows, {"10":"1","11":"2","12":"2","13":"2","14":"2"})
        ranked = d.rank_matches(matched)
        self.assertEqual([x[2] for x in ranked], ["10", "13"])

    def test_budget_unique_group_determinism(self):
        rows = [row(i, i+100, 79_000_000) for i in range(1,10)]
        labels = {str(i+100):"2" for i in range(1,10)}
        matched, _, _ = d.match_rows(rows, labels)
        a = d.rank_matches(matched)
        self.assertEqual(a, d.rank_matches(list(reversed(matched))))
        self.assertEqual(len(a), 3)
        self.assertLessEqual(sum(x[0]["size"] for x in a), d.MAX_TOTAL_BYTES)
        self.assertEqual(len({x[1] for x in a}), len(a))

    def test_explicit_typed_session_corroboration(self):
        r = row(1, 10)
        meta = {"path":r["path"],"contentSize":r["size"],"access":[{"status":"dandi:OpenAccess"}],
                "encodingFormat":"application/x-nwb","digest":{"dandi:sha2-256":"a"*64},
                "wasGeneratedBy":[{"schemaKey":"Session","identifier":"10"}]}
        self.assertEqual(d.corroborate(meta, r, "10"), ("a"*64, True))
        self.assertFalse(d.corroborate(meta, r, "11")[1])
        meta["wasGeneratedBy"] = [{"schemaKey":"Activity","identifier":"10"}]
        self.assertFalse(d.corroborate(meta, r, "10")[1])
        meta["path"] = "wrong"
        with self.assertRaisesRegex(ValueError, "path"):
            d.corroborate(meta, r, "10")

    def test_prior_all_29_pins_excluded(self):
        ids, hashes = d.previous_assets()
        self.assertEqual(len(ids), 29)
        self.assertEqual(len(hashes), 29)


if __name__ == "__main__":
    unittest.main()
