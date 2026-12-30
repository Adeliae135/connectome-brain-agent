"""Deterministic data/interface fixtures only, no neural benchmark execution."""

import unittest

from evaluation import snn_visual_motion_transfer as ev


class FrozenSplitFixtures(unittest.TestCase):
    def test_exact_counts_class_balance_and_orbits(self):
        data = ev.generate()
        expected = {"A_train":64, "B_train":48, "A_held":48,
                    "B_held":32, "C1_held":80, "C2_held":20}
        self.assertEqual({k:len(v) for k,v in data.items()}, expected)
        seen = set()
        for name in ("A_train","B_train","A_held","B_held","C1_held"):
            group = {x.motif_index for x in data[name]}
            self.assertFalse(group & seen)
            seen.update(group)
            for c in range(4):
                self.assertEqual(sum(e.target == c for e in data[name]), len(data[name])//4)
        self.assertEqual(seen, set(range(17)))
        self.assertEqual({e.motif_index for e in data["C2_held"]},
                         {e.motif_index for e in data["C1_held"]})
        self.assertTrue(all(e.magnitude == 1 for k,v in data.items() if k != "C2_held" for e in v))
        self.assertTrue(all(e.magnitude == 2 for e in data["C2_held"]))

    def test_all_eight_orbits_and_no_shift_duplicate(self):
        visited = set()
        for m in ev.all_motifs():
            orbit = ev.motif_orbit(m)
            self.assertTrue(orbit)
            self.assertFalse(visited & orbit)
            self.assertEqual(ev.canonical_motif(m),m)
            visited |= orbit
        data = ev.generate()
        all_pixels = [e.pixels for rows in data.values() for e in rows]
        self.assertEqual(len(all_pixels),len(set(all_pixels)))
        def signatures(train):
            result = set()
            for k, rows in data.items():
                if k.endswith("_train") != train:
                    continue
                for e in rows:
                    first = [i for i,b in enumerate(e.pixels[:49]) if b]
                    second = [i for i,b in enumerate(e.pixels[49:]) if b]
                    top = min(i//7 for i in first)
                    left = min(i%7 for i in first)
                    result.add(tuple(tuple(sorted((i//7-top,i%7-left) for i in f))
                                     for f in (first,second)))
            return result
        self.assertEqual(len(signatures(True)),28)
        self.assertEqual(len(signatures(False)),60)
        self.assertFalse(signatures(True) & signatures(False))

    def test_winner_uses_spike_counts_and_actual_ties(self):
        s = [[False]*ev.HIDDEN for _ in range(ev.STEPS)]
        s[4][2] = s[5][2] = True
        s[1][1] = s[7][1] = True
        s[1][3] = s[7][3] = True
        s[0][4] = True
        idx, counts = ev.winner_indices(s)
        self.assertEqual(idx, [1,3,2,4])
        self.assertEqual((counts[1],counts[2],counts[3],counts[4]),(2,2,2,1))
        self.assertEqual(ev.winner_indices([[False]*ev.HIDDEN for _ in range(ev.STEPS)])[0], [])

    def test_render_translation_signature_not_direction_signature(self):
        # Separate three-pixel fixture, not one of the five-pixel cohorts.
        motif = ((0,0),(1,0),(0,1))
        a = ev.render(motif,(2,2),0)
        b = ev.render(motif,(3,3),0)
        c = ev.render(motif,(2,2),3)
        d = ev.render(motif,(2,2),0,2)
        self.assertNotEqual(a,b)
        self.assertEqual(ev.translated_signature(a),ev.translated_signature(b))
        self.assertNotEqual(ev.translated_signature(a),ev.translated_signature(c))
        self.assertNotEqual(ev.translated_signature(a),ev.translated_signature(d))
        self.assertEqual(ev.centroid_prediction(a),0)
        self.assertEqual(ev.centroid_prediction(c),3)

    def test_abstentions_not_counted_as_correct(self):
        rows = [ev.Example((0,),n,0,(0,0),1) for n in (0,1,2,3)]
        self.assertEqual(ev.scores([0,None,0,3],rows),
                         {"correct":2,"wrong":1,"abstain":1,"n":4})


if __name__ == "__main__":
    unittest.main()
