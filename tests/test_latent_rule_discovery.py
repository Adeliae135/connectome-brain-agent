import unittest
from collections import Counter
from evaluation import latent_rule_discovery as m


class TestLatentRuleDiscovery(unittest.TestCase):
    def test_primitive_and_composition(self):
        self.assertEqual(m.primitive('rotate', 128), 1)
        self.assertEqual(m.primitive('swap', 1), 2)
        self.assertEqual(m.primitive('conditional', 4), 36)
        self.assertEqual(m.primitive('conditional', 0), 0)
        self.assertEqual(m.program_map(('invert_low', 'invert_low')), bytes(range(256)))

    def test_disjoint_nested_input_splits(self):
        a, b = m.observations(m.SEEDS[0])
        self.assertEqual((len(a), len(b)), (32, 64))
        self.assertFalse(set(a) & set(b))
        self.assertEqual((a, b), m.observations(m.SEEDS[0]))

    def test_evidence_only_filter_and_votes(self):
        h = (b'\x00' * 256, b'\x01' * 256)
        self.assertEqual(m.consistent(h, ()), h)
        self.assertEqual(m.consistent(h, ((3, 1),)), (h[1],))
        self.assertEqual(m.consistent(h, ((3, 2),)), ())
        self.assertEqual(m.vote(h, 99), Counter({0: 1, 1: 1}))

    def test_proper_scores_and_abstention(self):
        self.assertEqual(m.score(Counter({2:1}), 2), (2, True, 0.))
        self.assertEqual(m.score(Counter({2:1}), 3), (2, False, 2.))
        self.assertEqual(m.score(Counter({2:1,3:1}), 3), (None, False, .5))
        self.assertEqual(m.score(Counter(), 3), (None, False, 255/256))

    def test_evaluation_no_held_learning(self):
        target = bytes(x ^ 1 for x in range(256))
        h = (bytes(range(256)), target)
        row = m.evaluate(h, target, (0,1,2,3), (4,5,6,7), 4)
        self.assertEqual(row['viable'], 1)
        self.assertEqual(row['arms']['grammar']['correct'], 4)
        self.assertEqual(row['arms']['exact_memory']['covered'], 0)
        with self.assertRaises(ValueError):
            m.evaluate(h, target, (0,1,2,3), (3,4), 4)


if __name__ == '__main__':
    unittest.main()
