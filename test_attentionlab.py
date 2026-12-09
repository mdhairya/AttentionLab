import unittest
from attentionlab import MultiHead, attention


class AttentionTests(unittest.TestCase):
    def test_causal_padding_and_all_masked(self):
        q = [[1000], [1000], [1000]]
        output, weights = attention(q, q, [[2], [5], [10]], causal=True, padding=[True, False, False])
        self.assertEqual(weights, [[0, 0, 0], [0, 1, 0], [0, 0.5, 0.5]])
        self.assertEqual(output, [[0], [5], [7.5]])

    def test_head_shapes(self):
        rows = [[1, 0, 0, 1], [0, 1, 1, 0]]
        output, weights = MultiHead(4, 2)(rows, rows, rows)
        self.assertEqual([len(row) for row in output], [4, 4])
        self.assertEqual([len(head) for head in weights], [2, 2])
        for head in weights:
            for row in head:
                self.assertAlmostEqual(sum(row), 1)

    def test_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            attention([[1]], [[1, 2]], [[1]])
        with self.assertRaises(ValueError):
            MultiHead(3, 2)
