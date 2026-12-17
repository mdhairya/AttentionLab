import unittest
import decode_bench as m


class Tests(unittest.TestCase):
    def test_replay(self):
        self.assertEqual(set(m.compare(4)), {"cached", "replay"})
        with self.assertRaises(ValueError):
            m.compare(0)

    def test_padding_leak(self):
        layer = m.MultiHead(2, 2)
        rows = [[1, 2], [3, 4], [5, 6]]
        mask = [False, True, False]
        a, _ = layer(rows, rows, rows, causal=True, padding=mask)
        rows[1] = [100, -100]
        b, _ = layer(rows, rows, rows, causal=True, padding=mask)
        self.assertEqual(a[2], b[2])
        self.assertEqual(a[0], b[0])
