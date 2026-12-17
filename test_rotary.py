import unittest
import rotary as m


class Tests(unittest.TestCase):
    def test_relative(self):
        layer = m.MultiHead(4, 2)
        x = [[1, 0, 1, 3], [2, 1, 0, 1]]
        for a, b in zip(m.causal(layer, x)[1], m.causal(layer, x, 9)[1]):
            self.assertAlmostEqual(a, b)
        self.assertEqual(m.causal(layer, x)[0], m.causal(layer, x[:1])[0])

    def test_plane(self):
        self.assertAlmostEqual(m.rotate([1., 0.], 1)[1], m.sin(1))
        with self.assertRaises(ValueError):
            m.rotate([1.], 0)
