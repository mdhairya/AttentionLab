import unittest

from decoder import Decoder, MultiHead, position


class DecoderTests(unittest.TestCase):
    def test_prefixes(self):
        layer = MultiHead(6, 2)
        stream = Decoder(layer)
        tokens = [[float(i)] * 6 for i in range(4)]
        rows = [[i+p for p in position(i, 6)] for i in range(4)]
        expected, _ = layer(rows, rows, rows, causal=True)
        self.assertEqual([stream.step(t) for t in tokens], expected)
        stream.reset()
        with self.assertRaises(ValueError):
            stream.step([1.])
        self.assertEqual(stream.step(tokens[0]), expected[0])
        self.assertEqual(position(0, 3), [0, 1, 0])
