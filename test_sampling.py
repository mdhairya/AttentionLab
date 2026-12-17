import unittest
import sampling as m


class Tests(unittest.TestCase):
    def test_prefix(self):
        rng = m.Random(3)
        for _ in range(20):
            self.assertEqual(m.sample([999, 1000], rng, p=.7), 1)
            self.assertEqual(m.sample([3, 3], rng, k=1), 0)

    def test_temperature(self):
        self.assertEqual(m.sample([0, 1], m.Random(2), .01), 1)
        self.assertEqual(m.sample([0, 1], m.Random(2), 10), 0)
        with self.assertRaises(ValueError):
            m.sample([1], m.Random(), 0)
