import unittest
import prefill as m


class Tests(unittest.TestCase):
    def test_resume(self):
        from attentionlab import MultiHead
        a, b = [m.Decoder(MultiHead(4, 2)) for _ in range(2)]
        rows = [[i]*4 for i in range(5)]
        for row in rows:
            a.step(row)
        m.prefill(b, rows[:2])
        m.prefill(b, rows[2:])
        self.assertEqual(a.history, b.history)
        self.assertEqual(a.step(rows[0]), b.step(rows[0]))

    def test_atomic(self):
        from attentionlab import MultiHead
        d = m.Decoder(MultiHead(2, 1))
        with self.assertRaises(ValueError):
            m.prefill(d, [[1, 2], [3]])
        self.assertEqual(d.index, 0)
