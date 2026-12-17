"""Run python decode_bench.py for seconds by decoding strategy."""
from time import perf_counter

from decoder import Decoder, position
from attentionlab import MultiHead


def compare(length: int) -> dict[str, float]:
    """Benchmark a deterministic eight-channel sequence."""
    if length < 1:
        raise ValueError("Empty sequence")
    rows = [[(i+j) % 5 for j in range(8)] for i in range(length)]
    layer = MultiHead(8, 2)
    start = perf_counter()
    stream = Decoder(layer)
    actual = [stream.step(row) for row in rows]
    mid = perf_counter()
    prefix, expected = [], []
    for i, row in enumerate(rows):
        prefix.append([a+b for a, b in zip(row, position(i, 8))])
        output, _ = layer(prefix, prefix, prefix, causal=True)
        expected.append(output[-1])
    end = perf_counter()
    if actual != expected:
        raise ArithmeticError("Cache diverged from causal prefix")
    return {"cached": mid-start, "replay": end-mid}


if __name__ == "__main__":
    for n in (8, 16, 32):
        print(n, compare(n))
