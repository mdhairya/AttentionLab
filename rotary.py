"""Rotary causal attention with existing projection weights."""
from math import cos, sin

from attentionlab import MultiHead, attention, shape


def rotate(row: list[float], pos: int) -> list[float]:
    """Rotate each plane through pos times its inverse wavelength."""
    if not row or len(row) % 2:
        raise ValueError("Expected even head width")
    result = []
    for i in range(0, len(row), 2):
        angle = pos / 10000**(i/len(row))
        a, b = row[i:i+2]
        result.extend([a*cos(angle)-b*sin(angle), a*sin(angle)+b*cos(angle)])
    return result


def causal(layer: MultiHead, rows: list[list[float]], offset: int = 0) -> list[list[float]]:
    """Project, rotate independently within each head and recombine."""
    if shape(rows)[1] != layer.width:
        raise ValueError("Width mismatch")
    q, k, v = [layer.project(rows, p) for p in layer.projections[:3]]
    width = layer.width // layer.heads
    joined = [[] for _ in rows]
    for start in range(0, layer.width, width):
        part = slice(start, start+width)
        queries, keys = [[rotate(r[part], offset+i) for i, r in enumerate(matrix)]
                         for matrix in (q, k)]
        out, _ = attention(queries, keys, [r[part] for r in v], causal=True)
        for dst, src in zip(joined, out):
            dst.extend(src)
    return layer.project(joined, layer.projections[-1])
