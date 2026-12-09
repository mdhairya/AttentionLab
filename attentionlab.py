"""Scaled dot-product and projected multi-head attention."""
from math import exp, fsum, isfinite, sqrt
from random import Random


def shape(matrix):
    if not matrix or not matrix[0]:
        raise ValueError("Matrices must be nonempty")
    width = len(matrix[0])
    if any(len(row) != width or not all(map(isfinite, row)) for row in matrix):
        raise ValueError("Matrices must be rectangular and finite")
    return len(matrix), width


def dot(left, right):
    return fsum(x * y for x, y in zip(left, right))


def attention(query, key, value, *, causal=False, padding=None):
    length, width = shape(query)
    columns, key_width = shape(key)
    value_length, value_width = shape(value)
    if width != key_width or columns != value_length:
        raise ValueError("Incompatible attention dimensions")
    if causal and length != columns:
        raise ValueError("Causal attention requires aligned query and key lengths")
    if padding is None:
        padding = [False] * columns
    if len(padding) != columns or any(type(x) is not bool for x in padding):
        raise ValueError("Expected one boolean padding flag per key")
    scale = sqrt(width)
    result, weights = [], []
    for i, row in enumerate(query):
        scores = {j: dot(row, key[j]) / scale for j in range(columns)
                  if not padding[j] and (not causal or j <= i)}
        probabilities = [0.0] * columns
        if scores:
            top = max(scores.values())
            exponents = {j: exp(score - top) for j, score in scores.items()}
            total = fsum(exponents.values())
            for j, weight in exponents.items():
                probabilities[j] = weight / total
        result.append([dot(probabilities, [row[c] for row in value]) for c in range(value_width)])
        weights.append(probabilities)
    return result, weights


class MultiHead:
    def __init__(self, width, heads, seed=42):
        if type(width) is not int or type(heads) is not int or heads < 1 or width < 1 or width % heads:
            raise ValueError("Width must be divisible by a positive head count")
        self.width, self.heads = width, heads
        rng = Random(seed)
        bound = 1 / sqrt(width)
        self.projections = [[[rng.uniform(-bound, bound) for _ in range(width)]
                             for _ in range(width)] for _ in range(4)]

    @staticmethod
    def project(matrix, projection):
        return [[dot(row, column) for column in projection] for row in matrix]

    def __call__(self, query, key, value, **mask):
        inputs = (query, key, value)
        if any(shape(matrix)[1] != self.width for matrix in inputs):
            raise ValueError("Input width does not match projection width")
        projected = [self.project(x, w) for x, w in zip(inputs, self.projections)]
        width = self.width // self.heads
        combined, weights = [[] for _ in query], []
        for start in range(0, self.width, width):
            chunks = [[[x for x in row[start:start + width]] for row in matrix] for matrix in projected]
            output, head = attention(*chunks, **mask)
            for joined, row in zip(combined, output):
                joined.extend(row)
            weights.append(head)
        # Keep fully masked outputs zero; the output projection has no bias.
        return self.project(combined, self.projections[-1]), weights


if __name__ == "__main__":
    rows = [[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 0, 0]]
    result, heads = MultiHead(4, 2)(rows, rows, rows, causal=True)
    print(f"Output: {len(result)} x {len(result[0])}")
    print("First head:", [[round(x, 3) for x in row] for row in heads[0]])
