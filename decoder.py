"""Single-sequence incremental self-attention."""
from math import cos, sin

from attentionlab import MultiHead, attention, shape


def position(index: int, width: int) -> list[float]:
    """Pair sine and cosine at geometrically spaced frequencies."""
    return [(cos if i % 2 else sin)(index / 10000 ** (2 * (i // 2) / width))
            for i in range(width)]


class Decoder:
    """Keep one projected history per head for fixed model weights."""

    def __init__(self, layer: MultiHead):
        self.layer = layer
        self.reset()

    def reset(self) -> None:
        """Begin an independent sequence."""
        self.history = [([], []) for _ in range(self.layer.heads)]
        self.index = 0

    def step(self, token: list[float]) -> list[float]:
        """Append one embedding and return its contextual representation."""
        layer = self.layer
        if shape([token])[1] != layer.width:
            raise ValueError("Wrong embedding width")
        row = [x + p for x, p in zip(token, position(self.index, layer.width))]
        q, k, v = [layer.project([row], w)[0] for w in layer.projections[:3]]
        size = layer.width // layer.heads
        joined = []
        for i, (keys, values) in enumerate(self.history):
            part = slice(i * size, (i + 1) * size)
            keys.append(k[part])
            values.append(v[part])
            output, _ = attention([q[part]], keys, values)
            joined.extend(output[0])
        self.index += 1
        return layer.project([joined], layer.projections[3])[0]
