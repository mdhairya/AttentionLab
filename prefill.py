"""Linear-time prompt ingestion for Decoder."""
from attentionlab import shape
from decoder import Decoder, position


def prefill(stream: Decoder, prompt: list[list[float]]) -> None:
    """Append a rectangular prompt to an empty or partially populated cache."""
    if not prompt:
        return
    layer = stream.layer
    if shape(prompt)[1] != layer.width:
        raise ValueError("Wrong prompt width")
    rows = [[x+p for x, p in zip(row, position(stream.index+i, layer.width))]
            for i, row in enumerate(prompt)]
    keys, values = [layer.project(rows, w) for w in layer.projections[1:3]]
    size = layer.width // layer.heads
    for i, (past_k, past_v) in enumerate(stream.history):
        part = slice(i*size, (i+1)*size)
        past_k.extend(row[part] for row in keys)
        past_v.extend(row[part] for row in values)
    stream.index += len(rows)
