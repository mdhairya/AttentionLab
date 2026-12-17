"""Seedable next-token selection."""
from math import exp, isfinite, fsum
from random import Random


def sample(logits: list[float], rng: Random, temperature: float = 1.,
           k: int | None = None, p: float = 1.) -> int:
    """Draw from the smallest ranked prefix reaching p of retained mass."""
    if not logits or not all(map(isfinite, logits)):
        raise ValueError("Expected finite logits")
    if not 0 < p <= 1 or not 0 < temperature or not isfinite(temperature):
        raise ValueError("Invalid sampling parameters")
    if k is not None and (type(k) != int or k < 1):
        raise ValueError("Expected positive k")
    order = sorted(range(len(logits)), key=logits.__getitem__, reverse=True)[:k]
    peak = logits[order[0]]
    weights = [exp((logits[i]-peak)/temperature) for i in order]
    threshold = p*fsum(weights)
    mass = 0.
    for end, weight in enumerate(weights, 1):
        mass += weight
        if mass >= threshold:
            break
    return rng.choices(order[:end], weights[:end])[0]
