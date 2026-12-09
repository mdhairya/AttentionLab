# AttentionLab

A first-principles implementation of scaled dot-product attention using Python lists. Each head projects queries, keys and values, applies stable softmax to scaled scores, then combines weighted values. A final projection combines heads. Attention maps are returned separately.

Use Python 3.11+ with no extra dependencies. Run `python attentionlab.py` for the deterministic two-head example and `python -m unittest discover -v` for verification. Both implementation and demo are in `attentionlab.py`; tests live in `test_attentionlab.py`.

Boolean padding flags suppress keys. Causality prevents a query from attending to later positions; a fully masked row returns zeros. There is no batch dimension, gradient support, optimized kernel, or decoding cache.
