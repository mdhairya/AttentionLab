# AttentionLab

A first-principles implementation of scaled dot-product attention using Python lists. Each head projects queries, keys and values, applies stable softmax to scaled scores, then combines weighted values. A final projection combines heads. Attention maps are returned separately.

Use Python 3.11+ with no extra dependencies. Run `python attentionlab.py` for the deterministic two-head example and `python -m unittest discover -v` for verification. Both implementation and demo are in `attentionlab.py`; tests live in `test_attentionlab.py`.

Boolean padding flags suppress keys. Causality prevents a query from attending to later positions; a fully masked row returns zeros. There is no batch dimension, gradient support, optimized kernel, or decoding cache.

## cache projected keys and values for causal decoding

Add sinusoidal positions before projection. At step t only keys through t exist, so the current query needs no explicit causal mask. Cache storage grows as O(t d) for width d. Reset between sequences and keep projections fixed. This demo accepts unpadded embeddings.

Run with Python 3.10+ from the repository root.

~~~sh
python -c "from decoder import Decoder, MultiHead; d=Decoder(MultiHead(4,2)); print([d.step([1,0,1,0]) for _ in range(2)])"
python -m unittest
~~~
