# Adaptive retention for KIVI prefix caches

This experiment uses KIVI's PyTorch packing routines on a CPU. It compares fixed FP16 windows with a length-dependent policy that retains 0, 32 and 64 tokens for prefixes of 128, 256 and 512 tokens.

## Reproduce

Run from the repository root with Python 3.9+.

```sh
python -m pip install torch==2.8.0 transformers==4.49.0 numpy==2.0.2
python -m experiments.adaptive_window
```

The script downloads SmolLM2-135M-Instruct and Tiny Shakespeare. It scores 16 next-token predictions on each of 48 passages. The reference is an FP16 prefix. Cache size includes packed data, group minima, scales and the FP16 tail. The experiment measures stored prefix bytes, excluding working memory and model weights.

At the same average budget of 1,889,280 bytes per prefix, the adaptive policy had a mean negative log likelihood of 3.4734 versus 3.4528 for the fixed 32-token window. The improvement on long prefixes was outweighed by the loss on short prefixes.
