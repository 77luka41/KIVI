# Adaptive retention for KIVI prefix caches

This experiment compares a length-dependent FP16 window with fixed windows in a packed, two-bit KV cache. It uses the original KIVI PyTorch packing routines on a CPU. The experiment runs independently of the CUDA kernels and measures prefix storage and prediction quality.

## Reproduce

From the repository root, in a Python 3.9+ environment:

```sh
python -m pip install torch==2.8.0 transformers==4.49.0 numpy==2.0.2
python -m experiments.adaptive_window
```

The script downloads [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare). To use local data, pass `--model /path/to/model --text /path/to/input.txt`. The default output is `results.csv`. The checked-in [per-passage results](adaptive_results.csv) came from two identical CPU runs on macOS with Python 3.9.6. Model weights SHA-256: `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`. Text SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.

## Method

- Use 48 nonoverlapping passages, 16 per prefix length. The first 48 blocks of 529 tokens are split into three consecutive groups. Each group uses prefixes of 128, 256 or 512 tokens, respectively. Score 16 next-token predictions per passage using the same ground-truth continuation for every policy.
- For length L, the requested window is `32 * min(L // 256, 2)`. An incomplete group stays in FP16. The chosen window applies to the prefix. During evaluation, the packed prefix is restored to the model's compute dtype and used in a standard forward pass with the 16 continuation tokens.
- Use [KIVI](https://proceedings.mlr.press/v235/liu24bz.html) two-bit quantization with groups of 32. Keys are grouped along the sequence axis and values along the channel axis. The compressed cache holds packed integers, FP16 scales, FP16 minima, and the retained FP16 tail.
- Cache size is the sum of the tensor payloads of that packed prefix. It excludes model weights, Python object overhead and temporary decoding buffers. It is a storage comparison, not a peak RAM or speed measurement.
- NLL is mean negative log likelihood in nats per token. KL is the mean KL divergence from the FP16 predictive distribution to the tested distribution. Top-1 agreement is the fraction of argmax predictions matching FP16. Each policy uses a fresh cache for each continuation.

## Results

| Policy | Mean prefix bytes | NLL | KL | Top-1 agreement |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 6,881,280 | 3.3562 | 0.0000 | 100.00% |
| Fixed 0 | 1,290,240 | 3.5298 | 0.1865 | 76.82% |
| Fixed 32 | 1,889,280 | 3.4528 | 0.1184 | 80.34% |
| Fixed 64 | 2,488,320 | 3.4363 | 0.1058 | 82.68% |
| Adaptive | 1,889,280 | 3.4734 | 0.1333 | 80.47% |

The adaptive policy retains 0, 32 and 64 tokens at the three lengths. Its mean footprint matches fixed 32 exactly on this balanced sample, with 72.5% fewer bytes than FP16. The difference in NLL (adaptive minus fixed 32) was +0.0807 at 128 tokens, zero at 256 and -0.0190 at 512. The loss on short passages outweighed the gain on long ones. The two policies tied in storage averaged across this particular mixture, not on each passage. The results are descriptive for this model and corpus.

## Code layout

- `quant/torch_pack.py` isolates the original PyTorch pack and unpack routines from Triton. The existing `quant/new_pack.py` exports remain available. The reference path handles zero-range groups and uses tuple indexing.
- `quant/adaptive.py` defines the window policy and a reusable packed prefix with restoration to a Transformers DynamicCache.
- `experiments/adaptive_window.py` runs the evaluation and saves one row per policy and passage.
