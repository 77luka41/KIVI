"""Run with python -m experiments.adaptive_window from the repository root."""
import argparse
import csv
from pathlib import Path
import urllib.request

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from quant.adaptive import PackedPrefix

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
TEXT = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
LENGTHS = (128, 256, 512)
POLICIES = {"fp16": 512, "fixed_0": 0, "fixed_32": 32, "fixed_64": 64, "adaptive": None}
COUNT, BATCH, STEPS = 16, 4, 16


def examples(tokenizer, text):
    if not text.exists():
        urllib.request.urlretrieve(TEXT, text)
    tokens = tokenizer.encode(text.read_text(encoding="utf-8"), add_special_tokens=False, verbose=False)
    # Disjoint passages, with balanced counts for each prefix length.
    stride = max(LENGTHS) + STEPS + 1
    return torch.tensor(tokens[:stride * COUNT * len(LENGTHS)]).reshape(len(LENGTHS), COUNT, stride)


@torch.inference_mode()
def evaluate(model, data):
    for length, passages in zip(LENGTHS, data):
        for start in range(0, COUNT, BATCH):
            batch = passages[start:start + BATCH]
            prefix = model(batch[:, :length], use_cache=True, logits_to_keep=1).past_key_values
            context = batch[:, length:length + STEPS]
            targets = batch[:, length + 1:length + STEPS + 1]
            for policy, window in POLICIES.items():
                packed = PackedPrefix(prefix, window)
                restored = packed.restore(model.dtype)
                assert restored.get_seq_length() == length
                logits = model(context, past_key_values=restored, use_cache=True).logits
                logp = F.log_softmax(logits.float(), dim=-1)
                if policy == "fp16":
                    reference = logp
                nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean(-1)
                kl = F.kl_div(logp, reference, log_target=True, reduction="none").sum(-1).mean(-1)
                match = (logp.argmax(-1) == reference.argmax(-1)).float().mean(-1)
                for i in range(len(batch)):
                    yield [length, start + i, policy, packed.layers[0].recent_key.size(-2),
                           packed.storage_bytes() // len(batch), nll[i].item(), kl[i].item(), match[i].item()]
        print("Completed", length, "tokens", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--text", type=Path, default=Path("tinyshakespeare.txt"))
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).eval()
    rows = list(evaluate(model, examples(tokenizer, args.text)))
    with args.output.open("w", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(["prefix", "sample", "policy", "retained", "cache_bytes", "nll", "kl", "top1_agreement"])
        out.writerows(rows)


if __name__ == "__main__":
    main()
