"""A random transformer and an uncached reference for all five lessons."""
import torch

from model.config import ModelConfig
from model.layers import DecoderLM


def tiny(seed=10):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        config = ModelConfig(vocab_size=19, d_model=16, n_layers=2, n_q_heads=4,
                             n_kv_heads=2, d_ff=32, max_seq_len=64)
        return DecoderLM(config=config).eval()


@torch.inference_mode()
def greedy(model, prompt, count):
    tokens = list(prompt)
    for _ in range(count):
        logits = model(torch.tensor([tokens]))
        tokens.append(int(logits[0, -1].argmax()))
    return tokens[len(prompt):]
