import argparse
import codecs
from collections.abc import Callable, Iterator

import torch
from torch import Tensor
from torch.nn import functional as F

from src.gpt.device import get_device
from src.gpt.model import GPT
from src.shared.bpe import BPETokenizer
from src.shared.env import (
    require_int_env,
    require_non_negative_int_env,
    require_path_env,
    require_positive_float_env,
)


def generate(
    model: GPT,
    idx: Tensor,
    num_tokens: int,
    temperature: float,
    top_k: int,
) -> Iterator[int]:
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")

    model.eval()
    with torch.no_grad():
        for _ in range(num_tokens):
            idx_cond = idx[:, -model.context_size :]                   # (1, <= context_size)
            logits = model(idx_cond)                                   # (1, T, V)
            last_logits = logits[:, -1, :] / temperature               # (1, V)
            if 0 < top_k < last_logits.size(-1):
                top_vals, _ = torch.topk(last_logits, top_k)           # (1, top_k)
                cutoff = top_vals[:, [-1]]                             # (1, 1)
                last_logits = last_logits.masked_fill(last_logits < cutoff, float("-inf"))
            probs = F.softmax(last_logits, dim=-1)                     # (1, V)
            next_token = torch.multinomial(probs, num_samples=1)       # (1, 1)
            idx = torch.cat((idx_cond, next_token), dim=1)             # (1, <= context_size + 1)
            yield int(next_token.item())


def build_codec(tokenizer_meta: dict) -> tuple[Callable[[str], list[int]], Callable[[int], str]]:
    tok_type = tokenizer_meta["type"]
    if tok_type == "bpe":
        tokenizer = BPETokenizer.from_dict(tokenizer_meta)
        utf8_stream = codecs.getincrementaldecoder("utf-8")(errors="replace")
        return tokenizer.encode, lambda token_id: utf8_stream.decode(tokenizer.decode_bytes([token_id]))

    if tok_type == "char":
        chars: list[str] = tokenizer_meta["chars"]
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}

        def encode_chars(text: str) -> list[int]:
            unknown = sorted({ch for ch in text if ch not in stoi})
            if unknown:
                raise ValueError(f"Unsupported characters not in checkpoint vocabulary: {unknown!r}")
            return [stoi[ch] for ch in text]

        return encode_chars, lambda token_id: itos[token_id]

    raise ValueError(f"Unsupported tokenizer type in checkpoint: {tok_type!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with the trained GPT model.")
    parser.add_argument(
        "--prompt",
        type=str,
        default="",
        help="Optional input text used to seed generation.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Override GPT_INFERENCE_TEMPERATURE (> 0).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override GPT_INFERENCE_TOP_K (>= 0, 0 disables top-k filtering).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    checkpoint_path = require_path_env("GPT_CHECKPOINT_PATH")
    num_tokens = require_int_env("GPT_INFERENCE_NUM_TOKENS")
    temperature = (
        args.temperature
        if args.temperature is not None
        else require_positive_float_env("GPT_INFERENCE_TEMPERATURE")
    )
    top_k = (
        args.top_k
        if args.top_k is not None
        else require_non_negative_int_env("GPT_INFERENCE_TOP_K")
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. Run `python3 -m src.gpt.train` first."
        )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = GPT(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    encode_fn, decode_token = build_codec(checkpoint["tokenizer"])

    if args.prompt:
        start_ids = encode_fn(args.prompt)
        print(args.prompt, end="", flush=True)
    else:
        start_ids = encode_fn("\n")

    start_idx = torch.tensor([start_ids], dtype=torch.long, device=device)
    for token_id in generate(model, start_idx, num_tokens, temperature=temperature, top_k=top_k):
        print(decode_token(token_id), end="", flush=True)
    print()


if __name__ == "__main__":
    main()
