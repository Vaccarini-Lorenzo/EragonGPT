import argparse
from collections.abc import Iterator

import torch
from torch import Tensor
from torch.nn import functional as F

from src.bigram.model import BigramModel
from src.shared.data import decode, encode, get_vocab_size
from src.shared.env import require_int_env, require_path_env


def generate(model: BigramModel, idx: Tensor, num_chars: int) -> Iterator[int]:
    model.eval()
    with torch.no_grad():
        for _ in range(num_chars):
            logits = model(idx[:, -1:])                           # (1, 1, V)
            last_logits = logits[:, -1, :]                        # (1, V)
            probs = F.softmax(last_logits, dim=-1)                # (1, V)
            next_token = torch.multinomial(probs, num_samples=1)  # (1, 1)
            idx = next_token                                      # (1, 1)
            yield int(next_token.item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with the trained Bigram model.")
    parser.add_argument(
        "--prompt",
        type=str,
        default="",
        help="Optional input text used to seed generation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = require_path_env("BIGRAM_CHECKPOINT_PATH")
    num_chars = require_int_env("BIGRAM_INFERENCE_NUM_CHARS")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. Run `python3 -m src.bigram.train` first."
        )

    model = BigramModel(get_vocab_size())
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))

    if args.prompt:
        start_idx = torch.tensor([encode(args.prompt)], dtype=torch.long)
        print(args.prompt, end="", flush=True)
    else:
        start_idx = torch.zeros((1, 1), dtype=torch.long)

    for token_id in generate(model, start_idx, num_chars):
        print(decode([token_id]), end="", flush=True)
    print()


if __name__ == "__main__":
    main()
