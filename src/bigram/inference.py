import argparse

import torch
from torch import Tensor
from torch.nn import functional as F

from src.bigram.model import BigramModel
from src.shared.data import decode, encode, get_vocab_size
from src.shared.env import require_int_env, require_path_env


@torch.no_grad()
def generate(model: BigramModel, idx: Tensor, num_chars: int) -> Tensor:
    model.eval()
    for _ in range(num_chars):
        logits = model(idx)                     # (B, T, V)
        last_logits = logits[:, -1, :]          # (B, V)
        probs = F.softmax(last_logits, dim=-1)  # (B, V)
        next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)
        idx = torch.cat((idx, next_token), dim=1)             # (B, T + 1)
    return idx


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
        generated = generate(model, start_idx, num_chars)
        text = decode(generated[0].tolist())
    else:
        start_idx = torch.zeros((1, 1), dtype=torch.long)
        generated = generate(model, start_idx, num_chars)
        text = decode(generated[0, 1:].tolist())

    print(text)


if __name__ == "__main__":
    main()
