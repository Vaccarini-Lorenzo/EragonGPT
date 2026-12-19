from functools import lru_cache

import torch
from torch import Tensor

from src.shared.env import require_env, require_float_env, require_path_env


@lru_cache(maxsize=1)
def _load_corpus() -> tuple[Tensor, Tensor, dict[str, int], dict[int, str]]:
    data_dir = require_path_env("DATA_DIR")
    corpus_file = require_env("CORPUS_FILE")
    train_split = require_float_env("TRAIN_SPLIT")

    corpus_path = data_dir / corpus_file
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    text = corpus_path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    encoded = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    split_idx = int(len(encoded) * train_split)
    return encoded[:split_idx], encoded[split_idx:], stoi, itos


def get_train_data() -> Tensor:
    train_data, _, _, _ = _load_corpus()
    return train_data


def get_val_data() -> Tensor:
    _, val_data, _, _ = _load_corpus()
    return val_data


def get_vocab_size() -> int:
    _, _, stoi, _ = _load_corpus()
    return len(stoi)


def encode(text: str) -> list[int]:
    _, _, stoi, _ = _load_corpus()
    unknown = sorted({ch for ch in text if ch not in stoi})
    if unknown:
        raise ValueError(f"Unsupported characters not in corpus vocabulary: {unknown!r}")
    return [stoi[ch] for ch in text]


def decode(ids: list[int]) -> str:
    _, _, _, itos = _load_corpus()
    return "".join(itos[i] for i in ids)


def get_batch(data: Tensor, batch_size: int, block_size: int) -> Tensor:
    if len(data) <= block_size:
        raise ValueError(
            f"Dataset length ({len(data)}) must be greater than block_size ({block_size})"
        )

    starts = torch.randint(len(data) - block_size, (batch_size,))
    return torch.stack([data[i : i + block_size + 1] for i in starts])
