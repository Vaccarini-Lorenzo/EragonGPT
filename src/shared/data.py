from functools import lru_cache
import os
from pathlib import Path

import torch
from torch import Tensor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _require_env(name: str) -> str:
    _load_dotenv(ENV_PATH)
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _require_int_env(name: str) -> int:
    raw = _require_env(name)
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def _require_float_env(name: str) -> float:
    raw = _require_env(name)
    value = float(raw)
    if not (0.0 < value < 1.0):
        raise ValueError(f"{name} must be between 0 and 1, got {value}")
    return value


@lru_cache(maxsize=1)
def _load_corpus() -> tuple[Tensor, Tensor, dict[str, int], dict[int, str]]:
    data_dir = Path(_require_env("DATA_DIR"))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    corpus_file = _require_env("CORPUS_FILE")
    train_split = _require_float_env("TRAIN_SPLIT")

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
    return [stoi[ch] for ch in text]


def decode(ids: list[int]) -> str:
    _, _, _, itos = _load_corpus()
    return "".join(itos[i] for i in ids)


def get_batch(data: Tensor) -> Tensor:
    batch_size = _require_int_env("BATCH_SIZE")
    block_size = _require_int_env("BLOCK_SIZE")

    if len(data) <= block_size:
        raise ValueError(
            f"Dataset length ({len(data)}) must be greater than BLOCK_SIZE ({block_size})"
        )

    starts = torch.randint(len(data) - block_size, (batch_size,))
    return torch.stack([data[i : i + block_size + 1] for i in starts])
