from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from src.shared.bpe import BPETokenizer
from src.shared.env import require_env, require_float_env, require_int_env, require_path_env


@dataclass(frozen=True)
class GPTDataset:
    train_data: Tensor
    val_data: Tensor
    vocab_size: int
    tokenizer_type: str
    tokenizer_meta: dict
    train_chars: int
    val_chars: int
    val_bytes: int


@lru_cache(maxsize=1)
def get_corpus_splits() -> tuple[str, str]:
    data_dir = require_path_env("DATA_DIR")
    corpus_file = require_env("CORPUS_FILE")
    train_split = require_float_env("TRAIN_SPLIT")

    corpus_path = data_dir / corpus_file
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    text = corpus_path.read_text(encoding="utf-8")
    split_idx = int(len(text) * train_split)
    return text[:split_idx], text[split_idx:]


@lru_cache(maxsize=1)
def _load_corpus() -> tuple[Tensor, Tensor, dict[str, int], dict[int, str]]:
    train_text, val_text = get_corpus_splits()
    chars = sorted(set(train_text + val_text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    train_encoded = torch.tensor([stoi[ch] for ch in train_text], dtype=torch.long)
    val_encoded = torch.tensor([stoi[ch] for ch in val_text], dtype=torch.long)
    return train_encoded, val_encoded, stoi, itos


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


def get_gpt_dataset() -> GPTDataset:
    tokenizer_type = require_env("GPT_TOKENIZER").lower()
    train_text, val_text = get_corpus_splits()
    val_bytes = len(val_text.encode("utf-8"))

    if tokenizer_type == "char":
        train_data, val_data, stoi, _ = _load_corpus()
        return GPTDataset(
            train_data=train_data,
            val_data=val_data,
            vocab_size=len(stoi),
            tokenizer_type="char",
            tokenizer_meta={"type": "char", "chars": list(stoi.keys())},
            train_chars=len(train_text),
            val_chars=len(val_text),
            val_bytes=val_bytes,
        )

    if tokenizer_type == "bpe":
        vocab_size = require_int_env("BPE_VOCAB_SIZE")
        tokenizer_path = require_path_env("BPE_TOKENIZER_PATH")
        tokenizer = BPETokenizer.train(train_text, vocab_size=vocab_size)
        tokenizer.save(tokenizer_path)

        train_data = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
        val_data = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
        return GPTDataset(
            train_data=train_data,
            val_data=val_data,
            vocab_size=tokenizer.vocab_size,
            tokenizer_type="bpe",
            tokenizer_meta=tokenizer.to_dict(),
            train_chars=len(train_text),
            val_chars=len(val_text),
            val_bytes=val_bytes,
        )

    raise ValueError(f"Unsupported GPT_TOKENIZER={tokenizer_type!r}. Expected 'char' or 'bpe'.")


def get_batch(data: Tensor, batch_size: int, block_size: int) -> Tensor:
    if len(data) <= block_size:
        raise ValueError(
            f"Dataset length ({len(data)}) must be greater than block_size ({block_size})"
        )

    starts = torch.randint(len(data) - block_size, (batch_size,))
    return torch.stack([data[i : i + block_size + 1] for i in starts])
