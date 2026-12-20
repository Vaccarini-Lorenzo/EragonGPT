from collections import Counter, defaultdict
import json
from pathlib import Path
import re

PRETOKEN_RE = re.compile(
    r"""(?:['’](?:s|t|re|ve|m|ll|d))| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""",
    re.UNICODE,
)


def _merge_word(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]]) -> None:
        self.merges: list[tuple[int, int]] = list(merges)
        self.merge_ranks: dict[tuple[int, int], int] = {
            pair: 256 + i for i, pair in enumerate(self.merges)
        }
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        self._encode_cache: dict[bytes, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    @classmethod
    def train(cls, text: str, vocab_size: int) -> "BPETokenizer":
        if vocab_size < 256:
            raise ValueError(f"BPE vocab_size must be >= 256, got {vocab_size}")

        num_merges = vocab_size - 256
        chunk_counts = Counter(chunk.encode("utf-8") for chunk in PRETOKEN_RE.findall(text))
        words: list[list[int]] = [list(chunk) for chunk in chunk_counts]
        counts: list[int] = list(chunk_counts.values())

        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for word_idx, ids in enumerate(words):
            freq = counts[word_idx]
            for j in range(len(ids) - 1):
                pair = (ids[j], ids[j + 1])
                pair_counts[pair] += freq
                pair_to_words[pair].add(word_idx)

        merges: list[tuple[int, int]] = []
        for merge_idx in range(num_merges):
            if not pair_counts:
                break
            best_pair, best_count = max(pair_counts.items(), key=lambda item: item[1])
            if best_count < 2:
                break

            new_id = 256 + merge_idx
            merges.append(best_pair)

            affected = list(pair_to_words.pop(best_pair, ()))
            for word_idx in affected:
                old_ids = words[word_idx]
                freq = counts[word_idx]
                for j in range(len(old_ids) - 1):
                    old_pair = (old_ids[j], old_ids[j + 1])
                    pair_counts[old_pair] -= freq
                    if pair_counts[old_pair] <= 0:
                        pair_counts.pop(old_pair, None)

                new_ids = _merge_word(old_ids, best_pair, new_id)
                words[word_idx] = new_ids
                for j in range(len(new_ids) - 1):
                    new_pair = (new_ids[j], new_ids[j + 1])
                    pair_counts[new_pair] += freq
                    pair_to_words[new_pair].add(word_idx)

        return cls(merges)

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        cached = self._encode_cache.get(chunk_bytes)
        if cached is not None:
            return cached

        ids = list(chunk_bytes)
        while len(ids) >= 2:
            best_pair = None
            best_rank = None
            for j in range(len(ids) - 1):
                pair = (ids[j], ids[j + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None or best_rank is None:
                break
            ids = _merge_word(ids, best_pair, best_rank)

        self._encode_cache[chunk_bytes] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        token_ids: list[int] = []
        for chunk in PRETOKEN_RE.findall(text):
            token_ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return token_ids

    def decode_bytes(self, ids: list[int]) -> bytes:
        return b"".join(self.vocab[i] for i in ids)

    def decode(self, ids: list[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {
            "type": "bpe",
            "vocab_size": self.vocab_size,
            "merges": [[a, b] for a, b in self.merges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BPETokenizer":
        return cls([(a, b) for a, b in data["merges"]])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
