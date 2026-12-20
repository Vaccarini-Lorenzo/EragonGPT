import argparse
import codecs
from collections.abc import Callable, Iterator
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)

from src.shared.bpe import BPETokenizer
from src.shared.env import (
    require_int_env,
    require_non_negative_int_env,
    require_positive_float_env,
)


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def generate(
    session: ort.InferenceSession,
    context_size: int,
    start_ids: list[int],
    num_tokens: int,
    temperature: float,
    top_k: int,
) -> Iterator[int]:
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")

    ids = list(start_ids)
    rng = np.random.default_rng()
    for _ in range(num_tokens):
        window = np.array([ids[-context_size:]], dtype=np.int64)
        logits = session.run(["logits"], {"input_ids": window})[0][0, -1].astype(np.float64)
        logits = logits / temperature

        if 0 < top_k < logits.size:
            cutoff = np.partition(logits, -top_k)[-top_k]
            logits = np.where(logits < cutoff, -np.inf, logits)

        probs = _softmax(logits)
        next_token = int(rng.choice(len(probs), p=probs))
        ids.append(next_token)
        yield next_token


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
                raise ValueError(f"Unsupported characters not in vocabulary: {unknown!r}")
            return [stoi[ch] for ch in text]

        return encode_chars, lambda token_id: itos[token_id]

    raise ValueError(f"Unsupported tokenizer type in meta.json: {tok_type!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run zero-PyTorch inference with an exported ONNX model.")
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to an exported model directory (containing model.onnx and meta.json).",
    )
    parser.add_argument("--prompt", type=str, default="", help="Optional seed prompt.")
    parser.add_argument("--num-tokens", type=int, default=None, help="Override GPT_INFERENCE_NUM_TOKENS.")
    parser.add_argument("--temperature", type=float, default=None, help="Override GPT_INFERENCE_TEMPERATURE (> 0).")
    parser.add_argument("--top-k", type=int, default=None, help="Override GPT_INFERENCE_TOP_K (>= 0, 0 disables).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    onnx_path = args.model / "model.onnx"
    meta_path = args.model / "meta.json"
    if not onnx_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Expected model.onnx and meta.json inside {args.model}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    num_tokens = args.num_tokens if args.num_tokens is not None else require_int_env("GPT_INFERENCE_NUM_TOKENS")
    temperature = (
        args.temperature
        if args.temperature is not None
        else require_positive_float_env("GPT_INFERENCE_TEMPERATURE")
    )
    top_k = args.top_k if args.top_k is not None else require_non_negative_int_env("GPT_INFERENCE_TOP_K")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    encode_fn, decode_token = build_codec(meta["tokenizer"])

    if args.prompt:
        start_ids = encode_fn(args.prompt)
        print(args.prompt, end="", flush=True)
    else:
        start_ids = encode_fn("\n")

    for token_id in generate(
        session=session,
        context_size=int(meta["context_size"]),
        start_ids=start_ids,
        num_tokens=num_tokens,
        temperature=temperature,
        top_k=top_k,
    ):
        print(decode_token(token_id), end="", flush=True)
    print()


if __name__ == "__main__":
    main()
