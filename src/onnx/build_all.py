import argparse
import copy
import time

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.bigram.model import BigramModel
from src.gpt.device import get_device
from src.gpt.model import GPT
from src.onnx.experiments import EXPERIMENTS, BareGPT, ExperimentSpec, export_model_to_onnx
from src.shared.bpe import BPETokenizer
from src.shared.data import get_batch, get_corpus_splits, get_train_data, get_val_data, get_vocab_size
from src.shared.env import require_int_env, require_path_env


def _char_tokenizer_meta() -> dict:
    train_text, val_text = get_corpus_splits()
    chars = sorted(set(train_text + val_text))
    return {"type": "char", "chars": chars}


@torch.no_grad()
def _evaluate(
    model: nn.Module,
    data: Tensor,
    val_iters: int,
    batch_size: int,
    context_size: int,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    for _ in range(val_iters):
        batch_full = get_batch(data, batch_size, context_size).to(device)
        logits = model(batch_full[:, :-1])
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.reshape(B * T, V), batch_full[:, 1:].reshape(B * T))
        total += loss.item()
    model.train()
    return total / val_iters


def _train_model(
    model: nn.Module,
    train_data: Tensor,
    val_data: Tensor,
    spec: ExperimentSpec,
    eval_interval: int,
    val_iters: int,
    device: torch.device,
) -> tuple[float, float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec.learning_rate)
    best_val = float("inf")
    best_train = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    model.train()
    t0 = time.time()
    for step in range(spec.steps + 1):
        if step % eval_interval == 0 or step == spec.steps:
            tr = _evaluate(model, train_data, val_iters, spec.batch_size, spec.context_size, device)
            va = _evaluate(model, val_data, val_iters, spec.batch_size, spec.context_size, device)
            marker = ""
            if va < best_val:
                best_val = va
                best_train = tr
                best_state = copy.deepcopy(model.state_dict())
                marker = " *"
            print(f"  [{spec.name}] step {step:4d}/{spec.steps} | train {tr:.4f} | val {va:.4f} | {time.time() - t0:.1f}s{marker}")
            if step == spec.steps:
                break

        batch_full = get_batch(train_data, spec.batch_size, spec.context_size).to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_full[:, :-1])
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.reshape(B * T, V), batch_full[:, 1:].reshape(B * T))
        loss.backward()
        optimizer.step()

    model.load_state_dict(best_state)
    return best_train, best_val


def _build_or_load(
    spec: ExperimentSpec,
    device: torch.device,
    eval_interval: int,
    val_iters: int,
) -> tuple[nn.Module, int, dict]:
    if spec.name == "01_bigram":
        vocab_size = get_vocab_size()
        model = BigramModel(vocab_size).to(device)
        ckpt_path = require_path_env("BIGRAM_CHECKPOINT_PATH")
        if ckpt_path.is_file():
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            print(f"[{spec.name}] Reused trained checkpoint: {ckpt_path}")
        else:
            _train_model(model, get_train_data(), get_val_data(), spec, eval_interval, val_iters, device)
        return model, vocab_size, _char_tokenizer_meta()

    if spec.name == "08_bpe_preln":
        ckpt_path = require_path_env("GPT_CHECKPOINT_PATH")
        if ckpt_path.is_file():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            if ckpt.get("tokenizer", {}).get("type") == "bpe":
                model = GPT(**ckpt["config"]).to(device)
                model.load_state_dict(ckpt["state_dict"])
                print(f"[{spec.name}] Reused trained checkpoint: {ckpt_path}")
                return model, ckpt["config"]["vocab_size"], ckpt["tokenizer"]

        train_text, val_text = get_corpus_splits()
        tok = BPETokenizer.train(train_text, vocab_size=spec.bpe_vocab_size)
        train_data = torch.tensor(tok.encode(train_text), dtype=torch.long)
        val_data = torch.tensor(tok.encode(val_text), dtype=torch.long)
        model = GPT(
            vocab_size=tok.vocab_size,
            embedding_size=spec.embedding_size,
            context_size=spec.context_size,
            attention_heads=spec.attention_heads,
            head_size=spec.head_size,
            mlp_hidden_size_multiplier=spec.mlp_multiplier,
            block_num=spec.block_num,
            dropout=spec.dropout,
        ).to(device)
        _train_model(model, train_data, val_data, spec, eval_interval, val_iters, device)
        return model, tok.vocab_size, tok.to_dict()

    vocab_size = get_vocab_size()
    if spec.kind == "bare_gpt":
        model: nn.Module = BareGPT(
            vocab_size=vocab_size,
            embedding_size=spec.embedding_size,
            context_size=spec.context_size,
            attention_heads=spec.attention_heads,
            head_size=spec.head_size,
            block_num=spec.block_num,
        ).to(device)
    else:
        model = GPT(
            vocab_size=vocab_size,
            embedding_size=spec.embedding_size,
            context_size=spec.context_size,
            attention_heads=spec.attention_heads,
            head_size=spec.head_size,
            mlp_hidden_size_multiplier=spec.mlp_multiplier,
            block_num=spec.block_num,
            dropout=spec.dropout,
        ).to(device)

    params = sum(p.numel() for p in model.parameters())
    print(f"[{spec.name}] Training on {device} ({params:,} params, {spec.steps} steps)")
    _train_model(model, get_train_data(), get_val_data(), spec, eval_interval, val_iters, device)
    return model, vocab_size, _char_tokenizer_meta()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train (or reuse) and export all experiments to ONNX.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=[e.name for e in EXPERIMENTS],
        default=None,
        help="Optional subset of experiment names to build/export.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    export_dir = require_path_env("ONNX_EXPORT_DIR")
    eval_interval = require_int_env("GPT_EVAL_INTERVAL")
    val_iters = require_int_env("GPT_VAL_ITERATIONS")

    selected = [e for e in EXPERIMENTS if args.only is None or e.name in args.only]
    for spec in selected:
        model, vocab_size, tok_meta = _build_or_load(spec, device, eval_interval, val_iters)
        params = sum(p.numel() for p in model.parameters())
        out_dir = export_dir / spec.name
        meta = {
            "name": spec.name,
            "context_size": spec.context_size,
            "vocab_size": vocab_size,
            "params": params,
            "tokenizer": tok_meta,
        }
        max_diff = export_model_to_onnx(model, spec.context_size, vocab_size, out_dir, meta)
        size_mb = (out_dir / "model.onnx").stat().st_size / (1024 * 1024)
        print(f"  -> Exported {out_dir / 'model.onnx'} ({size_mb:.2f} MB, params={params:,}, max_diff={max_diff:.2e})")


if __name__ == "__main__":
    main()
