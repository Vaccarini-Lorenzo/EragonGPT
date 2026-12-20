import copy
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from src.gpt.device import get_device
from src.gpt.model import GPT
from src.shared.data import GPTDataset, get_batch, get_gpt_dataset
from src.shared.env import (
    require_dropout_env,
    require_env,
    require_int_env,
    require_path_env,
    require_positive_float_env,
)
from src.shared.plot import save_loss_svg


def build_model(device: torch.device, vocab_size: int) -> tuple[GPT, dict[str, int | float]]:
    embedding_size = require_int_env("GPT_EMBEDDING_SIZE")
    attention_heads = require_int_env("GPT_ATTENTION_HEADS")
    if embedding_size % attention_heads != 0:
        raise ValueError(
            f"GPT_EMBEDDING_SIZE ({embedding_size}) must be divisible by GPT_ATTENTION_HEADS ({attention_heads})"
        )

    config = {
        "vocab_size": vocab_size,
        "embedding_size": embedding_size,
        "context_size": require_int_env("GPT_CONTEXT_SIZE"),
        "attention_heads": attention_heads,
        "head_size": embedding_size // attention_heads,
        "mlp_hidden_size_multiplier": require_int_env("GPT_MLP_MULTIPLIER"),
        "block_num": require_int_env("GPT_NUM_BLOCKS"),
        "dropout": require_dropout_env("GPT_DROPOUT"),
    }
    model = GPT(**config).to(device)
    return model, config


@torch.no_grad()
def evaluate(
    model: GPT,
    data: Tensor,
    iterations: int,
    batch_size: int,
    context_size: int,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    for _ in range(iterations):
        val_batch = get_batch(data, batch_size, context_size).to(device)
        batch = val_batch[:, :-1]
        targets = val_batch[:, 1:]
        logits = model(batch)
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))
        total_loss += loss.item()
    model.train()
    return total_loss / iterations


def _format_metrics(
    step: int,
    train_loss: float,
    val_loss: float,
    dataset: GPTDataset,
) -> str:
    if dataset.tokenizer_type == "char":
        return f"step {step:5d} | train loss: {train_loss:.4f} | val loss: {val_loss:.4f}"

    train_per_char = train_loss * len(dataset.train_data) / dataset.train_chars
    val_per_char = val_loss * len(dataset.val_data) / dataset.val_chars
    val_bpb = val_loss * len(dataset.val_data) / (dataset.val_bytes * math.log(2))
    return (
        f"step {step:5d} | train: {train_loss:.4f} ({train_per_char:.4f}/ch) | "
        f"val: {val_loss:.4f} ({val_per_char:.4f}/ch, {val_bpb:.3f} bpb)"
    )


def train_model(
    model: GPT,
    dataset: GPTDataset,
    device: torch.device,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]], dict, int, float]:
    batch_size = require_int_env("GPT_BATCH_SIZE")
    context_size = require_int_env("GPT_CONTEXT_SIZE")
    learning_rate = require_positive_float_env("GPT_LEARNING_RATE")
    train_iterations = require_int_env("GPT_TRAIN_ITERATIONS")
    eval_interval = require_int_env("GPT_EVAL_INTERVAL")
    val_iterations = require_int_env("GPT_VAL_ITERATIONS")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    param_count = sum(p.numel() for p in model.parameters())
    train_ch_per_tok = dataset.train_chars / len(dataset.train_data)
    val_ch_per_tok = dataset.val_chars / len(dataset.val_data)
    print(
        f"Tokenizer: {dataset.tokenizer_type} | vocab: {dataset.vocab_size:,} | "
        f"train: {len(dataset.train_data):,} toks ({train_ch_per_tok:.2f} ch/tok) | "
        f"val: {len(dataset.val_data):,} toks ({val_ch_per_tok:.2f} ch/tok)"
    )
    print(f"Training GPT ({param_count:,} params) on {device} for {train_iterations} steps")

    train_history: list[tuple[int, float]] = []
    val_history: list[tuple[int, float]] = []
    best_val_loss = float("inf")
    best_step = 0
    best_state_dict = copy.deepcopy(model.state_dict())

    def record_eval(step: int) -> None:
        nonlocal best_val_loss, best_step, best_state_dict
        train_loss = evaluate(model, dataset.train_data, val_iterations, batch_size, context_size, device)
        val_loss = evaluate(model, dataset.val_data, val_iterations, batch_size, context_size, device)
        train_history.append((step, train_loss))
        val_history.append((step, val_loss))
        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_step = step
            best_state_dict = copy.deepcopy(model.state_dict())
            marker = " *"
        print(_format_metrics(step, train_loss, val_loss, dataset) + marker)

    model.train()
    for step in range(train_iterations):
        if step % eval_interval == 0:
            record_eval(step)

        train_batch = get_batch(dataset.train_data, batch_size, context_size).to(device)
        batch = train_batch[:, :-1]
        targets = train_batch[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))
        loss.backward()
        optimizer.step()

    record_eval(train_iterations)
    return train_history, val_history, best_state_dict, best_step, best_val_loss


def main() -> None:
    device = get_device()
    dataset = get_gpt_dataset()
    model, config = build_model(device, dataset.vocab_size)

    train_history, val_history, best_state_dict, best_step, best_val_loss = train_model(model, dataset, device)

    checkpoint_path = require_path_env("GPT_CHECKPOINT_PATH")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": config,
            "tokenizer": dataset.tokenizer_meta,
            "state_dict": best_state_dict,
        },
        checkpoint_path,
    )
    print(f"Saved best checkpoint (step {best_step}, val {best_val_loss:.4f}) to {checkpoint_path}")

    plot_path = require_path_env("GPT_PLOT_PATH")
    plot_title = require_env("GPT_PLOT_TITLE")
    param_count = sum(p.numel() for p in model.parameters())
    learning_rate = require_positive_float_env("GPT_LEARNING_RATE")
    batch_size = require_int_env("GPT_BATCH_SIZE")

    train_scale = len(dataset.train_data) / dataset.train_chars
    val_scale = len(dataset.val_data) / dataset.val_chars
    plot_train = [(s, v * train_scale) for s, v in train_history]
    plot_val = [(s, v * val_scale) for s, v in val_history]
    uniform_char_loss = math.log(config["vocab_size"]) * val_scale

    if dataset.tokenizer_type == "bpe":
        best_val_bpb = best_val_loss * len(dataset.val_data) / (dataset.val_bytes * math.log(2))
        ch_per_tok = dataset.val_chars / len(dataset.val_data)
        subtitle = (
            f"params={param_count:,}, vocab={config['vocab_size']:,} ({ch_per_tok:.2f} ch/tok), "
            f"best val={best_val_loss:.2f}/tok ({best_val_loss * val_scale:.2f}/ch, {best_val_bpb:.2f} bpb), "
            f"dropout={config['dropout']}, lr={learning_rate}"
        )
        ref_label = f"Uniform baseline ln({config['vocab_size']}) / {ch_per_tok:.2f} = {uniform_char_loss:.2f}/ch"
        train_label = "Train loss (nats/char)"
        val_label = "Val loss (nats/char)"
    else:
        subtitle = (
            f"params={param_count:,}, heads={config['attention_heads']}, blocks={config['block_num']}, "
            f"embd={config['embedding_size']}, ctx={config['context_size']}, dropout={config['dropout']}, batch={batch_size}, lr={learning_rate}"
        )
        ref_label = f"Uniform baseline ln({config['vocab_size']}) = {uniform_char_loss:.2f}"
        train_label = "Train loss"
        val_label = "Val loss"

    save_loss_svg(
        path=plot_path,
        title=plot_title,
        subtitle=subtitle,
        series=[
            {"label": train_label, "points": plot_train, "color": "#2563eb"},
            {"label": val_label, "points": plot_val, "color": "#ea580c", "dashed": True},
        ],
        reference_line=(uniform_char_loss, ref_label),
    )
    print(f"Saved loss chart to {plot_path}")


if __name__ == "__main__":
    main()
