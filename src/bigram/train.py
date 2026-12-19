import math

import torch
from torch import Tensor
from torch.nn import functional as F

from src.bigram.model import BigramModel
from src.shared.data import get_batch, get_train_data, get_val_data, get_vocab_size
from src.shared.env import require_int_env, require_path_env, require_positive_float_env
from src.shared.plot import save_loss_svg


@torch.no_grad()
def evaluate(model: BigramModel, data: Tensor, iterations: int, batch_size: int, block_size: int) -> float:
    model.eval()
    total_loss = 0.0
    for _ in range(iterations):
        eval_batch = get_batch(data, batch_size, block_size)
        batch = eval_batch[:, :-1]
        targets = eval_batch[:, 1:]
        logits = model(batch)
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))
        total_loss += loss.item()
    model.train()
    return total_loss / iterations


def train_model(
    model: BigramModel,
    train_data: Tensor,
    val_data: Tensor,
    train_iterations_num: int,
    eval_interval: int,
    val_iterations_num: int,
    batch_size: int,
    block_size: int,
    learning_rate: float,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    train_history: list[tuple[int, float]] = []
    val_history: list[tuple[int, float]] = []

    model.train()
    for step in range(train_iterations_num):
        if step % eval_interval == 0:
            train_loss = evaluate(model, train_data, val_iterations_num, batch_size, block_size)
            val_loss = evaluate(model, val_data, val_iterations_num, batch_size, block_size)
            train_history.append((step, train_loss))
            val_history.append((step, val_loss))
            print(f"step {step:5d} | train loss: {train_loss:.4f} | val loss: {val_loss:.4f}")

        train_batch = get_batch(train_data, batch_size, block_size)
        batch = train_batch[:, :-1]
        targets = train_batch[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))
        loss.backward()
        optimizer.step()

    final_train = evaluate(model, train_data, val_iterations_num, batch_size, block_size)
    final_val = evaluate(model, val_data, val_iterations_num, batch_size, block_size)
    train_history.append((train_iterations_num, final_train))
    val_history.append((train_iterations_num, final_val))
    print(f"step {train_iterations_num:5d} | train loss: {final_train:.4f} | val loss: {final_val:.4f}")
    return train_history, val_history


def main() -> None:
    batch_size = require_int_env("BIGRAM_BATCH_SIZE")
    block_size = require_int_env("BIGRAM_BLOCK_SIZE")
    learning_rate = require_positive_float_env("BIGRAM_LEARNING_RATE")
    train_iterations = require_int_env("BIGRAM_TRAIN_ITERATIONS")
    eval_interval = require_int_env("BIGRAM_EVAL_INTERVAL")
    val_iterations = require_int_env("BIGRAM_VAL_ITERATIONS")
    checkpoint_path = require_path_env("BIGRAM_CHECKPOINT_PATH")
    plot_path = require_path_env("BIGRAM_PLOT_PATH")

    vocab_size = get_vocab_size()
    train_data = get_train_data()
    val_data = get_val_data()

    model = BigramModel(vocab_size)
    train_history, val_history = train_model(
        model,
        train_data,
        val_data,
        train_iterations,
        eval_interval,
        val_iterations,
        batch_size,
        block_size,
        learning_rate,
    )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")

    uniform_loss = math.log(vocab_size)
    save_loss_svg(
        path=plot_path,
        title="Stage 1: Simple Bigram Language Model",
        subtitle=f"vocab={vocab_size}, params={vocab_size * vocab_size:,}, batch={batch_size}, block={block_size}, lr={learning_rate}",
        series=[
            {"label": "Train loss", "points": train_history, "color": "#2563eb"},
            {"label": "Val loss", "points": val_history, "color": "#ea580c", "dashed": True},
        ],
        reference_line=(uniform_loss, f"Uniform baseline ln({vocab_size}) = {uniform_loss:.2f}"),
    )
    print(f"Saved loss chart to {plot_path}")


if __name__ == "__main__":
    main()
