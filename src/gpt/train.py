import torch
from torch import Tensor
from torch.nn import functional as F

from src.gpt.device import get_device
from src.gpt.model import GPT
from src.shared.data import get_batch, get_train_data, get_val_data, get_vocab_size
from src.shared.env import require_int_env, require_path_env, require_positive_float_env


def build_model(device: torch.device) -> tuple[GPT, dict[str, int]]:
    embedding_size = require_int_env("GPT_EMBEDDING_SIZE")
    attention_heads = require_int_env("GPT_ATTENTION_HEADS")
    if embedding_size % attention_heads != 0:
        raise ValueError(f"GPT_EMBEDDING_SIZE ({embedding_size}) must be divisible by GPT_ATTENTION_HEADS ({attention_heads})")

    config = {
        "vocab_size": get_vocab_size(),
        "embedding_size": embedding_size,
        "context_size": require_int_env("GPT_CONTEXT_SIZE"),
        "attention_heads": attention_heads,
        "head_size": embedding_size // attention_heads,
        "mlp_hidden_size_multiplier": require_int_env("GPT_MLP_MULTIPLIER"),
        "block_num": require_int_env("GPT_NUM_BLOCKS"),
    }
    model = GPT(**config).to(device)
    return model, config


@torch.no_grad()
def evaluate(model: GPT, data: Tensor, iterations: int, batch_size: int, context_size: int, device: torch.device) -> float:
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


def train_model(model: GPT, train_data: Tensor, val_data: Tensor, device: torch.device) -> None:
    batch_size = require_int_env("GPT_BATCH_SIZE")
    context_size = require_int_env("GPT_CONTEXT_SIZE")
    learning_rate = require_positive_float_env("GPT_LEARNING_RATE")
    train_iterations = require_int_env("GPT_TRAIN_ITERATIONS")
    eval_interval = require_int_env("GPT_EVAL_INTERVAL")
    val_iterations = require_int_env("GPT_VAL_ITERATIONS")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Training GPT ({param_count:,} params) on {device} for {train_iterations} steps")

    model.train()
    for step in range(train_iterations):
        if step % eval_interval == 0:
            train_loss = evaluate(model, train_data, val_iterations, batch_size, context_size, device)
            val_loss = evaluate(model, val_data, val_iterations, batch_size, context_size, device)
            print(f"step {step:5d} | train loss: {train_loss:.4f} | val loss: {val_loss:.4f}")

        train_batch = get_batch(train_data, batch_size, context_size).to(device)
        batch = train_batch[:, :-1]
        targets = train_batch[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))
        loss.backward()
        optimizer.step()

    final_train = evaluate(model, train_data, val_iterations, batch_size, context_size, device)
    final_val = evaluate(model, val_data, val_iterations, batch_size, context_size, device)
    print(f"step {train_iterations:5d} | train loss: {final_train:.4f} | val loss: {final_val:.4f}")


def main() -> None:
    device = get_device()
    train_data = get_train_data()
    val_data = get_val_data()
    model, config = build_model(device)

    train_model(model, train_data, val_data, device)

    checkpoint_path = require_path_env("GPT_CHECKPOINT_PATH")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config, "state_dict": model.state_dict()}, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()
