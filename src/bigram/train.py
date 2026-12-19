import torch
from torch.nn import functional as F

from src.bigram.model import BigramModel
from src.shared.data import get_batch, get_train_data, get_val_data, get_vocab_size
from src.shared.env import require_int_env, require_path_env, require_positive_float_env


def train_model(model: BigramModel, train_iterations_num: int, batch_size: int, block_size: int, learning_rate: float) -> None:
    train_data = get_train_data()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for _ in range(train_iterations_num):
        # batches = [[47, 11, ... block_size + 1 ... ] [55, 87, ...] ... batch_size ... ]
        train_batch = get_batch(train_data, batch_size, block_size)
        batch = train_batch[:, :-1]
        targets = train_batch[:, 1:]

        optimizer.zero_grad()
        logits = model(batch)
        B, T, V = logits.shape
        # cross_entropy expects a 2-dimensional tensor for logits (rows: independent training points & columns: predicted values) and a one-dimensional tensor for targets (expected prediction for each training point)
        loss = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))
        print(f"training loss: {loss.item():.4f}")
        loss.backward()
        optimizer.step()


@torch.no_grad()
def validate(model: BigramModel, val_iterations_num: int, batch_size: int, block_size: int) -> None:
    val_data = get_val_data()
    cumulate_log_loss = 0.0
    for _ in range(val_iterations_num):
        val_batch = get_batch(val_data, batch_size, block_size)
        batch = val_batch[:, :-1]
        targets = val_batch[:, 1:]
        logits = model(batch)
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))
        cumulate_log_loss += loss.item()

    print(f"val loss: {(cumulate_log_loss / val_iterations_num):.4f}")


if __name__ == "__main__":
    batch_size = require_int_env("BIGRAM_BATCH_SIZE")
    block_size = require_int_env("BIGRAM_BLOCK_SIZE")
    learning_rate = require_positive_float_env("BIGRAM_LEARNING_RATE")
    train_iterations = require_int_env("BIGRAM_TRAIN_ITERATIONS")
    val_iterations = require_int_env("BIGRAM_VAL_ITERATIONS")
    checkpoint_path = require_path_env("BIGRAM_CHECKPOINT_PATH")

    model = BigramModel(get_vocab_size())
    train_model(model, train_iterations, batch_size, block_size, learning_rate)
    validate(model, val_iterations, batch_size, block_size)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    print(f"saved checkpoint to {checkpoint_path}")
