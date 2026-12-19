import torch
from src.bigram.model import BigramModel
from torch.nn import functional as F
from src.shared.data import get_batch, get_train_data, get_val_data, get_vocab_size
from src.shared.env import require_path_env

learning_rate = 1e-2

def train_model(model, train_iterations_num: int):
    train_data = get_train_data()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)


    for _ in range(train_iterations_num):
        # batches = [[47, 11, ... block_size + 1 ... ] [55, 87, ...] ... batch_size ... ]
        train_batch = get_batch(train_data)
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

@torch.no_grad
def validate(model, val_iterations_num):
    val_data = get_val_data()
    cumulate_log_loss = 0
    for _ in range(val_iterations_num):
        val_batch = get_batch(val_data)
        batch = val_batch[:, :-1]
        targets = val_batch[:, 1:]
        logits = model(batch)
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))
        cumulate_log_loss += loss.item()
    
    print(f"val loss: {(cumulate_log_loss / val_iterations_num):.4f}")

if __name__ == "__main__":
    model = BigramModel(get_vocab_size())
    train_model(model, train_iterations_num=20000)
    validate(model, val_iterations_num=1000)

    checkpoint_path = require_path_env("BIGRAM_CHECKPOINT_PATH")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    print(f"saved checkpoint to {checkpoint_path}")