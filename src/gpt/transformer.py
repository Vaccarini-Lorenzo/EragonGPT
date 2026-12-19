from torch import nn


class TransformerHead(nn.Module):
    def __init__(self, embedding_size, head_size):
        super().__init__()
        self.query = nn.Linear(embedding_size, head_size, bias=False)
        self.key = nn.Linear(embedding_size, head_size, bias=False)
        self.value = nn.Linear(embedding_size, head_size, bias=False)

    # embedding is B x C
    def forward(self, embedding):
        pass

class TransformerBlock(nn.Module):
    pass

class MultiHeadAttentionBlocks(nn.Module):
    pass