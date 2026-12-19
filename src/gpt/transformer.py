from torch import nn
import torch
from torch.nn import functional as F


class AttentionHead(nn.Module):
    def __init__(self, embedding_size, head_size, context_size, dropout):
        super().__init__()
        self.head_size = head_size
        self.query = nn.Linear(embedding_size, head_size, bias=False)
        self.key = nn.Linear(embedding_size, head_size, bias=False)
        self.value = nn.Linear(embedding_size, head_size, bias=False)
        # buffer NON-TRAINABLE structure
        self.register_buffer('tril', torch.tril(torch.ones(context_size, context_size)))
        self.dropout = nn.Dropout(dropout)

    # input has shape (B, T, C)
    def forward(self, input):
        # Compute Q for all the chars in the input -> (B, T, head_size)
        q = self.query(input)
        # Compute K for all the chars in the input -> (B, T, head_size)
        k = self.key(input)
        # Compute V for all the chars in the input -> (B, T, head_size)
        v = self.value(input)

        affinity = q @ k.transpose(-2, -1)
        # Divide by root of head_size to keep variance bounded
        affinity *= self.head_size ** -0.5
        # Decoder only: mask the future tokens
        affinity = affinity.masked_fill(self.tril[:input.shape[1], :input.shape[1]] == 0, float('-inf'))
        affinity = F.softmax(affinity, dim=-1)
        affinity = self.dropout(affinity)

        # Apply value based on weighted token/char affinity
        return affinity @ v

class AttentionBlock(nn.Module):
    def __init__(self, embedding_size, head_size, context_size, attention_heads, mlp_hidden_size_multiplier, dropout):
        if head_size * attention_heads != embedding_size:
            raise ValueError("attention_heads * head_size must be equal to embedding_size")
        super().__init__()
        self.pre_attention_norm = nn.LayerNorm(embedding_size)
        self.pre_mlp_norm = nn.LayerNorm(embedding_size)
        self.heads = nn.ModuleList(AttentionHead(embedding_size, head_size, context_size, dropout) for _ in range(attention_heads))
        self.projection = nn.Linear(embedding_size, embedding_size)
        self.attn_dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(nn.Linear(embedding_size, embedding_size * mlp_hidden_size_multiplier),
                                 nn.ReLU(),
                                 nn.Linear(embedding_size * mlp_hidden_size_multiplier, embedding_size),
                                 nn.Dropout(dropout))

    # input has shape (B, T, C)
    def forward(self, input):
        input_norm = self.pre_attention_norm(input)
        heads_out = torch.cat([h(input_norm) for h in self.heads], dim=-1)
        projection = self.attn_dropout(self.projection(heads_out))
        x = input + projection
        x = x + self.mlp(self.pre_mlp_norm(x))
        return x


class TransformerBlocks(nn.Module):
    def __init__(self, embedding_size, head_size, context_size, attention_heads, mlp_hidden_size_multiplier, num_blocks, dropout):
        super().__init__()
        self.blocks = nn.Sequential(*[AttentionBlock(embedding_size, head_size, context_size, attention_heads, mlp_hidden_size_multiplier, dropout) for _ in range(num_blocks)])

    # input has shape (B, T, C)
    def forward(self, input):
        logits = self.blocks(input)
        return logits