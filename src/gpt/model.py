from torch import nn
import torch
from src.gpt.transformer import TransformerBlocks


class GPT(nn.Module):
    def __init__(self, vocab_size, embedding_size, context_size, attention_heads, head_size, mlp_hidden_size_multiplier, block_num, dropout):
       super().__init__()
       self.context_size = context_size
       self.embedding_lookup = nn.Embedding(vocab_size, embedding_size)
       self.positional_encoding = nn.Embedding(context_size, embedding_size)
       self.transformers = TransformerBlocks(embedding_size, head_size, context_size, attention_heads,
                                             mlp_hidden_size_multiplier, block_num, dropout)
       self.norm = nn.LayerNorm(embedding_size)
       self.vocab_w = nn.Linear(embedding_size, vocab_size)

    # input has (B, T) where:
    # B is the batch size
    # T is the time sequence (how many tokens/chars in each chunk) 
    # (later) C is the embedding size
    def forward(self, input):
        # (B, T, C)
        e = self.embedding_lookup(input)
        # (T, C)
        pos = self.positional_encoding(torch.arange(input.shape[1], device=input.device))
        tmp = e + pos
        tmp = self.transformers(tmp)
        tmp = self.norm(tmp)
        logits = self.vocab_w(tmp)
        return logits