from torch import nn
from src.gpt.transformer import TransformerBlocks


class GPT(nn.Module):
    def __init__(self, vocab_size, embedding_size, context_size, attention_heads, head_size, mlp_hidden_size_multiplier, block_num):
       super().__init__()
       self.embedding_lookup = nn.Embedding(vocab_size, embedding_size)
       self.positional_encoding = nn.Embedding(context_size, embedding_size)
       self.transformers = TransformerBlocks(embedding_size, head_size, context_size,attention_heads,
                                             mlp_hidden_size_multiplier, block_num)
       self.norm = nn.LayerNorm(embedding_size)
       self.vocab_w = nn.Linear(embedding_size, vocab_size)

    # the input `x` has (B, T) where:
    # B is the batch size
    # T is the time sequence (how many tokens/chars in each chunk) 
    # (later) C is the embedding size
    def forward(self, x):
        e = self.embedding_lookup(x)        # (B, T, C)
        pos = self.positional_encoding(x)   # (B, T, C)
        tmp = e + pos
        tmp = self.transformers(tmp)
        tmp = self.norm(tmp)
        logits = self.vocab_w(tmp)
        return logits