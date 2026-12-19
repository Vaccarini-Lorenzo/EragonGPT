from torch import nn

from gpt.transformer import MultiHeadAttentionBlocks


class GPT(nn.Module):
    def __init__(self, vocab_size, embedding_size, context_size, block_num):
        super().__init__()
        self.embedding_lookup = nn.Embedding(vocab_size, embedding_size)
        self.positional_encoding = nn.Embedding(context_size, embedding_size)
        self.attention_heads = MultiHeadAttentionBlocks(block_num)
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
        tmp = self.attention_heads(tmp)
        tmp = self.norm(tmp)
        logits = self.vocab_w(tmp)
        return logits