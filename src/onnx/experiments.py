import copy
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ort.set_default_logger_severity(3)
from torch import Tensor, nn
from torch.nn import functional as F

from src.gpt.transformer import AttentionHead


class BareAttentionBlock(nn.Module):
    def __init__(self, embedding_size: int, head_size: int, context_size: int, attention_heads: int) -> None:
        if head_size * attention_heads != embedding_size:
            raise ValueError("attention_heads * head_size must equal embedding_size")
        super().__init__()
        self.heads = nn.ModuleList(
            AttentionHead(embedding_size, head_size, context_size, dropout=0.0)
            for _ in range(attention_heads)
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat([h(x) for h in self.heads], dim=-1)


class BareGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_size: int,
        context_size: int,
        attention_heads: int,
        head_size: int,
        block_num: int,
    ) -> None:
        super().__init__()
        self.context_size = context_size
        self.embedding_lookup = nn.Embedding(vocab_size, embedding_size)
        self.positional_encoding = nn.Embedding(context_size, embedding_size)
        self.blocks = nn.Sequential(
            *[
                BareAttentionBlock(embedding_size, head_size, context_size, attention_heads)
                for _ in range(block_num)
            ]
        )
        self.vocab_w = nn.Linear(embedding_size, vocab_size)

    def forward(self, x: Tensor) -> Tensor:
        e = self.embedding_lookup(x)
        pos = self.positional_encoding(torch.arange(x.shape[1], device=x.device))
        return self.vocab_w(self.blocks(e + pos))


class _DynamicMaskAttentionHead(nn.Module):
    """Export wrapper sharing Q/K/V weights without baking constant tril buffers into ONNX."""

    def __init__(self, head: AttentionHead) -> None:
        super().__init__()
        self.head_size = head.head_size
        self.query = head.query
        self.key = head.key
        self.value = head.value

    def forward(self, x: Tensor) -> Tensor:
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        affinity = (q @ k.transpose(-2, -1)) * (self.head_size ** -0.5)
        pos = torch.arange(x.shape[1], device=x.device)
        causal_mask = pos.unsqueeze(0) > pos.unsqueeze(1)
        affinity = affinity.masked_fill(causal_mask, float("-inf"))
        return F.softmax(affinity, dim=-1) @ v


def _strip_tril_buffers(model: nn.Module) -> nn.Module:
    export_model = copy.deepcopy(model).to("cpu").eval()

    def replace_heads(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, AttentionHead):
                setattr(module, name, _DynamicMaskAttentionHead(child))
            else:
                replace_heads(child)

    replace_heads(export_model)
    return export_model


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    kind: str  # "bigram" | "bare_gpt" | "gpt"
    tokenizer: str  # "char" | "bpe"
    context_size: int
    embedding_size: int
    attention_heads: int
    head_size: int
    mlp_multiplier: int
    block_num: int
    dropout: float
    batch_size: int
    learning_rate: float
    steps: int
    bpe_vocab_size: int = 0


EXPERIMENTS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec("01_bigram", "bigram", "char", 12, 0, 0, 0, 0, 0, 0.0, 32, 1e-2, 5000),
    ExperimentSpec("02_1head", "bare_gpt", "char", 32, 32, 1, 32, 0, 1, 0.0, 32, 1e-3, 5000),
    ExperimentSpec("03_multihead", "bare_gpt", "char", 32, 32, 4, 8, 0, 1, 0.0, 32, 1e-3, 5000),
    ExperimentSpec("04_multiblock_bare", "bare_gpt", "char", 32, 32, 4, 8, 0, 4, 0.0, 32, 1e-3, 5000),
    ExperimentSpec("05_full_preln", "gpt", "char", 32, 32, 4, 8, 4, 4, 0.0, 32, 1e-3, 5000),
    ExperimentSpec("06_scaled_preln", "gpt", "char", 256, 384, 6, 64, 4, 6, 0.0, 64, 3e-4, 5000),
    ExperimentSpec("07_scaled_dropout", "gpt", "char", 512, 512, 8, 64, 4, 8, 0.2, 64, 3e-4, 5000),
    ExperimentSpec("08_bpe_preln", "gpt", "bpe", 256, 384, 6, 64, 4, 6, 0.3, 64, 3e-4, 5000, bpe_vocab_size=2000),
)


def export_model_to_onnx(
    model: nn.Module,
    context_size: int,
    vocab_size: int,
    out_dir: Path,
    meta: dict,
) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"
    meta_path = out_dir / "meta.json"

    ref_model = model.to("cpu").eval()
    export_model = _strip_tril_buffers(ref_model)

    dummy_len = min(8, context_size)
    if dummy_len < 2:
        raise ValueError(f"context_size must be >= 2 for dynamic ONNX export, got {context_size}")
    dummy_ids = torch.zeros((1, dummy_len), dtype=torch.long)

    seq_dim = torch.export.Dim("seq_len", min=1, max=context_size)
    batch_dim = torch.export.Dim("batch", min=1)

    torch.onnx.export(
        export_model,
        (dummy_ids,),
        str(onnx_path),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_shapes=({0: batch_dim, 1: seq_dim},),
        opset_version=18,
        dynamo=True,
        external_data=False,
    )

    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Verify numerical parity across multiple dynamic sequence lengths
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    test_lengths = sorted({1, min(7, context_size), min(32, context_size)})
    rng = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for seq_len in test_lengths:
            sample = torch.randint(0, vocab_size, (1, seq_len), dtype=torch.long, generator=rng)
            pt_logits = ref_model(sample).numpy()
            ort_logits = session.run(["logits"], {"input_ids": sample.numpy()})[0]
            diff = float(np.max(np.abs(pt_logits - ort_logits)))
            max_diff = max(max_diff, diff)

    if max_diff >= 1e-4:
        raise RuntimeError(f"ONNX parity check failed for {out_dir.name}: max_diff={max_diff:.2e}")
    return max_diff
