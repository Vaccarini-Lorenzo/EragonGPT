# EragonGPT

A small personal exercise to experiment with decoder-only transformer architectures (inspired by nanoGPT).

## About

I am a big fan of *Eragon* and *The Inheritance Cycle*, so I decided to see how a character-level language model behaves when trained on the books.

## Architecture Progression & Results

All models below were trained for **5,000 steps** on the cleaned *Inheritance Cycle* character corpus (`3,508,990` characters, `90` unique characters, `90/10` train/validation split, uniform random baseline $\ln(90) = 4.50$). Attention runs share the same CPU-friendly setup (`batch_size = 32`, `context_size = 32`, `embedding_size = 32`, `lr = 1e-3`).

![Validation Loss Across Architectures](assets/comparison_val_loss.svg)

| Architecture | Params | Final Train Loss | Final Val Loss | Key Takeaway |
|---|---:|---:|---:|---|
| **Simple Bigram** | `8,100` | `2.41` | **`2.41`** | Predicts next char from 1 char only; hits hard ceiling |
| **1 Self-Attention Head** *(no LN/res/MLP)* | `9,946` | `2.31` | **`2.31`** | First jump from attending to prior context (`-0.10`) |
| **Multi-Head Attention (4 × 8)** *(no LN/res/MLP)* | `9,946` | `2.22` | **`2.21`** | Exact same param count as 1 head, yet `-0.10` better |
| **Multi-Head + 4 Blocks** *(no LN/res/MLP)* | `19,162` | `2.21` | **`2.19`** | 2× params, stalled at `~3.08` for 1,000+ steps (vanishing gradients) |
| **Full Pre-LN GPT** *(4 Heads, 4 Blocks + Residuals + LayerNorm + 4× MLP)* | `57,370` | `1.73` | **`1.72`** | Residual highway + LayerNorm remove the plateau; MLP drives a `-0.47` drop |

---

### 1. Simple Bigram Language Model

Predicts the next character using only the single previous character (`nn.Embedding(90, 90)`).

![Simple Bigram Language Model](assets/bigram_loss.svg)

**Generated sample (200 chars):**
```text
Yodon ond hit ri!”
Erd Orchwar, bthobappplsiepuimal t bars. lergy ha’se waveloremyesthesindould Th wasanoushokewik h edllangoft ssplgonxpheorsseare lat minjorong war onthellvinstis tit, Shthoflissqu t
```

---

### 2. Single Self-Attention Head (No LayerNorm / Residuals / MLP)

Replaces the direct bigram table with token + position embeddings feeding a single causal attention head (`head_size = 32`).

![1 Self-Attention Head](assets/gpt_1head_loss.svg)

**Generated sample (200 chars):**
```text
Ar the lcik arm whed, re
A sened ine ht. Wawhe end nin hingif er thatiro the wicay osant. Pafral ad and pter tik sorul singowongsthlew amm. The frors play on “Yout wa, rt thel ard for.
Thary iontis wa
```

---

### 3. Multi-Head Self-Attention (4 Heads × 8, No LayerNorm / Residuals / MLP)

Splits the 32-dim attention layer into 4 parallel heads of size 8. Parameter count stays identical (`9,946`), yet loss drops another `-0.10` because multiple heads can track different patterns simultaneously.

![Multi-Head Self-Attention](assets/gpt_multihead_loss.svg)

**Generated sample (200 chars):**
```text
Mligh thet hid as hagh yf ing ya’zit wif wigh wilbele rolee olf en, therd lleve bod mingien Sanot Shan
Erar. I’rth gon Uthere non the wardt hes ide sistingizis, esis. War ieve. Themappprih, berd bwis 
```

---

### 4. Multi-Head + 4 Stacked Blocks (No LayerNorm / Residuals / MLP)

Stacking 4 bare attention blocks doubles the parameters (`19,162`) but exposes deep-network optimization trouble: without residual connections or LayerNorm, training stalls on a flat plateau around `3.08` from step `250` to `1,250` before slowly breaking through, finishing barely ahead of 1 block (`2.19` vs. `2.21`).

![Multi-Head + 4 Blocks](assets/gpt_multiblock_loss.svg)

**Generated sample (200 chars):**
```text
“silz.
Rhik ca judes. Sathed agtrexwd didare colpehed pas adid
es cowas furkearaci, bar to ung mepantaa Grladapiets.”
“Thef, gull one fare oum, doner old an saradrem. Foon,’s und, Naself the have ying
```

---

### 5. Full Pre-LN GPT (Residuals + LayerNorm + Projection + 4× MLP)

Adding Pre-LN LayerNorm, residual skip connections (`x + attn(ln(x))`, `x + mlp(ln(x))`), the head output projection ($W_O$), and a 4× feedforward MLP eliminates the optimization plateau completely (`2.48` by step `250`) and drives validation loss down to **`1.72`**.

![Full Pre-LN GPT](assets/gpt_full_loss.svg)

**Generated sample (200 chars):**
```text
Slosion,” id as out with a purputonded with her wast?” I kirnacks, promeached awme hardlers so palless sarcon anmunding on of mein.”
“What, and nenhing as reaped angregisted when bating the eyes eireq
```

---

## Legal Disclaimer

- This is a purely educational, non-commercial project; I have no intention of making any profit from it.
- All books used for local experiments were legally purchased.
- No copyrighted book text, datasets, or trained weights are included in this repository—only the source code is shared.
- *Eragon* and *The Inheritance Cycle* are the property of Christopher Paolini and their respective publishers. This project is not affiliated with or endorsed by them.
