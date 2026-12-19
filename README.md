# EragonGPT

A small personal exercise to experiment with decoder-only transformer architectures, largely inspired by Andrej Karpathy's lesson ([for reference](https://www.youtube.com/watch?v=kCc8FmEb1nY)).

As a big fan of *Eragon*, I decided to see how a character-level language model behaves when trained on Paolini's work. 

## Architecture Progression & Results

All models below were trained for **5,000 steps** on the cleaned *Inheritance Cycle* corpus (`3,508,990` characters, `90` unique characters, `90/10` train/validation split, uniform random baseline $\ln(90) = 4.50$). 

![Validation Loss Across Architectures](assets/comparison_val_loss.svg)

![Parameter Count by Architecture](assets/comparison_params.svg)

| Architecture | Params | Final Train Loss | Final Val Loss | Comments |
|---|---:|---:|---:|---|
| **Simple Bigram** | `8,100` | `2.41` | **`2.41`** | Simplest possible language model. As expected, it hits a hard ceiling. |
| **1 Self-Attention Head** | `9,946` | `2.31` | **`2.31`** | First jump from attending to prior context (`-0.10`) |
| **Multi-Head Attention** | `9,946` | `2.22` | **`2.21`** | Exact same param count as 1 head, yet `-0.10` better |
| **Multi-Head + 4 Blocks** | `19,162` | `2.21` | **`2.19`** | 2× params, stalled at `~3.08` for 1,000+ steps (vanishing gradients) |
| **Full Pre-LN GPT** | `57,370` | `1.73` | **`1.72`** | Residual highway + LayerNorm remove the plateau; MLP drives a `-0.47` drop |
| **Scaled Pre-LN GPT** | `10,808,154` | `1.01` | **`1.13`** | Coherent Eragon prose & dialogue. First signs of overfitting are showing |
| **(Extra) Scaled Pre-LN GPT + Dropout** | `25,562,202` | `0.88` | **`1.05`** | Best val loss (`-0.08` further drop); val plateaus around `1.05` after step `5,000` |

---

### 1. Simple Bigram Language Model

Predicts the next character using only the single previous character.

| Params | Block Size | Batch | LR | Steps |
|---:|---:|---:|---:|---:|
| `8,100` | `12` | `32` | `1e-2` | `5,000` |

![Simple Bigram Language Model](assets/bigram_loss.svg)

**Generated sample (200 chars):**
```text
Yodon ond hit ri!”
Erd Orchwar, bthobappplsiepuimal t bars. lergy ha’se waveloremyesthesindould Th wasanoushokewik h edllangoft ssplgonxpheorsseare lat minjorong war onthellvinstis tit, Shthoflissqu t
```

---

### 2. Single Self-Attention Head (No LayerNorm / Residuals / MLP)

Replaces the direct bigram table with char + position embeddings feeding a single attention head.

| Params | Embd | Ctx | Heads | Head Size | Blocks | LN / Res / MLP | Dropout | Batch | LR | Steps |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `9,946` | `32` | `32` | `1` | `32` | `1` | No | `0.0` | `32` | `1e-3` | `5,000` |

![1 Self-Attention Head](assets/gpt_1head_loss.svg)

**Generated sample (200 chars):**
```text
Ar the lcik arm whed, re
A sened ine ht. Wawhe end nin hingif er thatiro the wicay osant. Pafral ad and pter tik sorul singowongsthlew amm. The frors play on “Yout wa, rt thel ard for.
Thary iontis wa
```

---

### 3. Multi-Head Self-Attention (4 Heads × 8, No LayerNorm / Residuals / MLP)

Splits the 32-dim attention layer into 4 parallel heads of size 8. Parameter count stays identical (`9,946`), yet loss drops another `-0.10`: multiple heads can track different patterns simultaneously.

| Params | Embd | Ctx | Heads | Head Size | Blocks | LN / Res / MLP | Dropout | Batch | LR | Steps |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `9,946` | `32` | `32` | `4` | `8` | `1` | No | `0.0` | `32` | `1e-3` | `5,000` |

![Multi-Head Self-Attention](assets/gpt_multihead_loss.svg)

**Generated sample (200 chars):**
```text
Mligh thet hid as hagh yf ing ya’zit wif wigh wilbele rolee olf en, therd lleve bod mingien Sanot Shan
Erar. I’rth gon Uthere non the wardt hes ide sistingizis, esis. War ieve. Themappprih, berd bwis 
```

---

### 4. Multi-Head + 4 Stacked Blocks (No LayerNorm / Residuals / MLP)

Stacking 4 bare attention blocks doubles the parameters (`19,162`) but exposes deep-network optimization trouble: without residual connections or LayerNorm, training stalls on a flat plateau around `3.08` from step `250` to `1,250` before slowly breaking through, finishing barely ahead of 1 block (`2.19` vs. `2.21`).

| Params | Embd | Ctx | Heads | Head Size | Blocks | LN / Res / MLP | Dropout | Batch | LR | Steps |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `19,162` | `32` | `32` | `4` | `8` | `4` | No | `0.0` | `32` | `1e-3` | `5,000` |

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

| Params | Embd | Ctx | Heads | Head Size | Blocks | LN / Res / 4× MLP | Dropout | Batch | LR | Steps |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `57,370` | `32` | `32` | `4` | `8` | `4` | Yes | `0.0` | `32` | `1e-3` | `5,000` |

![Full Pre-LN GPT](assets/gpt_full_loss.svg)

**Generated sample (200 chars):**
```text
Slosion,” id as out with a purputonded with her wast?” I kirnacks, promeached awme hardlers so palless sarcon anmunding on of mein.”
“What, and nenhing as reaped angregisted when bating the eyes eireq
```

---

### 6. Scaled Pre-LN GPT (10.8M Params)

Scaling the exact same Pre-LN architecture up drops validation loss down to **`1.13`** and starts generating grammatical English sentences (still nonsense) and character names (*Eragon*). First signs of overfitting show on the `3.5M` character corpus.

| Params | Embd | Ctx | Heads | Head Size | Blocks | LN / Res / 4× MLP | Dropout | Batch | LR | Steps |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `10,808,154` | `384` | `256` | `6` | `64` | `6` | Yes | `0.0` | `64` | `3e-4` | `5,000` |

![Scaled Pre-LN GPT (10.8M)](assets/gpt_scaled_loss.svg)

**Generated sample (200 chars):**
```text
Of sometime. We can’t leave them like it’s certain making a sure to Eragon wet upon such constructions cause for use.”

Eragon went to join the above the hall and convince himself hummered in mysterio
```

---

### 7. (Extra) Scaled Pre-LN GPT + Dropout (25.6M Params)

Scaling the architecture further and adding dropout brings validation loss down to **`1.05`** (`0.88` train).

| Params | Embd | Ctx | Heads | Head Size | Blocks | LN / Res / 4× MLP | Dropout | Batch | LR | Steps |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `25,562,202` | `512` | `512` | `8` | `64` | `8` | Yes | `0.2` | `64` | `3e-4` | `5,000` |

![(Extra) Scaled Pre-LN GPT + Dropout (25.6M)](assets/gpt_scaled_dropout_loss.svg)

**Generated sample (200 chars):**
```text
The warriors of the force of a man-bearer cloud deadly wrapped onto a low tiny buildings, where from battle of a thousand man, pool green, and jet over to the bread into each with a crew of two diamon
```

---

## Legal Disclaimer

- This is a purely educational, non-commercial project; I have no intention of making any profit from it.
- All books used for local experiments were legally purchased.
- No copyrighted book text, datasets, or trained weights are included in this repository—only the source code is shared.
- *Eragon* and *The Inheritance Cycle* are the property of Christopher Paolini and their respective publishers. This project is not affiliated with or endorsed by them.
