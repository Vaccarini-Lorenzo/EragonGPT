# EragonGPT

A small personal exercise to experiment with decoder-only transformer architectures, largely inspired by Andrej Karpathy's lesson ([for reference](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=1665s)).

As big fan of *Eragon*, I decided to see how a character-level language model behaves when trained on Paolini's work. 

## Architecture Progression & Results

All models below were trained for **5,000 steps** on the cleaned *Inheritance Cycle* corpus (`3,508,990` characters, `90` unique characters, `90/10` train/validation split, uniform random baseline $\ln(90) = 4.50$). 

<p align="center">
  <img src="assets/comparison_val_loss.svg" alt="Validation Loss Across Architectures" width="49%" />
  <img src="assets/comparison_params.svg" alt="Parameter Count by Architecture" width="49%" />
</p>

| Architecture | Params | Final Train Loss | Final Val Loss | Comments |
|---|---:|---:|---:|---|
| **Simple Bigram** | `8,100` | `2.41` | **`2.41`** | Simplest possible language model. As such, hits a hard ceiling. |
| **1 Self-Attention Head** | `9,946` | `2.31` | **`2.31`** | First jump from attending to prior context (`-0.10`) |
| **Multi-Head Attention (4 × 8)** | `9,946` | `2.22` | **`2.21`** | Exact same param count as 1 head, yet `-0.10` better |
| **Multi-Head + 4 Blocks** | `19,162` | `2.21` | **`2.19`** | 2× params, stalled at `~3.08` for 1,000+ steps (vanishing gradients) |
| **Full Pre-LN GPT** *(4 Heads, 4 Blocks + Residuals + LayerNorm + 4× MLP)* | `57,370` | `1.73` | **`1.72`** | Residual highway + LayerNorm remove the plateau; MLP drives a `-0.47` drop |
| **Scaled Pre-LN GPT** *(6 Heads, 6 Blocks, Embd 384, Ctx 256)* | `10,808,154` | `1.01` | **`1.13`** | Coherent Eragon prose & dialogue; train/val gap (`0.12`) shows overfitting kicking in |

---

### 1. Simple Bigram Language Model

Predicts the next character using only the single previous character.

![Simple Bigram Language Model](assets/bigram_loss.svg)

**Generated sample (200 chars):**
```text
Yodon ond hit ri!”
Erd Orchwar, bthobappplsiepuimal t bars. lergy ha’se waveloremyesthesindould Th wasanoushokewik h edllangoft ssplgonxpheorsseare lat minjorong war onthellvinstis tit, Shthoflissqu t
```

---

### 2. Single Self-Attention Head (No LayerNorm / Residuals / MLP)

Replaces the direct bigram table with char + position embeddings feeding a single attention head (`head_size = 32`).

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

### 6. Scaled Pre-LN GPT (10.8M Params)

NOT CPU-friendy.
Scaling the exact same Pre-LN architecture to `embedding_size = 384`, `context_size = 256`, `6` heads (`head_size = 64`), `6` blocks, `batch_size = 64`, and `lr = 3e-4` drops validation loss down to **`1.13`** and starts generating grammatical English sentences (still nonsense) and character names (*Eragon*). First signs of overfitting show on the `3.5M` character corpus.

![Scaled Pre-LN GPT (10.8M)](assets/gpt_scaled_loss.svg)

**Generated sample (200 chars):**
```text
Of sometime. We can’t leave them like it’s certain making a sure to Eragon wet upon such constructions cause for use.”

Eragon went to join the above the hall and convince himself hummered in mysterio
```

---

## Legal Disclaimer

- This is a purely educational, non-commercial project; I have no intention of making any profit from it.
- All books used for local experiments were legally purchased.
- No copyrighted book text, datasets, or trained weights are included in this repository—only the source code is shared.
- *Eragon* and *The Inheritance Cycle* are the property of Christopher Paolini and their respective publishers. This project is not affiliated with or endorsed by them.
