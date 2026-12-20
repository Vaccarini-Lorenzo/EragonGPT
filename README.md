# EragonGPT

A small personal exercise to experiment with decoder-only transformer architectures, largely inspired by Andrej Karpathy's lesson ([for reference](https://www.youtube.com/watch?v=kCc8FmEb1nY)).

As a big fan of *Eragon*, I decided to see how a character-level language model behaves when trained on Paolini's work.

## Architecture Progression & Results

As a learning excercise, rather than jumping straight to a finished Transformer, the experiments below are built **additively**: starting from the simplest possible character baseline, each architecture builds directly on top of the previous one by introducing (or scaling) one piece at a time. That makes it easy to see what each component actually buys in terms of validation loss and generated text.

All runs were trained on the cleaned *Inheritance Cycle* corpus (`3,508,990` characters, `90` unique characters, `90/10` train/validation split, uniform char baseline $\ln(90) = 4.50$). Every chart compares the first **5,000 steps** on the same char-normalized axis (`nats/char`, so character and BPE runs remain apples-to-apples).

![Validation Loss Across Architectures](assets/comparison_val_loss.svg)

![Parameter Count by Architecture](assets/comparison_params.svg)

| Architecture | Params | Final Train Loss | Final Val Loss | Comments |
|---|---:|---:|---:|---|
| **Simple Bigram** | `8,100` | `2.41` | **`2.41`** | Simplest possible language model. As expected, it hits a hard ceiling. |
| **1 Self-Attention Head** | `9,946` | `2.31` | **`2.31`** | First jump from attending to prior context (`-0.10`) |
| **Multi-Head Attention** | `9,946` | `2.22` | **`2.21`** | Exact same param count as 1 head, yet `-0.10` better |
| **Multi-Head + 4 Blocks** | `19,162` | `2.21` | **`2.19`** | 2× params, stalled at `~3.08` for 1,000+ steps (vanishing gradients) |
| **Full Pre-LN GPT** | `57,370` | `1.73` | **`1.72`** | Residual connections + LayerNorm remove the plateau; MLP drives a `-0.47` drop |
| **Scaled Pre-LN GPT** | `10,808,154` | `1.01` | **`1.13`** | Eragon-like prose & dialogue; first signs of overfitting appear |
| **(Extra) Scaled Pre-LN GPT + Dropout** | `25,562,202` | `0.88` | **`1.05`** | Low improvement to network size improvement but cleaner spelling & phrasing |
| **BPE Pre-LN GPT (Vocab 2K)** | `12,276,944` | `0.80/ch` *(2.61/tok)* | **`1.03/ch`** *(3.38/tok)* | New best (`1.46 bpb`) with half the params of Step 7; best val at step 4,000 before overfitting |

---

### 1. Simple Bigram

| Params | Block Size | Batch | LR | Steps |
|---:|---:|---:|---:|---:|
| `8,100` | `12` | `32` | `1e-2` | `5,000` |

A lookup table that predicts the next character using **only the single previous character**. None of the tokens in a sequence talk to each other yet, so the model can only learn pairwise letter frequencies and quickly hits a hard ceiling at **`2.41`**.

![Simple Bigram Language Model](assets/bigram_loss.svg)

**Generated sample (200 chars):**
```text
Yodon ond hit ri!”
Erd Orchwar, bthobappplsiepuimal t bars. lergy ha’se waveloremyesthesindould Th wasanoushokewik h edllangoft ssplgonxpheorsseare lat minjorong war onthellvinstis tit, Shthoflissqu t
```

---

### 2. Adding a Single Self-Attention Head

| Params | Embd | Ctx | Heads | Head Size | Blocks | LN / Res / MLP | Dropout | Batch | LR | Steps |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `9,946` | `32` | `32` | `1` | `32` | `1` | No | `0.0` | `32` | `1e-3` | `5,000` |

To break the bigram ceiling, the direct lookup table is replaced with character + positional embeddings and introduce **one self-attention head**.

Tokens can now look back across the previous 32 characters instead of just 1, immediately dropping validation loss from `2.41` down to **`2.31`** and producing recognizable short words like `the`, `and`, `for`.


![1 Self-Attention Head](assets/gpt_1head_loss.svg)

**Generated sample (200 chars):**
```text
Ar the lcik arm whed, re
A sened ine ht. Wawhe end nin hingif er thatiro the wicay osant. Pafral ad and pter tik sorul singowongsthlew amm. The frors play on “Yout wa, rt thel ard for.
Thary iontis wa
```

---

### 3. Splitting Into Multiple Heads

| Params | Embd | Ctx | Heads | Head Size | Blocks | LN / Res / MLP | Dropout | Batch | LR | Steps |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `9,946` | `32` | `32` | `4` | `8` | `1` | No | `0.0` | `32` | `1e-3` | `5,000` |

A single attention head only gets one set of weights to average over everything it sees. It's hard to encode multiple relationships between chars in a single head, we might need more.

Keeping the exact same embedding width (`32`) and **identical parameter count (`9,946`)**,the single head is split into **4 parallel heads of size 8**. Giving the model four independent communication channels drops validation loss another `-0.10` down to **`2.21`**.

![Multi-Head Self-Attention](assets/gpt_multihead_loss.svg)

**Generated sample (200 chars):**
```text
Mligh thet hid as hagh yf ing ya’zit wif wigh wilbele rolee olf en, therd lleve bod mingien Sanot Shan
Erar. I’rth gon Uthere non the wardt hes ide sistingizis, esis. War ieve. Themappprih, berd bwis 
```

---

### 4. Stacking Multiple Blocks

| Params | Embd | Ctx | Heads | Head Size | Blocks | LN / Res / MLP | Dropout | Batch | LR | Steps |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `19,162` | `32` | `32` | `4` | `8` | `4` | No | `0.0` | `32` | `1e-3` | `5,000` |

One single attention block can only do so much. With (four) **multiple stacked attention blocks** the exchange of information and enrichment of vectors that have already attended to the previous context becomes possible.

Even though this nearly doubles the parameters (`19,162`), the network actually struggles to train: without residual paths or normalization, gradients shrink across layers and training stalls on a flat plateau around `3.08` from step `250` to `1,250`.

Depth alone is not enough without fixing these deep-network issues.

![Multi-Head + 4 Blocks](assets/gpt_multiblock_loss.svg)

**Generated sample (200 chars):**
```text
“silz.
Rhik ca judes. Sathed agtrexwd didare colpehed pas adid
es cowas furkearaci, bar to ung mepantaa Grladapiets.”
“Thef, gull one fare oum, doner old an saradrem. Foon,’s und, Naself the have ying
```

---

### 5. Adding Residuals, LayerNorm, and a Feedforward MLP

Building on top of the exact same 4-block, 4-head skeleton from Step 4.

To fix the deep-network bottleneck and give each token room to compute on the context it gathers the following optimizations are implemented:
- **Residual connections**: create an uninterrupted gradient highway straight through the stack.
- **Pre-LN LayerNorm**: keeps vector scales well-behaved before each sublayer.
- **4× feedforward MLP**: processes each token individually and introduces some non-linear memory capacity.

This is the standard transformer decoder architecture. The `3.08` plateau is overcome by step `250`, and validation loss plunges **`-0.47`** down to **`1.72`**.

The generated sample starts sounding like English but it's still gibberish.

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

### 6. Scaling the Model Up

With the full Pre-LN Transformer architecture in place, it's time to scale it up (`57K` → `10.8M` params, ~`188×`):
- **Context window**: `256` (`8×` longer)
- **Embedding size**: `384` (`12×` wider)
- **Depth & heads**: `6` heads / `6` blocks
- **Batch size**: batch size `64`
- **Lower learning rate**: `3e-4`

Validation loss drops all the way to **`1.13`** and the model starts writing grammatical English sentences (still nonsense though) with real character names (*Eragon*).

It's possible the first signs of overfitting: from step `2,000` onward, train loss (`1.01`) pulls below validation loss (`1.13`).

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

### 7. Scaling Further with Dropout

Finally, to push capacity further while countering the overfitting from Step 6 (`10.8M` → `25.6M` params, ~`2.4×`):
- **Context window**: `512` (`2×` longer wrt the previous experiment)
- **Embedding size**: `512` (`+33%` wider wrt the previous experiment)
- **Depth & heads**: `8` heads / `8` blocks (`+25%` wrt the previous experiment)
- **Regularization**: add **Dropout (`0.2`)** inside attention, after the head projection, and at the end of each MLP

Nearly every generated word is now properly spelled English with pseudo-coherent fantasy phrasing.

| Params | Embd | Ctx | Heads | Head Size | Blocks | LN / Res / 4× MLP | Dropout | Batch | LR | Steps |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `25,562,202` | `512` | `512` | `8` | `64` | `8` | Yes | `0.2` | `64` | `3e-4` | `6,000` |

![(Extra) Scaled Pre-LN GPT + Dropout (25.6M)](assets/gpt_scaled_dropout_loss.svg)

**Generated sample (200 chars):**
```text
The warriors of the force of a man-bearer cloud deadly wrapped onto a low tiny buildings, where from battle of a thousand man, pool green, and jet over to the bread into each with a crew of two diamon
```

---

### 8. Byte-Level BPE Tokenization

Instead of predicting one character at a time (`vocab = 90`), the tokenizer is swapped to a **Byte-Level BPE tokenizer** (`vocab = 2,000`) fitted on the training split only (`~3.29 chars/token`, compressing the corpus from `3.16M` chars down to `974K` tokens and turning frequent names like `Eragon` and `Saphira` into single tokens):
- **Effective context**: `256` BPE tokens ≈ `~840` characters (~1.6× longer effective memory than Step 7's `512` characters)
- **Model size**: back down to `6` heads / `6` blocks / `384` embd (`12.3M` params — less than half of Step 7)
- **Regularization**: `dropout = 0.3` + best-validation checkpointing
- **Fair loss comparison**: raw BPE cross-entropy (`nats/token`) isn't directly comparable to character loss, so losses are normalized to `nats/char` (`loss * val_tokens / val_chars`) and bits-per-byte (`bpb`)

Validation loss hits a new best of **`1.03 nats/char`** (`3.38 nats/tok`, `1.46 bpb`) at step **`4,000`** before turning upward (`1.0269 → 1.0339`), showing the classic U-shaped overfitting boundary of a `3.5M`-character corpus.

| Params | Vocab | Embd | Ctx | Heads | Head Size | Blocks | LN / Res / 4× MLP | Dropout | Batch | LR | Steps |
|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `12,276,944` | `2,000` (BPE) | `384` | `256` | `6` | `64` | `6` | Yes | `0.3` | `64` | `3e-4` | `5,000` *(best @ 4,000)* |

![BPE Pre-LN GPT (12.3M)](assets/gpt_bpe_loss.svg)

**Generated sample (200 tokens):**
```text
Braising his beard, he deposited the courtyard and took a deep breaths appeared slow, standing in his strab, and murmured, “Gcome, you say. It doesn’t seem to be well far away.”

Sumatching himself upright and paced Eragon’s own account. Instead of midst, he listened. “Is that this goes this happen?”

“Aye. There Kells the dwarves have no way inside, with Nia ago. There are many elves here.”

As I met the same examining the pavilion, Oromis brought about where he found the sites etched in one of his back and gvelvet lined to Eragon, enjoying by the two of them. “That is Islanzadí, but we certain dwarf law, so long as you wish to del
```

---

## Legal Disclaimer

- This is a purely educational, non-commercial project; I have no intention of making any profit from it.
- All books used for local experiments were legally purchased.
- No copyrighted book text, datasets, or trained weights are included in this repository—only the source code is shared.
- *Eragon* and *The Inheritance Cycle* are the property of Christopher Paolini and their respective publishers. This project is not affiliated with or endorsed by them.
