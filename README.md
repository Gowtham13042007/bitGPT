# bitGPT

A character-level Shakespeare language model project that compares a standard GPT implementation with a quantization-aware BitGPT implementation.

## Demo

### BitGPT

![ShakespeareBitGPT demo](screenshots/bitgpt.png)

The BitGPT interface generates Shakespeare-style text character by character. It uses ternary weights (`-1`, `0`, `+1`) and 8-bit-style activation quantization.

### Standard GPT

![ShakespeareGPT demo](screenshots/gpt.png)

The standard GPT interface provides the same Streamlit chat experience using regular floating-point linear layers.

## Features

- Character-level tokenization of the Shakespeare text corpus
- Decoder-only transformer with causal self-attention
- Configurable generation length, temperature, and top-k sampling
- Separate standard GPT and BitGPT implementations
- Interactive Streamlit chat interface
- CPU and CUDA device selection
- Saved PyTorch model checkpoints

## Model

The main implementations use:

- 256-token context window
- 384 embedding dimensions
- 6 attention heads
- 6 transformer blocks
- 0.2 dropout

The BitGPT variant replaces linear layers with `BitLinear` layers. Weights are ternary-quantized during the forward pass using a straight-through estimator, while activations are quantized to an 8-bit signed range.

## Implementation

### Data and tokenization

- `shakespeare.txt` is read as one string, and the vocabulary is the sorted set of unique characters in it (`vocab_size` characters, about 65 for the standard Shakespeare corpus).
- `stoi` maps each character to an integer id and `itos` maps it back. `encode` turns a string into a list of ids and `decode` does the reverse.
- The encoded text is split 90% for training and 10% for validation.
- Each training batch is 64 random windows of 256 characters. The target for every position is simply the next character, so the targets are the inputs shifted by one.

### Transformer architecture

Both models share the same decoder-only design:

1. **Embeddings:** a learned token embedding plus a learned position embedding are summed (`token_embedding_table + position_embedding_table`).
2. **Transformer blocks (x6):** each block uses pre-LayerNorm and residual connections:
   - `x = x + attention(LayerNorm(x))`
   - `x = x + feed_forward(LayerNorm(x))`
3. **Multi-head causal self-attention:** one fused `qkv` projection (no bias) is split into queries, keys and values, then reshaped into 6 heads. Attention runs through `F.scaled_dot_product_attention(..., is_causal=True)`, so each character only attends to earlier characters. Attention dropout is applied only in training, and the heads are merged and passed through an output projection with residual dropout.
4. **Feed-forward network:** `Linear(384 -> 1536)`, ReLU, `Linear(1536 -> 384)`, dropout (a 4x expansion).
5. **Output head:** a final LayerNorm followed by a linear layer that produces one logit per vocabulary character.

Training uses cross-entropy loss between the logits and the next-character targets.

### BitLinear (BitGPT only)

`BitLinear` is a drop-in replacement for `nn.Linear`. It keeps full-precision "latent" weights for the optimizer, but the forward pass uses quantized versions of both the weights and the inputs:

- **Ternary weights:** the scale is the mean absolute weight, `alpha = mean(|w|)`. Weights become `clamp(round(w / alpha), -1, 1) * alpha`, so each weight is -alpha, 0 or +alpha.
- **8-bit activations:** each token's activation vector is scaled by its largest absolute value (`absmax / 127`), rounded, and clamped to the range -127 to 127, then scaled back.
- **Straight-through estimator (STE):** the quantized value is computed as `x + (x_q - x).detach()`. The forward pass sees the quantized numbers, while the backward pass treats rounding as the identity, so gradients still reach the full-precision weights.

`BitLinear` is used in the attention `qkv` and output projection, both feed-forward layers, and the final `lm_head`. Token and position embeddings and all LayerNorms stay in full precision.

### Training loop

- Optimizer: AdamW, learning rate `3e-4`
- 5000 steps with batch size 64
- Every 500 steps (and at the last step), train and validation loss are estimated by averaging 200 random batches with the model in eval mode
- After training, `save_checkpoint` writes the weights (moved to CPU), `stoi`, `itos` and the config (`vocab_size`, `block_size`, `n_emb`, `n_head`, `n_layer`, `dropout`) into a single `.pt` file
- The scripts then print the final losses and 500 characters of generated sample text

Storing the config and vocabulary inside the checkpoint means the Streamlit apps can rebuild the exact model without importing the training script.

### Text generation and sampling

The Streamlit apps stream one character at a time:

1. The prompt is encoded. Characters that are not in the vocabulary are dropped, and an empty result falls back to id `0`.
2. Only the last 256 characters are fed to the model, since that is the context window.
3. The logits for the final position are divided by the **temperature** (lower is safer and more repetitive, higher is more random).
4. With **top-k** enabled, every logit below the k-th highest is set to `-inf`, so those characters cannot be chosen.
5. A softmax turns the remaining logits into probabilities, and one character is sampled with `torch.multinomial`.
6. The new character is appended to the sequence and yielded to the UI, and the loop repeats up to the chosen number of new characters.

Newlines are converted to markdown line breaks so verse displays correctly.

### Streamlit app

- `@st.cache_resource` loads the checkpoint once, so the model is not reloaded on every interaction.
- `st.write_stream` displays the characters as they are generated.
- The sidebar sliders control max new characters (50 to 1000), temperature (0.1 to 1.5) and top-k (0 to 65, where 0 is off), and a button clears the chat.
- Chat history is kept in `st.session_state`. It is only used to show past messages: each prompt is generated independently and the model does not see earlier turns.

### Notes and limitations

- BitGPT uses *simulated* (fake) quantization. The weights are still stored as float32 tensors, so the model reproduces the behaviour of ternary weights but does not reduce memory or increase speed. Real savings would need packed low-bit weights and custom kernels.
- It is a small character-level model trained on a single corpus, so the output is Shakespeare-like in style, with invented words and imperfect grammar.

## Project Structure

| File | Description |
| --- | --- |
| `v3.py` | Standard GPT training and checkpoint generation |
| `v5.py` | BitGPT training and checkpoint generation |
| `testing.py` | Streamlit app for the standard GPT |
| `testing_bitgpt.py` | Streamlit app for the BitGPT model |
| `testing_nanogpt.py` | Alternate Streamlit GPT app |
| `shakespeare.txt` | Training corpus |
| `shakespeare_gpt.pt` | Saved standard GPT checkpoint |
| `shakespeare_bitgpt.pt` | Saved BitGPT checkpoint |
| `screenshots/bitgpt.png` | BitGPT interface screenshot |
| `screenshots/gpt.png` | Standard GPT interface screenshot |

Earlier experiments and progressive implementations are also included in `v1.py`, `v2.py`, `v4.py`, `trail.py`, and the `testing_*.py` files.

## Setup

Requires Python 3.9 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch streamlit
```

Place `shakespeare.txt` in the repository root.

## Train

Train the standard GPT:

```bash
python v3.py
```

Train the BitGPT model:

```bash
python v5.py
```

Training writes `shakespeare_gpt.pt` or `shakespeare_bitgpt.pt` in the repository directory.

## Run the Interface

Run the BitGPT interface:

```bash
streamlit run testing_bitgpt.py
```

Run the standard GPT interface:

```bash
streamlit run testing.py
```

The `testing_*.py` model paths may need to be updated from their absolute local paths to the repository-relative checkpoint paths:

```python
MODEL_PATH = "shakespeare_bitgpt.pt"
```

or:

```python
MODEL_PATH = "shakespeare_gpt.pt"
```
