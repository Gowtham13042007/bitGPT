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
