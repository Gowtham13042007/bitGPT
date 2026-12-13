import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st

# v5.py saves to "shakespeare_bitgpt.pt" -- point this at wherever that file lives
MODEL_PATH = "/home/gowtham-papani/Documents/nano_gpt/bitGPT/shakespeare_bitgpt.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------- Model (same as v5.py training) -----------------------------
class BitLinear(nn.Module):
    """Ternary weights (-1, 0, +1) * per-tensor scale, int8-style per-token
    activation quantization, both with straight-through estimators."""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    @staticmethod
    def quantize_weights(w):
        alpha = w.abs().mean().clamp(min=1e-5)
        w_q = torch.round(w / alpha).clamp(-1, 1) * alpha
        return w + (w_q - w).detach()

    @staticmethod
    def quantize_activations(x):
        scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127
        x_q = torch.round(x / scale).clamp(-127, 127) * scale
        return x + (x_q - x).detach()

    def forward(self, x):
        x = self.quantize_activations(x)
        w = self.quantize_weights(self.weight)
        return F.linear(x, w, self.bias)


class MultiHeadAttention(nn.Module):
    def __init__(self, n_emb, n_head, dropout):
        super().__init__()
        assert n_emb % n_head == 0
        self.n_head = n_head
        self.qkv = BitLinear(n_emb, 3 * n_emb, bias=False)
        self.proj = BitLinear(n_emb, n_emb)
        self.attn_dropout = dropout
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_emb, dropout):
        super().__init__()
        self.net = nn.Sequential(
            BitLinear(n_emb, 4 * n_emb),
            nn.ReLU(),
            BitLinear(4 * n_emb, n_emb),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_emb, n_head, dropout):
        super().__init__()
        self.sa = MultiHeadAttention(n_emb, n_head, dropout)
        self.ffwd = FeedForward(n_emb, dropout)
        self.ln1 = nn.LayerNorm(n_emb)
        self.ln2 = nn.LayerNorm(n_emb)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class BitGPTLanguageModel(nn.Module):
    def __init__(self, vocab_size, block_size, n_emb, n_head, n_layer, dropout):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_emb)
        self.position_embedding_table = nn.Embedding(block_size, n_emb)
        self.blocks = nn.Sequential(*[Block(n_emb, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_emb)
        self.lm_head = BitLinear(n_emb, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
        x = self.blocks(x)
        x = self.ln_f(x)
        return self.lm_head(x)


@st.cache_resource
def load_everything():
    ckpt = torch.load(MODEL_PATH, map_location=device)
    cfg = ckpt["config"]
    model = BitGPTLanguageModel(
        cfg["vocab_size"], cfg["block_size"], cfg["n_emb"],
        cfg["n_head"], cfg["n_layer"], cfg["dropout"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt["stoi"], ckpt["itos"], cfg["block_size"]


model, stoi, itos, block_size = load_everything()

# encoding made safe for characters the model has never seen
encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: "".join([itos[i] for i in l])


@torch.no_grad()
def stream_generate(prompt, max_new_tokens, temperature, top_k):
    ids = encode(prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        logits = model(idx[:, -block_size:])[:, -1, :] / max(temperature, 1e-5)
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        idx = torch.cat([idx, nxt], dim=1)
        ch = decode([nxt.item()])
        yield ch.replace("\n", "  \n")  # keep line breaks in markdown


st.set_page_config(page_title="ShakespeareBitGPT", page_icon="🎭")
st.title("🎭 ShakespeareBitGPT")
st.caption(
    "A character-level BitGPT (ternary weights + 8-bit activations) trained on Shakespeare. "
    "Type the start of a line and it continues in the Bard's style."
)

with st.sidebar:
    st.header("Settings")
    max_tokens = st.slider("Max new characters", 50, 1000, 400, 50)
    temperature = st.slider("Temperature", 0.1, 1.5, 0.8, 0.05)
    top_k = st.slider("Top-k (0 = off)", 0, 65, 40)
    st.caption(f"Device: {device}")
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🎭"):
        st.markdown(m["content"])

if prompt := st.chat_input("Try: ROMEO:  or  To be, or not to be"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🎭"):
        reply = st.write_stream(stream_generate(prompt, max_tokens, temperature, top_k))
    st.session_state.messages.append({"role": "assistant", "content": reply})