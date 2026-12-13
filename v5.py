import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------- Config -----------------------------
MODEL_PATH = "shakespeare_bitgpt.pt"

torch.manual_seed(1337)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

batch_size = 64
block_size = 256
max_iters = 5000
eval_iters = 200
eval_interval = 500
learning_rate = 3e-4
n_emb = 384
n_head = 6
n_layer = 6
dropout = 0.2

# ----------------------------- Data -----------------------------
with open("shakespeare.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# ----------------------------- BitLinear -----------------------------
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


# ----------------------------- Model -----------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, n_emb, n_head):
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
    def __init__(self, n_emb):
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
    def __init__(self, n_emb, n_head):
        super().__init__()
        self.sa = MultiHeadAttention(n_emb, n_head)
        self.ffwd = FeedForward(n_emb)
        self.ln1 = nn.LayerNorm(n_emb)
        self.ln2 = nn.LayerNorm(n_emb)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class BitGPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_emb)
        self.position_embedding_table = nn.Embedding(block_size, n_emb)
        self.blocks = nn.Sequential(*[Block(n_emb, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_emb)
        self.lm_head = BitLinear(n_emb, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        # BitLinear initializes itself (std 0.02, zero bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def save_checkpoint(path):
    checkpoint = {
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "stoi": stoi,
        "itos": itos,
        "config": {
            "vocab_size": vocab_size,
            "block_size": block_size,
            "n_emb": n_emb,
            "n_head": n_head,
            "n_layer": n_layer,
            "dropout": dropout,
        },
    }
    torch.save(checkpoint, path)
    print(f"Model saved to {path}")


# ----------------------------- Training -----------------------------
model = BitGPTLanguageModel().to(device)
print("Device:", device)
print("Vocabulary size:", vocab_size)
print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

xb, yb = get_batch('train')
logits, loss = model(xb, yb)
print("Initial logits shape:", logits.shape)
print("Initial loss:", loss.item())

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for step in range(max_iters):
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss()
        print(
            f"Step: {step} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Val Loss: {losses['val']:.4f}"
        )

    xb, yb = get_batch('train')
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

save_checkpoint(MODEL_PATH)

losses = estimate_loss()
print("\nTraining completed!")
print("Final Train Loss:", losses['train'])
print("Final Validation Loss:", losses['val'])

# ----------------------------- Generation -----------------------------
model.eval()
context = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = model.generate(idx=context, max_new_tokens=500)
print("\nGenerated Shakespeare Text:\n")
print(decode(generated[0].tolist()))