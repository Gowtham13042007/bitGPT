import torch
import torch.nn as nn
import torch.nn.functional as F


torch.manual_seed(1337)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

batch_size = 32
block_size = 8
max_iters = 10000
eval_iters = 200
eval_interval = 1000
learning_rate = 1e-3



with open("/home/gowtham-papani/Documents/nano_gpt/shakespeare.txt","r",encoding="utf-8") as f:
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
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size,(batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y



@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out




class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size,vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
            logits = logits.view(B, T, C)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs,num_samples=1)
            idx = torch.cat((idx, idx_next),dim=1)
        return idx



model = BigramLanguageModel()
model = model.to(device)
print("Device:", device)
print("Vocabulary size:", vocab_size)

xb, yb = get_batch('train')
logits, loss = model(xb, yb)

print("Initial logits shape:", logits.shape)
print("Initial loss:", loss.item())



optimizer = torch.optim.AdamW(model.parameters(),lr=learning_rate)


for steps in range(max_iters):
    if steps % eval_interval == 0:
        losses = estimate_loss()
        print(
            f"Step: {steps} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Val Loss: {losses['val']:.4f}"
        )

    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()



losses = estimate_loss()
print("\nTraining completed!")
print("Final Train Loss:", losses['train'])
print("Final Validation Loss:", losses['val'])


context = torch.zeros((1, 1),dtype=torch.long,device=device)
generated = model.generate(idx=context,max_new_tokens=500)
output = decode(generated[0].tolist())
print("\nGenerated Shakespeare Text:\n")
print(output)
