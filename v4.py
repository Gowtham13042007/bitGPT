import torch
import torch.nn as nn
import torch.nn.functional as F
import  joblib
import tiktoken
import math


enc=tiktoken.get_encoding("gpt2")

MODEL_PATH = "shakespeare_gpt_alpha.joblib"


torch.manual_seed(1337)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

batch_size = 64
block_size = 256
max_iters = 5000
eval_iters = 200
eval_interval = 500
learning_rate = 3e-4
n_emb=384
n_head=6
n_layer=6
dropout=0.2



with open("shakespeare.txt","r",encoding="utf-8") as f:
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

class BitLinear(nn.Module):
    def __init__(self,in_features,out_features,bias=True):
        super().__init__()
        self.in_features=in_features
        self.out_features=out_features
        self.weight=nn.Parameter(torch.empty(out_features,in_features))
        if bias:
            self.bias=nn.Parameter(torch.empty(out_features))
        else:
            self.register_buffer("bias",None)

        nn.init.kaiming_uniform_(self.weight,a=math.sqrt(5))
        
        if self.bias is not None:
            bound=1/math.sqrt(in_features)
            nn.init.uniform_(self.bias,-bound,bound)
        
    def quantize_weights(self,w):
        alpha=w.abs().mean().clamp(min=1e-5)
        w_ternary=torch.round(w/alpha).clamp(-1,1)
        w_quantized=w_ternary*alpha
        w_ste = w + (w_quantized - w).detach()
        return w_ste

    def quantize_activations(self, x):
        scale= x.abs().amax(dim=-1,keepdim=True).clamp(min=1e-5)/127
        x_quantized=torch.round(x/scale).clamp(-127,127)*scale
        x_ste=x+(x_quantized-x).detach()
        return x_ste

    def forward(self,x):
        x=self.quantize_activations(x)
        w=self.quantize_weights(self.weight)
        return F.linear(x,w,self.bias)
        


class Head(nn.Module):
    def __init__(self,head_size):
        super().__init__()
        self.key=BitLinear(n_emb,head_size,bias=False)
        self.query=BitLinear(n_emb,head_size,bias=False)
        self.value=BitLinear(n_emb,head_size,bias=False)
        self.register_buffer('tril',torch.tril(torch.ones(block_size,block_size)))
        self.dropout=nn.Dropout(dropout)
    
    def forward(self,x):
        B,T,C=x.shape
        k=self.key(x)
        q=self.query(x)
        wei = q @ k.transpose(-2, -1) * math.sqrt(1 / k.shape[-1])
        wei=wei.masked_fill(self.tril[:T,:T]==0,float('-inf'))
        wei=F.softmax(wei,dim=-1)
        wei=self.dropout(wei)
        v=self.value(x)
        out=wei @ v
        return out
    
class MultiHeadAttention(nn.Module):
    def __init__(self,num_heads,head_size):
        super().__init__()
        self.heads=nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj=BitLinear(n_emb,n_emb)
        self.dropout=nn.Dropout(dropout)

    def forward(self,x):
        out=torch.cat([h(x) for h in self.heads],dim=-1)
        out=self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    def __init__(self,n_emb):
        super().__init__()
        self.net=nn.Sequential(
            BitLinear(n_emb,4*n_emb),
            nn.ReLU(),
            BitLinear(4*n_emb,n_emb),
            nn.Dropout(dropout),
        )
    
    def forward(self,x):
        return self.net(x)
    
class Block(nn.Module):
    def __init__(self,n_emb,n_head):
        super().__init__()
        head_size=n_emb//n_head
        self.sa=MultiHeadAttention(n_head,head_size)
        self.ffwd=FeedForward(n_emb)
        self.ln1=nn.LayerNorm(n_emb)
        self.ln2=nn.LayerNorm(n_emb)

    
    def forward(self,x):
        x=x+self.sa(self.ln1(x))
        x=x+self.ffwd(self.ln2(x))
        return x

class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size,n_emb)
        self.position_embedding_table=nn.Embedding(block_size,n_emb)
        self.blocks=nn.Sequential(*[Block(n_emb,n_head=n_head) for _ in range(n_layer)])
        self.ln_f=nn.LayerNorm(n_emb)
        self.lm_head=BitLinear(n_emb,vocab_size)

    def forward(self, idx, targets=None):
        B,T=idx.shape
        tok_emb=self.token_embedding_table(idx)
        pos_emb=self.position_embedding_table(torch.arange(T,device=device))
        x=tok_emb+pos_emb
        x=self.blocks(x)
        x=self.ln_f(x)
        logits=self.lm_head(x)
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
            idx_cond=idx[:,-block_size:]
            logits, loss = self(idx_cond)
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

checkpoint = {
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "config": {
            "vocab_size": vocab_size,
            "block_size": block_size,
            "n_emb": n_emb,
            "n_head": n_head,
            "n_layer": n_layer,
            "dropout": dropout,
        },
    }

joblib.dump(checkpoint, MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")



losses = estimate_loss()
print("\nTraining completed!")
print("Final Train Loss:", losses['train'])
print("Final Validation Loss:", losses['val'])


context = torch.zeros((1, 1),dtype=torch.long,device=device)
generated = model.generate(idx=context,max_new_tokens=500)
output = decode(generated[0].tolist())
print("\nGenerated Shakespeare Text:\n")
print(output)
