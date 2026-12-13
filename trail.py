 
# with open('/home/gowtham-papani/Documents/nano_gpt/shakespeare.txt','r',encoding='utf-8') as f:
#     text=f.read()

# chars=sorted(list(set(text)))
# # print(chars)

# stoi={ ch:i for i,ch in enumerate(chars)}
# itos={ i:ch for i,ch in enumerate(chars)}

# encode=lambda s:[stoi[c] for c in s]
# decode=lambda l:''.join([itos[i] for i in l])

# # print(encode("hii there"))
# # print(decode(encode("hii there")))

# import torch
# data= torch.tensor(encode(text),dtype=torch.long)
# # print(data.shape,data.type)
# # print(data[:100])

# n=int(0.9*len(data))
# train_data=data[:n]
# val_data=data[n:]

# # block_size=8
# # print(train_data[:block_size+1])

# # x=train_data[:block_size]
# # y=train_data[1:block_size+1]
# # for t in range(block_size):
# #     context=x[:t+1]
# #     target=y[t]
# #     print(f"When input is {context} the target: {target}")

# torch.manual_seed(1337)
# batch_size=4
# block_size=8

# def get_batch(split):
#     data=train_data if split=='train' else val_data
#     ix=torch.randint(len(data)-block_size,(batch_size,))
#     x=torch.stack([data[i:i+block_size] for i in ix])
#     y=torch.stack([data[i+1:i+block_size+1] for i in ix])
#     return x,y

# xb,yb=get_batch('train')
# # print('Inputs:')
# # print(xb.shape)
# # print(xb)
# # print('Targets:')
# # print(yb.shape)
# # print(yb)

# #print('-----')

# for b in range(batch_size):
#     for t in range(block_size):
#         context=xb[b,:t+1]
#         target=yb[b,t]
#         #print(f"When input is {context.tolist()} the target:{target}")



# import torch
# import torch.nn as nn
# import torch.nn.functional as f

# torch.manual_seed(1337)

# class BigramLanguageModel(nn.Module):

#     def __init__(self, vocab_size):
#         super().__init__()
#         self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

#     def forward(self, idx, targets=None):
#         logits = self.token_embedding_table(idx)
#         if targets is None:
#             loss=None
#         else:
#             B, T, C = logits.shape
#             logits = logits.view(B * T, C)
#             targets = targets.view(B * T)
#             loss = f.cross_entropy(logits, targets)
#         return logits, loss

#     def generate(self,idx,max_new_tokens):
#         for _ in range(max_new_tokens):
#             logits,loss=self(idx)
#             logits=logits[:,-1,:]
#             probs=f.softmax(logits,dim=-1)
#             idx_next=torch.multinomial(probs,num_samples=1)
#             idx=torch.cat((idx,idx_next),dim=1)

#         return idx
     
# m = BigramLanguageModel(len(chars))
# logits, loss = m(xb, yb)
# print("Logits shape:", logits.shape)
# print("Loss:", loss)
# context = torch.zeros((1, 1), dtype=torch.long)

# generated = m.generate(
#     context,
#     max_new_tokens=500
# )
# # print(generated.shape)
# # # Decode token IDs into text
# # print(decode(generated[0].tolist()))

# optimizer=torch.optim.AdamW(m.parameters(),lr=1e-3)

# batch_size=32
# for steps in range(10000):
#     xb,yb=get_batch("train")
#     logits,loss=m(xb,yb)
#     optimizer.zero_grad(set_to_none=True)
#     loss.backward()
#     optimizer.step()

# print(loss.item())

# print(decode(m.generate(idx=torch.zeros((1,1),dtype=torch.long),max_new_tokens=300)[0].tolist()))

import torch
import torch.nn.functional as f
import torch.nn as nn

# torch.manual_seed(1337)
B,T,C=4,8,2
x=torch.randn(B,T,C)
# print(x)
# print(x.shape)

# xbow=torch.zeros((B,T,C))
# for b in range(B):
#     for t in range(T):
#         xprev=x[b,:t+1]
#         xbow[b,t]=torch.mean(xprev,0)

# torch.manual_seed(42)
# a=torch.tril(torch.ones(3,3))
# a=a/torch.sum(a,1,keepdim=True)
# b=torch.randint(0,10,(3,2)).float()
# c=a@b

# print(a)
# print(b)
# print(c)


# tril=torch.tril(torch.ones(T,T))
# wei=torch.zeros((T,T))
# wei=wei.masked_fill(tril==0,float('-inf'))
# wei=f.softmax(wei,dim=-1)
# xbow3=wei@x

torch.manual_seed(1337)

B,T,C=4,8,32
x=torch.randn(B,T,C)

head_size=16
key=nn.Linear(C,head_size,bias=False)
query=nn.Linear(C,head_size,bias=False)  #q= what info am i looking for k=what info do i have v=what info can i provide
value=nn.Linear(C,head_size,bias=False)
k=key(x) # (B,T,16)
q=query(x) #(B,T,16)
wei= q @ k.transpose(-2,-1) #(B,T,16) @ (B,16,T)  --> (B,T,T)


tril=torch.tril(torch.ones(T,T))
wei= wei.masked_fill(tril==0,float('-inf'))
wei=f.softmax(wei,dim=-1)
v=value(x)
out=wei @ v
print(out.shape)
print(out)



