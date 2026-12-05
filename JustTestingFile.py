import torch

x = torch.tensor([[1., 0.], [3., 2.], [5., 4.], [7., 6.]])
wei = torch.tril(torch.ones(4, 4))

wei = wei / wei.sum(dim = 1, keepdim= True)


out = wei @ x

x = torch.randn(4,8)
Wq = torch.randn(8,4)
Wk = torch.randn(8,4)

print(Wq)
print(Wk)

q = x @ Wq
k = x @ Wk 

scores = q @ k.T / 4 ** 0.5
print(scores)

tril = torch.tril(torch.ones(4, 4))
scores = scores.masked_fill(tril == 0, float('-inf'))

print(scores)
wei = torch.softmax(scores,dim= 1)
print(wei)

Wv = torch.randn(8,4)

v = x @ Wv
out = wei @ v

print(out[0])
print(v[0])