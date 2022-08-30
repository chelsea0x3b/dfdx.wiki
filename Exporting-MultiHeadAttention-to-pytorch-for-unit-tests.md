This assumes you've MHA params as well as q, k, v like so:
```rust
mha.w_q.save("w_q.npz");
mha.w_k.save("w_k.npz");
mha.w_v.save("w_v.npz");
mha.w_o.save("w_o.npz");
numpy::save("q.npy", q.data());
numpy::save("k.npy", k.data());
numpy::save("v.npy", v.data());
```

# Unbatched MHA
```python
import torch
import numpy as np

torch.set_printoptions(precision=8, sci_mode=False)

S = 3
E = 8
H = 2

mha = torch.nn.MultiheadAttention(E, H, batch_first=True)

w_q = np.load("w_q.npz")
w_k = np.load("w_k.npz")
w_v = np.load("w_v.npz")
w_o = np.load("w_o.npz")

q_weight = torch.from_numpy(w_q["weight"])
k_weight = torch.from_numpy(w_k["weight"])
v_weight = torch.from_numpy(w_v["weight"])
weight = torch.cat([q_weight, k_weight, v_weight])
assert weight.shape == mha.in_proj_weight.shape
mha.in_proj_weight.data = weight

q_bias = torch.from_numpy(w_q["bias"])
k_bias = torch.from_numpy(w_k["bias"])
v_bias = torch.from_numpy(w_v["bias"])
bias = torch.cat([q_bias, k_bias, v_bias])
assert bias.shape == mha.in_proj_bias.shape
mha.in_proj_bias.data = bias

o_weight = torch.from_numpy(w_o["weight"])
o_bias = torch.from_numpy(w_o["bias"])
assert o_weight.shape == mha.out_proj.weight.shape
assert o_bias.shape == mha.out_proj.bias.shape
mha.out_proj.weight.data = o_weight
mha.out_proj.bias.data = o_bias

Q = torch.from_numpy(np.load("q.npy"))
K = torch.from_numpy(np.load("k.npy"))
V = torch.from_numpy(np.load("v.npy"))
Y = torch.from_numpy(np.load("y.npy"))

# v = F.linear(V, v_weight, v_bias).reshape(S, H, E // H).transpose(1, 0)
# k = F.linear(K, k_weight, k_bias).reshape(S, H, E // H).transpose(1, 0)
# q = F.linear(Q, q_weight, q_bias).reshape(S, H, E // H).transpose(1, 0)
# w = torch.bmm(q, k.transpose(-2, -1)) / math.sqrt(E // H)
# w = w.softmax(-1)
# t = torch.bmm(w, v)
# t = t.transpose(1, 0).reshape(S, E)
# o = F.linear(t, o_weight, o_bias)
#
# assert o.shape == Y.shape, (o.shape, Y.shape)
# assert torch.allclose(o, Y), (o, Y)

y, _ = mha(query=Q, key=K, value=V)
assert y.shape == Y.shape
assert torch.allclose(y, Y)

print(y)
```

# Batched MHA
```python
import math
import torch.nn.functional as F
import torch
import numpy as np

torch.set_printoptions(precision=8, sci_mode=False)

S1 = 3
S2 = 4
E = 8
H = 2
B = 5

mha = torch.nn.MultiheadAttention(E, H, batch_first=True)

w_q = np.load("w_q.npz")
w_k = np.load("w_k.npz")
w_v = np.load("w_v.npz")
w_o = np.load("w_o.npz")

q_weight = torch.from_numpy(w_q["weight"])
k_weight = torch.from_numpy(w_k["weight"])
v_weight = torch.from_numpy(w_v["weight"])
weight = torch.cat([q_weight, k_weight, v_weight])
assert weight.shape == mha.in_proj_weight.shape
mha.in_proj_weight.data = weight

q_bias = torch.from_numpy(w_q["bias"])
k_bias = torch.from_numpy(w_k["bias"])
v_bias = torch.from_numpy(w_v["bias"])
bias = torch.cat([q_bias, k_bias, v_bias])
assert bias.shape == mha.in_proj_bias.shape
mha.in_proj_bias.data = bias

o_weight = torch.from_numpy(w_o["weight"])
o_bias = torch.from_numpy(w_o["bias"])
assert o_weight.shape == mha.out_proj.weight.shape
assert o_bias.shape == mha.out_proj.bias.shape
mha.out_proj.weight.data = o_weight
mha.out_proj.bias.data = o_bias

Q = torch.from_numpy(np.load("q.npy"))
K = torch.from_numpy(np.load("k.npy"))
V = torch.from_numpy(np.load("v.npy"))
Y = torch.from_numpy(np.load("y.npy"))

v = F.linear(V, v_weight, v_bias).reshape(B, S2, H, E // H).permute(0, 2, 1, 3)
k = F.linear(K, k_weight, k_bias).reshape(B, S2, H, E // H).permute(0, 2, 1, 3)
q = F.linear(Q, q_weight, q_bias).reshape(B, S1, H, E // H).permute(0, 2, 1, 3)

w = (q @ k.transpose(-2, -1)) / math.sqrt(E // H)
w = w.softmax(-1)
t = w @ v
t = t.permute(0, 2, 1, 3).reshape(B, S1, E)
o = F.linear(t, o_weight, o_bias)

y, _ = mha(query=Q, key=K, value=V)

assert o.shape == y.shape, (o.shape, y.shape)
assert torch.allclose(o, y), (o, y)

assert y.shape == Y.shape
assert torch.allclose(y, Y), (y, Y)

print(y)

```