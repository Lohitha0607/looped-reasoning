# The transformer block used by the toy looped model: multi-head attention + MLP, each with RMSNorm and a residual
# connection. Taken from my from-scratch GPT; standalone here (no dataset needed).
import torch
import torch.nn as nn
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

n_embd = 128       # numbers per position vector
n_head = 4         # heads per attention layer
block_size = 64    # maximum sequence length the attention mask supports

class MultiHeadAttention(nn.Module):
    """several heads, each asking its own question, run in parallel and joined"""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)   # Wq, Wk, Wv for all heads at once
        self.proj = nn.Linear(n_embd, n_embd, bias=False)      # mixes the heads' answers together
        self.register_buffer("allowed", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(n_embd, dim=2)
        # split each into n_head heads: [B, T, C] -> [B, n_head, T, head_size]
        q, k, v = (t.view(B, T, n_head, C // n_head).transpose(1, 2) for t in (q, k, v))
        scores = q @ k.transpose(-2, -1) / (C // n_head) ** 0.5
        scores = scores.masked_fill(self.allowed[:T, :T] == 0, float("-inf"))
        out = F.softmax(scores, dim=-1) @ v                    # each head: its own weighted average
        out = out.transpose(1, 2).reshape(B, T, C)             # join the heads back together
        return self.proj(out)


class MLP(nn.Module):
    """each letter 'thinks' about what it gathered: expand to 4x, bend (GELU), shrink back"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """one transformer block (one 'floor'): read the past, then think, each added onto the residual stream"""

    def __init__(self):
        super().__init__()
        self.norm1, self.attn = nn.RMSNorm(n_embd), MultiHeadAttention()
        self.norm2, self.mlp = nn.RMSNorm(n_embd), MLP()

    def forward(self, x):
        x = x + self.attn(self.norm1(x))   # residual: add, don't replace
        x = x + self.mlp(self.norm2(x))
        return x


