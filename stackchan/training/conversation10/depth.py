"""One tied attention+FFN block, two learned step embeddings, optional early exit."""

import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "conversation9"))
from loop import core


class AdaptiveLM(core.LM):
    def __init__(self):
        super().__init__()
        self.step_embed = nn.Parameter(torch.zeros(2, 256))
        self.gates = nn.Parameter(torch.zeros(2, 256))
        self.down = nn.ModuleList(nn.Linear(256, 56, bias=False) for _ in range(2))
        self.up = nn.ModuleList(nn.Linear(56, 256, bias=False) for _ in range(2))
        self.router = nn.Linear(256, 24, bias=False)
        self.exit_scores = nn.Linear(24, 2, bias=False)
        self.register_buffer("thresholds", torch.tensor([-1.0, -1.0]))
        for layer in self.up:
            nn.init.zeros_(layer.weight)

    @torch.no_grad()
    def from_parent(self, state):
        self.load_state_dict(state, strict=False)
        self.gates[0].copy_(state["gate"])
        self.down[0].weight[:16].copy_(state["reduce.weight"])
        self.up[0].weight[:, :16].copy_(state["expand.weight"])

    def forward(self, ids, depth=None):
        n, length = ids.shape
        x = self.emb(ids) + self.pos(torch.arange(length, device=ids.device))
        for b in self.blocks[:2]:
            x = b(x)
        b = self.blocks[2]
        q, k, v = b.qkv(b.n1(x)).reshape(n, length, 3, 8, 32).permute(2, 0, 3, 1, 4).unbind(0)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + b.o(att.transpose(1, 2).reshape(n, length, 256))
        x = x + b.down(F.relu(b.up(b.n2(x))))
        sep = ids.eq(2)
        u = (x * sep.unsqueeze(-1)).sum(1, keepdim=True)
        mask = (sep.int().cumsum(1) - sep.int() == 0)[:, None, None, :]
        # Keep routing gradients out of the backbone. Keys and values are immutable.
        state = u[:, 0].detach()
        scores = self.exit_scores(F.relu(self.router(F.normalize(state, dim=-1) * 16)))
        if depth is None:
            fired = scores > self.thresholds
            depth = fired[:, 1].long() * 2 + (fired[:, 0] & ~fired[:, 1]).long()
        late = self.late_mask(state) if hasattr(self, "late_mask") else torch.ones_like(depth)
        original = u
        for i in range(len(self.down)):
            y = u + self.step_embed[i]
            query = F.linear(b.n1(y), b.qkv.weight[:256]).reshape(n, 8, 1, 32)
            att = F.scaled_dot_product_attention(query, k, v, attn_mask=mask)
            z = y + b.o(att.reshape(n, 1, 256))
            z = z + b.down(F.relu(b.up(b.n2(z))))
            delta = z - y
            residual = self.gates[i] * delta + self.up[i](F.relu(self.down[i](delta)))
            active = depth > i if i < 2 else late
            u = u + residual * active[:, None, None]
        x = x + sep.unsqueeze(-1) * (u - original)
        return F.linear(self.norm(self.blocks[3](x)), self.emb.weight), scores
