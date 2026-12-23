import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from typing import Optional

class AdaptiveNodeGatedGAT(nn.Module):
    """
    Norm-Gated Attention (NGA): Adaptive Node Representation Gating.
    Gate: g_v = sigmoid(||h_v||_2 / sqrt(out_dim) - |tau|)
    Applies ELU + RMS-scaled node norm gating WITHOUT trailing LayerNorm cancellation,
    preserving learned node-level amplitude modulation; does NOT prune graph edges.
    """
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.3,
                 init_tau: float = 0.3, freeze_tau: bool = False):
        super().__init__()
        assert out_dim % heads == 0, f"out_dim ({out_dim}) must be divisible by heads ({heads})"
        self.out_dim = out_dim
        self.gat = GATConv(in_dim, out_dim // heads, heads=heads, concat=True,
                           dropout=dropout, add_self_loops=True)
        self.drop = dropout
        self.tau = nn.Parameter(torch.tensor(float(init_tau)), requires_grad=(not freeze_tau))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.gat(x, edge_index))
        rms = h.norm(dim=-1, keepdim=True) / math.sqrt(self.out_dim)
        gate = torch.sigmoid(rms - torch.abs(self.tau))
        h = h * gate
        return F.dropout(h, p=self.drop, training=self.training)

    def get_tau(self) -> float:
        return float(self.tau.item())


class DifferentiableEdgeGatedGAT(nn.Module):
    """
    Differentiable Edge-Level Gating (DEG) with either learnable threshold tau
    or fixed threshold (e.g., tau = 0.3), plus optional hard pruning of edges
    whose gate falls below the threshold.
    """
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.4,
                 init_tau: float = 0.1, freeze_tau: bool = False, hard_threshold: Optional[float] = None):
        super().__init__()
        assert out_dim % heads == 0, f"out_dim ({out_dim}) must be divisible by heads ({heads})"
        self.gat = GATConv(in_dim, out_dim // heads, heads=heads, concat=True,
                           dropout=dropout, add_self_loops=True, edge_dim=1)
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        self.bn = nn.LayerNorm(out_dim)
        self.drop = dropout
        self.tau = nn.Parameter(torch.tensor(float(init_tau)), requires_grad=(not freeze_tau))
        self.hard_threshold = hard_threshold
        self.last_edge_weights: Optional[torch.Tensor] = None
        self.last_pruned_pct: float = 0.0

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        edge_feat = torch.cat([x[src], x[dst]], dim=-1)
        edge_logits = self.edge_mlp(edge_feat)
        edge_gate = torch.sigmoid(edge_logits - torch.abs(self.tau))  # Shape [E, 1]
        self.last_edge_weights = edge_gate.squeeze(-1).detach()

        if self.hard_threshold is not None:
            keep = (edge_gate.squeeze(-1) >= self.hard_threshold)
            self.last_pruned_pct = float((~keep).float().mean().item() * 100.0)
            if keep.any():
                edge_index_used = edge_index[:, keep]
                edge_gate_used = edge_gate[keep]
            else:
                edge_index_used = edge_index
                edge_gate_used = edge_gate
        else:
            self.last_pruned_pct = float((edge_gate.squeeze(-1) < 0.5).float().mean().item() * 100.0)
            edge_index_used = edge_index
            edge_gate_used = edge_gate

        h = self.gat(x, edge_index_used, edge_attr=edge_gate_used)
        h = F.elu(self.bn(h))
        return F.dropout(h, p=self.drop, training=self.training)

    def get_tau(self) -> float:
        return float(self.tau.item())

    def get_edge_sparsity(self, threshold: float = 0.5) -> float:
        """Percentage of edges attenuated below threshold (or hard-pruned)."""
        if self.hard_threshold is not None:
            return self.last_pruned_pct
        if self.last_edge_weights is None:
            return 0.0
        return float((self.last_edge_weights < threshold).float().mean().item() * 100)


# Canonical Aliases (as named in revised manuscript)
NormGatedAttention = AdaptiveNodeGatedGAT
DifferentiableEdgeGating = DifferentiableEdgeGatedGAT
