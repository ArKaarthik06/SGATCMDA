import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.nn import GCNConv, GATConv
from typing import List, Tuple, Optional
from .layers import AdaptiveNodeGatedGAT, DifferentiableEdgeGatedGAT

class ParallelCrossLevelEncoder(nn.Module):
    """
    Upgraded Parallel GCN + PreNorm-NGA Dual-Branch Encoder with Lightweight Residual Branch Fusion.
    Removes intermediate pre-projection bottleneck, triple-LayerNorm res_norms, and 1.18M fusion_gate matrices,
    passing continuous edge_weight to GCNConv and blending PreNorm-NGA via sigmoid(res_alpha) into pure linear out_proj.
    Supports NGA (node norm gating) or DEG (differentiable edge gating, learnable/fixed/hard).
    """
    def __init__(self, in_dim: int, hidden: int, out_dim: int,
                 n_layers: int = 3, heads: int = 4, dropout: float = 0.3,
                 edge_gating_mode: str = "node_norm", init_tau: float = 0.3,
                 freeze_tau: bool = False, hard_threshold: Optional[float] = None):
        super().__init__()
        self.n_layers = n_layers
        self.gcn_layers = nn.ModuleList()
        self.gat_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        self.out_proj = nn.ModuleList()
        self.res_alphas = nn.ParameterList()

        for i in range(n_layers):
            d_in = in_dim if i == 0 else hidden
            self.gcn_layers.append(GCNConv(d_in, hidden))
            if edge_gating_mode in ("differentiable_edge", "differentiable_edge_hard"):
                ht = hard_threshold if hard_threshold is not None else (0.3 if edge_gating_mode == "differentiable_edge_hard" else None)
                self.gat_layers.append(DifferentiableEdgeGatedGAT(
                    d_in, hidden, heads=heads, dropout=dropout,
                    init_tau=init_tau, freeze_tau=freeze_tau, hard_threshold=ht))
            else:
                self.gat_layers.append(AdaptiveNodeGatedGAT(
                    d_in, hidden, heads=heads, dropout=dropout,
                    init_tau=init_tau, freeze_tau=freeze_tau))
            self.bn_layers.append(nn.LayerNorm(hidden))
            self.out_proj.append(nn.Linear(hidden, out_dim))
            self.res_alphas.append(nn.Parameter(torch.tensor(0.0)))

        self.level_w = nn.Parameter(torch.ones(n_layers))
        self.drop = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        w = F.softmax(self.level_w, dim=0)
        h = x
        out = []
        for i in range(self.n_layers):
            h_gcn = F.relu(self.bn_layers[i](self.gcn_layers[i](h, edge_index, edge_weight=edge_weight)))
            h_gcn = F.dropout(h_gcn, p=self.drop, training=self.training)
            h_gat = self.gat_layers[i](h, edge_index)
            h_fused = h_gcn + torch.sigmoid(self.res_alphas[i]) * h_gat
            out.append(w[i] * self.out_proj[i](h_fused))
            h = h_fused
        return sum(out)

    def get_branch_representations(self, x: torch.Tensor, edge_index: torch.Tensor,
                                   edge_weight: Optional[torch.Tensor] = None) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        h = x
        reps = []
        for i in range(self.n_layers):
            h_gcn = F.relu(self.bn_layers[i](self.gcn_layers[i](h, edge_index, edge_weight=edge_weight)))
            h_gcn = F.dropout(h_gcn, p=self.drop, training=self.training)
            h_gat = self.gat_layers[i](h, edge_index)
            reps.append((h_gcn.detach(), h_gat.detach()))
            h = h_gcn + torch.sigmoid(self.res_alphas[i]) * h_gat
        return reps

    def get_tau_values(self) -> List[float]:
        return [layer.get_tau() for layer in self.gat_layers]

    def get_edge_sparsity(self, threshold: float = 0.5) -> float:
        sparsities = []
        for layer in self.gat_layers:
            if hasattr(layer, 'get_edge_sparsity'):
                sparsities.append(layer.get_edge_sparsity(threshold))
        return float(np.mean(sparsities)) if sparsities else 0.0


class SerialCrossLevelEncoder(nn.Module):
    """Serial GCN -> GAT Architecture (GCATCMDA baseline style)."""
    def __init__(self, in_dim: int, hidden: int, out_dim: int,
                 n_layers: int = 3, heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.n_layers = n_layers
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.gcn_layers = nn.ModuleList()
        self.gat_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        self.proj_layers = nn.ModuleList()
        for i in range(n_layers):
            d_out = out_dim if i == n_layers - 1 else hidden
            assert d_out % heads == 0
            self.gcn_layers.append(GCNConv(hidden, hidden))
            self.gat_layers.append(GATConv(hidden, d_out // heads, heads=heads, concat=True,
                                           dropout=dropout, add_self_loops=True))
            self.bn_layers.append(nn.LayerNorm(d_out))
            self.proj_layers.append(nn.Linear(d_out, out_dim))
        self.level_w = nn.Parameter(torch.ones(n_layers) / n_layers)
        self.drop = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.proj(x)
        w = F.softmax(self.level_w, dim=0)
        out = []
        for i in range(self.n_layers):
            h_gcn = F.relu(self.gcn_layers[i](h, edge_index, edge_weight=edge_weight))
            h_gcn = F.dropout(h_gcn, p=self.drop, training=self.training)
            h_gat = F.elu(self.bn_layers[i](self.gat_layers[i](h_gcn, edge_index)))
            h_gat = F.dropout(h_gat, p=self.drop, training=self.training)
            
            p = self.proj_layers[i]
            out.append(w[i] * p(h_gat))
            if h_gat.shape[-1] == h.shape[-1]:
                h = h_gat + h
            else:
                h = h_gat
        return sum(out)


class GCNOnlyEncoder(nn.Module):
    """Weighted multi-scale GCN encoder (used in View B similarity graphs and GCN-only ablation)."""
    def __init__(self, in_dim: int, hidden: int, out_dim: int, n_layers: int = 3, dropout: float = 0.3):
        super().__init__()
        self.gcn_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        self.out_proj = nn.ModuleList()
        for i in range(n_layers):
            d_in = in_dim if i == 0 else hidden
            self.gcn_layers.append(GCNConv(d_in, hidden))
            self.bn_layers.append(nn.LayerNorm(hidden))
            self.out_proj.append(nn.Linear(hidden, out_dim))
        self.level_w = nn.Parameter(torch.ones(n_layers))
        self.drop = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        w = F.softmax(self.level_w, dim=0)
        h = x
        out = []
        for i in range(len(self.gcn_layers)):
            h = F.relu(self.bn_layers[i](self.gcn_layers[i](h, edge_index, edge_weight=edge_weight)))
            h = F.dropout(h, p=self.drop, training=self.training)
            out.append(w[i] * self.out_proj[i](h))
        return sum(out)


class GATOnlyEncoder(nn.Module):
    """Ablation: GAT-only encoder."""
    def __init__(self, in_dim: int, hidden: int, out_dim: int, n_layers: int = 3, heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(0.2))
        self.gat_layers = nn.ModuleList()
        self.level_w = nn.Parameter(torch.ones(n_layers) / n_layers)
        self.drop = dropout
        for i in range(n_layers):
            d_out = out_dim if i == n_layers - 1 else hidden
            assert d_out % heads == 0
            self.gat_layers.append(GATConv(hidden, d_out // heads, heads=heads,
                                           concat=True, dropout=dropout, add_self_loops=True))
        self.out_proj = nn.ModuleList([nn.Linear(hidden if i < n_layers - 1 else out_dim, out_dim) for i in range(n_layers)])

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.proj(x)
        w = F.softmax(self.level_w, dim=0)
        out = []
        for i, layer in enumerate(self.gat_layers):
            h = F.elu(layer(h, edge_index))
            h = F.dropout(h, p=self.drop, training=self.training)
            out.append(w[i] * self.out_proj[i](h))
        return sum(out)
