import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional
from .encoders import ParallelCrossLevelEncoder, SerialCrossLevelEncoder, GCNOnlyEncoder, GATOnlyEncoder

class SGAT_CLMDA(nn.Module):
    """
    NGAT-CLMDA / SGAT-CLMDA Framework:
    Combines:
      - Dual-view graph encoding (View A: Heterogeneous, View B: Disjoint Similarity)
      - 3-Layer Parallel GCN + NGA Dual-Branch architecture (or configurable Serial / Ablation mode)
      - Adaptive node norm gating (or differentiable edge gating with learnable/fixed/hard threshold)
      - Dual-View Contrastive Learning (NT-Xent)
      - Layer-Normalized Scaled Bilinear Link Prediction Head (or Dot-product for ablation)
    """
    def __init__(self, nd: int, nm: int, feat_dim: int,
                 hidden: int = 256, out_dim: int = 64,
                 n_layers: int = 3, heads: int = 4, dropout: float = 0.3,
                 edge_gating_mode: str = "node_norm",
                 architecture: str = "parallel",
                 encoder_type: str = "full",
                 decoder_type: str = "bilinear",
                 init_tau: float = 0.1,
                 freeze_tau: bool = False,
                 hard_threshold: Optional[float] = None):
        super().__init__()
        self.nd = nd
        self.nm = nm
        self.out_dim = out_dim
        self.edge_gating_mode = edge_gating_mode
        self.architecture = architecture
        self.encoder_type = encoder_type
        self.decoder_type = decoder_type

        if encoder_type == "gcn_only":
            enc_fn = lambda in_d: GCNOnlyEncoder(in_d, hidden, out_dim, n_layers, dropout)
        elif encoder_type == "gat_only":
            enc_fn = lambda in_d: GATOnlyEncoder(in_d, hidden, out_dim, n_layers, heads, dropout)
        elif architecture == "serial":
            enc_fn = lambda in_d: SerialCrossLevelEncoder(in_d, hidden, out_dim, n_layers, heads, dropout)
        else:
            enc_fn = lambda in_d: ParallelCrossLevelEncoder(
                in_d, hidden, out_dim, n_layers, heads, dropout,
                edge_gating_mode=edge_gating_mode, init_tau=init_tau,
                freeze_tau=freeze_tau, hard_threshold=hard_threshold)

        self.enc_A = enc_fn(feat_dim)
        self.enc_B_d = enc_fn(nd)
        self.enc_B_m = enc_fn(nm)

        self.combine_d = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU()
        )
        self.combine_m = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU()
        )

        if decoder_type == "bilinear":
            self.ln_d = nn.LayerNorm(out_dim)
            self.ln_m = nn.LayerNorm(out_dim)
            self.W = nn.Parameter(torch.eye(out_dim) * 0.5)
            self.scale = np.sqrt(out_dim)
            self.bias = nn.Parameter(torch.zeros(1))

    def encode(self, X: torch.Tensor, ei_h: torch.Tensor,
               FD: torch.Tensor, FM: torch.Tensor,
               ei_d: torch.Tensor, ei_m: torch.Tensor):
        z_A = self.enc_A(X, ei_h)
        zd_A = z_A[:self.nd]
        zm_A = z_A[self.nd:]
        zd_B = self.enc_B_d(FD, ei_d)
        zm_B = self.enc_B_m(FM, ei_m)
        
        zd = self.combine_d(torch.cat([zd_A, zd_B], dim=-1))
        zm = self.combine_m(torch.cat([zm_A, zm_B], dim=-1))
        return zd, zm, zd_A, zm_A, zd_B, zm_B

    def decode(self, zd: torch.Tensor, zm: torch.Tensor) -> torch.Tensor:
        if self.decoder_type == "dot":
            return torch.sigmoid(zd @ zm.T)
        return torch.sigmoid((self.ln_d(zd) @ self.W @ self.ln_m(zm).T) / self.scale + self.bias)

    def forward(self, X: torch.Tensor, ei_h: torch.Tensor,
                FD: torch.Tensor, FM: torch.Tensor,
                ei_d: torch.Tensor, ei_m: torch.Tensor):
        zd, zm, zd_A, zm_A, zd_B, zm_B = self.encode(X, ei_h, FD, FM, ei_d, ei_m)
        scores = self.decode(zd, zm)
        return scores, zd, zm, zd_A, zm_A, zd_B, zm_B

    def get_tau_history(self) -> Dict[str, float]:
        taus = {}
        if hasattr(self.enc_A, 'gat_layers'):
            for enc_name, enc in [('A', self.enc_A), ('B_d', self.enc_B_d), ('B_m', self.enc_B_m)]:
                for li, layer in enumerate(enc.gat_layers):
                    if hasattr(layer, 'get_tau'):
                        taus[f'{enc_name}_L{li}'] = layer.get_tau()
        return taus

    def get_branch_representations(self, X: torch.Tensor, ei_h: torch.Tensor):
        if hasattr(self.enc_A, 'get_branch_representations'):
            return self.enc_A.get_branch_representations(X, ei_h)
        return []

    def get_edge_sparsity(self, threshold: float = 0.5) -> float:
        sparsities = []
        for enc in (self.enc_A, self.enc_B_d, self.enc_B_m):
            if hasattr(enc, 'get_edge_sparsity'):
                sparsities.append(enc.get_edge_sparsity(threshold))
        return float(np.mean(sparsities)) if sparsities else 0.0

NGAT_CLMDA = SGAT_CLMDA
FinalSGAT = SGAT_CLMDA
