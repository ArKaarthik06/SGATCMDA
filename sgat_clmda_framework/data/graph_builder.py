import torch
import numpy as np
from typing import Tuple

class GraphBuilder:
    """
    Constructs dual-view graphs:
      View A: Heterogeneous Association Network (331 nodes: 39 diseases + 292 microbes)
      View B: Disjoint Disease Similarity Network & Microbe Similarity Network
    """

    @staticmethod
    def _microbe_knn_edges(SM_mat: np.ndarray, k: int = 10, min_sim: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        nm = SM_mat.shape[0]
        s = SM_mat.copy()
        np.fill_diagonal(s, -1.0)
        # Exact top-k matching np.argsort(s)[-k:] order-independently
        idx = np.argsort(s, axis=1)[:, -k:]
        rows = np.repeat(np.arange(nm), k)
        cols = idx.reshape(-1)
        mask = s[rows, cols] >= min_sim
        return rows[mask], cols[mask]

    @classmethod
    def build_hetero_network(cls, A_mat: np.ndarray, SD_mat: np.ndarray, SM_mat: np.ndarray,
                             threshold: float = 0.3) -> Tuple[torch.Tensor, torch.Tensor]:
        nd = SD_mat.shape[0]
        nm = SM_mat.shape[0]
        n_total = nd + nm
        
        # Heterogeneous block-structured feature matrix Y
        Y = np.zeros((n_total, n_total), dtype=np.float32)
        Y[:nd, :nd] = SD_mat
        Y[:nd, nd:] = A_mat
        Y[nd:, :nd] = A_mat.T
        Y[nd:, nd:] = SM_mat
        
        # 1. Disease-Microbe association edges (both directions)
        dr, mc = np.where(A_mat == 1)
        dm_src = np.r_[dr, nd + mc]
        dm_dst = np.r_[nd + mc, dr]
        
        # 2. Disease-Disease similarity edges
        dd_src, dd_dst = np.where((SD_mat >= threshold) & (np.eye(nd) == 0))
        
        # 3. Microbe-Microbe KNN similarity edges (top 10 with sim >= 0.05)
        mr, mc_knn = cls._microbe_knn_edges(SM_mat, k=10, min_sim=0.05)
        mm_src = nd + mr
        mm_dst = nd + mc_knn
        
        src = np.r_[dm_src, dd_src, mm_src].astype(np.int64)
        dst = np.r_[dm_dst, dd_dst, mm_dst].astype(np.int64)
        edge_index = torch.from_numpy(np.stack([src, dst], axis=0))
        X = torch.from_numpy(Y)
        return X, edge_index

    @classmethod
    def build_sim_networks(cls, SD_mat: np.ndarray, SM_mat: np.ndarray,
                           threshold: float = 0.3) -> Tuple[torch.Tensor, torch.Tensor]:
        nd = SD_mat.shape[0]
        nm = SM_mat.shape[0]
        
        # Disease similarity graph
        r, c = np.where((SD_mat >= threshold) & (np.eye(nd) == 0))
        if len(r) == 0:
            r = c = np.arange(nd)
        ei_d = torch.from_numpy(np.stack([r, c], axis=0).astype(np.int64))
        
        # Microbe similarity graph
        mr, mc = cls._microbe_knn_edges(SM_mat, k=10, min_sim=0.05)
        if len(mr) == 0:
            mr = mc = np.arange(nm)
        ei_m = torch.from_numpy(np.stack([mr, mc], axis=0).astype(np.int64))
        
        return ei_d, ei_m

    @staticmethod
    def build_edge_weights(nd: int, ei_h: torch.Tensor, ei_d: torch.Tensor, ei_m: torch.Tensor,
                           SD_mat: np.ndarray, SM_mat: np.ndarray,
                           device: torch.device = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute continuous edge weights (1.0 for bipartite associations; SD/SM similarity weights for sim edges)."""
        u = ei_h[0].detach().cpu().numpy()
        v = ei_h[1].detach().cpu().numpy()
        ew_h_np = np.ones(len(u), dtype=np.float32)
        dd_mask = (u < nd) & (v < nd)
        mm_mask = (u >= nd) & (v >= nd)
        if dd_mask.any():
            ew_h_np[dd_mask] = SD_mat[u[dd_mask], v[dd_mask]]
        if mm_mask.any():
            ew_h_np[mm_mask] = SM_mat[u[mm_mask] - nd, v[mm_mask] - nd]

        ed_u, ed_v = ei_d[0].detach().cpu().numpy(), ei_d[1].detach().cpu().numpy()
        em_u, em_v = ei_m[0].detach().cpu().numpy(), ei_m[1].detach().cpu().numpy()
        ew_d_np = SD_mat[ed_u, ed_v].astype(np.float32)
        ew_m_np = SM_mat[em_u, em_v].astype(np.float32)

        ew_h = torch.from_numpy(ew_h_np)
        ew_d = torch.from_numpy(ew_d_np)
        ew_m = torch.from_numpy(ew_m_np)
        if device is not None:
            ew_h = ew_h.to(device)
            ew_d = ew_d.to(device)
            ew_m = ew_m.to(device)
        return ew_h, ew_d, ew_m
