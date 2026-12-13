import os
import json
import torch
import numpy as np
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from typing import Optional

from ..config import Config
from ..data.dataset_loader import DatasetLoader
from ..data.similarity import SimilarityEngine
from ..data.graph_builder import GraphBuilder
from ..models.sgat_model import SGAT_CLMDA
from ..analysis.graph_proximity import GraphProximityAuditor
from ..analysis.case_study_engine import EXTERNAL_VALIDATIONS

class ModelService:
    """
    Inference and audit engine for SGAT-CLMDA microservice.
    """
    _instance = None

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.dataset = DatasetLoader(self.config.data_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.proximity_auditor = GraphProximityAuditor(self.dataset)
        
        # Build graphs and load model
        self.A_full = self.dataset.A
        self.SD, self.SM = SimilarityEngine.compute_fold_similarities(self.A_full)
        self.X, self.ei_h = GraphBuilder.build_hetero_network(self.A_full, self.SD, self.SM)
        self.ei_d, self.ei_m = GraphBuilder.build_sim_networks(self.SD, self.SM)
        
        self.FD = torch.tensor(self.SD, dtype=torch.float32, device=self.device)
        self.FM = torch.tensor(self.SM, dtype=torch.float32, device=self.device)
        self.X = self.X.to(self.device)
        self.ei_h = self.ei_h.to(self.device)
        self.ei_d = self.ei_d.to(self.device)
        self.ei_m = self.ei_m.to(self.device)

        self.model = SGAT_CLMDA(
            self.dataset.nd, self.dataset.nm,
            feat_dim=self.dataset.nd + self.dataset.nm,
            hidden=self.config.hidden_dim,
            out_dim=self.config.out_dim,
            n_layers=self.config.n_layers,
            heads=self.config.heads,
            dropout=self.config.dropout
        ).to(self.device)

        # Load weights if available
        weights_path = os.path.join(self.config.output_dir, "sgat_clmda_final.pt")
        legacy_weights = os.path.join(self.config.workspace_dir, "sgat_clmda_final.pt")
        for p in [weights_path, legacy_weights]:
            if os.path.exists(p):
                try:
                    self.model.load_state_dict(torch.load(p, map_location=self.device), strict=False)
                    print(f"Loaded trained model weights from {p}")
                    break
                except Exception as e:
                    print(f"Could not load weights from {p}: {e}")

        self.model.eval()
        with torch.no_grad():
            self.score_matrix, *_ = self.model(self.X, self.ei_h, self.FD, self.FM, self.ei_d, self.ei_m)
            self.score_np = self.score_matrix.cpu().numpy()

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = ModelService()
        return cls._instance

    def predict_pair(self, disease: str, microbe: str) -> dict:
        if disease not in self.dataset.d2i:
            return {"error": f"Unknown disease '{disease}'"}
        if microbe not in self.dataset.m2i:
            return {"error": f"Unknown microbe '{microbe}'"}
            
        d_idx = self.dataset.d2i[disease]
        m_idx = self.dataset.m2i[microbe]
        score = float(self.score_np[d_idx, m_idx])
        is_known = bool(self.dataset.A[d_idx, m_idx] == 1.0)
        proximity = self.proximity_auditor.analyze_pair_proximity(d_idx, m_idx)
        
        ext_info = EXTERNAL_VALIDATIONS.get(disease, {}).get(microbe, None)
        
        return {
            "disease": disease,
            "microbe": microbe,
            "score": score,
            "is_known_hmdad": is_known,
            "status": "Known" if is_known else "Novel Candidate",
            "topological_distance": proximity['shortest_path_length'],
            "discovery_type": proximity['discovery_type'],
            "external_validation": ext_info if ext_info else "Pending experimental confirmation"
        }

    def predict_top_k(self, disease: str, k: int = 10) -> dict:
        if disease not in self.dataset.d2i:
            return {"error": f"Unknown disease '{disease}'"}
            
        d_idx = self.dataset.d2i[disease]
        row = self.score_np[d_idx].copy()
        known_mask = (self.dataset.A[d_idx] == 1.0)
        row[known_mask] = -1.0 # exclude known
        
        top_indices = np.argsort(row)[::-1][:k]
        total_candidates = np.sum(~known_mask)
        
        predictions = []
        for rank, m_idx in enumerate(top_indices, start=1):
            m_name = self.dataset.i2m[m_idx]
            ext_info = EXTERNAL_VALIDATIONS.get(disease, {}).get(m_name, None)
            percentile = ((total_candidates - rank + 1) / total_candidates) * 100.0
            
            predictions.append({
                "rank": rank,
                "microbe": m_name,
                "score": float(row[m_idx]),
                "pool_percentile": round(percentile, 1),
                "external_validation": "Confirmed" if ext_info else "Novel Candidate",
                "validation_source": ext_info['source'] if ext_info else "Literature Pending",
                "pmid": ext_info['pmid'] if ext_info else None
            })
            
        return {
            "disease": disease,
            "top_k": predictions,
            "total_candidates_screened": int(total_candidates)
        }


class MicroserviceRequestHandler(BaseHTTPRequestHandler):
    """
    REST API Handler for SGAT-CLMDA Microservice.
    """
    def _set_headers(self, status: int = 200):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        service = ModelService.get_instance()

        if path == '/health':
            res = {
                "status": "healthy",
                "service": "SGAT-CLMDA Microservice",
                "num_diseases": service.dataset.nd,
                "num_microbes": service.dataset.nm,
                "device": str(service.device)
            }
            self._set_headers(200)
            self.wfile.write(json.dumps(res).encode('utf-8'))

        elif path == '/predict/top':
            disease = query.get('disease', [None])[0]
            k = int(query.get('k', [10])[0])
            if not disease:
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": "Missing 'disease' parameter"}).encode('utf-8'))
                return
            res = service.predict_top_k(disease, k)
            self._set_headers(200 if 'error' not in res else 404)
            self.wfile.write(json.dumps(res, indent=2).encode('utf-8'))

        elif path == '/predict/pair':
            disease = query.get('disease', [None])[0]
            microbe = query.get('microbe', [None])[0]
            if not disease or not microbe:
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": "Both 'disease' and 'microbe' parameters required"}).encode('utf-8'))
                return
            res = service.predict_pair(disease, microbe)
            self._set_headers(200 if 'error' not in res else 404)
            self.wfile.write(json.dumps(res, indent=2).encode('utf-8'))

        elif path == '/diseases':
            self._set_headers(200)
            self.wfile.write(json.dumps({"diseases": service.dataset.diseases}).encode('utf-8'))

        elif path == '/microbes':
            self._set_headers(200)
            self.wfile.write(json.dumps({"microbes": service.dataset.microbes}).encode('utf-8'))

        else:
            self._set_headers(404)
            self.wfile.write(json.dumps({
                "error": "Endpoint not found",
                "available_endpoints": [
                    "/health",
                    "/predict/top?disease=<name>&k=<int>",
                    "/predict/pair?disease=<name>&microbe=<name>",
                    "/diseases",
                    "/microbes"
                ]
            }).encode('utf-8'))


def start_server(port: int = 8000):
    server = HTTPServer(('0.0.0.0', port), MicroserviceRequestHandler)
    print(f"🚀 SGAT-CLMDA Microservice running on http://localhost:{port}")
    server.serve_forever()

if __name__ == '__main__':
    start_server()
