import urllib.request
import urllib.parse
import json
from typing import Dict, Optional

class SGATClient:
    """
    Client for interacting with the SGAT-CLMDA microservice.
    """
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip('/')

    def _get(self, endpoint: str, params: Optional[Dict] = None) -> Dict:
        url = f"{self.base_url}{endpoint}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={'User-Agent': 'SGAT-Client'})
        with urllib.request.urlopen(req) as response:
            return json.loads(response.read().decode('utf-8'))

    def health(self) -> Dict:
        return self._get('/health')

    def predict_pair(self, disease: str, microbe: str) -> Dict:
        return self._get('/predict/pair', {'disease': disease, 'microbe': microbe})

    def predict_top_k(self, disease: str, k: int = 10) -> Dict:
        return self._get('/predict/top', {'disease': disease, 'k': k})

    def list_diseases(self) -> Dict:
        return self._get('/diseases')

    def list_microbes(self) -> Dict:
        return self._get('/microbes')
