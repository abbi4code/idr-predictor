from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

from fastapi.testclient import TestClient

from backend.main import app

def main() -> None:
    with TestClient(app) as client:

        r = client.get("/")
        print("GET /        ->", r.status_code, r.json())
        r = client.get("/health")
        print("GET /health  ->", r.status_code, r.json())
        assert r.json()["status"] == "ok", "Model failed to load on startup"

        seq = "MEEPQSDPSVEPPLSQETFSDLWKLLPENN"
        r = client.post("/predict", json={"sequence": seq})
        print(f"\nPOST /predict ({len(seq)} residues) -> {r.status_code}")
        body = r.json()
        print("  sequence_length :", body["sequence_length"])
        print("  pct_disordered  :", body["pct_disordered"], "%")
        print("  threshold       :", body["threshold"])
        print("  first 8 probs   :", [round(p, 3) for p in body["predictions"][:8]])
        print("  first 8 binary  :", body["binary"][:8])
        print("  model_info      :", json.dumps(body["model_info"], indent=2))
        assert len(body["predictions"]) == len(seq)
        assert len(body["binary"]) == len(seq)
        assert all(0 <= p <= 1 for p in body["predictions"])

        r = client.post("/predict", json={"sequence": seq, "threshold": 0.3})
        print("\nPOST /predict with threshold=0.3 -> binary[:8]:",
              r.json()["binary"][:8])

        r = client.post("/predict", json={"sequence": "MVLS123"})
        print("\nPOST /predict invalid char     ->", r.status_code, r.json()["detail"])
        assert r.status_code == 400

        r = client.post("/predict", json={"sequence": ""})
        print("POST /predict empty            ->", r.status_code)
        assert r.status_code == 422

        print("\nAll API smoke checks PASSED.")

if __name__ == "__main__":
    main()
