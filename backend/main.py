from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import AMINO_ACIDS, extract_features
from src.model import BiLSTMTagger
from src.utils import PROJECT_ROOT, get_device

CKPT_PATH = PROJECT_ROOT / "models" / "bilstm_best.pt"
NORM_PATH = PROJECT_ROOT / "data" / "feature_norm.json"

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

VALID_AAS = set(AMINO_ACIDS) | set("BJOUXZ")
MAX_SEQ_LEN = 10000

class _State:

    model: BiLSTMTagger | None = None
    device: str = "cpu"
    means: np.ndarray | None = None
    stds: np.ndarray | None = None
    scalar_indices: list[int] = []
    checkpoint_epoch: int = -1
    val_metrics: dict = {}

STATE = _State()

@asynccontextmanager
async def lifespan(_: FastAPI):

    if not CKPT_PATH.exists():
        raise RuntimeError(f"Model checkpoint not found at {CKPT_PATH}. Run scripts/05_train_bilstm.py first.")
    if not NORM_PATH.exists():
        raise RuntimeError(f"Feature norm file not found at {NORM_PATH}. Run scripts/03_extract_features.py first.")

    STATE.device = get_device()
    ckpt = torch.load(CKPT_PATH, weights_only=False, map_location=STATE.device)
    cfg = ckpt["config"]

    model = BiLSTMTagger(
        input_dim=cfg["input_dim"], hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"], dropout=cfg["dropout"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(STATE.device)
    model.eval()
    STATE.model = model

    STATE.checkpoint_epoch = int(ckpt["epoch"])
    STATE.val_metrics = ckpt["val_metrics"]

    norm = json.load(open(NORM_PATH))
    STATE.means = np.asarray(norm["means"], dtype=np.float32)
    STATE.stds = np.asarray(norm["stds"], dtype=np.float32)
    STATE.scalar_indices = list(norm["scalar_indices"])

    print(f"[startup] Model loaded on {STATE.device} (epoch {STATE.checkpoint_epoch}).")
    yield

app = FastAPI(title="IDR Predictor", version="1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    sequence: str = Field(..., min_length=1, description="Single-letter amino acid sequence")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Cutoff for binary predictions")

class PredictResponse(BaseModel):
    sequence_length: int
    predictions: list[float]
    binary: list[int]
    threshold: float
    pct_disordered: float
    model_info: dict

@app.get("/")
def root():
    return {
        "service": "idr-predictor",
        "version": "1.0",
        "endpoints": ["GET /health", "POST /predict"],
    }

@app.get("/health")
def health():
    return {
        "status": "ok" if STATE.model is not None else "model_not_loaded",
        "device": STATE.device,
        "checkpoint_epoch": STATE.checkpoint_epoch,
    }

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if STATE.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    seq = req.sequence.upper().strip()
    if not seq:
        raise HTTPException(status_code=400, detail="Empty sequence after stripping whitespace")
    if len(seq) > MAX_SEQ_LEN:
        raise HTTPException(
            status_code=413,
            detail=f"Sequence length {len(seq)} exceeds limit {MAX_SEQ_LEN}",
        )
    bad = set(seq) - VALID_AAS
    if bad:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid amino acid characters: {sorted(bad)}",
        )

    X = extract_features(seq)

    X[:, STATE.scalar_indices] = (X[:, STATE.scalar_indices] - STATE.means) / STATE.stds

    X_t = torch.from_numpy(X).unsqueeze(0).to(STATE.device)
    with torch.no_grad():
        logits = STATE.model(X_t).squeeze(0)
        probs = torch.sigmoid(logits).cpu().numpy()

    binary = (probs >= req.threshold).astype(int).tolist()
    pct = 100.0 * float(np.mean(binary)) if binary else 0.0

    return PredictResponse(
        sequence_length=len(seq),

        predictions=[round(float(p), 4) for p in probs],
        binary=binary,
        threshold=req.threshold,
        pct_disordered=round(pct, 2),
        model_info={
            "architecture": "BiLSTM",
            "checkpoint_epoch": STATE.checkpoint_epoch,
            "val_roc_auc": round(STATE.val_metrics.get("roc_auc", 0.0), 4),
            "val_mcc": round(STATE.val_metrics.get("mcc", 0.0), 4),
            "device": STATE.device,
            "threshold_used": req.threshold,
        },
    )
