from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .catalog import describe_class
from .database import PredictionDatabase
from .datasets import inspect_dataset
from .model import ModelService, open_rgb_image

BASE = Path(__file__).resolve().parents[1]
PROJECT = BASE.parent
MODEL_PATH = Path(os.getenv("CROPCARE_MODEL_PATH", str(PROJECT / "models" / "cropcare_model.pt"))).expanduser().resolve()
DB_PATH = Path(os.getenv("CROPCARE_DATABASE_PATH", str(PROJECT / "data" / "cropcare.sqlite3"))).expanduser().resolve()
DATA_PATH = Path(os.getenv("CROPCARE_DATA_PATH", str(BASE / "data" / "raw"))).expanduser().resolve()
MAX_UPLOAD_BYTES = int(os.getenv("CROPCARE_MAX_UPLOAD_MB", "10")) * 1024 * 1024

model_service = ModelService(MODEL_PATH)
model_service.load()
database = PredictionDatabase(DB_PATH)
app = FastAPI(title="CropCare AI", description="Plant health image classification and dataset inspection API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


class ClearResponse(BaseModel):
    deleted: int


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/status")
def status() -> dict:
    return {"ready": model_service.ready, "model_name": "CropCare residual CNN" if model_service.ready else None,
            "classes": len(model_service.classes), "class_names": model_service.classes,
            "artifact_exists": MODEL_PATH.is_file(), "model_error": model_service.load_error,
            "validation_metrics": model_service.metrics, "training_summary": model_service.training_summary,
            "dataset": inspect_dataset(DATA_PATH)}


@app.get("/api/datasets")
def datasets() -> dict:
    return inspect_dataset(DATA_PATH)


@app.get("/api/evaluation")
def evaluation() -> dict:
    return {"available": model_service.ready and bool(model_service.metrics),
            "metrics": model_service.metrics, "training_summary": model_service.training_summary,
            "classes": model_service.classes, "note": "Validation metrics are recorded from the selected dataset split; they do not guarantee field performance."}


@app.get("/api/diseases")
def diseases() -> dict:
    if not model_service.ready:
        return {"available": False, "diseases": [], "message": "Disease classes become available after a model is trained."}
    return {"available": True, "diseases": [describe_class(name) for name in model_service.classes]}


@app.post("/api/predict")
async def predict(file: Annotated[UploadFile, File(...)]) -> dict:
    if not model_service.ready:
        raise HTTPException(status_code=503, detail="The trained model is not available yet. Add an approved dataset and train the model first.")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Image exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.")
    try:
        image = open_rgb_image(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    probabilities = model_service.predict(image)
    top = probabilities[0]
    record = database.add(Path(file.filename or "leaf-image").name[:255], str(top["class_name"]), float(top["probability"]), probabilities)
    return {**record, "prediction": describe_class(str(top["class_name"]))}


@app.get("/api/history")
def history() -> dict:
    return {"items": database.list(), "count": len(database.list())}


@app.delete("/api/history/{record_id}")
def delete_history(record_id: int) -> dict:
    if not database.delete(record_id):
        raise HTTPException(status_code=404, detail="Prediction record not found.")
    return {"deleted": 1}


@app.delete("/api/history")
def clear_history() -> ClearResponse:
    return ClearResponse(deleted=database.clear())
