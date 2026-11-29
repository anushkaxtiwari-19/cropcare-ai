import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app, model_service
from app.model import LeafClassifier, ModelService, open_rgb_image, preprocess_image

client = TestClient(app)


def png_bytes(width=96, height=80):
    image = Image.new("RGB", (width, height), (74, 134, 63))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_and_dataset_explorer():
    assert client.get("/api/health").json() == {"status": "ok"}
    assert "available" in client.get("/api/datasets").json()


def test_status_exposes_model_unavailable_truthfully():
    response = client.get("/api/status")
    assert response.status_code == 200
    assert "ready" in response.json()


def test_predict_does_not_fabricate_when_artifact_is_absent():
    original = model_service.model
    try:
        model_service.model = None
        response = client.post("/api/predict", files={"file": ("leaf.png", png_bytes(), "image/png")})
        assert response.status_code == 503
        assert "trained model" in response.json()["detail"].lower()
    finally:
        model_service.model = original


def test_image_validation_and_preprocessing():
    image = open_rgb_image(png_bytes())
    tensor = preprocess_image(image)
    assert tensor.shape == (1, 3, 224, 224)
    with pytest.raises(ValueError, match="not a valid image"):
        open_rgb_image(b"not an image")
    with pytest.raises(ValueError, match="at least 32"):
        open_rgb_image(png_bytes(12, 20))


def test_trained_artifact_loads_and_real_inference(tmp_path: Path):
    classes = ["apple___healthy", "tomato___early_blight"]
    artifact = tmp_path / "model.pt"
    torch.save({"model_state_dict": LeafClassifier(2).state_dict(), "class_names": classes,
                "validation_metrics": {"accuracy": 0.75}, "training_summary": {"epochs": 1}}, artifact)
    service = ModelService(artifact)
    assert service.load()
    predictions = service.predict(open_rgb_image(png_bytes()))
    assert {item["class_name"] for item in predictions} == set(classes)
    assert abs(sum(item["probability"] for item in predictions) - 1.0) < 1e-6


def test_history_clear_endpoint():
    assert client.delete("/api/history").status_code == 200


def test_predict_rejects_invalid_image_after_trained_checkpoint():
    original = (model_service.model, model_service.classes)
    model_service.model = LeafClassifier(2)
    model_service.classes = ["class_a", "class_b"]
    try:
        response = client.post("/api/predict", files={"file": ("bad.png", b"not an image", "image/png")})
        assert response.status_code == 400
        assert "valid image" in response.json()["detail"].lower()
    finally:
        model_service.model, model_service.classes = original


def test_prediction_endpoint_runs_inference_and_persists_history():
    original = (model_service.model, model_service.classes)
    model_service.model = LeafClassifier(2)
    model_service.model.eval()
    model_service.classes = ["apple___healthy", "tomato___early_blight"]
    try:
        response = client.post("/api/predict", files={"file": ("field-leaf.png", png_bytes(), "image/png")})
        assert response.status_code == 200
        result = response.json()
        assert result["filename"] == "field-leaf.png"
        assert result["prediction"]["class_name"] in model_service.classes
        assert len(result["probabilities"]) == 2
        assert abs(sum(row["probability"] for row in result["probabilities"]) - 1.0) < 1e-6
        assert any(item["id"] == result["id"] for item in client.get("/api/history").json()["items"])
    finally:
        model_service.model, model_service.classes = original
        client.delete("/api/history")
