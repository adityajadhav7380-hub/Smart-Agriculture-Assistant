"""
Unified API for the Dual-Stage Smart Agriculture System.

Endpoints:
    POST /diagnose    -> upload a leaf image, get disease diagnosis
    POST /recommend   -> submit soil/weather metrics, get crop recommendations
    GET  /health      -> basic healthcheck

Run with:
    uvicorn app.main:app --reload --port 8000

Requires the trained artifacts produced by:
    train_disease_model.py        -> models/disease_model/{disease_model.keras, class_names.json}
    train_crop_recommendation.py  -> models/crop_model/{crop_model.joblib, label_encoder.joblib, metadata.json}
"""

import io
import json
import os

import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

app = FastAPI(title="Smart Agriculture API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your frontend's origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)

_static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(_static_dir):
    # Mounted under /ui (not /) so it never shadows the /diagnose, /recommend,
    # /health API routes below. Visit http://localhost:8000/ui/ for the demo.
    app.mount("/ui", StaticFiles(directory=_static_dir, html=True), name="static")

DISEASE_MODEL_DIR = os.environ.get("DISEASE_MODEL_DIR", "models/disease_model")
CROP_MODEL_DIR = os.environ.get("CROP_MODEL_DIR", "models/crop_model")
IMG_SIZE = (224, 224)

# Lazily-loaded globals so the API can start even if one model isn't trained yet
_disease_model = None
_disease_classes = None
_crop_model = None
_crop_encoder = None
_crop_metadata = None


def get_disease_model():
    global _disease_model, _disease_classes
    if _disease_model is None:
        import tensorflow as tf  # imported lazily to keep startup light
        model_path = os.path.join(DISEASE_MODEL_DIR, "disease_model.keras")
        classes_path = os.path.join(DISEASE_MODEL_DIR, "class_names.json")
        if not os.path.exists(model_path):
            raise HTTPException(status_code=503, detail="Disease model not found. Train it first.")
        _disease_model = tf.keras.models.load_model(model_path)
        with open(classes_path) as f:
            _disease_classes = json.load(f)
    return _disease_model, _disease_classes


def get_crop_model():
    global _crop_model, _crop_encoder, _crop_metadata
    if _crop_model is None:
        model_path = os.path.join(CROP_MODEL_DIR, "crop_model.joblib")
        encoder_path = os.path.join(CROP_MODEL_DIR, "label_encoder.joblib")
        metadata_path = os.path.join(CROP_MODEL_DIR, "metadata.json")
        if not os.path.exists(model_path):
            raise HTTPException(status_code=503, detail="Crop model not found. Train it first.")
        _crop_model = joblib.load(model_path)
        _crop_encoder = joblib.load(encoder_path)
        with open(metadata_path) as f:
            _crop_metadata = json.load(f)
    return _crop_model, _crop_encoder, _crop_metadata



# Schemas

class CropRequest(BaseModel):
    N: float = Field(..., description="Soil Nitrogen ratio")
    P: float = Field(..., description="Soil Phosphorus ratio")
    K: float = Field(..., description="Soil Potassium ratio")
    temperature: float = Field(..., description="Temperature in deg C")
    humidity: float = Field(..., description="Relative humidity %")
    ph: float = Field(..., description="Soil pH")
    rainfall: float = Field(..., description="Rainfall in mm")
    top_k: int = Field(3, ge=1, le=10, description="How many recommendations to return")


class CropRecommendation(BaseModel):
    crop: str
    confidence: float


class CropResponse(BaseModel):
    recommendations: list[CropRecommendation]


class DiseaseResponse(BaseModel):
    prediction: str
    confidence: float
    top_predictions: list[dict]


# Endpoints


@app.get("/health")
def health():
    return {
        "status": "ok",
        "disease_model_available": os.path.exists(
            os.path.join(DISEASE_MODEL_DIR, "disease_model.keras")
        ),
        "crop_model_available": os.path.exists(
            os.path.join(CROP_MODEL_DIR, "crop_model.joblib")
        ),
    }


@app.post("/diagnose", response_model=DiseaseResponse)
async def diagnose(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    model, class_names = get_disease_model()

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image file.")

    image = image.resize(IMG_SIZE)
    arr = np.array(image, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)

    # NOTE: match this to whichever backbone preprocessing you trained with
    # MobileNetV2 or ResNet50 — see train_disease_model.py
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    arr = preprocess_input(arr)

    preds = model.predict(arr, verbose=0)[0]
    top_indices = np.argsort(preds)[::-1][:5]

    top_predictions = [
        {"label": class_names[i], "confidence": float(preds[i])} for i in top_indices
    ]

    return DiseaseResponse(
        prediction=class_names[top_indices[0]],
        confidence=float(preds[top_indices[0]]),
        top_predictions=top_predictions,
    )


@app.post("/recommend", response_model=CropResponse)
def recommend(request: CropRequest):
    model, encoder, _ = get_crop_model()

    features = np.array([[
        request.N, request.P, request.K,
        request.temperature, request.humidity,
        request.ph, request.rainfall,
    ]])

    proba = model.predict_proba(features)[0]
    top_indices = np.argsort(proba)[::-1][:request.top_k]

    recommendations = [
        CropRecommendation(crop=encoder.classes_[i], confidence=float(proba[i]))
        for i in top_indices
    ]

    return CropResponse(recommendations=recommendations)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
@app.get("/backgrounds")
def backgrounds():
    folder = os.path.join(BASE_DIR, "static", "background")
    exts = (".jpg", ".jpeg", ".png", ".webp")
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(exts)) 