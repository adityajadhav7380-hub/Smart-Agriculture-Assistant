# Dual-Stage Smart Agriculture System

Plant disease detection (CNN) + crop recommendation (XGBoost), served
behind one FastAPI backend with a minimal demo frontend.

## Project layout

```
smart-agriculture/
├── train_disease_model.py         # Module 1: CNN training (MobileNetV2/ResNet50)
├── train_crop_recommendation.py   # Module 2: XGBoost training
├── requirements.txt
├── app/
│   ├── main.py                    # FastAPI integration layer
│   └── static/index.html          # Minimal demo UI
├── data/                          # put your datasets here (not included)
└── models/
    ├── disease_model/             # created by train_disease_model.py
    └── crop_model/                # created by train_crop_recommendation.py
```

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Train Module 1 — Disease Detection

Download PlantVillage (or another leaf disease dataset) and arrange it as:

```
data/train/<class_name>/*.jpg
data/val/<class_name>/*.jpg
```

Then:

```bash
python train_disease_model.py \
    --train_dir data/train \
    --val_dir data/val \
    --backbone mobilenet \
    --epochs 15 \
    --output_dir models/disease_model
```

This runs a two-stage transfer-learning fine-tune (frozen backbone → head
training, then unfreeze top layers → low-LR fine-tune) and saves:
- `models/disease_model/disease_model.keras`
- `models/disease_model/class_names.json`

## 3. Train Module 2 — Crop Recommendation

Get the "Crop Recommendation Dataset" (N, P, K, temperature, humidity, ph,
rainfall, label columns) and place it at, e.g., `data/crop_recommendation.csv`.

```bash
python train_crop_recommendation.py \
    --data data/crop_recommendation.csv \
    --output_dir models/crop_model
```

This runs a `RandomizedSearchCV` hyperparameter search over XGBoost,
evaluates on a held-out test split, prints feature importances, and saves:
- `models/crop_model/crop_model.joblib`
- `models/crop_model/label_encoder.joblib`
- `models/crop_model/metadata.json`

## 4. Run the integrated API

```bash
uvicorn app.main:app --reload --port 8000
```

- `GET  /health`     — checks which models are loaded
- `POST /diagnose`   — multipart image upload → disease diagnosis
- `POST /recommend`  — JSON soil/weather metrics → top-k crop recommendations
- Demo UI at `http://localhost:8000/ui/`

### Example requests

```bash
curl -X POST http://localhost:8000/diagnose \
  -F "file=@sample_leaf.jpg"

curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"N":90,"P":42,"K":43,"temperature":21,"humidity":82,"ph":6.5,"rainfall":203,"top_k":3}'
```

## Notes / next steps

- The disease model's `/diagnose` route currently hardcodes MobileNetV2
  preprocessing — update the import in `app/main.py` if you train with
  `--backbone resnet50`.
- For a real mobile deployment, export the Keras model to TensorFlow Lite
  (`tf.lite.TFLiteConverter`) for on-device inference instead of hitting
  the `/diagnose` endpoint over the network.
- Consider retraining/augmenting Module 1 with real field photos —
  PlantVillage alone is lab-condition images and can overfit to plain
  backgrounds.
- `CORSMiddleware` is wide open (`allow_origins=["*"]`) for local dev —
  restrict it before deploying publicly.
