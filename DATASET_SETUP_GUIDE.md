# CropCare AI — local setup and PlantVillage training

This project uses the original CropCare React/Vite frontend and FastAPI backend. It includes a reproducible PlantVillage downloader and training pipeline. **The PlantVillage images and trained checkpoint are not bundled**: the source image archive is about 2.18 GB, so download and train locally on your Mac.

## Dataset selected

PlantVillage (Mohanty et al., 2016): 54,306 leaf images, 14 crop species, 26 diseases and 38 class labels in the commonly cited release. Source: https://huggingface.co/datasets/mohanty/PlantVillage . The dataset card declares CC BY-SA 3.0; review the source terms and attribution requirements before reuse or redistribution. PlantVillage images were collected in controlled/lab conditions, so results on real field photographs may be lower. This is a learning/demo classifier, not an agricultural diagnosis.

## 1. Backend setup (Mac)

Open the `cropcare-ai` project folder in VS Code. In Terminal:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[test]"
```

## 2. Download the dataset

From the same `backend/` terminal, run:

```bash
python scripts/download_plantvillage.py --max-per-class 200
```

This downloads the upstream archive from Hugging Face (about 2.18 GB) and extracts up to 200 RGB images per class into `backend/data/raw/<class-name>/`. Use `--max-per-class 0` to extract all images (requires substantial disk space and training time).

## 3. Train the model

```bash
python scripts/train.py --data-dir data/raw --epochs 8 --batch-size 24
```

Training uses Apple Silicon MPS when available, otherwise CUDA or CPU. It creates:

- `models/cropcare_model.pt` — trained weights, class names, validation metrics and training summary
- `models/class_distribution.csv` — class counts

Training time depends on Mac hardware. Do not close the terminal until it reports `Saved trained model`.

## 4. Start the backend

Still in `backend/` with `.venv` active:

```bash
uvicorn app.main:app --reload
```

Check `http://127.0.0.1:8000/api/status`. It should return `"ready": true` and 38 classes (or fewer if the source archive changes).

## 5. Start the frontend

Open a second VS Code terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal, usually `http://localhost:5173`.

## Notes

- Keep the backend and frontend terminals running together.
- If the model status is still false, check that `backend/models/cropcare_model.pt` exists and restart Uvicorn.
- The API returns HTTP 503 when there are no trained weights; it never fabricates a prediction.
- A softmax confidence score is the model's score, not a calibrated probability or diagnosis.
- PlantVillage's controlled backgrounds do not represent every field condition. Test with separate field images before relying on results.
