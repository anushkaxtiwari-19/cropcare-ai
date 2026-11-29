# CropCare AI

CropCare AI is a local-first plant-image classification application built from scratch with React, Vite, Tailwind CSS, FastAPI, PyTorch, Pillow, NumPy, pandas, scikit-learn, SQLite, and pytest. It includes seven responsive sections: Home, Disease Detection, Dataset Explorer, Model Evaluation, Disease Library, Prediction History, and About.

> **Important:** No licensed third-party dataset or pretrained weights are bundled. The app intentionally disables inference until you train the included Python classifier on data you are entitled to use. Its compact residual CNN has real training and inference code, but has not been trained in this project workspace because no dataset files or Kaggle credentials were available. It does not produce fabricated predictions or performance metrics.

## Start on macOS (including Apple Silicon)

Use Python 3.11–3.13 and Node.js 20.19+ or 22.12+ (compatible with Vite 8). Python 3.11 is recommended for the broadest ML-wheel availability. PyTorch CPU training and inference are supported; CUDA and Apple Silicon's MPS accelerator are selected automatically when available.

In VS Code, open the project folder. Keep one integrated terminal for the backend and another for the frontend.

### 1. Prepare and train a labeled dataset

Add images that you have permission to use under `backend/data/raw/`. The simplest layout is a directory per label:

```text
backend/data/raw/
├── arecanut_healthy_leaf/
│   ├── leaf-001.jpg
│   └── leaf-002.jpg
└── arecanut_ring_spot/
    ├── leaf-101.jpg
    └── leaf-102.jpg
```

The first run requires at least two labels and two images per label. A stratified 80/20 train/validation split is created for this layout. If your dataset already contains `train/<class>/` and `valid/<class>/` (or `validation/<class>/`) folders, those splits are used. Add optional `test/<class>/` folders for an independent test evaluation.

From the repository root:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[test]"
python scripts/train.py --data-dir data/raw --epochs 12 --batch-size 24
```

Training writes `models/cropcare_model.pt` and `models/class_distribution.csv` in the project root. Validation metrics, per-class precision/recall/F1/support, a confusion matrix, optional test scores, class labels, preprocessing metadata, device, and training history are saved in the checkpoint. Training uses deterministic seeds, horizontal-flip/color augmentation on the training split only, a stratified split when required, early-best-validation checkpoint selection, and the same 224 × 224 ImageNet-channel-normalized RGB preprocessing used by inference.

The default CNN starts from randomly initialized weights (no pretrained model downloads) and can take a long time on CPU, especially on larger datasets. Try `--epochs 1 --batch-size 8` to smoke-test your own dataset before longer training. The training and checkpoint inference pipeline was smoke-tested for one epoch against temporary synthetic two-class images; that validates execution only and is not a useful disease model or accuracy claim. Disease model training on plant images has not been completed in this workspace. Output quality depends on data quality, sufficient examples, class balance, and a representative independent field evaluation.

### 2. Start the API

In the backend terminal, from `backend/` with its virtual environment active:

```bash
uvicorn app.main:app --reload
```

The API and interactive endpoint documentation are served locally at `http://127.0.0.1:8000` and `/docs`.

### 3. Start the frontend

Open another terminal at `frontend/`:

```bash
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. The Vite development server proxies `/api` to the local FastAPI server. Keep both processes running. Inference, evaluation metrics, history, and class-specific model labels become available after restarting the API with a valid trained checkpoint.

### Run the tests and production build

From the project root:

```bash
cd backend && python -m pytest -q
cd ../frontend && npm run build
```

### Configuration

Optional environment variables (set before launching the backend):

```text
CROPCARE_MODEL_PATH=/absolute/path/to/cropcare_model.pt
CROPCARE_DATABASE_PATH=/absolute/path/to/cropcare.sqlite3
CROPCARE_DATA_PATH=/absolute/path/to/labeled-images
CROPCARE_MAX_UPLOAD_MB=10
```

SQLite stores filenames, predictions, confidence, probabilities and timestamps, not original images. History can be removed on the website.

## Dataset sources investigated

The website contains source links and honest dataset notes in the Dataset Explorer. Before downloading, verify Kaggle’s current listing, provenance, class folders, annotations, image quality, and exact license. Do not assume a label listing or a dataset aggregator grants reuse rights.

- [Arecanut Plant Disease Dataset — Sumanth S. Adiga](https://www.kaggle.com/datasets/sumanthsadiga/arecanut-plant-disease-dataset) is the primary arecanut candidate. On 2026-11-20, Kaggle metadata reported **nine described classes** (`bud borer`, `healthy foot`, `healthy leaf`, `healthy nut`, `healthy trunk`, `male koleroga`, `stem cracking`, `stem bleeding`, `yellow leaf`), a 1,122,460,141-byte archive (about 1.05 GiB), and **CC BY-NC-SA 4.0**. These are the publisher’s description, not counts verified by inspecting archive contents; claims in that description such as field provenance and reported model accuracy are likewise not independently validated. The public Kaggle metadata endpoint was reachable, but its download endpoint required Kaggle authentication and could not be accessed here. There is a material discrepancy with older search results that described six different classes and about 300 images; use the current listing, archive contents and exact license terms to resolve it before training.
- [PlantVillage — Abdallah Ali](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) lists color, grayscale, and segmented assets; its Kaggle page reports CC BY-NC-SA 4.0. These are predominantly controlled-background images, so that distribution may not represent field photographs. Do not merge labels with other crops or tasks without a careful mapping.
- [New Plant Diseases Dataset — Vipooool](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) describes about 87,000 augmented RGB images, 38 classes, train/validation folders and 33 additional test images. The Kaggle page says the files are © original authors; it is a derivative of an existing dataset. Resolve the source license, attribution, and duplication before use.
- [Healthy vs. Diseased Leaf Image Dataset — amandam1](https://www.kaggle.com/datasets/amandam1/healthy-vs-diseased-leaf-image-dataset) reports a 6,913,427,059-byte archive (about 6.44 GiB) and a Kaggle listing license of CC0: Public Domain. Its description does not establish the exact class labels or image counts; inspect the archive and confirm provenance before use. The archive is particularly large for a small laptop.
- [Crop and Weed Detection Data with Bounding Boxes — ravirajsinh45](https://www.kaggle.com/datasets/ravirajsinh45/crop-and-weed-detection-data-with-bounding-boxes) is a separate object-detection task. It is not compatible with this image-level classifier, and no object detection feature is claimed here.

Kaggle's dataset downloads require the downloader's own authenticated Kaggle account/API credentials. Do not paste secrets into this application or commit them. Install the Kaggle CLI locally if you want to use it, authenticate through Kaggle's official flow, and download only datasets permitted by their current terms. Then place the appropriate labeled image tree under `backend/data/raw/`.

## Architecture

- `frontend/src/`: JavaScript/JSX React application; React Router, Lucide React, Recharts and Tailwind CSS.
- `backend/app/model.py`: real PyTorch residual CNN, defensive Pillow validation and shared inference preprocessing.
- `backend/scripts/train.py`: dataset loading, CPU/macOS-friendly training, augmentation, split handling and scikit-learn evaluation.
- `backend/app/main.py`: FastAPI endpoints, upload validation, status, evaluation, dataset inventory, disease classes and prediction history.
- `backend/app/database.py`: local SQLite metadata and history.
- `backend/tests/`: API, image validation, preprocessing, truthful unavailable-model behavior, and artifact-backed model inference tests.

Endpoints include `GET /api/health`, `/api/status`, `/api/datasets`, `/api/evaluation`, `/api/diseases`, `/api/history`, `POST /api/predict`, `DELETE /api/history`, and `DELETE /api/history/{id}`.

Image-level disease classification is not a confirmed diagnosis or treatment recommendation. Confidence values are not calibrated, performance may not transfer to field conditions, and local extension or agricultural expertise should guide consequential crop decisions.
