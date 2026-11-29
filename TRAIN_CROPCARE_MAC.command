#!/bin/bash
set -e
cd "$(dirname "$0")/backend"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[test]"
python scripts/download_plantvillage.py --max-per-class 200
python scripts/train.py --data-dir data/raw --epochs 8 --batch-size 24
echo "Training finished. Start the backend with: uvicorn app.main:app --reload"
