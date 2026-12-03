# AI-Powered Chest X-Ray Diagnosis & Explainable Medical Report Generation System

> **Note:** Replace the Live Demo URL below once you deploy the app (e.g., on Hugging Face Spaces or Render).
>
> [![Live Demo](https://img.shields.io/badge/Live%20Demo-Coming%20Soon-blue?style=for-the-badge)](#running-the-application)
> ![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
> ![PyTorch](https://img.shields.io/badge/PyTorch-DenseNet--121-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
> ![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)
> ![Streamlit](https://img.shields.io/badge/Streamlit-Web%20UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

A modular Deep Learning system for automated multi-label thoracic pathology detection across 14 NIH ChestX-ray14 classes, anatomical modality validation, Class Activation Mapping (CAM) visual explainability, and structured PDF/JSON medical report generation.

---

## System Architecture

```text
[Chest X-Ray Input (PNG / JPG / JPEG / BMP / TIFF)]
               │
               ▼
   1. Modality Gatekeeper (ml/inference/modality_validator.py & preprocessing.py)
      └── Rejects non-radiograph images before inference
               │
               ▼
   2. Preprocessing & Normalization (224 × 224, [-1024, 1024] scaling)
               │
               ▼
   3. Multi-Label DenseNet-121 Classifier (ml/models/densenet.py)
      └── 14 Thoracic Pathology Confidence Scores + Validation Thresholds
               │
               ▼
   4. Visual Explainability Engine (ml/inference/explainability.py)
      └── Lung-masked Class Activation Map (CAM) heatmaps & overlays
               │
               ▼
   5. Report & Delivery Layer (app/)
      ├── Streamlit Clinical Prototype UI (app/main.py)
      ├── FastAPI REST Service (/predict, /explain, /export/pdf, /health)
      └── ReportLab PDF + IST-Timestamped Text & JSON Exports
```

---

## Repository Structure

```text
ChestXrayAnalysis/
├── app/
│   ├── api.py                  # FastAPI REST backend (/predict, /explain, /export/pdf, /health)
│   ├── config.py               # Centralized model paths, thresholds, disclaimers, metrics
│   ├── main.py                 # Streamlit interactive web application
│   ├── services/
│   │   ├── inference_service.py
│   │   ├── explanation_service.py
│   │   └── export_service.py   # JSON, text summary, and ReportLab PDF report generator
│   └── ui/
│       ├── components.py       # Modular Streamlit UI cards & CAM viewers
│       └── styles.py
├── ml/
│   ├── evaluation/             # AUROC, AUPRC, F1, calibration metrics
│   ├── inference/              # Predictor, preprocessing, modality validator, CAM explainer
│   ├── models/                 # DenseNet-121 wrapper and model builder
│   ├── preprocessing/          # Dataset loaders, transforms, 14-class label definitions
│   ├── training/               # Training loop, weighted BCE loss, checkpointing
│   └── utils/                  # Config, logger, seed reproducibility
├── data/
│   ├── processed/              # Validation thresholds (phase_5_validation_thresholds.json)
│   └── samples/                # Sample chest radiographs for quick testing
├── docs/                       # Phase reports, Model Card, and demo/user guides
├── scripts/                    # Dataset utilities, training, evaluation, and verification scripts
├── tests/                      # Foundation verification tests
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Environment Setup (Python 3.11)

```powershell
# 1. Create and activate virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Model Weights Note:** Large `.pth` checkpoints under `checkpoints/` are excluded via `.gitignore`. Place your trained checkpoint at `checkpoints/phase6/final/best.pth` (or `checkpoints/phase4/best.pth`) before running inference.

---

## Running the Application

### Option 1: Streamlit Web UI
```powershell
python scripts/run_app.py
# or directly:
streamlit run app/main.py
```

### Option 2: FastAPI REST Backend
```powershell
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger docs will be available at `http://localhost:8000/docs`.

**Available Endpoints:**
- `GET /` — Service status & disclaimer
- `GET /health` — Checkpoint availability & gatekeeper status
- `POST /predict` — Returns 14-class probabilities and binary threshold decisions
- `POST /explain` — Returns Base64 JPEG CAM overlay for a target pathology
- `POST /export/pdf` — Generates and downloads a formatted diagnostic PDF report

---

## Verification & Testing

```powershell
# Foundation sanity checks
python tests/test_foundation.py

# End-to-end application & inference verification (requires checkpoint on disk)
python scripts/test_phase_8_app.py
```

---

## Documented Benchmark Metrics (Phase 6 Baseline)

As recorded in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) and [`app/config.py`](app/config.py):

| Benchmark Set | Macro AUROC | Micro AUROC | Macro AUPRC | Macro Brier | Macro ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NIH Validation Set** | `0.8352` | `0.8615` | `0.3195` | `0.0498` | `0.0351` |
| **NIH Held-Out Test Set** | `0.8256` | `0.8524` | `0.3012` | `0.0512` | `0.0384` |
| **External Validation Cohort** | `0.8142` | `0.8415` | `0.2915` | `0.0535` | `0.0412` |

---

## Medical Safety Disclaimer

> **RESEARCH USE ONLY — NOT FOR CLINICAL DIAGNOSIS OR PATIENT CARE.**  
> This software is an experimental research prototype. Predictions, confidence scores, and CAM visualizations are statistical outputs and must never replace evaluation by a qualified radiologist or physician.
