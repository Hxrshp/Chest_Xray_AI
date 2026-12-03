"""
NIH ChestX-ray14 FastAPI Research Backend
-----------------------------------------
REST API providing programmatic inference, modality validation,
Grad-CAM explainability, and structured PDF report generation endpoints.
"""

import sys
import io
import time
import base64
import hashlib
from pathlib import Path
from typing import Optional
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import ENABLE_ANATOMICAL_GATEKEEPER, CHECKPOINT_PATH
from app.services.inference_service import run_inference
from app.services.explanation_service import generate_gradcam_explanation
from app.services.export_service import generate_pdf_report
from ml.inference.preprocessing import validate_radiograph_modality
from ml.preprocessing.labels import PATHOLOGY_CLASSES

app = FastAPI(
    title="NIH ChestX-ray14 Research API",
    description="Multi-label chest X-ray inference, visual explainability, and PDF report API backend.",
    version="1.2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _decode_and_validate_upload(contents: bytes) -> Image.Image:
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    if ENABLE_ANATOMICAL_GATEKEEPER:
        is_valid_xray, modality_error = validate_radiograph_modality(pil_img)
        if not is_valid_xray:
            raise HTTPException(
                status_code=422,
                detail=modality_error or "Invalid image: please upload a valid chest radiograph."
            )

    return pil_img


@app.get("/")
def root():
    return {
        "status": "online",
        "service": "NIH ChestX-ray14 Research API",
        "version": "1.2.0",
        "num_classes": len(PATHOLOGY_CLASSES),
        "disclaimer": "RESEARCH USE ONLY — NOT FOR CLINICAL DIAGNOSIS"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "checkpoint_available": CHECKPOINT_PATH.exists(),
        "gatekeeper_enabled": ENABLE_ANATOMICAL_GATEKEEPER,
    }


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    contents = await file.read()
    pil_img = _decode_and_validate_upload(contents)
    try:
        result = run_inference(pil_img)
        return result.to_dict()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/explain")
async def explain_endpoint(
    file: UploadFile = File(...),
    target_class: Optional[str] = Form(None)
):
    contents = await file.read()
    pil_img = _decode_and_validate_upload(contents)
    try:
        exp_res = generate_gradcam_explanation(pil_img, target_class=target_class)

        buffered = io.BytesIO()
        exp_res["overlay_pil"].save(buffered, format="JPEG")
        overlay_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        return {
            "target_class": exp_res["target_class"],
            "target_probability": exp_res["target_probability"],
            "overlay_base64_jpeg": overlay_b64,
            "disclaimer": exp_res["disclaimer"]
        }
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/export/pdf")
async def export_pdf_endpoint(
    file: UploadFile = File(...),
    patient_name: str = Form("Anonymous Patient"),
    patient_age: str = Form("N/A"),
    patient_gender: str = Form("Unspecified"),
    patient_id: Optional[str] = Form(None),
):
    contents = await file.read()
    pil_img = _decode_and_validate_upload(contents)
    try:
        start_t = time.time()
        result = run_inference(pil_img)
        elapsed = time.time() - start_t

        resolved_pid = patient_id or f"CXR-2026-{hashlib.sha256(contents).hexdigest()[:6].upper()}"
        pdf_bytes = generate_pdf_report(
            result,
            patient_info={
                "patient_id": resolved_pid,
                "name": patient_name,
                "age": patient_age,
                "gender": patient_gender,
            },
            image_bytes=contents,
            inference_time_sec=elapsed,
        )
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="Medical_Report_{resolved_pid}.pdf"'
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
