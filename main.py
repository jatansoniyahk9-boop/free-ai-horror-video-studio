
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pathlib import Path
from uuid import uuid4
import os

app = FastAPI(title="Free AI Horror Video Studio")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

jobs = {}

MAX_FILE_SIZE = 15 * 1024 * 1024

@app.get("/")
def home():
    return {
        "app": "Free AI Horror Video Studio",
        "status": "Backend running",
        "video_engine": "Not connected yet"
    }

@app.get("/api/health")
def health():
    return {"status": "ok"}

@app.post("/api/generate")
async def generate(
    prompt: str = Form(...),
    aspect_ratio: str = Form("9:16"),
    duration: int = Form(5),
    reference_image: UploadFile = File(None),
    reference_audio: UploadFile = File(None)
):
    if not prompt.strip():
        raise HTTPException(400, "Prompt is required")

    if aspect_ratio not in ["9:16", "16:9", "1:1"]:
        raise HTTPException(400, "Invalid aspect ratio")

    if duration < 4 or duration > 8:
        raise HTTPException(400, "Duration must be 4 to 8 seconds")

    job_id = str(uuid4())

    jobs[job_id] = {
        "status": "waiting_for_model",
        "message": "Video model is not connected yet."
    }

    return {
        "job_id": job_id,
        **jobs[job_id]
    }

@app.get("/api/status/{job_id}")
def job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    return {"job_id": job_id, **jobs[job_id]}
