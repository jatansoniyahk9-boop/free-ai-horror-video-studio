
import os
from pathlib import Path
from uuid import uuid4

import httpx

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException,
    BackgroundTasks
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from model_adapter import VideoModelAdapter


app = FastAPI(title="Free AI Horror Video Studio")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(exist_ok=True)

jobs = {}

MAX_FILE_SIZE = 15 * 1024 * 1024


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": "Wan 2.2 I2V 14B"
    }


@app.get("/api/token-check")
async def token_check():
    token = os.getenv("HF_TOKEN")

    if not token:
        return {
            "status": "missing",
            "message": "HF_TOKEN is not configured."
        }

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.get(
                "https://huggingface.co/api/whoami-v2",
                headers={
                    "Authorization": f"Bearer {token}"
                }
            )

        if response.status_code == 200:
            return {
                "status": "valid",
                "message": "Hugging Face token was accepted."
            }

        if response.status_code in [401, 403]:
            return {
                "status": "invalid_or_limited",
                "message": "Token was rejected or lacks required access.",
                "http_status": response.status_code
            }

        return {
            "status": "check_failed",
            "message": "Hugging Face returned an unexpected response.",
            "http_status": response.status_code
        }

    except httpx.RequestError:
        return {
            "status": "connection_error",
            "message": "Could not connect to Hugging Face."
        }


async def run_generation(
    job_id,
    prompt,
    aspect_ratio,
    duration,
    image_path
):
    try:
        jobs[job_id] = {
            "status": "processing",
            "message": "Wan 2.2 is generating your video."
        }

        adapter = VideoModelAdapter()

        result = await adapter.generate_video(
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            duration=duration,
            reference_image=image_path,
            reference_audio=None
        )

        video_path = Path(result["video_path"]).resolve()

        if not video_path.is_file():
            raise RuntimeError("Generated video file not found.")

        jobs[job_id] = {
            "status": "completed",
            "message": "Video generated successfully.",
            "video_path": str(video_path),
            "video_url": f"/api/video/{job_id}"
        }

    except Exception as error:
        jobs[job_id] = {
            "status": "failed",
            "message": str(error)
        }


@app.post("/api/generate")
async def generate(
    background_tasks: BackgroundTasks,
    prompt: str = Form(...),
    aspect_ratio: str = Form("9:16"),
    duration: int = Form(5),
    reference_image: UploadFile = File(None),
    reference_audio: UploadFile = File(None)
):
    if not prompt.strip():
        raise HTTPException(400, "Prompt is required.")

    if aspect_ratio not in ["9:16", "16:9", "1:1"]:
        raise HTTPException(400, "Invalid aspect ratio.")

    if duration < 4 or duration > 8:
        raise HTTPException(
            400,
            "Duration must be 4 to 8 seconds."
        )

    if not reference_image:
        raise HTTPException(
            400,
            "Please upload a reference image. Wan 2.2 requires an image."
        )

    if reference_audio:
        raise HTTPException(
            400,
            "Reference audio is not supported by this model yet."
        )

    if reference_image.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(400, "Unsupported image format.")

    image_data = await reference_image.read(MAX_FILE_SIZE + 1)

    if len(image_data) > MAX_FILE_SIZE:
        raise HTTPException(400, "Reference image is too large.")

    suffix = Path(
        reference_image.filename or ""
    ).suffix.lower()

    if suffix not in [".jpg", ".jpeg", ".png", ".webp"]:
        suffix = ".jpg"

    image_path = UPLOAD_DIR / f"{uuid4()}{suffix}"
    image_path.write_bytes(image_data)

    job_id = str(uuid4())

    jobs[job_id] = {
        "status": "queued",
        "message": "Your video request has been queued."
    }

    background_tasks.add_task(
        run_generation,
        job_id,
        prompt,
        aspect_ratio,
        duration,
        str(image_path)
    )

    return {
        "job_id": job_id,
        **jobs[job_id]
    }


@app.get("/api/status/{job_id}")
def job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found.")

    return {
        "job_id": job_id,
        **jobs[job_id]
    }


@app.get("/api/video/{job_id}")
def get_video(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found.")

    job = jobs[job_id]

    if job["status"] != "completed":
        raise HTTPException(409, "Video is not ready yet.")

    video_path = Path(job["video_path"])

    if not video_path.is_file():
        raise HTTPException(404, "Generated video file not found.")

    return FileResponse(
        video_path,
        media_type="video/mp4",
        filename=f"horror_video_{job_id}.mp4"
    )
