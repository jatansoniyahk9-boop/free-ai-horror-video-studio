from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pathlib import Path
from uuid import uuid4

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

    saved_files = []

    for upload, allowed in [
        (reference_image, ["image/jpeg", "image/png", "image/webp"]),
        (reference_audio, ["audio/mpeg", "audio/wav", "audio/mp4", "audio/x-wav"])
    ]:
        if upload:
            if upload.content_type not in allowed:
                raise HTTPException(400, "Unsupported reference file type")

            data = await upload.read(MAX_FILE_SIZE + 1)

            if len(data) > MAX_FILE_SIZE:
                raise HTTPException(400, "Reference file is too large")

            suffix = Path(upload.filename or "").suffix.lower()
            if suffix not in [".jpg", ".jpeg", ".png", ".webp",
                              ".mp3", ".wav", ".m4a"]:
                suffix = ".bin"

            path = UPLOAD_DIR / (str(uuid4()) + suffix)
            path.write_bytes(data)
            saved_files.append(str(path))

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
