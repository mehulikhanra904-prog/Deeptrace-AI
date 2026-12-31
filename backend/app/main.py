from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import tempfile
import os

from .service import analyze_file

MAX_BYTES = 100 * 1024 * 1024
ALLOWED = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".mp4", ".mov", ".avi", ".mkv",
    ".wav", ".mp3", ".m4a", ".flac"
}

app = FastAPI(
    title="DeepTrace AI",
    description="Multimodal media-forensics MVP. Outputs are review signals, not proof.",
    version="0.1.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "DeepTrace AI"}

@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, f"Unsupported file type: {suffix or 'unknown'}")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File exceeds 100 MB limit.")
    if not data:
        raise HTTPException(400, "Uploaded file is empty.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        return analyze_file(tmp_path, file.filename or "uploaded-media")
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Analysis failed: {type(exc).__name__}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
