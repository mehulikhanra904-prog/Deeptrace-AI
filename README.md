# DeepTrace AI — Multimodal Media Forensics MVP

A runnable hackathon starter for analysing images, videos, and audio for signals that may warrant further review.

## Important limitation
This repository is an **MVP forensic signal analyser**, not a validated deepfake detector. The included image/audio/video checks are explainable heuristics and must not be treated as proof that media is genuine or manipulated. The API deliberately reports `inconclusive` and confidence-like signal scores rather than making definitive authenticity claims.

For a competition-grade system, replace or augment the baseline detectors with evaluated, modality-specific models trained on representative datasets (for example, FaceForensics++, DFDC, ASVspoof, and domain-specific data), calibrate them, and report dataset limitations.

## Features
- Image upload: dimensions, file metadata, JPEG recompression indicators, high-frequency residual statistics, and face-region count when OpenCV's Haar cascade is available.
- Video upload: samples frames at a configurable interval and aggregates image signals.
- Audio upload: duration, sample rate, clipping, silence ratio, spectral flatness, and suspiciously uniform segment statistics.
- Evidence report with per-signal explanations and an overall review priority.
- React frontend with drag-and-drop upload and results view.
- FastAPI backend, upload validation, file-size limits, and tests.

## Requirements
- Python 3.10+
- Node.js 18+
- FFmpeg is optional (video support uses OpenCV; audio decoding uses librosa/soundfile fallback).

## Run backend
```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API docs: http://127.0.0.1:8000/docs

## Run frontend
```bash
cd frontend
npm install
npm run dev
```
Open the Vite URL, normally http://localhost:5173.

## Supported formats
- Images: `.jpg`, `.jpeg`, `.png`, `.webp`
- Videos: `.mp4`, `.mov`, `.avi`, `.mkv`
- Audio: `.wav`, `.mp3`, `.m4a`, `.flac`

## API
`POST /api/analyze` — multipart form with field `file`.

`GET /api/health` — health check.

## Production / judging checklist
1. Add a trained image deepfake model and publish validation metrics.
2. Add a trained audio spoof detector and evaluate on unseen speakers/codecs.
3. Add video temporal consistency and face-track analysis.
4. Add model cards, calibration, thresholds, and dataset provenance.
5. Store evidence hashes, not raw media, unless users explicitly consent.
6. Add privacy notice, retention controls, authentication, and rate limiting before deployment.
