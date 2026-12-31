from pathlib import Path
from datetime import datetime, timezone
import hashlib
import mimetypes
import numpy as np

from .detectors.image import analyze_image
from .detectors.ml_image import predict_image
from .detectors.audio import analyze_audio
from .detectors.video import analyze_video

IMAGE = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO = {".mp4", ".mov", ".avi", ".mkv"}
AUDIO = {".wav", ".mp3", ".m4a", ".flac"}

def analyze_file(path: str, original_name: str) -> dict:
    p = Path(path)
    ext = p.suffix.lower()
    raw = p.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()

    if ext in IMAGE:
        modality, signals = "image", analyze_image(path)
        try:
            ml_result = predict_image(path)
            fake_probability = ml_result["probabilities"]["fake"]
            signals.append({
                "name": "Trained EfficientNet-B0 classifier",
                "score": round(float(fake_probability), 3),
                "explanation": "Model-estimated fake-class score from a project-trained classifier. This is not a calibrated probability or proof.",
                "observed": f"Prediction: {ml_result['prediction']} | fake score: {fake_probability:.1%} | real score: {ml_result['probabilities']['real']:.1%}"
            })
        except (FileNotFoundError, ImportError, RuntimeError) as exc:
            signals.append({
                "name": "Trained image classifier",
                "score": None,
                "explanation": "No trained model prediction was produced. Baseline forensic heuristics remain available.",
                "observed": str(exc)
            })
    elif ext in AUDIO:
        modality, signals = "audio", analyze_audio(path)
    elif ext in VIDEO:
        modality, signals = "video", analyze_video(path)
    else:
        raise ValueError("Unsupported media format.")

    scores = [float(s["score"]) for s in signals if s.get("score") is not None]
    # A review-priority score, not a probability of manipulation.
    priority = int(round(100 * np.mean(scores))) if scores else 0
    if priority >= 65:
        status = "review_recommended"
    elif priority >= 35:
        status = "some_signals"
    else:
        status = "no_strong_signal"
    return {
        "id": digest[:16],
        "filename": original_name,
        "sha256": digest,
        "modality": modality,
        "analysed_at": datetime.now(timezone.utc).isoformat(),
        "review_priority": priority,
        "status": status,
        "verdict": "INCONCLUSIVE — heuristic signals only",
        "disclaimer": (
            "This result is not proof of authenticity or manipulation. "
            "Scores indicate review priority from simple forensic heuristics, "
            "not calibrated probabilities."
        ),
        "signals": signals,
        "next_steps": [
            "Check the original source and provenance of the media.",
            "Compare with independently obtained copies where possible.",
            "Use a validated, modality-specific detector and human review before making a claim."
        ]
    }
