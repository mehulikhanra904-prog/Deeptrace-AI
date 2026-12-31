from PIL import Image, ImageChops, ImageStat
import numpy as np
import cv2

def _signal(name, score, explanation, observed):
    return {
        "name": name,
        "score": round(float(np.clip(score, 0, 1)), 3),
        "explanation": explanation,
        "observed": observed
    }

def analyze_image(path: str) -> list:
    try:
        img = Image.open(path).convert("RGB")
    except Exception as exc:
        raise ValueError("Could not decode image.") from exc

    arr = np.asarray(img)
    h, w = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Residual/high-frequency statistics: a weak review cue only.
    blur = cv2.GaussianBlur(gray, (0, 0), 1.2)
    residual = gray.astype(np.float32) - blur.astype(np.float32)
    residual_std = float(np.std(residual))
    # Extremely low or high residual variation can merit inspection.
    residual_score = min(1.0, abs(residual_std - 10.0) / 18.0)

    # JPEG recompression artefact estimate using block-boundary discontinuity.
    gx = np.abs(np.diff(gray.astype(np.float32), axis=1))
    gy = np.abs(np.diff(gray.astype(np.float32), axis=0))
    vertical = float(np.mean(gx[:, 7::8])) if gx.shape[1] >= 8 else 0.0
    horizontal = float(np.mean(gy[7::8, :])) if gy.shape[0] >= 8 else 0.0
    other_v = float(np.mean(gx[:, 3::8])) if gx.shape[1] >= 4 else 0.0
    other_h = float(np.mean(gy[3::8, :])) if gy.shape[0] >= 4 else 0.0
    block_ratio = (vertical + horizontal + 1e-6) / (other_v + other_h + 1e-6)
    block_score = min(1.0, max(0.0, (block_ratio - 1.05) / 0.8))

    face_count = 0
    face_note = "Face detector unavailable or no face detected."
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        face_count = int(len(faces))
        face_note = f"Detected {face_count} face region(s); this does not establish identity or manipulation."
    except Exception:
        pass

    return [
        _signal("High-frequency residual", residual_score,
                "Unusual residual texture can occur after editing, denoising, resizing, or recompression. It is not deepfake-specific.",
                f"Residual standard deviation: {residual_std:.2f}"),
        _signal("JPEG block-boundary variation", block_score,
                "Block-boundary differences may reflect compression history. They can also be normal for compressed images.",
                f"8-pixel boundary ratio: {block_ratio:.3f}"),
        _signal("Image dimensions", 0.0,
                "Dimensions are reported for context and are not an authenticity test.",
                f"{w} × {h} pixels"),
        _signal("Face-region detection", 0.0,
                "Face count is contextual only; no face-recognition or identity matching is performed.",
                face_note),
    ]
