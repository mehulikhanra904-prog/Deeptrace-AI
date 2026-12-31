import cv2
import numpy as np
from .image import analyze_image
import tempfile, os

def analyze_video(path: str) -> list:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not decode video. Check the file or codec.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if fps > 0 else 0
    step = max(1, int(fps * 2)) if fps > 0 else 30
    frame_reports = []
    idx = 0
    sampled = 0
    while sampled < 12:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            cv2.imwrite(tmp_path, frame)
            frame_reports.append(analyze_image(tmp_path))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        sampled += 1
        idx += step
    cap.release()
    if not frame_reports:
        raise ValueError("No readable frames found in video.")

    names = ["High-frequency residual", "JPEG block-boundary variation"]
    signals = []
    for name in names:
        vals = [next((x["score"] for x in report if x["name"] == name), 0) for report in frame_reports]
        signals.append({
            "name": f"Sampled-frame {name.lower()}",
            "score": round(float(np.mean(vals)), 3),
            "explanation": "Average of simple image heuristics across sampled frames; not a temporal deepfake detector.",
            "observed": f"Mean score across {len(frame_reports)} sampled frame(s): {np.mean(vals):.3f}"
        })
    signals.append({
        "name": "Video properties", "score": 0.0,
        "explanation": "Basic container/frame information.",
        "observed": f"{duration:.2f}s · {fps:.2f} FPS · {total} total frames · {len(frame_reports)} sampled"
    })
    return signals
