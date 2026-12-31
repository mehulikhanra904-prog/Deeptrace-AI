import numpy as np
import soundfile as sf
from scipy.signal import welch

def analyze_audio(path: str) -> list:
    try:
        data, sr = sf.read(path, always_2d=True)
    except Exception as exc:
        raise ValueError("Could not decode this audio file. Try WAV or FLAC.") from exc
    if data.size == 0:
        raise ValueError("Audio file contains no samples.")
    mono = np.mean(data, axis=1).astype(np.float32)
    duration = len(mono) / float(sr)
    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono ** 2)))
    clipping = float(np.mean(np.abs(mono) >= 0.999))
    silence = float(np.mean(np.abs(mono) < 0.008))

    freqs, power = welch(mono, fs=sr, nperseg=min(4096, len(mono)))
    power = power + 1e-12
    p = power / np.sum(power)
    flatness = float(np.exp(np.mean(np.log(power))) / np.mean(power))

    # Segment RMS coefficient of variation: low variation may be normal speech/music.
    nseg = min(20, max(1, len(mono) // max(1, sr // 2)))
    chunks = np.array_split(mono, nseg)
    energies = np.array([np.sqrt(np.mean(c*c)) if len(c) else 0 for c in chunks])
    cv = float(np.std(energies) / (np.mean(energies) + 1e-8))
    flatness_score = float(np.clip((0.12 - flatness) / 0.12, 0, 1))
    uniformity_score = float(np.clip((0.18 - cv) / 0.18, 0, 1))
    clipping_score = float(np.clip(clipping * 100, 0, 1))

    return [
        {"name":"Spectral flatness","score":round(flatness_score,3),
         "explanation":"Atypical spectral flatness can occur in many audio conditions and is not a voice-cloning test.",
         "observed":f"{flatness:.4f}"},
        {"name":"Segment energy uniformity","score":round(uniformity_score,3),
         "explanation":"Unusually uniform energy can warrant listening review, but compression and recording setup also affect it.",
         "observed":f"RMS coefficient of variation: {cv:.3f}"},
        {"name":"Clipping","score":round(clipping_score,3),
         "explanation":"Clipping indicates possible recording or processing distortion, not synthetic speech by itself.",
         "observed":f"{clipping*100:.3f}% clipped samples"},
        {"name":"Audio properties","score":0.0,
         "explanation":"Basic technical metadata for context.",
         "observed":f"{duration:.2f}s · {sr} Hz · {data.shape[1]} channel(s) · peak {peak:.3f} · RMS {rms:.3f}"},
    ]
