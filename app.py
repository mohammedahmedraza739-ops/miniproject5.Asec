# backend/app.py
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pandas as pd
import io
import time

from scipy.signal import butter, filtfilt, find_peaks

app = FastAPI(title="ECG Analysis API + Frontend")

# Serve frontend files from ../frontend
app.mount("/", StaticFiles(directory="C:/Users/RAZA/OneDrive/Desktop/mini project/ecg-projects/frontend", html=True), name="frontend")


# CORS - for development allow all origins; change in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def simple_preprocess(signal: np.ndarray, fs: int = 250) -> np.ndarray:
    b, a = butter(2, 0.5/(fs/2), btype='high')
    sig = filtfilt(b, a, signal)
    sig = (sig - np.mean(sig)) / (np.std(sig) + 1e-9)
    return sig

def estimate_hr(signal: np.ndarray, fs: int = 250):
    threshold = 0.6 * np.max(signal)
    peaks, _ = find_peaks(signal, height=threshold, distance=0.3*fs)
    if len(peaks) < 2:
        return {"heart_rate_bpm": None, "rr_intervals": []}
    rr = np.diff(peaks) / fs
    hr = 60.0 / np.mean(rr)
    return {"heart_rate_bpm": float(np.round(hr, 1)), "rr_intervals": rr.tolist()}

@app.post("/analyze")
async def analyze_ecg(file: UploadFile = File(...), algorithm: str = "simple"):
    start = time.time()
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files accepted")

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail="Invalid CSV format")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        raise HTTPException(status_code=400, detail="CSV must contain a numeric ECG column")

    ecg_col = numeric_cols[0]
    signal = df[ecg_col].to_numpy(dtype=float)
    fs = 250

    sig = simple_preprocess(signal, fs=fs)
    hr_info = estimate_hr(sig, fs=fs)

    if algorithm == "fft":
        n = len(sig)
        freqs = np.fft.rfftfreq(n, d=1/fs)
        pxx = np.abs(np.fft.rfft(sig))**2
        dominant = freqs[np.argmax(pxx)]
        predicted = "Normal" if dominant < 5 else "Possible Arrhythmia"
        confidence = 0.8
        complexity = "O(n log n)"
    elif algorithm == "ml":
        predicted = "Possible Arrhythmia"
        confidence = 0.75
        complexity = "O(n²)"
    else:
        predicted = "Normal" if hr_info["heart_rate_bpm"] and 50 <= hr_info["heart_rate_bpm"] <= 100 else "Possible Arrhythmia"
        confidence = 0.9 if predicted == "Normal" else 0.7
        complexity = "O(n)"

    runtime_ms = int((time.time() - start) * 1000)

    slice_len = min(800, len(sig))
    payload_signal = sig[:slice_len].tolist()

    return JSONResponse({
        "predicted_condition": predicted,
        "confidence": int(confidence * 100),
        "complexity": complexity,
        "runtime_ms": runtime_ms,
        "heart_rate_bpm": hr_info["heart_rate_bpm"],
        "rr_intervals": hr_info["rr_intervals"],
        "signal": payload_signal,
        "fs": fs,
        "detailed_analysis": "Automatically generated analysis (demo)."
    })
