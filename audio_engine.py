"""Audio ingestion, normalization, and energy analysis using FFmpeg.

Supports virtually every audio format readable by FFmpeg:
MP3, WAV, M4A, AAC, OGG, Opus, FLAC, WMA, AMR, AIFF, WebM, M4B, 3GP, AC3, MP2, etc.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

SUPPORTED_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".wma",
    ".amr", ".aiff", ".aif", ".webm", ".m4b", ".3gp", ".ac3", ".mp2",
    ".oga", ".spx", ".caf", ".mkv", ".mp4", ".mov",
}


def probe_audio(file_path: Path) -> dict[str, Any]:
    """Extract duration, codec, sample rate, channels, and format metadata via ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise ValueError(f"Could not read audio file: {res.stderr.strip() or 'Unsupported format'}")

    info = json.loads(res.stdout or "{}")
    streams = info.get("streams", [])
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio_stream is None:
        raise ValueError("No audio stream found inside the uploaded file.")

    fmt = info.get("format", {})
    duration = float(audio_stream.get("duration") or fmt.get("duration") or 0.0)
    if duration <= 0:
        raise ValueError("Audio file has zero or unreadable duration.")

    return {
        "duration": round(duration, 3),
        "codec": audio_stream.get("codec_name", "unknown"),
        "sample_rate": int(audio_stream.get("sample_rate") or 44100),
        "channels": int(audio_stream.get("channels") or 1),
        "format_name": fmt.get("format_name", "unknown"),
        "size_bytes": int(fmt.get("size") or file_path.stat().st_size),
    }


def normalize_to_wav(input_path: Path, output_wav: Path, sample_rate: int = 44100) -> Path:
    """Convert any supported audio format to a clean stereo PCM WAV file."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        "-ac", "2",
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        str(output_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        # Fallback without loudnorm (very short clips or edge codecs can fail loudnorm)
        fallback = [
            "ffmpeg", "-y",
            "-i", str(input_path),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", str(sample_rate),
            "-ac", "2",
            str(output_wav),
        ]
        res2 = subprocess.run(fallback, capture_output=True, text=True, check=False)
        if res2.returncode != 0:
            raise ValueError(f"Audio conversion failed: {res2.stderr.strip()}")
    return output_wav


def extract_browser_mp3(input_path: Path, output_mp3: Path) -> Path:
    """Create a browser-playable MP3 copy so every format plays smoothly in HTML5 <audio>."""
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-vn",
        "-acodec", "libmp3lame",
        "-b:a", "128k",
        "-ar", "44100",
        str(output_mp3),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise ValueError(f"Could not prepare playback MP3: {res.stderr.strip()}")
    return output_mp3


def analyze_audio_envelope(
    wav_path: Path,
    waveform_points: int = 180,
    fps: int = 24,
    num_bands: int = 24,
) -> dict[str, Any]:
    """Compute normalized waveform peaks and per-frame spectral band energy for reactive visuals."""
    # Decode raw mono float32 PCM directly from ffmpeg stdout
    sr = 16000
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", str(wav_path),
        "-f", "f32le",
        "-ac", "1",
        "-ar", str(sr),
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0 or not res.stdout:
        raise ValueError("Failed to decode audio PCM for analysis.")

    samples = np.frombuffer(res.stdout, dtype=np.float32)
    if samples.size == 0:
        raise ValueError("Decoded audio buffer is empty.")

    duration = float(samples.size) / float(sr)

    # Waveform summary for UI scrubber
    chunk_size = max(1, samples.size // waveform_points)
    waveform: list[float] = []
    for i in range(waveform_points):
        start = i * chunk_size
        end = min(samples.size, start + chunk_size)
        if start >= samples.size:
            waveform.append(0.0)
        else:
            seg = samples[start:end]
            peak = float(np.sqrt(np.mean(seg * seg)))
            waveform.append(peak)
    max_wf = max(waveform) or 1.0
    waveform = [round(min(1.0, v / max_wf), 4) for v in waveform]

    # Per-frame RMS and log-spaced spectrum bands
    total_frames = max(1, int(math.ceil(duration * fps)))
    samples_per_frame = sr / float(fps)
    fft_size = 1024
    window = np.hanning(fft_size).astype(np.float32)
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / sr)
    band_edges = np.geomspace(55.0, min(7200.0, sr / 2.0 - 10.0), num_bands + 1)

    rms_values = np.zeros(total_frames, dtype=np.float32)
    bands = np.zeros((total_frames, num_bands), dtype=np.float32)

    for f_idx in range(total_frames):
        center = int(f_idx * samples_per_frame)
        start = max(0, center - fft_size // 2)
        end = start + fft_size
        frame = np.zeros(fft_size, dtype=np.float32)
        if end <= samples.size:
            frame[:] = samples[start:end]
        elif start < samples.size:
            avail = samples.size - start
            frame[:avail] = samples[start:]

        rms_values[f_idx] = float(np.sqrt(np.mean(frame * frame)))
        spec = np.abs(np.fft.rfft(frame * window))
        for b in range(num_bands):
            mask = (freqs >= band_edges[b]) & (freqs < band_edges[b + 1])
            if np.any(mask):
                bands[f_idx, b] = float(np.mean(spec[mask]))

    rms_norm = rms_values / (float(np.percentile(rms_values, 97)) + 1e-6)
    rms_norm = np.clip(rms_norm, 0.0, 1.0)

    # Normalize each band softly and smooth temporally for fluid motion
    band_scale = np.percentile(bands, 96, axis=0) + 1e-5
    bands_norm = np.clip(bands / band_scale, 0.0, 1.0)
    smoothed = np.copy(bands_norm)
    for f_idx in range(1, total_frames):
        smoothed[f_idx] = 0.45 * bands_norm[f_idx] + 0.55 * smoothed[f_idx - 1]

    # Simple silence/phrase break detection for intelligent scene pacing
    pause_points = detect_pause_points(rms_norm, fps=fps, duration=duration)

    return {
        "duration": round(duration, 3),
        "waveform": waveform,
        "fps": fps,
        "rms": rms_norm.tolist(),
        "bands": smoothed.tolist(),
        "pause_points": pause_points,
    }


def detect_pause_points(rms: np.ndarray, fps: int, duration: float) -> list[float]:
    """Identify gentle energy valleys suitable for natural scene cuts."""
    if duration < 6 or len(rms) < fps * 2:
        return []
    win = max(3, int(fps * 0.45))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    smooth = np.convolve(rms, kernel, mode="same")
    threshold = float(np.percentile(smooth, 28))

    points: list[float] = []
    min_gap = 2.8
    last_t = 0.0
    for i in range(win, len(smooth) - win):
        t = i / float(fps)
        if t - last_t < min_gap or t > duration - 2.2:
            continue
        if smooth[i] <= threshold and smooth[i] <= smooth[i - 1] and smooth[i] <= smooth[i + 1]:
            points.append(round(t, 2))
            last_t = t
    return points
