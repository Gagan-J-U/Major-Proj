"""Audio decoding and segment preprocessing for timestamp-preserving WAV output."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf


def _ffmpeg_executable() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "FFmpeg is required to extract audio from video; install imageio-ffmpeg"
        ) from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def extract_audio_track(input_path: str | Path, output_path: str | Path,
                        target_sr: int = 16000) -> dict:
    """Decode one source recording to a temporary mono PCM WAV for efficient slicing."""
    input_path, output_path = Path(input_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        _ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(input_path), "-map", "0:a:0", "-vn", "-ac", "1",
        "-ar", str(target_sr), "-c:a", "pcm_s16le", str(output_path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        return {"status": "extract_failed", "input_path": str(input_path), "error": str(exc)}
    if result.returncode:
        output_path.unlink(missing_ok=True)
        return {
            "status": "extract_failed", "input_path": str(input_path),
            "error": result.stderr.strip()[-2000:] or f"ffmpeg exited {result.returncode}",
        }
    try:
        info = sf.info(output_path)
    except (RuntimeError, OSError) as exc:
        output_path.unlink(missing_ok=True)
        return {"status": "corrupted", "input_path": str(input_path), "error": str(exc)}
    if info.frames <= 0:
        output_path.unlink(missing_ok=True)
        return {"status": "corrupted", "input_path": str(input_path), "error": "empty audio"}
    return {
        "status": "ok", "input_path": str(input_path), "output_path": str(output_path),
        "sampling_rate": int(info.samplerate), "channels": int(info.channels),
        "duration": float(info.duration), "frames": int(info.frames),
    }


def _write_mono_wav(data: np.ndarray, sample_rate: int, output_path: Path,
                    peak: float) -> None:
    mono = data.mean(axis=1) if data.ndim > 1 else data
    if peak > 0:
        abs_peak = float(np.max(np.abs(mono)))
        if abs_peak > 0:
            mono = mono * (peak / abs_peak)
    sf.write(output_path, np.clip(mono, -1.0, 1.0).astype(np.float32),
             sample_rate, subtype="PCM_16")


def slice_audio_segment(source_path: str | Path, output_path: str | Path,
                        start_time: float, end_time: float,
                        target_sr: int = 16000, peak: float = 0.95) -> dict:
    """Write a segment using absolute offsets in the decoded source recording."""
    source_path, output_path = Path(source_path), Path(output_path)
    if start_time < 0 or end_time <= start_time:
        return {"status": "invalid_interval", "start_time": start_time, "end_time": end_time}

    expected_frames = round((end_time - start_time) * target_sr)
    if output_path.is_file():
        try:
            cached = sf.info(output_path)
            if (cached.samplerate == target_sr and cached.channels == 1
                    and abs(cached.frames - expected_frames) <= 1):
                return {
                    "status": "ok", "output_path": str(output_path),
                    "processed_sampling_rate": target_sr, "processed_channels": 1,
                    "processed_duration": cached.frames / target_sr,
                    "cache_hit": True,
                }
        except (RuntimeError, OSError):
            pass

    try:
        with sf.SoundFile(source_path) as source:
            if source.samplerate != target_sr:
                return {
                    "status": "invalid_source", "error":
                        f"Expected {target_sr} Hz source audio, got {source.samplerate} Hz",
                }
            first_frame = round(start_time * source.samplerate)
            end_frame = round(end_time * source.samplerate)
            if end_frame > len(source):
                return {
                    "status": "out_of_bounds", "source_duration": len(source) / source.samplerate,
                    "start_time": start_time, "end_time": end_time,
                }
            source.seek(first_frame)
            data = source.read(end_frame - first_frame, dtype="float32", always_2d=True)
    except (RuntimeError, OSError) as exc:
        return {"status": "corrupted", "input_path": str(source_path), "error": str(exc)}
    if len(data) == 0:
        return {"status": "corrupted", "input_path": str(source_path), "error": "empty segment"}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_mono_wav(data, target_sr, output_path, peak)
    processed_frames = len(data)
    return {
        "status": "ok", "output_path": str(output_path),
        "processed_sampling_rate": target_sr, "processed_channels": 1,
        "processed_duration": processed_frames / target_sr, "cache_hit": False,
    }


def preprocess_audio(input_path: str | Path, output_path: str | Path,
                     target_sr: int = 16000, peak: float = 0.95) -> dict:
    """Convert a standalone audio file to mono 16-kHz WAV without time stretching."""
    input_path, output_path = Path(input_path), Path(output_path)
    try:
        data, original_sr = sf.read(input_path, always_2d=True)
    except Exception as exc:
        return {"status": "corrupted", "input_path": str(input_path), "error": str(exc)}
    if len(data) == 0:
        return {"status": "corrupted", "input_path": str(input_path), "error": "empty audio"}

    original_duration = len(data) / original_sr
    mono = data.mean(axis=1)
    if original_sr != target_sr:
        divisor = int(np.gcd(original_sr, target_sr))
        mono = scipy.signal.resample_poly(
            mono, target_sr // divisor, original_sr // divisor
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_mono_wav(mono, target_sr, output_path, peak)
    info = sf.info(output_path)
    return {
        "status": "ok", "input_path": str(input_path), "output_path": str(output_path),
        "original_sampling_rate": int(original_sr), "original_channels": int(data.shape[1]),
        "processed_sampling_rate": int(target_sr), "processed_channels": 1,
        "original_duration": float(original_duration), "processed_duration": float(info.duration),
        "duration_change": float(info.duration - original_duration),
    }
