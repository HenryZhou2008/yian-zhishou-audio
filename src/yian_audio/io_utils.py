"""多格式音频统一读取、单声道化与重采样工具。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly


@dataclass
class AudioClip:
    """加载后的标准音频容器。"""

    samples: np.ndarray  # shape: (N,), dtype: float32, range typically [-1, 1]
    sample_rate: int
    original_sample_rate: int
    original_channels: int
    source_path: str
    decoder: str

    @property
    def duration_sec(self) -> float:
        return float(len(self.samples)) / float(self.sample_rate) if self.sample_rate > 0 else 0.0

    @property
    def duration_ms(self) -> float:
        return self.duration_sec * 1000.0


def _decode_with_soundfile(path: Path) -> tuple[np.ndarray, int, int]:
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    orig_channels = int(data.shape[1])
    mono = np.mean(data, axis=1, dtype=np.float32)
    return mono, int(sr), orig_channels


def _decode_with_pyav(path: Path) -> tuple[np.ndarray, int, int]:
    import av

    chunks: list[np.ndarray] = []
    sr: int | None = None
    orig_channels = 1
    with av.open(str(path)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError(f"No audio stream found in {path}")
        sr = int(stream.rate or 16000)
        orig_channels = int(stream.channels or 1)
        resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=sr)
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32))
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1).astype(np.float32))
    if not chunks:
        return np.zeros(0, dtype=np.float32), int(sr or 16000), orig_channels
    return np.concatenate(chunks).astype(np.float32), int(sr or 16000), orig_channels


def _decode_with_scipy_wav(path: Path) -> tuple[np.ndarray, int, int]:
    from scipy.io import wavfile

    sr, data = wavfile.read(str(path))
    orig_channels = int(data.shape[1]) if data.ndim == 2 else 1

    # 先按原始 PCM 位深归一化至 [-1.0, 1.0]，再做多声道混音（避免 mean() 提前升格为 float64 跳过缩放）
    if data.dtype == np.uint8:
        scaled = (data.astype(np.float32) - 128.0) / 128.0
    elif np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        scale = float(max(abs(info.min), abs(info.max)))
        scaled = data.astype(np.float32) / scale
    else:
        scaled = data.astype(np.float32)

    mono = np.mean(scaled, axis=1, dtype=np.float32) if scaled.ndim == 2 else scaled
    return mono, int(sr), orig_channels


def resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """使用多相抗混叠滤波器将单声道音频重采样至目标采样率。"""
    if orig_sr == target_sr or len(samples) == 0:
        return samples.astype(np.float32, copy=False)
    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    resampled = resample_poly(samples.astype(np.float64), up, down)
    return resampled.astype(np.float32)


def load_audio(path: str | Path, target_sr: int | None = 16000) -> AudioClip:
    """读取任意常见格式音频并统一转为单声道 float32，可选重采样。"""
    audio_path = Path(path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    decoder = "soundfile"
    try:
        mono, orig_sr, orig_ch = _decode_with_soundfile(audio_path)
    except Exception:
        try:
            decoder = "pyav"
            mono, orig_sr, orig_ch = _decode_with_pyav(audio_path)
        except Exception:
            decoder = "scipy.wavfile"
            mono, orig_sr, orig_ch = _decode_with_scipy_wav(audio_path)

    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    final_sr = int(target_sr) if target_sr is not None else orig_sr
    if final_sr != orig_sr:
        mono = resample_audio(mono, orig_sr, final_sr)

    return AudioClip(
        samples=mono,
        sample_rate=final_sr,
        original_sample_rate=orig_sr,
        original_channels=orig_ch,
        source_path=str(audio_path),
        decoder=decoder,
    )


def save_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> Path:
    """保存单声道 16-bit PCM WAV 文件。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    try:
        import soundfile as sf

        sf.write(str(out), clipped, int(sample_rate), subtype="PCM_16")
    except Exception:
        from scipy.io import wavfile

        pcm = (clipped * 32767.0).astype(np.int16)
        wavfile.write(str(out), int(sample_rate), pcm)
    return out
