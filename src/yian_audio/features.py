"""双后端多维音频特征提取模块（58 维融合特征 + 64 维 Log-Mel）。

提供两个严格数值对齐的后端：
1. `librosa`：行业标准科研参考后端，用于学术验证与基准评估；
2. `edge`：纯 NumPy + SciPy 端侧轻量后端，零重型音频库依赖，面向陪护机器人端侧实时部署。

58 维单帧融合特征定义（总形状 (T, 58)）：
- [0:13]   MFCC 1..13（音色/声道包络）
- [13:26]  Delta MFCC 1..13（一阶动态变化率）
- [26:39]  Delta2 MFCC 1..13（二阶加速度变化）
- [39:41]  时域特征：RMS 短时能量, ZCR 过零率
- [41:45]  频谱形态：谱质心(Hz), 谱带宽(Hz), 谱滚降85%(Hz), 谱平坦度
- [45:47]  人声物理量：基频 F0(Hz), 浊音置信度(Voiced Confidence)
- [47:55]  8 频带粗梅尔对数能量（64 维 Log-Mel 按 8 组均值压缩）
- [55:58]  子带功率占比：低频(0-500Hz), 中频(500-2500Hz), 高频(2500Hz-Nyquist)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Literal
import numpy as np
from scipy.fft import dct
from scipy.signal import savgol_filter

from .preprocess import PreprocessedAudio


def build_feature_names(n_mfcc: int = 13) -> list[str]:
    names: list[str] = []
    names.extend([f"mfcc_{i:02d}" for i in range(n_mfcc)])
    names.extend([f"delta_mfcc_{i:02d}" for i in range(n_mfcc)])
    names.extend([f"delta2_mfcc_{i:02d}" for i in range(n_mfcc)])
    names.extend(["rms", "zcr"])
    names.extend([
        "spectral_centroid_hz",
        "spectral_bandwidth_hz",
        "spectral_rolloff_85_hz",
        "spectral_flatness",
    ])
    names.extend(["f0_hz", "voiced_conf"])
    names.extend([f"mel_group_{i:02d}_db" for i in range(8)])
    names.extend(["low_band_ratio", "mid_band_ratio", "high_band_ratio"])
    return names


FEATURE_NAMES: list[str] = build_feature_names(13)
FEATURE_DIM: int = len(FEATURE_NAMES)  # 58


@dataclass
class FeatureExtractionResult:
    """特征提取输出张量与性能指标。"""

    backend: str
    features: np.ndarray            # shape: (T, D), 默认 (T, 58), float32
    log_mel: np.ndarray             # shape: (T, n_mels), 默认 (T, 64), float32
    feature_names: list[str]
    frame_start_ms: np.ndarray      # shape: (T,)
    frame_center_ms: np.ndarray     # shape: (T,)
    timestamps_ms: np.ndarray       # UTC 毫秒时间戳，shape: (T,), int64
    vad_mask: np.ndarray            # shape: (T,), bool
    sample_rate: int
    frame_length_ms: float
    hop_length_ms: float
    runtime_ms: float
    audio_duration_ms: float
    rtf: float                      # Real-Time Factor = runtime / audio_duration

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.features.shape[0]), int(self.features.shape[1]))


# ---------------------------------------------------------------------------
# Slaney Mel 滤波器组（纯 NumPy 实现，与 librosa.filters.mel(htk=False, norm='slaney') 对齐）
# ---------------------------------------------------------------------------

def _hz_to_mel_slaney(freqs: np.ndarray | float) -> np.ndarray:
    freqs = np.asanyarray(freqs, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3.0
    mels = (freqs - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    if freqs.ndim:
        log_t = freqs >= min_log_hz
        mels[log_t] = min_log_mel + np.log(freqs[log_t] / min_log_hz) / logstep
    elif freqs >= min_log_hz:
        mels = min_log_mel + np.log(freqs / min_log_hz) / logstep
    return mels


def _mel_to_hz_slaney(mels: np.ndarray | float) -> np.ndarray:
    mels = np.asanyarray(mels, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3.0
    freqs = f_min + f_sp * mels
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    if mels.ndim:
        log_t = mels >= min_log_mel
        freqs[log_t] = min_log_hz * np.exp(logstep * (mels[log_t] - min_log_mel))
    elif mels >= min_log_mel:
        freqs = min_log_hz * np.exp(logstep * (mels - min_log_mel))
    return freqs


def create_slaney_mel_filterbank(
    sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float
) -> np.ndarray:
    """生成 Slaney 归一化的 Mel 滤波器组，形状 (n_mels, n_fft//2 + 1)。"""
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    min_mel = float(_hz_to_mel_slaney(fmin))
    max_mel = float(_hz_to_mel_slaney(fmax))
    mels = np.linspace(min_mel, max_mel, n_mels + 2, dtype=np.float64)
    mel_f = _mel_to_hz_slaney(mels)
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / max(fdiff[i], 1e-12)
        upper = ramps[i + 2] / max(fdiff[i + 1], 1e-12)
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / np.maximum(mel_f[2 : n_mels + 2] - mel_f[:n_mels], 1e-12)
    weights *= enorm[:, None]
    return weights


def compute_delta_matrix(data: np.ndarray, width: int = 9, order: int = 1) -> np.ndarray:
    """对形状 (T, D) 的序列计算一阶/二阶 Savitzky-Golay 差分（与 librosa.feature.delta 数学等价）。"""
    t_len = data.shape[0]
    w = min(width, t_len if t_len % 2 == 1 else max(1, t_len - 1))
    if w < 3 or order < 1:
        return np.zeros_like(data, dtype=np.float64)
    polyorder = min(w - 1, max(order, 1))
    return savgol_filter(
        data.astype(np.float64),
        window_length=w,
        polyorder=polyorder,
        deriv=order,
        axis=0,
        mode="nearest",
    )


def _extract_pitch_windows(
    waveform: np.ndarray,
    frame_center_samples: np.ndarray,
    pitch_win_len: int,
) -> np.ndarray:
    """以每帧中心采样点为基准提取用于基频估计的较长窗口（1024 点），保证精确覆盖低频基频周期。"""
    half = pitch_win_len // 2
    padded = np.pad(waveform.astype(np.float64), (half, half), mode="constant")
    starts = frame_center_samples.astype(np.int64)
    starts = np.clip(starts, 0, max(0, len(padded) - pitch_win_len))
    idx = starts[:, None] + np.arange(pitch_win_len)[None, :]
    return padded[idx]


def estimate_yin_pitch_edge(
    waveform: np.ndarray,
    frame_center_samples: np.ndarray,
    sr: int,
    fmin: float,
    fmax: float,
    rms_per_frame: np.ndarray,
    rms_floor: float = 0.005,
    pitch_win_len: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """纯 NumPy 实现 YIN (CMNDF) 基频与浊音置信度估计。"""
    windows = _extract_pitch_windows(waveform, frame_center_samples, pitch_win_len)
    t_len = windows.shape[0]
    tau_min = max(2, int(sr / fmax))
    tau_max = min(pitch_win_len // 2 - 1, int(sr / fmin))
    if tau_max <= tau_min:
        return np.zeros(t_len, dtype=np.float64), np.zeros(t_len, dtype=np.float64)

    f0 = np.zeros(t_len, dtype=np.float64)
    voiced_conf = np.zeros(t_len, dtype=np.float64)

    # 通过 FFT 批量加速自相关与差分函数 d(tau)
    n_fft_ac = 1 << (pitch_win_len - 1).bit_length() + 1
    half_len = pitch_win_len - tau_max
    for i in range(t_len):
        if rms_per_frame[i] < rms_floor:
            continue
        x = windows[i] - np.mean(windows[i])
        energy = float(np.dot(x, x))
        if energy < 1e-10:
            continue

        # 精确差分函数 d(tau) = sum_{j=0}^{W-1} (x[j] - x[j+tau])^2
        # 利用 cumsum + FFT 互相关实现 O(N log N)
        x_sq = x ** 2
        csum = np.concatenate(([0.0], np.cumsum(x_sq)))
        e0 = csum[half_len]
        X_ref = np.fft.rfft(x[:half_len], n=n_fft_ac)
        X_all = np.fft.rfft(x, n=n_fft_ac)
        ac = np.fft.irfft(np.conj(X_ref) * X_all, n=n_fft_ac)[: tau_max + 1]
        e_shift = csum[half_len : half_len + tau_max + 1] - csum[: tau_max + 1]
        d = np.maximum(0.0, e0 + e_shift - 2.0 * ac)

        # CMNDF
        cmndf = np.ones(tau_max + 1, dtype=np.float64)
        running_sum = np.cumsum(d[1:])
        taus = np.arange(1, tau_max + 1, dtype=np.float64)
        valid_sum = running_sum > 1e-12
        cmndf[1:][valid_sum] = d[1:][valid_sum] * taus[valid_sum] / running_sum[valid_sum]

        # 绝对门限搜索第一个局部谷值（与 librosa.yin trough_threshold=0.10 对齐），否则取全局最小值
        search = cmndf[tau_min : tau_max + 1]
        below = np.where(search < 0.10)[0]
        if len(below) > 0:
            best_rel = int(below[0])
            while best_rel + 1 < len(search) and search[best_rel + 1] < search[best_rel]:
                best_rel += 1
        else:
            best_rel = int(np.argmin(search))

        tau_best = tau_min + best_rel
        min_val = float(cmndf[tau_best])

        # 抛物线插值提高基频分辨率
        tau_interp = float(tau_best)
        if tau_min < tau_best < tau_max:
            s0, s1, s2 = cmndf[tau_best - 1], cmndf[tau_best], cmndf[tau_best + 1]
            denom = 2.0 * (2.0 * s1 - s2 - s0)
            if abs(denom) > 1e-12:
                tau_interp = tau_best + (s2 - s0) / denom

        conf = float(np.clip(1.0 - min_val, 0.0, 1.0))
        voiced_conf[i] = conf
        if conf >= 0.45 and tau_interp > 0:
            f0[i] = float(np.clip(sr / tau_interp, fmin, fmax))

    return f0, voiced_conf


def _compute_common_subband_features(
    power_spec: np.ndarray,
    log_mel: np.ndarray,
    freqs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """从功率谱 (T, F) 与 Log-Mel (T, M) 计算 8 组梅尔能量摘要与 3 子带功率占比。"""
    t_len, n_mels = log_mel.shape
    group_size = max(1, n_mels // 8)
    mel_groups = np.zeros((t_len, 8), dtype=np.float64)
    for g in range(8):
        start = g * group_size
        end = n_mels if g == 7 else min(n_mels, (g + 1) * group_size)
        mel_groups[:, g] = np.mean(log_mel[:, start:end], axis=1)

    total_power = np.sum(power_spec, axis=1) + 1e-12
    low_mask = freqs < 500.0
    mid_mask = (freqs >= 500.0) & (freqs < 2500.0)
    high_mask = freqs >= 2500.0

    low_ratio = np.sum(power_spec[:, low_mask], axis=1) / total_power if np.any(low_mask) else np.zeros(t_len)
    mid_ratio = np.sum(power_spec[:, mid_mask], axis=1) / total_power if np.any(mid_mask) else np.zeros(t_len)
    high_ratio = np.sum(power_spec[:, high_mask], axis=1) / total_power if np.any(high_mask) else np.zeros(t_len)

    # 纯静音帧归零避免数值噪声
    silent = np.sum(power_spec, axis=1) < 1e-10
    low_ratio[silent] = 0.0
    mid_ratio[silent] = 0.0
    high_ratio[silent] = 0.0

    ratios = np.stack([low_ratio, mid_ratio, high_ratio], axis=1)
    return mel_groups, ratios


def _extract_edge_backend(
    prep: PreprocessedAudio,
    base_timestamp_ms: int,
) -> FeatureExtractionResult:
    """纯 NumPy + SciPy 端侧轻量特征提取后端。"""
    t0 = time.perf_counter()
    cfg = prep.config
    sr = cfg.sample_rate
    n_fft = cfg.n_fft

    # 1. 预加重加窗 STFT：用于 64 维 Log-Mel 与 39 维 MFCC/Δ/ΔΔ（增强高频共振峰辨识度）
    spec_pre = np.fft.rfft(prep.frames_windowed.astype(np.float64), n=n_fft, axis=1)
    power_pre = np.abs(spec_pre) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    # 2. 降噪未预加重加窗 STFT：用于物理频谱形态与低/中/高频子带功率比（保留真实低频撞击能量）
    spec_phys = np.fft.rfft(prep.frames_denoised_windowed.astype(np.float64), n=n_fft, axis=1)
    mag_spec = np.abs(spec_phys)
    power_spec = mag_spec ** 2

    # 64 维 Log-Mel（Slaney 滤波器组，dB 标度）
    mel_fb = create_slaney_mel_filterbank(
        sr=sr, n_fft=n_fft, n_mels=cfg.n_mels, fmin=cfg.fmin_mel, fmax=cfg.effective_fmax_mel
    )
    mel_power = np.dot(power_pre, mel_fb.T)
    log_mel = 10.0 * np.log10(np.maximum(mel_power, 1e-10))

    # 13 维 MFCC + Δ13 + ΔΔ13 = 39 维
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, : cfg.n_mfcc]
    delta1 = compute_delta_matrix(mfcc, width=9, order=1)
    delta2 = compute_delta_matrix(mfcc, width=9, order=2)

    # 时域 RMS 与 ZCR（在未加窗降噪帧上计算，ZCR 带 1e-10 死区并以帧长归一化，与 librosa 对齐）
    frames_raw = prep.frames_raw.astype(np.float64)
    rms = np.sqrt(np.mean(frames_raw ** 2, axis=1))
    zcr_in = np.where(np.abs(frames_raw) <= 1e-10, 0.0, frames_raw)
    signs = np.signbit(zcr_in)
    zcr = np.sum(signs[:, 1:] != signs[:, :-1], axis=1) / float(frames_raw.shape[1])

    # 频谱形态 4 维
    mag_sum = np.sum(mag_spec, axis=1)
    safe_mag_sum = np.maximum(mag_sum, 1e-12)
    centroid = np.sum(mag_spec * freqs[None, :], axis=1) / safe_mag_sum
    bandwidth = np.sqrt(
        np.sum(mag_spec * ((freqs[None, :] - centroid[:, None]) ** 2), axis=1) / safe_mag_sum
    )
    cum_mag = np.cumsum(mag_spec, axis=1)
    rolloff_thresh = 0.85 * mag_sum[:, None]
    rolloff_idx = np.argmax(cum_mag >= rolloff_thresh, axis=1)
    rolloff = freqs[rolloff_idx]

    # 静音帧频谱统计归零
    silent_spec = mag_sum < 1e-9
    centroid[silent_spec] = 0.0
    bandwidth[silent_spec] = 0.0
    rolloff[silent_spec] = 0.0

    # 谱平坦度（对齐 librosa power=2.0）
    p_floor = np.maximum(power_spec, 1e-10)
    flatness = np.exp(np.mean(np.log(p_floor), axis=1)) / np.mean(p_floor, axis=1)

    # 人声基频 F0 + 浊音置信度（动态保证窗口覆盖 >=2.2 个最低基频周期，兼容 16kHz/44.1kHz）
    pitch_win_len = max(1024, 1 << math.ceil(math.log2(max(2, int(2.2 * sr / cfg.pitch_fmin_hz)))))
    frame_center_samples = np.round(prep.frame_center_ms * sr / 1000.0).astype(np.int64)
    f0_hz, voiced_conf = estimate_yin_pitch_edge(
        prep.denoised_waveform,
        frame_center_samples=frame_center_samples,
        sr=sr,
        fmin=cfg.pitch_fmin_hz,
        fmax=cfg.pitch_fmax_hz,
        rms_per_frame=rms,
        rms_floor=max(0.004, cfg.vad_rms_floor * 0.5),
        pitch_win_len=pitch_win_len,
    )

    # 8 组梅尔摘要 + 3 子带功率占比
    mel_groups, band_ratios = _compute_common_subband_features(power_spec, log_mel, freqs)

    features = np.column_stack([
        mfcc,
        delta1,
        delta2,
        rms,
        zcr,
        centroid,
        bandwidth,
        rolloff,
        flatness,
        f0_hz,
        voiced_conf,
        mel_groups,
        band_ratios,
    ]).astype(np.float32)

    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    log_mel_f32 = np.nan_to_num(log_mel, nan=-100.0, posinf=0.0, neginf=-100.0).astype(np.float32)

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    audio_dur_ms = max(prep.stats.duration_ms, 1e-3)
    timestamps_ms = (base_timestamp_ms + np.round(prep.frame_center_ms)).astype(np.int64)

    return FeatureExtractionResult(
        backend="edge_numpy_scipy",
        features=features,
        log_mel=log_mel_f32,
        feature_names=build_feature_names(cfg.n_mfcc),
        frame_start_ms=prep.frame_start_ms.copy(),
        frame_center_ms=prep.frame_center_ms.copy(),
        timestamps_ms=timestamps_ms,
        vad_mask=prep.vad_mask.copy(),
        sample_rate=sr,
        frame_length_ms=cfg.frame_length_ms,
        hop_length_ms=cfg.hop_length_ms,
        runtime_ms=round(runtime_ms, 3),
        audio_duration_ms=prep.stats.duration_ms,
        rtf=round(runtime_ms / audio_dur_ms, 5),
    )


def _extract_librosa_backend(
    prep: PreprocessedAudio,
    base_timestamp_ms: int,
) -> FeatureExtractionResult:
    """标准 librosa 科研参考特征提取后端。"""
    import librosa

    t0 = time.perf_counter()
    cfg = prep.config
    sr = cfg.sample_rate
    n_fft = cfg.n_fft
    t_len = prep.frames_raw.shape[0]

    # 1. 预加重加窗 STFT：用于 Mel / MFCC（对齐端侧后端）
    stft_pre_T_F = np.fft.rfft(prep.frames_windowed.astype(np.float64), n=n_fft, axis=1)
    power_pre_F_T = (np.abs(stft_pre_T_F) ** 2).T  # shape: (F, T)

    # 2. 降噪未预加重加窗 STFT：用于物理频谱形态与低/中/高频子带功率比
    stft_phys_T_F = np.fft.rfft(prep.frames_denoised_windowed.astype(np.float64), n=n_fft, axis=1)
    mag_F_T = np.abs(stft_phys_T_F).T
    power_F_T = mag_F_T ** 2

    mel_power_M_T = librosa.feature.melspectrogram(
        S=power_pre_F_T,
        sr=sr,
        n_fft=n_fft,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin_mel,
        fmax=cfg.effective_fmax_mel,
        htk=False,
        norm="slaney",
    )
    log_mel_M_T = librosa.power_to_db(mel_power_M_T, ref=1.0, amin=1e-10, top_db=None)
    mfcc_C_T = librosa.feature.mfcc(
        S=log_mel_M_T,
        sr=sr,
        n_mfcc=cfg.n_mfcc,
        dct_type=2,
        norm="ortho",
    )
    delta_width = min(9, t_len if t_len % 2 == 1 else max(1, t_len - 1))
    if delta_width >= 3:
        delta1_C_T = librosa.feature.delta(mfcc_C_T, width=delta_width, order=1, mode="nearest")
        delta2_C_T = librosa.feature.delta(mfcc_C_T, width=delta_width, order=2, mode="nearest")
    else:
        delta1_C_T = np.zeros_like(mfcc_C_T)
        delta2_C_T = np.zeros_like(mfcc_C_T)

    # RMS & ZCR（使用 librosa 接口在等长输入上计算）
    frames_raw = prep.frames_raw.astype(np.float64)
    rms = np.sqrt(np.mean(frames_raw ** 2, axis=1))
    # librosa.zero_crossing_rate on each frame
    zcr = np.array(
        [float(np.mean(librosa.zero_crossings(frame, pad=False))) for frame in frames_raw],
        dtype=np.float64,
    )

    centroid = librosa.feature.spectral_centroid(S=mag_F_T, sr=sr, n_fft=n_fft).reshape(-1)
    bandwidth = librosa.feature.spectral_bandwidth(S=mag_F_T, sr=sr, n_fft=n_fft).reshape(-1)
    rolloff = librosa.feature.spectral_rolloff(S=mag_F_T, sr=sr, n_fft=n_fft, roll_percent=0.85).reshape(-1)
    flatness = librosa.feature.spectral_flatness(S=mag_F_T, amin=1e-10, power=2.0).reshape(-1)

    # 静音帧清零与端侧一致
    silent_spec = np.sum(mag_F_T, axis=0) < 1e-9
    centroid[silent_spec] = 0.0
    bandwidth[silent_spec] = 0.0
    rolloff[silent_spec] = 0.0

    # 基频 F0：动态窗口长度确保覆盖 >=2.2 个最低基频周期，并与 frame_center_samples 严格中心对齐
    frame_center_samples = np.round(prep.frame_center_ms * sr / 1000.0).astype(np.int64)
    pitch_win_len = max(1024, 1 << math.ceil(math.log2(max(2, int(2.2 * sr / cfg.pitch_fmin_hz)))))
    pad_left = max(0, pitch_win_len // 2 - cfg.frame_length_samples // 2)
    need_len = (t_len - 1) * cfg.hop_length_samples + pitch_win_len
    pad_right = max(pitch_win_len // 2, need_len - len(prep.denoised_waveform) - pad_left)
    y_pad = np.pad(prep.denoised_waveform.astype(np.float64), (pad_left, pad_right), mode="constant")
    f0_raw = librosa.yin(
        y_pad,
        fmin=cfg.pitch_fmin_hz,
        fmax=cfg.pitch_fmax_hz,
        sr=sr,
        frame_length=pitch_win_len,
        hop_length=cfg.hop_length_samples,
        center=False,
    )
    if len(f0_raw) >= t_len:
        f0_lib = f0_raw[:t_len].copy()
    else:
        f0_lib = np.pad(f0_raw, (0, t_len - len(f0_raw)), mode="edge")

    # 基于 f0_lib 对应周期 lag 的 O(1) 归一化周期相关计算浊音置信度（避免重复运行 YIN 引入双倍耗时）
    pitch_windows = _extract_pitch_windows(prep.denoised_waveform, frame_center_samples, pitch_win_len)
    rms_floor = max(0.004, cfg.vad_rms_floor * 0.5)
    voiced_conf = np.zeros(t_len, dtype=np.float64)
    for i in range(t_len):
        if rms[i] < rms_floor or not np.isfinite(f0_lib[i]) or f0_lib[i] <= 0:
            continue
        lag = int(round(sr / float(f0_lib[i])))
        if 2 <= lag < pitch_win_len // 2:
            x = pitch_windows[i] - np.mean(pitch_windows[i])
            x1 = x[:-lag]
            x2 = x[lag:]
            denom = float(np.linalg.norm(x1) * np.linalg.norm(x2))
            if denom > 1e-10:
                corr = float(np.dot(x1, x2) / denom)
                voiced_conf[i] = float(np.clip(corr, 0.0, 1.0))
    f0_lib[(rms < rms_floor) | (voiced_conf < 0.45)] = 0.0

    log_mel_T_M = log_mel_M_T.T
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    mel_groups, band_ratios = _compute_common_subband_features(power_F_T.T, log_mel_T_M, freqs)

    features = np.column_stack([
        mfcc_C_T.T,
        delta1_C_T.T,
        delta2_C_T.T,
        rms,
        zcr,
        centroid,
        bandwidth,
        rolloff,
        flatness,
        f0_lib,
        voiced_conf,
        mel_groups,
        band_ratios,
    ]).astype(np.float32)

    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    log_mel_f32 = np.nan_to_num(log_mel_T_M, nan=-100.0, posinf=0.0, neginf=-100.0).astype(np.float32)

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    audio_dur_ms = max(prep.stats.duration_ms, 1e-3)
    timestamps_ms = (base_timestamp_ms + np.round(prep.frame_center_ms)).astype(np.int64)

    return FeatureExtractionResult(
        backend="librosa",
        features=features,
        log_mel=log_mel_f32,
        feature_names=build_feature_names(cfg.n_mfcc),
        frame_start_ms=prep.frame_start_ms.copy(),
        frame_center_ms=prep.frame_center_ms.copy(),
        timestamps_ms=timestamps_ms,
        vad_mask=prep.vad_mask.copy(),
        sample_rate=sr,
        frame_length_ms=cfg.frame_length_ms,
        hop_length_ms=cfg.hop_length_ms,
        runtime_ms=round(runtime_ms, 3),
        audio_duration_ms=prep.stats.duration_ms,
        rtf=round(runtime_ms / audio_dur_ms, 5),
    )


def extract_features(
    prep: PreprocessedAudio,
    backend: Literal["librosa", "edge"] = "librosa",
    base_timestamp_ms: int | None = None,
) -> FeatureExtractionResult:
    """运行指定后端提取 58 维融合特征矩阵与 64 维 Log-Mel 频谱。"""
    ts0 = int(base_timestamp_ms) if base_timestamp_ms is not None else int(time.time() * 1000)
    if backend == "librosa":
        return _extract_librosa_backend(prep, base_timestamp_ms=ts0)
    if backend == "edge":
        return _extract_edge_backend(prep, base_timestamp_ms=ts0)
    raise ValueError(f"Unsupported backend: {backend}")


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = a.reshape(-1).astype(np.float64)
    vb = b.reshape(-1).astype(np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def compare_backends(
    prep: PreprocessedAudio,
    base_timestamp_ms: int | None = None,
) -> dict[str, object]:
    """同时运行 librosa 与 edge 后端并量化数值一致性与端侧加速比。"""
    ts0 = int(base_timestamp_ms) if base_timestamp_ms is not None else int(time.time() * 1000)
    res_lib = extract_features(prep, backend="librosa", base_timestamp_ms=ts0)
    res_edge = extract_features(prep, backend="edge", base_timestamp_ms=ts0)

    n_mfcc = prep.config.n_mfcc
    mfcc_cos = _cosine_similarity(res_lib.features[:, :n_mfcc], res_edge.features[:, :n_mfcc])
    delta_cos = _cosine_similarity(
        res_lib.features[:, n_mfcc : 3 * n_mfcc], res_edge.features[:, n_mfcc : 3 * n_mfcc]
    )
    log_mel_cos = _cosine_similarity(res_lib.log_mel, res_edge.log_mel)
    rms_zcr_cos = _cosine_similarity(
        res_lib.features[:, 3 * n_mfcc : 3 * n_mfcc + 2],
        res_edge.features[:, 3 * n_mfcc : 3 * n_mfcc + 2],
    )
    spectral_cos = _cosine_similarity(
        res_lib.features[:, 3 * n_mfcc + 2 : 3 * n_mfcc + 6],
        res_edge.features[:, 3 * n_mfcc + 2 : 3 * n_mfcc + 6],
    )
    all_cos = _cosine_similarity(res_lib.features, res_edge.features)
    # 标准化 58 维一致性（按每维标准差归一化，避免大尺度频谱列掩盖小尺度特征差异）
    col_scale = np.maximum(np.std(res_lib.features.astype(np.float64), axis=0), 1e-6)
    std_cos = _cosine_similarity(
        res_lib.features.astype(np.float64) / col_scale,
        res_edge.features.astype(np.float64) / col_scale,
    )
    idx_f0 = res_lib.feature_names.index("f0_hz")
    f0_lib = res_lib.features[:, idx_f0].astype(np.float64)
    f0_edge = res_edge.features[:, idx_f0].astype(np.float64)
    both_voiced = (f0_lib > 0.0) & (f0_edge > 0.0)
    f0_mae_hz = float(np.mean(np.abs(f0_lib[both_voiced] - f0_edge[both_voiced]))) if np.any(both_voiced) else 0.0

    max_abs_log_mel_diff = float(np.max(np.abs(res_lib.log_mel - res_edge.log_mel)))
    speedup = round(res_lib.runtime_ms / max(res_edge.runtime_ms, 1e-4), 2)

    return {
        "librosa": res_lib,
        "edge": res_edge,
        "metrics": {
            "shape_match": res_lib.shape == res_edge.shape,
            "feature_shape": list(res_lib.shape),
            "log_mel_shape": list(res_lib.log_mel.shape),
            "mfcc_cosine_sim": round(mfcc_cos, 6),
            "delta_cosine_sim": round(delta_cos, 6),
            "log_mel_cosine_sim": round(log_mel_cos, 6),
            "rms_zcr_cosine_sim": round(rms_zcr_cos, 6),
            "spectral_shape_cosine_sim": round(spectral_cos, 6),
            "f0_mae_hz": round(f0_mae_hz, 3),
            "standardized_58d_cosine_sim": round(std_cos, 6),
            "overall_58d_cosine_sim": round(all_cos, 6),
            "max_abs_log_mel_diff_db": round(max_abs_log_mel_diff, 5),
            "librosa_runtime_ms": res_lib.runtime_ms,
            "edge_runtime_ms": res_edge.runtime_ms,
            "librosa_rtf": res_lib.rtf,
            "edge_rtf": res_edge.rtf,
            "edge_speedup_x": speedup,
        },
    }
