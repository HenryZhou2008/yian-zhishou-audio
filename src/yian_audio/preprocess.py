"""“颐安智守” 7 步可配置音频预处理流水线。

流程链路：
Stage 1: 格式解码与单声道化（由 io_utils 完成）
Stage 2: 统一重采样（默认 16000 Hz）
Stage 3: 去直流偏移（DC Removal）与带噪声门限保护的幅值归一化（Peak / RMS）
Stage 4: 高通滤波（80 Hz Butterworth）+ 自适应最小统计谱减降噪（Spectral Subtraction）
Stage 5: 一阶预加重滤波（Pre-emphasis, alpha=0.97，仅作用于 Log-Mel/MFCC 分支，物理频谱保留降噪非预加重分支）
Stage 6: 因果分帧加窗（默认 25 ms / 10 ms, Hann 窗）并绑定帧级毫秒偏移
Stage 7: 自适应双门限 VAD（短时能量 RMS + 物理谱平坦度，含去毛刺与尾音保持）
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
import numpy as np
from scipy.signal import butter, sosfiltfilt, get_window, stft, istft

from .config import AudioPipelineConfig
from .io_utils import AudioClip, resample_audio


@dataclass
class PreprocessStats:
    """预处理全流程统计指标与耗时记录。"""

    original_sample_rate: int
    target_sample_rate: int
    original_channels: int
    duration_ms: float
    num_samples: int
    num_frames: int
    frame_length_ms: float
    frame_length_samples: int
    hop_length_ms: float
    hop_length_samples: int
    n_fft: int
    dc_offset_removed: float
    peak_before_norm: float
    rms_before_denoise: float
    rms_after_denoise: float
    estimated_snr_before_db: float
    estimated_snr_after_db: float
    estimated_snr_gain_db: float
    active_frame_count: int
    active_frame_ratio: float
    silence_skip_ratio: float
    active_segments_ms: list[tuple[float, float]] = field(default_factory=list)
    runtime_ms: float = 0.0


@dataclass
class PreprocessedAudio:
    """预处理输出结果对象。"""

    config: AudioPipelineConfig
    raw_waveform: np.ndarray        # 重采样后原始单声道波形
    normalized_waveform: np.ndarray # 去直流+归一化后波形
    denoised_waveform: np.ndarray   # 高通+降噪后波形（用于人耳回听与 F0/RMS 物理量）
    preemphasized_waveform: np.ndarray  # 降噪+预加重后波形（用于 STFT/Mel/MFCC）
    frames_raw: np.ndarray          # 未加窗分帧（denoised），shape: (T, frame_length_samples)
    frames_denoised_windowed: np.ndarray  # 加窗分帧（denoised，未预加重，用于物理频谱形态与子带功率比）
    frames_windowed: np.ndarray     # 加窗分帧（preemphasized，用于 Log-Mel 与 MFCC）
    frame_start_ms: np.ndarray      # 每帧起始相对毫秒偏移，shape: (T,)
    frame_center_ms: np.ndarray     # 每帧中心相对毫秒偏移，shape: (T,)
    vad_mask: np.ndarray            # 每帧活动检测布尔掩码，shape: (T,)
    stats: PreprocessStats


def estimate_blind_snr_db(signal: np.ndarray, frame_len: int, hop_len: int) -> float:
    """基于分帧能量分位数盲估计信噪比（第 90 分位信号能 / 第 15 分位底噪能）。"""
    if len(signal) == 0:
        return 0.0
    frames = frame_signal(signal, frame_len, hop_len)
    energies = np.mean(frames.astype(np.float64) ** 2, axis=1)
    if len(energies) == 0 or float(np.max(energies)) <= 1e-12:
        return 0.0
    noise_power = float(np.percentile(energies, 15))
    signal_power = float(np.percentile(energies, 90))
    noise_power = max(noise_power, 1e-12)
    signal_power = max(signal_power, noise_power)
    return float(10.0 * np.log10(signal_power / noise_power))


def frame_signal(signal: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    """因果无中心填充切帧，不足一帧时右侧补零，确保至少输出 1 帧。"""
    sig = np.asarray(signal, dtype=np.float32)
    n = len(sig)
    if n < frame_length:
        padded = np.pad(sig, (0, frame_length - n), mode="constant")
        return padded[np.newaxis, :]

    num_frames = 1 + (n - frame_length) // hop_length
    # 若尾部剩余超过半帧，补零保留最后一帧避免末尾信息截断
    covered = (num_frames - 1) * hop_length + frame_length
    if n - covered >= hop_length // 2:
        pad_needed = hop_length - (n - covered)
        sig = np.pad(sig, (0, pad_needed), mode="constant")
        num_frames += 1

    idx = (
        np.arange(frame_length)[None, :]
        + np.arange(num_frames)[:, None] * hop_length
    )
    return sig[idx].astype(np.float32, copy=True)


def spectral_subtraction_denoise(
    signal: np.ndarray,
    sr: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    over_subtraction: float = 1.4,
    spectral_floor: float = 0.08,
) -> np.ndarray:
    """自适应最小统计噪声估计 + 过减谱减降噪（带平滑增益防止音乐噪声）。"""
    if len(signal) < win_length or float(np.max(np.abs(signal))) < 1e-8:
        return signal.astype(np.float32, copy=True)

    noverlap = max(0, win_length - hop_length)
    _, _, Zxx = stft(
        signal.astype(np.float64),
        fs=sr,
        window="hann",
        nperseg=win_length,
        noverlap=noverlap,
        nfft=n_fft,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)
    power = mag ** 2

    # 选取能量最低的 20% 帧作为平稳背景底噪谱估计（兼顾全程噪声与起止静音）
    frame_energy = np.mean(power, axis=0)
    k = max(1, int(np.ceil(len(frame_energy) * 0.20)))
    quiet_idx = np.argsort(frame_energy)[:k]
    noise_power = np.median(power[:, quiet_idx], axis=1, keepdims=True)

    # 仅在确实存在非零动态范围时执行温和谱减，避免把纯静音误伤
    snr_post = power / np.maximum(noise_power, 1e-12)
    clean_power = np.maximum(
        power - over_subtraction * noise_power,
        spectral_floor * power,
    )
    gain = np.sqrt(clean_power / np.maximum(power, 1e-12))

    # 对增益沿时间轴做 3 帧平滑，显著降低“音乐噪声”伪影
    if gain.shape[1] >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        gain = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, gain)

    # 防止在纯平稳底噪段增益震荡
    if float(np.percentile(snr_post, 95)) < 1.35:
        gain = np.minimum(gain, 0.35)

    Zxx_clean = (mag * gain) * np.exp(1j * phase)
    _, reconstructed = istft(
        Zxx_clean,
        fs=sr,
        window="hann",
        nperseg=win_length,
        noverlap=noverlap,
        nfft=n_fft,
        boundary=True,
    )
    reconstructed = reconstructed[: len(signal)]
    if len(reconstructed) < len(signal):
        reconstructed = np.pad(reconstructed, (0, len(signal) - len(reconstructed)))
    return np.nan_to_num(reconstructed, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def compute_vad_mask(
    frames_raw: np.ndarray,
    frames_phys_windowed: np.ndarray,
    n_fft: int,
    config: AudioPipelineConfig,
    duration_ms: float,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """自适应双门限 VAD：结合短时能量 RMS 与物理谱平坦度（非预加重谱），并合并重叠区间。"""
    num_frames = frames_raw.shape[0]
    if num_frames == 0:
        return np.zeros(0, dtype=bool), []

    rms = np.sqrt(np.mean(frames_raw.astype(np.float64) ** 2, axis=1) + 1e-12)
    spec = np.abs(np.fft.rfft(frames_phys_windowed.astype(np.float64), n=n_fft, axis=1)) ** 2
    geom_mean = np.exp(np.mean(np.log(spec + 1e-12), axis=1))
    arith_mean = np.mean(spec, axis=1) + 1e-12
    flatness = geom_mean / arith_mean

    noise_rms = float(np.percentile(rms, 20))
    adaptive_thresh = max(config.vad_rms_floor, noise_rms * config.vad_energy_multiplier)
    high_energy_thresh = max(config.vad_rms_floor * 2.5, adaptive_thresh * 1.45)

    # 满足：(能量高于自适应门限且非极高平坦度平稳白噪) 或 (能量显著突发，保留撞击声)
    raw_active = ((rms >= adaptive_thresh) & (flatness <= config.vad_flatness_max)) | (
        rms >= high_energy_thresh
    )

    # 形态学平滑：去除孤立毛刺（高能量突发脉冲保留）
    mask = raw_active.copy()
    min_run = config.vad_min_active_frames
    i = 0
    while i < num_frames:
        if mask[i]:
            j = i
            while j < num_frames and mask[j]:
                j += 1
            if (j - i) < min_run and float(np.max(rms[i:j])) < high_energy_thresh:
                mask[i:j] = False
            i = j
        else:
            i += 1

    # 尾音 hangover 延展，防止词尾辅音或撞击余波被截断
    if config.vad_hangover_frames > 0 and np.any(mask):
        extended = mask.copy()
        hang = 0
        for idx in range(num_frames):
            if mask[idx]:
                hang = config.vad_hangover_frames
            elif hang > 0:
                extended[idx] = True
                hang -= 1
        mask = extended

    # 提取连续活跃时间区间 (ms)，按真实采样点步长换算并合并重叠区间、钳位至总时长
    actual_hop_ms = config.hop_length_samples / float(config.sample_rate) * 1000.0
    actual_frame_ms = config.frame_length_samples / float(config.sample_rate) * 1000.0
    segments: list[tuple[float, float]] = []
    i = 0
    while i < num_frames:
        if mask[i]:
            j = i
            while j < num_frames and mask[j]:
                j += 1
            start_ms = round(i * actual_hop_ms, 2)
            end_ms = round(min(duration_ms, (j - 1) * actual_hop_ms + actual_frame_ms), 2)
            if segments and start_ms <= segments[-1][1]:
                segments[-1] = (segments[-1][0], max(segments[-1][1], end_ms))
            else:
                segments.append((start_ms, end_ms))
            i = j
        else:
            i += 1

    return mask, segments


class AudioPreprocessor:
    """可配置音频预处理执行器。"""

    def __init__(self, config: AudioPipelineConfig | None = None) -> None:
        self.config = config or AudioPipelineConfig()

    def process_waveform(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        original_channels: int = 1,
        recorded_original_sr: int | None = None,
    ) -> PreprocessedAudio:
        t0 = time.perf_counter()
        cfg = self.config

        sig = np.nan_to_num(np.asarray(waveform, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if sig.ndim == 2:
            # 兼容 (N, C) 与 (C, N) 两种多声道排列
            ch_axis = 0 if sig.shape[0] <= sig.shape[1] else 1
            sig = np.mean(sig, axis=ch_axis, dtype=np.float32)
        elif sig.ndim > 2:
            sig = sig.reshape(-1)

        orig_sr = int(sample_rate)
        reported_orig_sr = int(recorded_original_sr) if recorded_original_sr is not None else orig_sr
        if orig_sr != cfg.sample_rate:
            sig = resample_audio(sig, orig_sr, cfg.sample_rate)
        raw_waveform = sig.copy()

        # Stage 3: 去直流偏移 + 幅值归一化
        dc_offset = float(np.mean(sig)) if len(sig) > 0 else 0.0
        if cfg.remove_dc and len(sig) > 0:
            sig = sig - np.float32(dc_offset)

        peak_before = float(np.max(np.abs(sig))) if len(sig) > 0 else 0.0
        # 自动增益门限保护（AGC Noise-Floor Clamp）：极低幅值纯静音不进行百倍放大
        if cfg.normalize_mode == "peak" and peak_before > 0.02:
            sig = sig * np.float32(cfg.target_peak / peak_before)
        elif cfg.normalize_mode == "rms" and len(sig) > 0:
            cur_rms = float(np.sqrt(np.mean(sig.astype(np.float64) ** 2)))
            if cur_rms > 0.005:
                sig = np.clip(sig * np.float32(cfg.target_rms / cur_rms), -1.0, 1.0)
        normalized_waveform = sig.astype(np.float32, copy=True)

        rms_before = float(np.sqrt(np.mean(normalized_waveform.astype(np.float64) ** 2))) if len(normalized_waveform) > 0 else 0.0
        snr_before = estimate_blind_snr_db(
            normalized_waveform, cfg.frame_length_samples, cfg.hop_length_samples
        )

        # Stage 5a: 高通滤波（去除极低频电源/空调振动嗡嗡声）
        denoised = normalized_waveform.copy()
        if cfg.enable_highpass and len(denoised) >= 32:
            sos = butter(
                N=4,
                Wn=cfg.highpass_cutoff_hz,
                btype="highpass",
                fs=cfg.sample_rate,
                output="sos",
            )
            denoised = sosfiltfilt(sos, denoised.astype(np.float64)).astype(np.float32)

        # Stage 5b: 自适应谱减降噪
        if cfg.enable_denoise and len(denoised) >= cfg.frame_length_samples:
            denoised = spectral_subtraction_denoise(
                denoised,
                sr=cfg.sample_rate,
                n_fft=cfg.n_fft,
                hop_length=cfg.hop_length_samples,
                win_length=cfg.frame_length_samples,
                over_subtraction=cfg.denoise_over_subtraction,
                spectral_floor=cfg.denoise_spectral_floor,
            )

        rms_after = float(np.sqrt(np.mean(denoised.astype(np.float64) ** 2))) if len(denoised) > 0 else 0.0
        snr_after = estimate_blind_snr_db(
            denoised, cfg.frame_length_samples, cfg.hop_length_samples
        )

        # Stage 4: 预加重（放在降噪之后，防止把未降噪的高频底噪过度放大）
        if cfg.enable_preemphasis and len(denoised) > 1:
            preemph = np.empty_like(denoised)
            preemph[0] = denoised[0]
            preemph[1:] = denoised[1:] - np.float32(cfg.preemphasis_coef) * denoised[:-1]
        else:
            preemph = denoised.copy()

        # Stage 6: 分帧加窗
        frames_raw = frame_signal(denoised, cfg.frame_length_samples, cfg.hop_length_samples)
        frames_pre = frame_signal(preemph, cfg.frame_length_samples, cfg.hop_length_samples)
        win = get_window(cfg.window_type, cfg.frame_length_samples, fftbins=True).astype(np.float32)
        frames_denoised_windowed = frames_raw * win[None, :]
        frames_windowed = frames_pre * win[None, :]

        num_frames = frames_raw.shape[0]
        actual_hop_ms = cfg.hop_length_samples / float(cfg.sample_rate) * 1000.0
        actual_frame_ms = cfg.frame_length_samples / float(cfg.sample_rate) * 1000.0
        duration_ms = round(len(raw_waveform) / cfg.sample_rate * 1000.0, 2)
        frame_start_ms = np.arange(num_frames, dtype=np.float64) * actual_hop_ms
        frame_center_ms = frame_start_ms + actual_frame_ms / 2.0

        # Stage 7: 自适应双门限 VAD（基于物理降噪频谱，避免预加重改变谱平坦度）
        vad_mask, segments_ms = compute_vad_mask(
            frames_raw, frames_denoised_windowed, cfg.n_fft, cfg, duration_ms=duration_ms
        )
        active_count = int(np.sum(vad_mask))
        active_ratio = float(active_count / num_frames) if num_frames > 0 else 0.0

        runtime_ms = (time.perf_counter() - t0) * 1000.0
        stats = PreprocessStats(
            original_sample_rate=reported_orig_sr,
            target_sample_rate=cfg.sample_rate,
            original_channels=original_channels,
            duration_ms=duration_ms,
            num_samples=int(len(raw_waveform)),
            num_frames=int(num_frames),
            frame_length_ms=cfg.frame_length_ms,
            frame_length_samples=cfg.frame_length_samples,
            hop_length_ms=cfg.hop_length_ms,
            hop_length_samples=cfg.hop_length_samples,
            n_fft=cfg.n_fft,
            dc_offset_removed=round(dc_offset, 6),
            peak_before_norm=round(peak_before, 6),
            rms_before_denoise=round(rms_before, 6),
            rms_after_denoise=round(rms_after, 6),
            estimated_snr_before_db=round(snr_before, 2),
            estimated_snr_after_db=round(snr_after, 2),
            estimated_snr_gain_db=round(snr_after - snr_before, 2),
            active_frame_count=active_count,
            active_frame_ratio=round(active_ratio, 4),
            silence_skip_ratio=round(1.0 - active_ratio, 4),
            active_segments_ms=segments_ms,
            runtime_ms=round(runtime_ms, 3),
        )

        return PreprocessedAudio(
            config=cfg,
            raw_waveform=raw_waveform,
            normalized_waveform=normalized_waveform,
            denoised_waveform=denoised,
            preemphasized_waveform=preemph,
            frames_raw=frames_raw,
            frames_denoised_windowed=frames_denoised_windowed,
            frames_windowed=frames_windowed,
            frame_start_ms=frame_start_ms,
            frame_center_ms=frame_center_ms,
            vad_mask=vad_mask,
            stats=stats,
        )

    def process_clip(self, clip: AudioClip) -> PreprocessedAudio:
        return self.process_waveform(
            clip.samples,
            sample_rate=clip.sample_rate,
            original_channels=clip.original_channels,
            recorded_original_sr=clip.original_sample_rate,
        )
