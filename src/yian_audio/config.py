"""音频预处理与特征提取配置模型。"""

from __future__ import annotations

import math
from typing import Literal
from pydantic import BaseModel, Field, computed_field, model_validator


class AudioPipelineConfig(BaseModel):
    """“颐安智守”音频组标准流水线参数配置。

    默认基准配置：
    - 采样率: 16000 Hz
    - 帧长: 25.0 ms (400 samples)
    - 帧移: 10.0 ms (160 samples)
    - FFT 点数: 512 (自动向上取 2 的幂次)
    - 窗函数: hann
    - 特征维度: 58 维融合特征 + 64 维 Log-Mel
    - 隐私模式: retain_raw_audio=False（端侧脱敏，默认不落盘敏感原声）
    """

    sample_rate: int = Field(default=16000, ge=4000, le=96000, description="目标统一采样率 (Hz)")
    frame_length_ms: float = Field(default=25.0, ge=5.0, le=100.0, description="帧长 (ms)")
    hop_length_ms: float = Field(default=10.0, ge=2.0, le=50.0, description="帧移 (ms)")
    window_type: Literal["hann", "hamming"] = Field(default="hann", description="分帧窗函数类型")

    # 预处理开关与超参
    remove_dc: bool = Field(default=True, description="是否去除直流偏移")
    normalize_mode: Literal["peak", "rms", "none"] = Field(default="peak", description="幅值归一化方式")
    target_peak: float = Field(default=0.95, gt=0.0, le=1.0, description="峰值归一化目标幅值")
    target_rms: float = Field(default=0.1, gt=0.0, le=0.5, description="RMS 归一化目标均方根")
    enable_preemphasis: bool = Field(default=True, description="是否启用一阶预加重")
    preemphasis_coef: float = Field(default=0.97, ge=0.0, lt=1.0, description="预加重系数 alpha")
    enable_highpass: bool = Field(default=True, description="是否启用高通滤波抑制极低频嗡嗡声")
    highpass_cutoff_hz: float = Field(default=80.0, ge=20.0, le=300.0, description="高通截止频率 (Hz)")
    enable_denoise: bool = Field(default=True, description="是否启用自适应谱减降噪")
    denoise_over_subtraction: float = Field(default=1.4, ge=0.5, le=4.0, description="谱减过减因子")
    denoise_spectral_floor: float = Field(default=0.08, ge=0.01, le=0.5, description="谱减最小谱底限")

    # VAD 参数
    vad_rms_floor: float = Field(default=0.008, ge=0.0, le=0.5, description="VAD 绝对最小能量底限")
    vad_energy_multiplier: float = Field(default=2.2, ge=1.0, le=10.0, description="相对噪声底的自适应能量门限倍数")
    vad_flatness_max: float = Field(default=0.65, gt=0.0, le=1.0, description="非白噪语音/有效声学事件谱平坦度参考上限")
    vad_min_active_frames: int = Field(default=3, ge=1, le=50, description="去毛刺最小连续有效帧数")
    vad_hangover_frames: int = Field(default=5, ge=0, le=50, description="VAD 尾音保持帧数")

    # 特征提取参数
    n_mels: int = Field(default=64, ge=16, le=128, description="Mel 滤波器组数量")
    n_mfcc: int = Field(default=13, ge=8, le=40, description="基础 MFCC 维数（含 Δ 与 ΔΔ 共 3*n_mfcc 维）")
    fmin_mel: float = Field(default=50.0, ge=0.0, description="Mel 滤波器最低频率 (Hz)")
    fmax_mel: float | None = Field(default=None, description="Mel 滤波器最高频率 (Hz)，默认 sr/2")
    pitch_fmin_hz: float = Field(default=65.0, ge=40.0, le=150.0, description="基频检测下限 (Hz)")
    pitch_fmax_hz: float = Field(default=500.0, ge=250.0, le=1000.0, description="基频检测上限 (Hz)")

    # 端侧隐私与跨组元数据
    device_id: str = Field(default="yian-robot-edge-01", description="机器人端采集节点 ID")
    retain_raw_audio: bool = Field(default=False, description="端侧隐私约束：是否允许输出包含原始波形")

    @model_validator(mode="after")
    def _validate_relations(self) -> "AudioPipelineConfig":
        if self.hop_length_ms > self.frame_length_ms:
            raise ValueError("hop_length_ms must be <= frame_length_ms")
        if self.highpass_cutoff_hz >= self.sample_rate / 2.0:
            raise ValueError("highpass_cutoff_hz must be strictly less than Nyquist frequency")
        if self.fmax_mel is not None and self.fmax_mel > self.sample_rate / 2.0:
            raise ValueError("fmax_mel cannot exceed Nyquist frequency (sample_rate / 2)")
        eff_fmax = float(self.fmax_mel) if self.fmax_mel is not None else float(self.sample_rate / 2.0)
        if self.fmin_mel >= eff_fmax:
            raise ValueError("fmin_mel must be strictly less than effective fmax_mel")
        return self

    @computed_field
    @property
    def frame_length_samples(self) -> int:
        return max(16, int(round(self.sample_rate * self.frame_length_ms / 1000.0)))

    @computed_field
    @property
    def hop_length_samples(self) -> int:
        return max(8, int(round(self.sample_rate * self.hop_length_ms / 1000.0)))

    @computed_field
    @property
    def n_fft(self) -> int:
        return 1 << math.ceil(math.log2(self.frame_length_samples))

    @computed_field
    @property
    def overlap_ratio(self) -> float:
        return round(1.0 - self.hop_length_samples / self.frame_length_samples, 4)

    @computed_field
    @property
    def frames_per_second(self) -> float:
        return round(self.sample_rate / self.hop_length_samples, 2)

    @computed_field
    @property
    def effective_fmax_mel(self) -> float:
        return float(self.fmax_mel) if self.fmax_mel is not None else float(self.sample_rate / 2.0)
