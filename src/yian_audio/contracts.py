"""跨组数据契约与导出模块（对接视觉组 33 点骨骼 CSV 与通信组毫秒时间戳协议）。"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal
import numpy as np
from pydantic import BaseModel

from .acoustic_verifier import (
    AcousticEvidence,
    MultimodalVerificationResult,
    analyze_acoustic_segment,
)
from .features import FeatureExtractionResult


class AudioWindowPacket(BaseModel):
    """面向通信组（HTTP/WebSocket/WebRTC）与看板层的标准音频窗口脱敏消息包。"""

    schema_version: str = "1.0.0"
    modality: Literal["audio"] = "audio"
    device_id: str = "yian-robot-edge-01"
    session_id: str
    backend: str
    privacy_mode: Literal["edge_features_only", "raw_retained_debug"] = "edge_features_only"
    raw_audio_retained: bool = False

    # 核心工程参数（与组长记录口径一致）
    sample_rate: int
    frame_length_ms: float
    hop_length_ms: float
    feature_dim: int
    log_mel_dim: int

    # 毫秒级统一时间戳（UTC epoch ms）
    window_start_timestamp_ms: int
    window_end_timestamp_ms: int
    window_duration_ms: float
    frame_count: int
    active_frame_count: int
    active_frame_ratio: float

    # 窗口聚合脱敏特征向量（58 维均值与标准差，便于轻量传输）
    feature_names: list[str]
    feature_mean: list[float]
    feature_std: list[float]

    # 声学事件分析与可选声动联合核验结论
    acoustic_evidence: AcousticEvidence
    multimodal_verification: MultimodalVerificationResult | None = None


def export_features_csv(
    result: FeatureExtractionResult,
    out_path: str | Path,
) -> Path:
    """导出帧级特征 CSV（字段风格与视觉组 33 点骨骼 CSV 对齐，可直接按 timestamp_ms 做时间窗关联）。"""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "frame_index",
        "timestamp_ms",
        "offset_start_ms",
        "offset_center_ms",
        "vad_active",
        *result.feature_names,
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(result.features.shape[0]):
            row = [
                i,
                int(result.timestamps_ms[i]),
                round(float(result.frame_start_ms[i]), 3),
                round(float(result.frame_center_ms[i]), 3),
                int(bool(result.vad_mask[i])),
                *[round(float(v), 6) for v in result.features[i]],
            ]
            writer.writerow(row)
    return path


def build_sliding_window_packets(
    result: FeatureExtractionResult,
    session_id: str,
    device_id: str = "yian-robot-edge-01",
    window_ms: float = 1000.0,
    stride_ms: float = 500.0,
    retain_raw_audio: bool = False,
) -> list[AudioWindowPacket]:
    """按时序滑动窗口将帧级特征聚合成可经网络传输的脱敏 JSON 消息包序列。"""
    t_len = result.features.shape[0]
    if t_len == 0:
        return []

    win_frames = max(1, int(round(window_ms / max(result.hop_length_ms, 1.0))))
    stride_frames = max(1, int(round(stride_ms / max(result.hop_length_ms, 1.0))))
    packets: list[AudioWindowPacket] = []

    starts = list(range(0, max(1, t_len - win_frames + 1), stride_frames))
    if not starts:
        starts = [0]
    elif starts[-1] + win_frames < t_len:
        starts.append(max(0, t_len - win_frames))

    for st in starts:
        ed = min(t_len, st + win_frames)
        idx = np.arange(st, ed, dtype=np.int64)
        sub_feats = result.features[idx]
        sub_vad = result.vad_mask[idx]
        ev = analyze_acoustic_segment(result, frame_indices=idx)

        pkt = AudioWindowPacket(
            device_id=device_id,
            session_id=session_id,
            backend=result.backend,
            privacy_mode="raw_retained_debug" if retain_raw_audio else "edge_features_only",
            raw_audio_retained=retain_raw_audio,
            sample_rate=result.sample_rate,
            frame_length_ms=result.frame_length_ms,
            hop_length_ms=result.hop_length_ms,
            feature_dim=int(result.features.shape[1]),
            log_mel_dim=int(result.log_mel.shape[1]),
            window_start_timestamp_ms=int(result.timestamps_ms[st]),
            window_end_timestamp_ms=int(result.timestamps_ms[ed - 1]),
            window_duration_ms=round(float(result.frame_center_ms[ed - 1] - result.frame_center_ms[st] + result.frame_length_ms), 2),
            frame_count=int(len(idx)),
            active_frame_count=int(np.sum(sub_vad)),
            active_frame_ratio=round(float(np.mean(sub_vad)), 4),
            feature_names=list(result.feature_names),
            feature_mean=[round(float(x), 6) for x in np.mean(sub_feats, axis=0)],
            feature_std=[round(float(x), 6) for x in np.std(sub_feats, axis=0)],
            acoustic_evidence=ev,
        )
        packets.append(pkt)
    return packets


def export_window_jsonl(packets: list[AudioWindowPacket], out_path: str | Path) -> Path:
    """将脱敏音频窗口消息导出为 JSONL（每行一条标准 JSON 消息）。"""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for pkt in packets:
            f.write(pkt.model_dump_json() + "\n")
    return path


def align_audio_to_visual_window(
    audio_result: FeatureExtractionResult,
    visual_fps: float = 30.0,
    window_ms: float = 1000.0,
) -> dict[str, object]:
    """模拟并评估 30 FPS 视觉骨骼帧流与 100 FPS 音频特征帧流的毫秒级时间对齐精度。"""
    if len(audio_result.timestamps_ms) == 0:
        return {"visual_fps": visual_fps, "aligned_visual_frames": 0}

    t_start = int(audio_result.timestamps_ms[0])
    t_end = int(audio_result.timestamps_ms[-1])
    step_ms = 1000.0 / visual_fps
    n_vis = int(np.floor((t_end - t_start) / step_ms)) + 1
    vis_ts = t_start + np.arange(n_vis, dtype=np.float64) * step_ms

    # 对每个视觉帧寻找最近邻音频帧，并统计以视觉帧为中心的 window_ms 窗口内音频帧数量
    audio_ts = audio_result.timestamps_ms.astype(np.float64)
    nearest_errors: list[float] = []
    window_counts: list[int] = []
    half_win = window_ms / 2.0

    for vt in vis_ts:
        idx = int(np.searchsorted(audio_ts, vt))
        candidates = []
        if idx < len(audio_ts):
            candidates.append(abs(audio_ts[idx] - vt))
        if idx > 0:
            candidates.append(abs(audio_ts[idx - 1] - vt))
        nearest_errors.append(min(candidates) if candidates else 0.0)
        cnt = int(np.sum((audio_ts >= vt - half_win) & (audio_ts <= vt + half_win)))
        window_counts.append(cnt)

    return {
        "visual_fps": visual_fps,
        "audio_fps": round(1000.0 / audio_result.hop_length_ms, 2),
        "window_ms": window_ms,
        "simulated_visual_frames": int(len(vis_ts)),
        "audio_frames_total": int(len(audio_ts)),
        "mean_nearest_align_error_ms": round(float(np.mean(nearest_errors)), 3),
        "max_nearest_align_error_ms": round(float(np.max(nearest_errors)), 3),
        "theoretical_max_error_ms": round(audio_result.hop_length_ms / 2.0, 3),
        "mean_audio_frames_per_window": round(float(np.mean(window_counts)), 2),
    }
