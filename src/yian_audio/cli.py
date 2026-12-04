"""“颐安智守”音频组命令行入口（支持一键对任意真实 WAV/MP3/M4A 音频运行完整流水线）。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import numpy as np

from .acoustic_verifier import analyze_acoustic_segment
from .config import AudioPipelineConfig
from .contracts import (
    align_audio_to_visual_window,
    build_sliding_window_packets,
    export_features_csv,
    export_window_jsonl,
)
from .features import compare_backends, extract_features
from .io_utils import load_audio
from .preprocess import AudioPreprocessor


def cmd_extract(args: argparse.Namespace) -> int:
    cfg = AudioPipelineConfig(
        sample_rate=args.sr,
        frame_length_ms=args.frame_ms,
        hop_length_ms=args.hop_ms,
        window_type=args.window,
        enable_denoise=not args.no_denoise,
        enable_highpass=not args.no_highpass,
        enable_preemphasis=not args.no_preemphasis,
        device_id=args.device_id,
    )

    clip = load_audio(args.input, target_sr=None)
    prep = AudioPreprocessor(cfg).process_clip(clip)
    ts0 = int(args.base_ts_ms) if args.base_ts_ms is not None else int(time.time() * 1000)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input).stem

    comparison_metrics = None
    if args.backend == "both":
        cmp_res = compare_backends(prep, base_timestamp_ms=ts0)
        res_primary = cmp_res["librosa"]
        res_edge = cmp_res["edge"]
        comparison_metrics = cmp_res["metrics"]
        np.savez_compressed(
            out_dir / f"{stem}_features_edge.npz",
            features=res_edge.features,
            log_mel=res_edge.log_mel,
            timestamps_ms=res_edge.timestamps_ms,
            vad_mask=res_edge.vad_mask,
        )
    else:
        res_primary = extract_features(prep, backend=args.backend, base_timestamp_ms=ts0)

    evidence = analyze_acoustic_segment(res_primary)
    packets = build_sliding_window_packets(
        res_primary,
        session_id=f"session-{stem}",
        device_id=cfg.device_id,
        retain_raw_audio=cfg.retain_raw_audio,
    )
    align_stats = align_audio_to_visual_window(res_primary, visual_fps=30.0, window_ms=1000.0)

    csv_path = export_features_csv(res_primary, out_dir / f"{stem}_features.csv")
    jsonl_path = export_window_jsonl(packets, out_dir / f"{stem}_windows.jsonl")
    npz_path = out_dir / f"{stem}_features.npz"
    np.savez_compressed(
        npz_path,
        features=res_primary.features,
        log_mel=res_primary.log_mel,
        timestamps_ms=res_primary.timestamps_ms,
        vad_mask=res_primary.vad_mask,
        feature_names=np.array(res_primary.feature_names),
    )

    summary = {
        "input_file": str(Path(args.input).resolve()),
        "decoder": clip.decoder,
        "parameters": {
            "sample_rate_hz": cfg.sample_rate,
            "frame_length_ms": cfg.frame_length_ms,
            "frame_length_samples": cfg.frame_length_samples,
            "hop_length_ms": cfg.hop_length_ms,
            "hop_length_samples": cfg.hop_length_samples,
            "overlap_ratio": cfg.overlap_ratio,
            "n_fft": cfg.n_fft,
            "window_type": cfg.window_type,
            "feature_dim": res_primary.shape[1],
            "feature_tensor_shape": list(res_primary.shape),
            "log_mel_tensor_shape": list(res_primary.log_mel.shape),
        },
        "preprocess_stats": prep.stats.__dict__,
        "extraction": {
            "primary_backend": res_primary.backend,
            "runtime_ms": res_primary.runtime_ms,
            "rtf": res_primary.rtf,
        },
        "backend_comparison": comparison_metrics,
        "acoustic_evidence": evidence.model_dump(),
        "visual_audio_alignment_30fps": align_stats,
        "artifacts": {
            "csv": str(csv_path),
            "jsonl": str(jsonl_path),
            "npz": str(npz_path),
        },
    }
    summary_path = out_dir / f"{stem}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yian-audio",
        description="“颐安智守”大创项目音频组：音频预处理与多维特征提取 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="对单个音频文件执行预处理、特征提取与跨组契约导出")
    p_ext.add_argument("--input", "-i", required=True, help="输入音频文件路径（WAV/MP3/M4A/FLAC/OGG）")
    p_ext.add_argument("--out", "-o", default="outputs/cli_run", help="输出目录")
    p_ext.add_argument("--backend", choices=["librosa", "edge", "both"], default="both", help="特征提取后端")
    p_ext.add_argument("--sr", type=int, default=16000, help="目标采样率 (Hz)")
    p_ext.add_argument("--frame-ms", type=float, default=25.0, help="帧长 (ms)")
    p_ext.add_argument("--hop-ms", type=float, default=10.0, help="帧移 (ms)")
    p_ext.add_argument("--window", choices=["hann", "hamming"], default="hann", help="窗函数")
    p_ext.add_argument("--no-denoise", action="store_true", help="关闭谱减降噪")
    p_ext.add_argument("--no-highpass", action="store_true", help="关闭 80 Hz 高通滤波")
    p_ext.add_argument("--no-preemphasis", action="store_true", help="关闭预加重")
    p_ext.add_argument("--device-id", default="yian-robot-edge-01", help="采集设备 ID")
    p_ext.add_argument("--base-ts-ms", type=int, default=None, help="基准 UTC 毫秒时间戳（可选）")
    p_ext.set_defaults(func=cmd_extract)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
