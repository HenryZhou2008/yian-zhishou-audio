"""运行“颐安智守”音频组全量实验、三组参数消融、双后端对比、声动校验仿真与高清图表生成。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from yian_audio import (
    AudioPipelineConfig,
    AudioPreprocessor,
    MultimodalAudioVerifier,
    VisualEventCandidate,
    align_audio_to_visual_window,
    analyze_acoustic_segment,
    build_sliding_window_packets,
    compare_backends,
    export_features_csv,
    export_window_jsonl,
    extract_features,
    load_audio,
)

# 兼容 Windows / macOS / Linux 中文字体，避免中文方块乱码
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "PingFang SC",
    "Hiragino Sans GB",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "SimHei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def _resolve_sample_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (ROOT / p)


def _median_runtime(fn, repeats: int = 3):
    """预热 1 次后取多次运行中位耗时，消除 JIT 冷启动与系统瞬时抖动。"""
    res = fn()  # warmup
    times = []
    for _ in range(repeats):
        res = fn()
        times.append(res.runtime_ms if hasattr(res, "runtime_ms") else res.stats.runtime_ms)
    med = round(float(np.median(times)), 3)
    if hasattr(res, "runtime_ms"):
        res.runtime_ms = med
        res.rtf = round(med / max(res.audio_duration_ms, 1e-3), 5)
    else:
        res.stats.runtime_ms = med
    return res


def run_sample_rate_ablation(sample_path: Path) -> list[dict[str, object]]:
    """实验一：采样率对比（8000 / 16000 / 44100 Hz，预处理耗时完整计入重采样开销）。"""
    rows: list[dict[str, object]] = []
    raw_clip = load_audio(sample_path, target_sr=None)
    for sr in [8000, 16000, 44100]:
        cfg = AudioPipelineConfig(sample_rate=sr, frame_length_ms=25.0, hop_length_ms=10.0)
        prep = _median_runtime(lambda c=cfg: AudioPreprocessor(c).process_clip(raw_clip), repeats=3)
        res_lib = _median_runtime(lambda p=prep: extract_features(p, backend="librosa", base_timestamp_ms=1764813600000), repeats=3)
        res_edge = _median_runtime(lambda p=prep: extract_features(p, backend="edge", base_timestamp_ms=1764813600000), repeats=3)
        cmp_res = compare_backends(prep, base_timestamp_ms=1764813600000)
        m = cmp_res["metrics"]
        rows.append({
            "sample_rate_hz": sr,
            "nyquist_hz": sr // 2,
            "frame_length_samples": cfg.frame_length_samples,
            "hop_length_samples": cfg.hop_length_samples,
            "n_fft": cfg.n_fft,
            "num_frames": prep.stats.num_frames,
            "feature_shape": m["feature_shape"],
            "raw_pcm16_kb_per_min": round(sr * 2 * 60 / 1024.0, 1),
            "preprocess_ms": prep.stats.runtime_ms,
            "librosa_ms": res_lib.runtime_ms,
            "edge_ms": res_edge.runtime_ms,
            "edge_rtf": res_edge.rtf,
            "overall_cosine_sim": m["overall_58d_cosine_sim"],
            "standardized_cosine_sim": m["standardized_58d_cosine_sim"],
            "snr_gain_db": prep.stats.estimated_snr_gain_db,
        })
    return rows


def run_framing_ablation(sample_path: Path) -> list[dict[str, object]]:
    """实验二：帧长与帧移消融对比（20/10, 25/10, 32/16, 40/20 ms）。"""
    combos = [(20.0, 10.0), (25.0, 10.0), (32.0, 16.0), (40.0, 20.0)]
    rows: list[dict[str, object]] = []
    clip = load_audio(sample_path, target_sr=16000)
    for frame_ms, hop_ms in combos:
        cfg = AudioPipelineConfig(sample_rate=16000, frame_length_ms=frame_ms, hop_length_ms=hop_ms)
        prep = AudioPreprocessor(cfg).process_clip(clip)
        res_edge = _median_runtime(lambda p=prep: extract_features(p, backend="edge", base_timestamp_ms=1764813600000), repeats=3)
        res_lib = _median_runtime(lambda p=prep: extract_features(p, backend="librosa", base_timestamp_ms=1764813600000), repeats=3)
        align = align_audio_to_visual_window(res_edge, visual_fps=30.0, window_ms=1000.0)
        rows.append({
            "label": f"{int(frame_ms)}ms / {int(hop_ms)}ms",
            "frame_length_ms": frame_ms,
            "frame_length_samples": cfg.frame_length_samples,
            "hop_length_ms": hop_ms,
            "hop_length_samples": cfg.hop_length_samples,
            "overlap_ratio": cfg.overlap_ratio,
            "n_fft": cfg.n_fft,
            "freq_resolution_hz": round(16000.0 / cfg.n_fft, 2),
            "audio_fps": cfg.frames_per_second,
            "num_frames": res_edge.shape[0],
            "feature_shape": list(res_edge.shape),
            "edge_runtime_ms": res_edge.runtime_ms,
            "librosa_runtime_ms": res_lib.runtime_ms,
            "max_visual_align_error_ms": align["max_nearest_align_error_ms"],
            "mean_visual_align_error_ms": align["mean_nearest_align_error_ms"],
        })
    return rows


def run_multimodal_verification_suite(sample_results: dict[str, dict]) -> list[dict[str, object]]:
    """实验三：“视觉为主、音频为辅”防误报联合校验典型场景验证。"""
    verifier = MultimodalAudioVerifier(align_margin_ms=1500)
    scenarios = [
        (
            "场景A：视觉无异常 + 重物落地撞击声（验证零误报抑制）",
            "sim_heavy_object_drop",
            VisualEventCandidate(
                event_type="none",
                visual_confidence=0.05,
                start_timestamp_ms=1764813600000 + 1000,
                end_timestamp_ms=1764813600000 + 2000,
            ),
        ),
        (
            "场景B：视觉疑似跌倒(0.72) + 摔倒撞击伴随呼痛（验证正向置信度增强）",
            "sim_fall_impact_then_groan",
            VisualEventCandidate(
                event_type="fall",
                visual_confidence=0.72,
                start_timestamp_ms=1764813600000 + 900,
                end_timestamp_ms=1764813600000 + 2600,
            ),
        ),
        (
            "场景C：视觉高置信度软毯跌倒(0.88) + 环境静音（验证不因无声而漏报）",
            "sim_quiet_nap",
            VisualEventCandidate(
                event_type="fall",
                visual_confidence=0.88,
                start_timestamp_ms=1764813600000 + 500,
                end_timestamp_ms=1764813600000 + 2000,
            ),
        ),
        (
            "场景D：视觉临界跌倒(0.66) + 宠物/餐具高频干扰（验证降级为语音问询防误报）",
            "sim_pet_dishes_interference",
            VisualEventCandidate(
                event_type="fall",
                visual_confidence=0.66,
                start_timestamp_ms=1764813600000 + 400,
                end_timestamp_ms=1764813600000 + 2500,
            ),
        ),
        (
            "场景E：视觉长时间静止(0.75) + 静谧环境（验证优先双向语音问询区分午睡）",
            "sim_quiet_nap",
            VisualEventCandidate(
                event_type="prolonged_stillness",
                visual_confidence=0.75,
                start_timestamp_ms=1764813600000 + 500,
                end_timestamp_ms=1764813600000 + 2500,
            ),
        ),
        (
            "场景F：视觉长时间静止(0.75) + 老人持续人声呼救（验证紧急确认告警）",
            "sim_elderly_help_call",
            VisualEventCandidate(
                event_type="prolonged_stillness",
                visual_confidence=0.75,
                start_timestamp_ms=1764813600000 + 700,
                end_timestamp_ms=1764813600000 + 3200,
            ),
        ),
    ]
    out: list[dict[str, object]] = []
    for title, sample_id, cand in scenarios:
        if sample_id not in sample_results:
            continue
        res_obj = sample_results[sample_id]["edge_result"]
        ver = verifier.verify(cand, res_obj)
        out.append({
            "scenario": title,
            "sample_id": sample_id,
            **ver.model_dump(),
        })
    return out


def plot_figures(
    fig_dir: Path,
    primary_prep,
    primary_res,
    primary_title: str,
    sr_ablation: list[dict],
    frame_ablation: list[dict],
    per_sample_records: list[dict],
) -> list[str]:
    """生成 3 张高清学术风格实验图表。"""
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 图 1：核心样本预处理与特征全览（原始波形 vs 降噪波形 + VAD + Log-Mel + MFCC + F0）
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), dpi=180, sharex=False)
    sr = primary_prep.config.sample_rate
    t_wave = np.arange(len(primary_prep.normalized_waveform)) / sr
    t_frames = primary_res.frame_center_ms / 1000.0

    axes[0].plot(t_wave, primary_prep.normalized_waveform, color="#94a3b8", lw=0.7, alpha=0.85, label="归一化原始含噪波形")
    axes[0].plot(t_wave, primary_prep.denoised_waveform, color="#0f766e", lw=0.85, label="80Hz高通 + 谱减降噪后波形")
    for s_ms, e_ms in primary_prep.stats.active_segments_ms:
        axes[0].axvspan(s_ms / 1000.0, e_ms / 1000.0, color="#f59e0b", alpha=0.18)
    axes[0].set_title(
        f"图1  {primary_title} — 预处理波形对比与自适应 VAD 区间（SNR 提升 +{primary_prep.stats.estimated_snr_gain_db:.2f} dB）",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_ylabel("幅值")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(alpha=0.25)

    im1 = axes[1].imshow(
        primary_res.log_mel.T,
        aspect="auto",
        origin="lower",
        extent=[t_frames[0], t_frames[-1], 0, primary_res.log_mel.shape[1]],
        cmap="magma",
    )
    axes[1].set_title(f"64 维 Log-Mel 频谱图 — 输出张量形状 {list(primary_res.log_mel.shape)}", fontsize=10.5)
    axes[1].set_ylabel("Mel 频带")
    plt.colorbar(im1, ax=axes[1], pad=0.01, label="dB")

    mfcc_13 = primary_res.features[:, :13]
    im2 = axes[2].imshow(
        mfcc_13.T,
        aspect="auto",
        origin="lower",
        extent=[t_frames[0], t_frames[-1], 0, 13],
        cmap="coolwarm",
    )
    axes[2].set_title(f"前 13 维 MFCC 时序热力图（融合特征总形状 {list(primary_res.features.shape)}）", fontsize=10.5)
    axes[2].set_ylabel("MFCC 系数")
    plt.colorbar(im2, ax=axes[2], pad=0.01)

    idx_rms = primary_res.feature_names.index("rms")
    idx_f0 = primary_res.feature_names.index("f0_hz")
    ax3 = axes[3]
    ax3_r = ax3.twinx()
    ax3.plot(t_frames, primary_res.features[:, idx_rms], color="#1d4ed8", lw=1.3, label="短时能量 RMS")
    f0_vals = primary_res.features[:, idx_f0].copy()
    f0_vals[f0_vals <= 0] = np.nan
    ax3_r.plot(t_frames, f0_vals, color="#dc2626", lw=1.4, marker="o", markersize=2.0, label="人声基频 F0 (Hz)")
    ax3.set_title("短时能量 RMS 与人声基频 F0 轨迹（用于区分人声呼救与无基频机械噪声）", fontsize=10.5)
    ax3.set_xlabel("时间 (秒)")
    ax3.set_ylabel("RMS 能量", color="#1d4ed8")
    ax3_r.set_ylabel("F0 (Hz)", color="#dc2626")
    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.5, framealpha=0.92)
    ax3.grid(alpha=0.25)

    plt.tight_layout()
    f1 = fig_dir / "fig1_preprocessing_and_features.png"
    fig.savefig(f1, bbox_inches="tight")
    plt.close(fig)
    generated.append(str(f1))

    # 图 2：采样率与帧长/帧移消融实验对比
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    srs = [f"{r['sample_rate_hz']} Hz" for r in sr_ablation]
    x = np.arange(len(srs))
    w = 0.34
    ax_l.bar(x - w / 2, [r["librosa_ms"] for r in sr_ablation], width=w, color="#2563eb", label="librosa 后端耗时 (ms)")
    ax_l.bar(x + w / 2, [r["edge_ms"] for r in sr_ablation], width=w, color="#0d9488", label="NumPy+SciPy 端侧耗时 (ms)")
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(srs)
    ax_l.set_ylabel("单条音频特征提取耗时 (ms)")
    ax_l.set_title("图2a  不同采样率下双后端提取耗时对比", fontsize=11, fontweight="bold")
    ax_l.set_ylim(0, max(r["librosa_ms"] for r in sr_ablation) * 1.22)
    ax_l.legend(loc="upper left", fontsize=9, framealpha=0.92)
    ax_l.grid(axis="y", alpha=0.25)
    for i, r in enumerate(sr_ablation):
        ax_l.text(
            i + w / 2,
            r["edge_ms"] + max(r["librosa_ms"] for r in sr_ablation) * 0.025,
            f"RTF={r['edge_rtf']:.4f}",
            ha="center",
            fontsize=7.6,
            color="#0f766e",
            fontweight="bold",
        )

    flabels = [r["label"] for r in frame_ablation]
    x2 = np.arange(len(flabels))
    ax_r2 = ax_r.twinx()
    ax_r.bar(x2 - 0.18, [r["audio_fps"] for r in frame_ablation], width=0.35, color="#0284c7", label="音频输出帧率 (FPS)")
    ax_r2.plot(x2 + 0.18, [r["max_visual_align_error_ms"] for r in frame_ablation], color="#ea580c", marker="s", lw=2, label="30FPS 声画最大对齐误差 (ms)")
    ax_r.set_xticks(x2)
    ax_r.set_xticklabels(flabels)
    ax_r.set_ylim(0, 125)
    ax_r2.set_ylim(2.0, 9.8)
    ax_r.set_ylabel("音频特征帧率 (帧/秒)", color="#0284c7")
    ax_r2.set_ylabel("声画对齐最大误差 (ms)", color="#ea580c")
    ax_r.set_title("图2b  帧长/帧移消融：帧率 vs 30FPS 视觉对齐误差", fontsize=11, fontweight="bold")
    ax_r.grid(axis="y", alpha=0.25)
    lines1, labels1 = ax_r.get_legend_handles_labels()
    lines2, labels2 = ax_r2.get_legend_handles_labels()
    ax_r.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    f2 = fig_dir / "fig2_ablation_sr_and_framing.png"
    fig.savefig(f2, bbox_inches="tight")
    plt.close(fig)
    generated.append(str(f2))

    # 图 3：全样本集双后端一致性与声学类别物理特征雷达/对比图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=180)
    ids = [r["id"].replace("sim_", "").replace("open_real_", "real_") for r in per_sample_records]
    y_pos = np.arange(len(ids))
    ax1.barh(y_pos - 0.18, [r["backend_metrics"]["mfcc_cosine_sim"] for r in per_sample_records], height=0.34, color="#0f766e", label="MFCC 余弦相似度")
    ax1.barh(y_pos + 0.18, [r["backend_metrics"]["overall_58d_cosine_sim"] for r in per_sample_records], height=0.34, color="#3b82f6", label="58维全特征余弦相似度")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ids, fontsize=8.5)
    ax1.set_xlim(0.998, 1.00055)
    ax1.set_ylim(-0.6, len(ids) + 0.35)
    ax1.set_xlabel("librosa vs Edge(NumPy+SciPy) 数值余弦相似度")
    ax1.set_title("图3a  全样本双后端数值一致性检验", fontsize=11, fontweight="bold")
    for idx_y, r in enumerate(per_sample_records):
        v58 = r["backend_metrics"]["overall_58d_cosine_sim"]
        ax1.text(v58 + 0.00003, idx_y + 0.18, f"{v58:.5f}", va="center", fontsize=7.5, color="#1e3a8a")
    ax1.legend(loc="upper center", ncol=2, fontsize=8.2, framealpha=0.95)
    ax1.grid(axis="x", alpha=0.25)

    # 右图：不同居家声学样本的物理特征分布（浊音占比 vs 波峰因子）
    colors_map = {
        "human_help_call": "#0f766e",
        "fall_impact_with_vocal": "#dc2626",
        "fall_impact": "#ea580c",
        "interference_tv_pet": "#7c3aed",
        "ambient_appliance": "#64748b",
        "silence": "#94a3b8",
    }
    label_offsets = {
        "real_speech_libri1": (0, 12, "center"),
        "elderly_help_call": (-8, -18, "right"),
        "real_harmonic_trumpet": (0, -24, "center"),
        "pet_dishes_interference": (0, 14, "left"),
        "quiet_nap": (10, -6, "left"),
        "fall_impact_then_groan": (-10, 6, "right"),
        "heavy_object_drop": (10, -10, "left"),
    }
    for r in per_sample_records:
        ev = r["acoustic_evidence"]
        c = colors_map.get(ev["predicted_class"], "#334155")
        xv = ev["voiced_frame_ratio"] * 100.0
        yv = ev["rms_crest_factor"]
        ax2.scatter(
            xv,
            yv,
            s=115,
            color=c,
            edgecolors="white",
            linewidth=1.2,
            zorder=4,
        )
        short_id = r["id"].replace("sim_", "").replace("open_real_", "real_")
        dx, dy, ha = label_offsets.get(short_id, (8, 5, "left"))
        ax2.annotate(
            f"{short_id}\n({ev['predicted_class']})",
            (xv, yv),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=7.6,
        )
    ax2.set_xlim(-6, 108)
    ax2.set_ylim(0.4, 11.4)
    ax2.set_xlabel("有效人声浊音占比 (%)")
    ax2.set_ylabel("短时能量波峰因子 (Crest Factor)")
    ax2.set_title("图3b  多场景居家声学特征可分性（人声 vs 撞击 vs 干扰）", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    f3 = fig_dir / "fig3_backend_consistency_and_separability.png"
    fig.savefig(f3, bbox_inches="tight")
    plt.close(fig)
    generated.append(str(f3))

    return generated


def main() -> None:
    manifest_path = ROOT / "data" / "samples_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Please run scripts/prepare_samples.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    cfg = AudioPipelineConfig()
    preprocessor = AudioPreprocessor(cfg)
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    base_ts = 1764813600000  # 固定演示基准毫秒时间戳（可替换为实时 time.time()*1000）

    per_sample_records: list[dict[str, object]] = []
    sample_runtime_cache: dict[str, dict] = {}
    dashboard_payload_samples: list[dict[str, object]] = []

    for item in manifest["samples"]:
        sid = item["id"]
        spath = _resolve_sample_path(item["path"])
        clip = load_audio(spath, target_sr=None)
        prep = _median_runtime(lambda c=clip: preprocessor.process_clip(c), repeats=3)
        res_lib = _median_runtime(lambda p=prep: extract_features(p, backend="librosa", base_timestamp_ms=base_ts), repeats=3)
        res_edge = _median_runtime(lambda p=prep: extract_features(p, backend="edge", base_timestamp_ms=base_ts), repeats=3)
        cmp_res = compare_backends(prep, base_timestamp_ms=base_ts)
        metrics = cmp_res["metrics"]
        # 同步稳定中位耗时与实时率，避免冷启动抖动
        metrics["librosa_runtime_ms"] = res_lib.runtime_ms
        metrics["edge_runtime_ms"] = res_edge.runtime_ms
        metrics["librosa_rtf"] = res_lib.rtf
        metrics["edge_rtf"] = res_edge.rtf
        metrics["edge_speedup_x"] = round(res_lib.runtime_ms / max(res_edge.runtime_ms, 1e-4), 2)

        # 统一以端侧结果执行事件分析、契约导出与可视化（与机器人端下沉原则一致）
        evidence = analyze_acoustic_segment(res_edge)
        packets = build_sliding_window_packets(
            res_edge,
            session_id=f"demo-{sid}",
            device_id=cfg.device_id,
            retain_raw_audio=cfg.retain_raw_audio,
        )
        align_stats = align_audio_to_visual_window(res_edge, visual_fps=30.0, window_ms=1000.0)

        # 导出每个样本的跨组契约产物（CSV + JSONL + NPZ）
        s_out = out_dir / "samples" / sid
        csv_p = export_features_csv(res_edge, s_out / f"{sid}_features.csv")
        jsonl_p = export_window_jsonl(packets, s_out / f"{sid}_windows.jsonl")
        npz_p = s_out / f"{sid}_features.npz"
        np.savez_compressed(
            npz_p,
            features_librosa=res_lib.features,
            features_edge=res_edge.features,
            log_mel=res_edge.log_mel,
            timestamps_ms=res_edge.timestamps_ms,
            vad_mask=res_edge.vad_mask,
        )

        rec = {
            "id": sid,
            "source": item["source"],
            "original_sr": item["original_sr"],
            "duration_sec": item["duration_sec"],
            "expected_class": item["expected_class"],
            "description": item["description"],
            "preprocess_stats": prep.stats.__dict__,
            "backend_metrics": metrics,
            "acoustic_evidence": evidence.model_dump(),
            "classification_match": evidence.predicted_class == item["expected_class"],
            "visual_audio_alignment_30fps": align_stats,
            "sample_packet_preview": packets[0].model_dump() if packets else None,
            "artifacts": {
                "csv": csv_p.relative_to(ROOT).as_posix(),
                "jsonl": jsonl_p.relative_to(ROOT).as_posix(),
                "npz": npz_p.relative_to(ROOT).as_posix(),
            },
        }
        per_sample_records.append(rec)
        sample_runtime_cache[sid] = {
            "prep": prep,
            "librosa_result": res_lib,
            "edge_result": res_edge,
        }

        # 下采样波形与特征矩阵用于交互式 HTML 看板（使用 Python float 精确舍入减小 JSON 体积）
        ds_step = max(1, len(prep.normalized_waveform) // 600)
        t_wave = [round(float(x), 4) for x in (np.arange(0, len(prep.normalized_waveform), ds_step) / cfg.sample_rate)]
        raw_ds = [round(float(x), 4) for x in prep.normalized_waveform[::ds_step]]
        den_ds = [round(float(x), 4) for x in prep.denoised_waveform[::ds_step]]
        f_step = max(1, res_edge.shape[0] // 200)
        idx_rms = res_edge.feature_names.index("rms")
        idx_f0 = res_edge.feature_names.index("f0_hz")
        dashboard_payload_samples.append({
            "id": sid,
            "source": item["source"],
            "description": item["description"],
            "expected_class": item["expected_class"],
            "preprocess_stats": prep.stats.__dict__,
            "backend_metrics": metrics,
            "acoustic_evidence": evidence.model_dump(),
            "visual_audio_alignment_30fps": align_stats,
            "packet_preview": packets[0].model_dump() if packets else None,
            "wave_time_s": t_wave,
            "wave_raw": raw_ds,
            "wave_denoised": den_ds,
            "frame_time_s": [round(float(x), 3) for x in (res_edge.frame_center_ms[::f_step] / 1000.0)],
            "rms_series": [round(float(x), 5) for x in res_edge.features[::f_step, idx_rms]],
            "f0_series": [round(float(x), 2) for x in res_edge.features[::f_step, idx_f0]],
            "vad_series": [int(x) for x in res_edge.vad_mask[::f_step]],
            "mfcc_matrix": [[round(float(v), 2) for v in row] for row in res_edge.features[::f_step, :13].T],
            "log_mel_matrix": [[round(float(v), 1) for v in row] for row in res_edge.log_mel[::f_step, ::2].T],
        })

    # 三组系统对比实验（选用 44.1kHz 的呼救样本验证完整重采样+降噪+提取）
    ablation_sample_id = "sim_elderly_help_call"
    ablation_path = _resolve_sample_path(next(s["path"] for s in manifest["samples"] if s["id"] == ablation_sample_id))
    sr_ablation = run_sample_rate_ablation(ablation_path)
    frame_ablation = run_framing_ablation(ablation_path)
    mm_suite = run_multimodal_verification_suite(sample_runtime_cache)

    # 生成高清静态图（优先用呼救样本作为全览主图）
    primary_cache = sample_runtime_cache[ablation_sample_id]
    figs = plot_figures(
        ROOT / "reports" / "figures",
        primary_cache["prep"],
        primary_cache["edge_result"],
        primary_title="老人呼救含噪样本 (sim_elderly_help_call)",
        sr_ablation=sr_ablation,
        frame_ablation=frame_ablation,
        per_sample_records=per_sample_records,
    )
    figs_rel = [Path(f).resolve().relative_to(ROOT.resolve()).as_posix() for f in figs]

    # 保存全量实验摘要
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "baseline_config": cfg.model_dump(),
        "per_sample_results": per_sample_records,
        "ablation_sample_rate": sr_ablation,
        "ablation_framing": frame_ablation,
        "multimodal_verification_suite": mm_suite,
        "figures": figs_rel,
    }
    summary_path = ROOT / "reports" / "experiment_results.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    dash_data_path = ROOT / "reports" / "dashboard_data.json"
    dash_data_path.write_text(
        json.dumps(
            {
                "baseline_config": cfg.model_dump(),
                "samples": dashboard_payload_samples,
                "ablation_sample_rate": sr_ablation,
                "ablation_framing": frame_ablation,
                "multimodal_verification_suite": mm_suite,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    acc = sum(1 for r in per_sample_records if r["classification_match"])
    print(f"Experiments completed: {len(per_sample_records)} samples, acoustic match = {acc}/{len(per_sample_records)}")
    print(f"Saved: {summary_path}")
    for r in per_sample_records:
        bm = r["backend_metrics"]
        ps = r["preprocess_stats"]
        ev = r["acoustic_evidence"]
        print(
            f"  - {r['id']}: shape={bm['feature_shape']}, SNR_gain={ps['estimated_snr_gain_db']:+.2f}dB, "
            f"VAD={ps['active_frame_ratio']*100:.1f}%, cos58={bm['overall_58d_cosine_sim']:.5f}, "
            f"edge_RTF={bm['edge_rtf']:.5f}, pred={ev['predicted_class']} (exp={r['expected_class']})"
        )


if __name__ == "__main__":
    main()
