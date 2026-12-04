"""“颐安智守”音频组核心流水线自动化测试套件（含边界用例、双后端精度对齐、解码器与 CLI 验证）。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.io import wavfile

from yian_audio import (
    AudioPipelineConfig,
    AudioPreprocessor,
    FEATURE_DIM,
    FEATURE_NAMES,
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
    save_wav,
)
from yian_audio.cli import main as cli_main
from yian_audio.io_utils import _decode_with_scipy_wav


def _make_voice_like(sr: int = 16000, dur: float = 2.0, f0: float = 185.0) -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    sig = np.zeros_like(t)
    for k in range(1, 10):
        sig += (1.0 / k) * np.sin(2.0 * np.pi * (k * f0) * t)
    env = np.where((t >= 0.4) & (t <= 1.6), 1.0, 0.0)
    sig = sig * env
    sig /= np.max(np.abs(sig)) + 1e-9
    return (0.8 * sig).astype(np.float32)


def test_config_computed_fields_and_validation() -> None:
    cfg = AudioPipelineConfig(sample_rate=16000, frame_length_ms=25.0, hop_length_ms=10.0)
    assert cfg.frame_length_samples == 400
    assert cfg.hop_length_samples == 160
    assert cfg.n_fft == 512
    assert cfg.overlap_ratio == pytest.approx(0.6, abs=1e-4)
    assert cfg.frames_per_second == pytest.approx(100.0, abs=1e-2)
    assert cfg.retain_raw_audio is False

    with pytest.raises(ValueError):
        AudioPipelineConfig(sample_rate=16000, fmin_mel=4000.0, fmax_mel=3000.0)
    with pytest.raises(ValueError):
        VisualEventCandidate(
            event_type="fall",
            visual_confidence=0.8,
            start_timestamp_ms=2000,
            end_timestamp_ms=1000,
        )


def test_scipy_stereo_wav_normalization(tmp_path: Path) -> None:
    # 立体声 int16 WAV 必须正确缩放到 [-1, 1]，不能出现 ±32768
    left = (0.5 * 32767 * np.sin(2.0 * np.pi * 220.0 * np.arange(8000) / 16000)).astype(np.int16)
    right = (0.5 * 32767 * np.cos(2.0 * np.pi * 220.0 * np.arange(8000) / 16000)).astype(np.int16)
    stereo = np.stack([left, right], axis=1)
    p = tmp_path / "stereo_i16.wav"
    wavfile.write(str(p), 16000, stereo)

    mono, sr, ch = _decode_with_scipy_wav(p)
    assert sr == 16000
    assert ch == 2
    assert float(np.max(np.abs(mono))) <= 1.0
    assert float(np.max(np.abs(mono))) > 0.2


def test_io_resample_preserves_original_sr_and_non_overlapping_vad(tmp_path: Path) -> None:
    sig_44k = _make_voice_like(sr=44100, dur=1.5)
    wav_path = save_wav(tmp_path / "test_44k.wav", sig_44k, 44100)

    clip = load_audio(wav_path, target_sr=None)
    assert clip.original_sample_rate == 44100

    prep = AudioPreprocessor(AudioPipelineConfig()).process_clip(clip)
    assert prep.stats.original_sample_rate == 44100
    assert prep.stats.target_sample_rate == 16000
    assert np.all(np.isfinite(prep.denoised_waveform))
    assert np.all(np.isfinite(prep.frames_windowed))
    assert prep.stats.num_frames >= 140
    assert 0.2 < prep.stats.active_frame_ratio < 0.9

    # VAD 区间不得重叠且不得超过音频总时长
    segs = prep.stats.active_segments_ms
    for i, (s, e) in enumerate(segs):
        assert 0.0 <= s <= e <= prep.stats.duration_ms + 1e-6
        if i > 0:
            assert s > segs[i - 1][1]


def test_channel_first_stereo_and_nan_input() -> None:
    sig = _make_voice_like(sr=16000, dur=1.0)
    ch_first = np.stack([sig, sig * 0.5], axis=0)  # shape: (2, 16000)
    ch_first[0, 10] = np.nan
    prep = AudioPreprocessor(AudioPipelineConfig()).process_waveform(ch_first, sample_rate=16000)
    assert prep.stats.num_samples == 16000
    assert np.all(np.isfinite(prep.denoised_waveform))


@pytest.mark.parametrize("backend", ["edge", "librosa"])
def test_edge_cases_silence_and_ultra_short_both_backends(backend: str) -> None:
    cfg = AudioPipelineConfig()
    prep_zero = AudioPreprocessor(cfg).process_waveform(np.zeros(16000, dtype=np.float32), sample_rate=16000)
    res_zero = extract_features(prep_zero, backend=backend)  # type: ignore[arg-type]
    assert res_zero.shape[1] == FEATURE_DIM == 58
    assert np.all(np.isfinite(res_zero.features))
    ev = analyze_acoustic_segment(res_zero)
    assert ev.predicted_class == "silence"

    # 极短音频（100 点 < 单帧 400 点），双后端均需输出 (1, 58) 且无 NaN/Inf
    short = np.linspace(-0.2, 0.2, 100, dtype=np.float32)
    prep_short = AudioPreprocessor(cfg).process_waveform(short, sample_rate=16000)
    res_short = extract_features(prep_short, backend=backend)  # type: ignore[arg-type]
    assert res_short.shape == (1, 58)
    assert np.all(np.isfinite(res_short.features))


def test_denoise_improves_snr() -> None:
    rng = np.random.default_rng(42)
    clean = _make_voice_like(sr=16000, dur=3.0, f0=190.0)
    noise = 0.08 * rng.standard_normal(len(clean)).astype(np.float32)
    noisy = np.clip(clean + noise, -1.0, 1.0)

    prep = AudioPreprocessor(AudioPipelineConfig(enable_denoise=True)).process_waveform(noisy, sample_rate=16000)
    assert prep.stats.estimated_snr_gain_db > 1.5


def test_dual_backend_strict_numerical_parity() -> None:
    sig = _make_voice_like(sr=16000, dur=2.0, f0=180.0)
    prep = AudioPreprocessor(AudioPipelineConfig()).process_waveform(sig, sample_rate=16000)
    cmp_res = compare_backends(prep, base_timestamp_ms=1764813600000)
    m = cmp_res["metrics"]

    assert m["shape_match"] is True
    assert m["feature_shape"][1] == 58
    assert m["log_mel_shape"][1] == 64
    assert m["log_mel_cosine_sim"] >= 0.9999
    assert m["mfcc_cosine_sim"] >= 0.9999
    assert m["delta_cosine_sim"] >= 0.999
    assert m["rms_zcr_cosine_sim"] >= 0.9999
    assert m["spectral_shape_cosine_sim"] >= 0.9999
    assert m["f0_mae_hz"] <= 5.0
    assert m["standardized_58d_cosine_sim"] >= 0.98
    assert m["overall_58d_cosine_sim"] >= 0.999
    assert m["edge_rtf"] < 0.5


def test_short_impact_not_dismissed_as_silence() -> None:
    # 5 秒长录音里仅有一段 120ms 撞击（活跃帧占比 < 3%），绝不可误判为 silence
    sr = 16000
    imp = np.zeros(sr * 5, dtype=np.float32)
    t_imp = np.arange(int(0.12 * sr)) / sr
    imp[sr * 2 : sr * 2 + len(t_imp)] = (
        0.95 * np.exp(-t_imp / 0.025) * np.sin(2.0 * np.pi * 120.0 * t_imp)
    ).astype(np.float32)
    prep = AudioPreprocessor(AudioPipelineConfig()).process_waveform(imp, sample_rate=sr)
    res = extract_features(prep, backend="edge", base_timestamp_ms=1764813600000)
    ev = analyze_acoustic_segment(res)
    assert ev.predicted_class == "fall_impact"


def test_multimodal_verifier_all_scenarios() -> None:
    sr = 16000
    n = sr * 3
    imp = np.zeros(n, dtype=np.float32)
    t_imp = np.arange(2000) / sr
    imp[16000:18000] = (0.95 * np.exp(-t_imp / 0.02) * np.sin(2.0 * np.pi * 120.0 * t_imp)).astype(np.float32)
    res_imp = extract_features(
        AudioPreprocessor(AudioPipelineConfig()).process_waveform(imp, sample_rate=sr),
        backend="edge",
        base_timestamp_ms=1764813600000,
    )
    res_quiet = extract_features(
        AudioPreprocessor(AudioPipelineConfig()).process_waveform(np.zeros(n, dtype=np.float32), sample_rate=sr),
        backend="edge",
        base_timestamp_ms=1764813600000,
    )
    res_voice = extract_features(
        AudioPreprocessor(AudioPipelineConfig()).process_waveform(_make_voice_like(sr=sr, dur=3.0), sample_rate=sr),
        backend="edge",
        base_timestamp_ms=1764813600000,
    )
    verifier = MultimodalAudioVerifier()

    # 1. 无视觉异常 + 重物撞击 -> 抑制独立误报
    v1 = verifier.verify(
        VisualEventCandidate(event_type="none", visual_confidence=0.05, start_timestamp_ms=1764813600500, end_timestamp_ms=1764813602000),
        res_imp,
    )
    assert v1.decision == "suppress_audio_only"

    # 2. 视觉疑似跌倒 + 音频撞击 -> 正向增益并确认告警
    v2 = verifier.verify(
        VisualEventCandidate(event_type="fall", visual_confidence=0.72, start_timestamp_ms=1764813600500, end_timestamp_ms=1764813602000),
        res_imp,
    )
    assert v2.audio_assisted_delta > 0.0
    assert v2.decision == "confirm_alert"

    # 3. 视觉高置信软毯跌倒 + 静音 -> 不漏报
    v3 = verifier.verify(
        VisualEventCandidate(event_type="fall", visual_confidence=0.88, start_timestamp_ms=1764813600500, end_timestamp_ms=1764813602000),
        res_quiet,
    )
    assert v3.decision == "confirm_alert"
    assert v3.audio_assisted_delta == 0.0

    # 4. 视觉未通过多帧一致性 -> 强制降级为双向语音问询
    v4 = verifier.verify(
        VisualEventCandidate(
            event_type="prolonged_stillness",
            visual_confidence=0.85,
            start_timestamp_ms=1764813600500,
            end_timestamp_ms=1764813602000,
            multi_frame_consistent=False,
        ),
        res_voice,
    )
    assert v4.decision == "initiate_voice_inquiry"

    # 5. 求助手势 + 持续人声呼救 -> 确认告警
    v5 = verifier.verify(
        VisualEventCandidate(event_type="help_gesture", visual_confidence=0.70, start_timestamp_ms=1764813600500, end_timestamp_ms=1764813602000),
        res_voice,
    )
    assert v5.decision == "confirm_alert"
    assert v5.audio_assisted_delta > 0.0


def test_cross_group_contracts_alignment_and_cli(tmp_path: Path) -> None:
    sig = _make_voice_like(sr=16000, dur=2.0)
    wav_in = save_wav(tmp_path / "cli_sample.wav", sig, 16000)
    prep = AudioPreprocessor(AudioPipelineConfig()).process_waveform(sig, sample_rate=16000)
    res = extract_features(prep, backend="edge", base_timestamp_ms=1764813600000)

    assert np.all(np.diff(res.timestamps_ms) > 0)

    csv_path = export_features_csv(res, tmp_path / "audio.csv")
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0][:5] == ["frame_index", "timestamp_ms", "offset_start_ms", "offset_center_ms", "vad_active"]
    assert rows[0][5:] == FEATURE_NAMES
    assert len(rows) - 1 == res.shape[0]

    packets = build_sliding_window_packets(res, session_id="ut-session", retain_raw_audio=False)
    assert len(packets) >= 3
    assert all(p.raw_audio_retained is False and p.privacy_mode == "edge_features_only" for p in packets)
    jsonl_path = export_window_jsonl(packets, tmp_path / "windows.jsonl")
    first_obj = json.loads(jsonl_path.read_text(encoding="utf-8").splitlines()[0])
    assert first_obj["feature_dim"] == 58
    assert len(first_obj["feature_mean"]) == 58

    align = align_audio_to_visual_window(res, visual_fps=30.0, window_ms=1000.0)
    assert align["max_nearest_align_error_ms"] <= 3.35

    # CLI 端到端验证
    cli_out = tmp_path / "cli_out"
    rc = cli_main(["extract", "--input", str(wav_in), "--backend", "both", "--out", str(cli_out)])
    assert rc == 0
    assert (cli_out / "cli_sample_features.csv").exists()
    assert (cli_out / "cli_sample_windows.jsonl").exists()
    assert (cli_out / "cli_sample_summary.json").exists()
