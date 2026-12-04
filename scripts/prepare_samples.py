"""构建“颐安智守”音频组双轨测试数据集：
1. 开源公开真实音频样例（优先从 librosa 开源样例库获取真实人声/环境音频段并截取标准片段）；
2. 5 类物理声学建模的独居老人居家场景仿真音频（带已知 SNR 与精确 Ground-Truth 标注）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from yian_audio.io_utils import load_audio, save_wav


def _pinkish_noise(rng: np.random.Generator, n: int, sr: int) -> np.ndarray:
    """生成模拟空调/风扇/环境底噪的低频偏重平稳噪声。"""
    white = rng.standard_normal(n)
    sos = butter(3, [45.0, 1400.0], btype="bandpass", fs=sr, output="sos")
    colored = sosfilt(sos, white)
    hum = 0.25 * np.sin(2.0 * np.pi * 50.0 * np.arange(n) / sr)
    noise = colored + hum
    noise /= np.sqrt(np.mean(noise ** 2) + 1e-12)
    return noise.astype(np.float32)


def _synth_vowel_formant(
    t: np.ndarray,
    f0_curve: np.ndarray,
    formants: list[tuple[float, float]],
    sr: int,
) -> np.ndarray:
    """通过基频谐波源 + 声道共振峰带通滤波合成拟人声（含 50Hz-4kHz 谐波结构）。"""
    phase = 2.0 * np.pi * np.cumsum(f0_curve) / sr
    glottal = np.zeros_like(t, dtype=np.float64)
    for k in range(1, 16):
        glottal += (1.0 / (k ** 1.15)) * np.sin(k * phase)
    out = np.zeros_like(t, dtype=np.float64)
    for f_center, bw in formants:
        low = max(40.0, f_center - bw / 2.0)
        high = min(sr / 2.0 - 50.0, f_center + bw / 2.0)
        if high > low + 10.0:
            sos = butter(2, [low, high], btype="bandpass", fs=sr, output="sos")
            out += sosfilt(sos, glottal)
    out /= np.max(np.abs(out)) + 1e-9
    return out.astype(np.float32)


def _add_noise_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float, active_mask: np.ndarray) -> np.ndarray:
    """在指定有效区间按精确目标 SNR (dB) 混入平稳底噪。"""
    sig_power = float(np.mean(clean[active_mask].astype(np.float64) ** 2)) if np.any(active_mask) else float(np.mean(clean ** 2))
    noise_power = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-12
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(target_noise_power / noise_power)
    mixed = clean.astype(np.float64) + scale * noise.astype(np.float64)
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.95:
        mixed = mixed * (0.95 / peak)
    return mixed.astype(np.float32)


def generate_synthetic_suite(out_dir: Path) -> list[dict[str, object]]:
    """生成 5 类居家老人监护仿真测试音频。"""
    rng = np.random.default_rng(20261204)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []

    # 1. 老人人声呼救 + 空调平稳底噪（44.1 kHz 输入测试重采样，目标 SNR=12 dB）
    sr1 = 44100
    dur1 = 4.0
    n1 = int(sr1 * dur1)
    t1 = np.arange(n1) / sr1
    clean1 = np.zeros(n1, dtype=np.float32)
    active1 = np.zeros(n1, dtype=bool)
    for start_s, end_s, f0_base, f0_end in [
        (0.7, 1.55, 165.0, 225.0),
        (2.1, 3.10, 180.0, 240.0),
    ]:
        s_i, e_i = int(start_s * sr1), int(end_s * sr1)
        seg_t = t1[s_i:e_i] - start_s
        env = np.maximum(0.0, np.sin(np.pi * seg_t / (end_s - start_s))) ** 0.7
        f0_curve = np.linspace(f0_base, f0_end, e_i - s_i) + 6.0 * np.sin(2.0 * np.pi * 5.0 * seg_t)
        voice = _synth_vowel_formant(seg_t, f0_curve, [(680.0, 220.0), (1250.0, 320.0), (2450.0, 400.0)], sr1)
        clean1[s_i:e_i] += (0.85 * env * voice).astype(np.float32)
        active1[s_i:e_i] = True
    noise1 = _pinkish_noise(rng, n1, sr1)
    mix1 = _add_noise_at_snr(clean1, noise1, snr_db=12.0, active_mask=active1)
    p1 = save_wav(out_dir / "sim_elderly_help_call.wav", mix1, sr1)
    entries.append({
        "id": "sim_elderly_help_call",
        "path": str(p1),
        "source": "synthetic_physics",
        "license": "project-generated",
        "original_sr": sr1,
        "duration_sec": dur1,
        "expected_class": "human_help_call",
        "known_snr_db": 12.0,
        "description": "44.1kHz 拟老人双段呼救人声（基频 165–240 Hz + 共振峰）叠加 12dB 空调底噪，用于验证重采样、降噪与人声特征提取。",
    })

    # 2. 摔倒撞击声 + 后续低沉呼痛呻吟（16 kHz）
    sr2 = 16000
    dur2 = 4.0
    n2 = int(sr2 * dur2)
    t2 = np.arange(n2) / sr2
    clean2 = np.zeros(n2, dtype=np.float32)
    # 1.0s 处发生剧烈撞击（低频主冲击 + 短促宽带衰减）
    imp_s = int(1.0 * sr2)
    imp_len = int(0.18 * sr2)
    imp_t = np.arange(imp_len) / sr2
    thud = (
        0.95 * np.exp(-imp_t / 0.032) * np.sin(2.0 * np.pi * 115.0 * imp_t)
        + 0.45 * np.exp(-imp_t / 0.018) * rng.standard_normal(imp_len)
    )
    clean2[imp_s : imp_s + imp_len] += thud.astype(np.float32)
    # 1.45s ~ 2.65s 后续低沉人声呻吟
    g_s, g_e = int(1.45 * sr2), int(2.65 * sr2)
    gt = np.arange(g_e - g_s) / sr2
    g_env = np.maximum(0.0, np.sin(np.pi * gt / 1.2)) ** 0.8
    g_f0 = np.linspace(145.0, 125.0, g_e - g_s) + 3.0 * np.sin(2.0 * np.pi * 4.0 * gt)
    groan = _synth_vowel_formant(gt, g_f0, [(520.0, 180.0), (1050.0, 260.0), (2200.0, 350.0)], sr2)
    clean2[g_s:g_e] += (0.55 * g_env * groan).astype(np.float32)
    active2 = np.zeros(n2, dtype=bool)
    active2[imp_s : imp_s + imp_len] = True
    active2[g_s:g_e] = True
    noise2 = _pinkish_noise(rng, n2, sr2)
    mix2 = _add_noise_at_snr(clean2, noise2, snr_db=14.0, active_mask=active2)
    p2 = save_wav(out_dir / "sim_fall_impact_then_groan.wav", mix2, sr2)
    entries.append({
        "id": "sim_fall_impact_then_groan",
        "path": str(p2),
        "source": "synthetic_physics",
        "license": "project-generated",
        "original_sr": sr2,
        "duration_sec": dur2,
        "expected_class": "fall_impact_with_vocal",
        "known_snr_db": 14.0,
        "description": "模拟 1.0s 跌倒低频撞击脉冲 + 1.45~2.65s 低沉呼痛呻吟（F0 125–145 Hz），用于验证复合异常声学事件校验。",
    })

    # 3. 纯重物落地撞击声（无后续人声，测试单模态不误报）
    sr3 = 16000
    dur3 = 3.5
    n3 = int(sr3 * dur3)
    clean3 = np.zeros(n3, dtype=np.float32)
    imp3_s = int(1.3 * sr3)
    imp3_len = int(0.14 * sr3)
    imp3_t = np.arange(imp3_len) / sr3
    heavy = (
        0.98 * np.exp(-imp3_t / 0.024) * np.sin(2.0 * np.pi * 140.0 * imp3_t)
        + 0.50 * np.exp(-imp3_t / 0.014) * rng.standard_normal(imp3_len)
    )
    clean3[imp3_s : imp3_s + imp3_len] += heavy.astype(np.float32)
    active3 = np.zeros(n3, dtype=bool)
    active3[imp3_s : imp3_s + imp3_len] = True
    noise3 = _pinkish_noise(rng, n3, sr3)
    mix3 = _add_noise_at_snr(clean3, noise3, snr_db=16.0, active_mask=active3)
    p3 = save_wav(out_dir / "sim_heavy_object_drop.wav", mix3, sr3)
    entries.append({
        "id": "sim_heavy_object_drop",
        "path": str(p3),
        "source": "synthetic_physics",
        "license": "project-generated",
        "original_sr": sr3,
        "duration_sec": dur3,
        "expected_class": "fall_impact",
        "known_snr_db": 16.0,
        "description": "模拟纯重物落地瞬态撞击（无后续人声），用于验证“无视觉异常时绝不单独触发误报”机制。",
    })

    # 4. 居家高频/宠物/餐具干扰声（高质心 + 高频占优，无成人人声基频）
    sr4 = 16000
    dur4 = 3.5
    n4 = int(sr4 * dur4)
    t4 = np.arange(n4) / sr4
    clean4 = np.zeros(n4, dtype=np.float32)
    for bs in [0.5, 1.3, 2.2]:
        bi = int(bs * sr4)
        blen = int(0.28 * sr4)
        bt = np.arange(blen) / sr4
        # 模拟宠物高频吠叫/餐具清脆敲击（2800–4800 Hz 主导）
        env = np.sin(np.pi * bt / 0.28)
        chirp = (
            0.55 * np.sin(2.0 * np.pi * (3100.0 + 700.0 * bt) * bt)
            + 0.45 * np.sin(2.0 * np.pi * 4300.0 * bt)
            + 0.30 * sosfilt(butter(2, [2600.0, 5800.0], btype="bandpass", fs=sr4, output="sos"), rng.standard_normal(blen))
        )
        clean4[bi : bi + blen] += (env * chirp).astype(np.float32)
    noise4 = _pinkish_noise(rng, n4, sr4)
    active4 = np.abs(clean4) > 0.05
    mix4 = _add_noise_at_snr(clean4, noise4, snr_db=14.0, active_mask=active4)
    p4 = save_wav(out_dir / "sim_pet_dishes_interference.wav", mix4, sr4)
    entries.append({
        "id": "sim_pet_dishes_interference",
        "path": str(p4),
        "source": "synthetic_physics",
        "license": "project-generated",
        "original_sr": sr4,
        "duration_sec": dur4,
        "expected_class": "interference_tv_pet",
        "known_snr_db": 14.0,
        "description": "模拟宠物高频叫声/餐具碰撞等居家非人声干扰（2.6–5.8 kHz 主导），用于验证干扰过滤。",
    })

    # 5. 安静午睡低底噪环境（测试 VAD 静音跳过与低算力休眠）
    sr5 = 16000
    dur5 = 3.0
    n5 = int(sr5 * dur5)
    quiet = (0.0025 * _pinkish_noise(rng, n5, sr5)).astype(np.float32)
    p5 = save_wav(out_dir / "sim_quiet_nap.wav", quiet, sr5)
    entries.append({
        "id": "sim_quiet_nap",
        "path": str(p5),
        "source": "synthetic_physics",
        "license": "project-generated",
        "original_sr": sr5,
        "duration_sec": dur5,
        "expected_class": "silence",
        "known_snr_db": 0.0,
        "description": "模拟独居老人静谧午睡环境极低底噪，用于验证 VAD 静音跳过率与静息防误判。",
    })

    return entries


def fetch_open_source_samples(out_dir: Path) -> list[dict[str, object]]:
    """尝试获取 librosa 官方开源真实音频样例（LibriSpeech 真实人声 + 真实环境/乐声），离线时优雅降级。"""
    import librosa

    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = [
        (
            "libri1",
            "open_real_speech_libri1.wav",
            "human_help_call",
            "开源真实英文朗读人声片段（LibriSpeech via librosa.example('libri1')，截取前 4.0 秒），用于验证真实人类语音预处理与基频/MFCC 提取。",
            4.0,
        ),
        (
            "trumpet",
            "open_real_harmonic_trumpet.wav",
            "interference_tv_pet",
            "开源真实非人声乐器片段（librosa.example('trumpet')，截取前 4.0 秒），模拟电视音乐/管乐背景音，用于真实环境音特征对比。",
            4.0,
        ),
    ]
    entries: list[dict[str, object]] = []
    for key, fname, exp_cls, desc, max_sec in candidates:
        dst = out_dir / fname
        try:
            if dst.exists():
                clip = load_audio(dst, target_sr=None)
                entries.append({
                    "id": dst.stem,
                    "path": str(dst),
                    "source": f"librosa.example('{key}')",
                    "license": "CC-BY / Public Domain (librosa-data)",
                    "original_sr": clip.original_sample_rate,
                    "duration_sec": round(clip.duration_sec, 3),
                    "expected_class": exp_cls,
                    "known_snr_db": None,
                    "description": desc,
                })
                print(f"[OK] Reused bundled open-source sample '{key}' -> {dst} (sr={clip.original_sample_rate})")
                continue

            src_path = librosa.example(key)
            clip = load_audio(src_path, target_sr=None)
            max_n = int(clip.original_sample_rate * max_sec)
            seg = clip.samples[:max_n]
            saved = save_wav(dst, seg, clip.original_sample_rate)
            entries.append({
                "id": dst.stem,
                "path": str(saved),
                "source": f"librosa.example('{key}')",
                "license": "CC-BY / Public Domain (librosa-data)",
                "original_sr": clip.original_sample_rate,
                "duration_sec": round(len(seg) / clip.original_sample_rate, 3),
                "expected_class": exp_cls,
                "known_snr_db": None,
                "description": desc,
            })
            print(f"[OK] Fetched open-source sample '{key}' -> {saved} (sr={clip.original_sample_rate})")
        except Exception as exc:
            print(f"[WARN] Could not fetch librosa.example('{key}'): {exc}")
    return entries


def main() -> None:
    data_dir = ROOT / "data"
    syn_entries = generate_synthetic_suite(data_dir / "synthetic")
    open_entries = fetch_open_source_samples(data_dir / "open_source")

    manifest = {
        "project": "“颐安智守”大创项目音频组测试样本集",
        "total_samples": len(syn_entries) + len(open_entries),
        "open_source_count": len(open_entries),
        "synthetic_count": len(syn_entries),
        "samples": [
            {
                **entry,
                "path": Path(str(entry["path"])).resolve().relative_to(ROOT.resolve()).as_posix(),
            }
            for entry in (open_entries + syn_entries)
        ],
    }
    manifest_path = data_dir / "samples_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Manifest saved: {manifest_path} ({manifest['total_samples']} samples)")


if __name__ == "__main__":
    main()
