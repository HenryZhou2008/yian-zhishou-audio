# “颐安智守”大创项目 — 音频组工程模块（`yian-audio`）

> **项目名称**：“颐安智守”——基于声动时序联合识别的独居老人异常行为检测与低误报报警系统  
> **所属团队**：大学生创新训练项目 · **音频组**

## 核心功能亮点

1. **7 步可配置音频预处理链路**（`src/yian_audio/preprocess.py`）
   - 多格式解码转单声道（WAV/MP3/M4A/FLAC/OGG）→ 统一重采样（`16000 Hz`）→ 去直流偏移与带噪声门限保护的幅值归一化 → 80 Hz Butterworth 高通滤波 + 自适应最小统计谱减降噪 → 预加重（$\alpha=0.97$）→ 分帧加窗（`25 ms / 400 点` 帧长，`10 ms / 160 点` 帧移，`Hann` 窗）→ 自适应双门限 VAD。
2. **双后端 58 维融合特征 + 64 维 Log-Mel 提取**（`src/yian_audio/features.py`）
   - `librosa` 科研参考后端 vs 纯 `NumPy + SciPy` 端侧轻量后端（零重型音频库依赖，余弦相似度 `> 0.999`，端侧超实时推理 `RTF < 0.05`）。
   - 单帧 `58` 维输出形状 `(T, 58)`：MFCC(13) + Δ(13) + ΔΔ(13) + RMS/ZCR(2) + 频谱形态(4) + 基频 $F_0$/浊音度(2) + 8 组梅尔摘要(8) + 低/中/高频能量比(3)。
3. **居家干扰音过滤与“视觉为主、音频为辅”防误报校验**（`src/yian_audio/acoustic_verifier.py`）
   - 区分人声呼救、摔倒撞击（含/不含呼痛）、重物落地/宠物电视干扰与安静午睡。
   - 严格落实“音频为辅、绝不独立报警”和“无声软毯跌倒不漏报”原则。
4. **跨组毫秒级时间戳契约与隐私脱敏**（`src/yian_audio/contracts.py`）
   - 默认 `privacy_mode="edge_features_only"`（`retain_raw_audio=False`），导出可直接与视觉组 33 点骨骼 CSV 及通信组 JSONL 协议联调的标准文件。

## 快速开始（请在 `audio_module` 目录下执行）

### 1. 对任意真实音频一键跑通流水线（支持 WAV/MP3/M4A/FLAC/OGG）

```bash
.venv\Scripts\python.exe -m yian_audio.cli extract \
  --input path/to/your_recording.wav \
  --backend both \
  --out outputs/my_test
```

### 2. 重新运行开源 + 仿真全量对比实验、图表与离线交互看板

```bash
.venv\Scripts\python.exe scripts/prepare_samples.py
.venv\Scripts\python.exe scripts/run_experiments.py
.venv\Scripts\python.exe scripts/build_dashboard.py
```

### 3. 运行自动化单元测试

```bash
.venv\Scripts\python.exe -m pytest -v
```

## 关键交付物索引

- **组长汇报正式文档**：[docs/音频组阶段交付报告.md](docs/音频组阶段交付报告.md)
- **跨组联调接口契约**：[docs/跨组接口契约_视觉与通信对接.md](docs/跨组接口契约_视觉与通信对接.md)
- **离线可交互特征看板**：[reports/interactive_dashboard.html](reports/interactive_dashboard.html)（直接双击用浏览器打开）
- **高清架构图与实验图**：`reports/figures/`
- **全量实验数据 JSON**：[reports/experiment_results.json](reports/experiment_results.json)
