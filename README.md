# “颐安智守”大创项目 — 音频组工程模块（`yian-audio`）

> **项目名称**：“颐安智守”——基于声动时序联合识别的独居老人异常行为检测与低误报报警系统  
> **所属团队**：大学生创新训练项目 · **音频组**

## 一、免安装直接浏览成果

克隆或下载仓库后，**无需配置 Python 环境**即可直接查阅以下完整成果：
- **阶段交付报告（含组长要求的参数总表、消融实验与高清图表）**：[docs/音频组阶段交付报告.md](docs/音频组阶段交付报告.md)
- **跨组联调接口契约（视觉组 CSV / 通信组 JSONL）**：[docs/跨组接口契约_视觉与通信对接.md](docs/跨组接口契约_视觉与通信对接.md)
- **离线可交互特征分析看板**：下载仓库后双击打开 [reports/interactive_dashboard.html](reports/interactive_dashboard.html)（零外网依赖，支持浏览器交互切换 7 条测试音频查看波形、VAD、Log-Mel、MFCC 与 $F_0$）

---

## 二、核心功能亮点

1. **7 步可配置音频预处理链路**（`src/yian_audio/preprocess.py`）
   - 多格式解码转单声道（WAV/MP3/M4A/FLAC/OGG）→ 统一重采样（`16000 Hz`）→ 去直流偏移与带噪声门限保护的幅值归一化 → 80 Hz Butterworth 高通滤波 + 自适应最小统计谱减降噪 → 双分支频谱（预加重 $\alpha=0.97$ 专供 Mel/MFCC；物理频谱保留降噪非预加重分支以防衰减跌倒低频撞击）→ 因果分帧加窗（`25 ms / 400 点` 帧长，`10 ms / 160 点` 帧移，`Hann` 窗）→ 自适应双门限 VAD。
2. **双后端 58 维融合特征 + 64 维 Log-Mel 提取**（`src/yian_audio/features.py`）
   - `librosa` 科研参考后端 vs 纯 `NumPy + SciPy` 端侧轻量后端（零重型音频库依赖，58 维余弦相似度 `> 0.9998`，Delta 一致度 `1.0000`，端侧超实时推理 `RTF = 0.009 ~ 0.050`）。
   - 单帧 `58` 维输出形状 `(T, 58)`：MFCC(13) + Δ(13) + ΔΔ(13) + RMS/ZCR(2) + 物理频谱形态(4) + 基频 $F_0$/浊音度(2) + 8 组梅尔摘要(8) + 低/中/高频功率比(3)。
3. **居家干扰音过滤与“视觉为主、音频为辅”防误报校验**（`src/yian_audio/acoustic_verifier.py`）
   - 区分人声呼救、摔倒撞击（含/不含呼痛）、重物落地/宠物电视干扰与安静午睡。
   - 严格落实“音频为辅、绝不独立报警”和“无声软毯跌倒不漏报”原则。
4. **跨组毫秒级时间戳契约与隐私脱敏**（`src/yian_audio/contracts.py`）
   - 默认 `privacy_mode="edge_features_only"`（`retain_raw_audio=False`），导出可直接与视觉组 33 点骨骼 CSV 及通信组 JSONL 协议联调的标准文件。

---

## 三、在新电脑上一键复现运行（Windows / macOS / Linux 通用）

> **环境要求**：Python **3.10 及以上**（推荐 Python 3.11 / 3.12）。仓库内已打包全部 7 条开源真实与仿真测试样本（`data/` 目录），安装依赖后即可**完全离线复现**。

### Step 1：克隆仓库并创建独立虚拟环境

**Windows（PowerShell / CMD）**：
```bash
git clone https://github.com/HenryZhou2008/yian-zhishou-audio.git
cd yian-zhishou-audio
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]" -i https://pypi.tuna.tsinghua.edu.cn/simple
```

**macOS / Linux**：
```bash
git clone https://github.com/HenryZhou2008/yian-zhishou-audio.git
cd yian-zhishou-audio
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]" -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> 提示：若使用 Conda，可直接 `conda create -n yian-audio python=3.12 -y && conda activate yian-audio`，再执行 `pip install -e ".[dev]" -i https://pypi.tuna.tsinghua.edu.cn/simple`。

### Step 2：一键自检（自动跑通 11 项单元测试 + CLI 端到端特征提取）

```bash
python scripts/quick_verify.py
```

看到 `ALL CHECKS PASSED!` 即说明当前环境已完全跑通。

### Step 3：对任意自定义真实音频跑通流水线（支持 WAV/MP3/M4A/FLAC/OGG）

```bash
yian-audio extract --input path/to/your_recording.wav --backend both --out outputs/my_test
# 或使用模块方式调用：
python -m yian_audio.cli extract --input data/open_source/open_real_speech_libri1.wav --backend both --out outputs/my_test
```

运行后将在 `outputs/my_test/` 自动输出：
- `*_features.csv`（63 列帧级特征，含 `timestamp_ms` 可直接与视觉组骨骼 CSV 对齐）
- `*_windows.jsonl`（脱敏滑动窗口消息包，可直接对接通信组）
- `*_features.npz`（`(T, 58)` 与 `(T, 64)` NumPy 张量）
- `*_summary.json`（采样率、帧长、帧移、张量形状、SNR 提升、双后端一致度与声学判定结果）

### Step 4：完整复现全部消融实验、高清图表与离线看板（可选）

```bash
python scripts/prepare_samples.py
python scripts/run_experiments.py
python scripts/build_dashboard.py
```

---

## 四、目录结构与交付物索引

```text
yian-zhishou-audio/
├── docs/
│   ├── 音频组阶段交付报告.md              # 组长与导师正式汇报报告
│   └── 跨组接口契约_视觉与通信对接.md       # 视觉 CSV / 通信 JSONL 字段与时间戳对齐规范
├── src/yian_audio/
│   ├── config.py                         # Pydantic 强类型流水线配置
│   ├── io_utils.py                       # 多格式统一解码（soundfile / PyAV / scipy）与重采样
│   ├── preprocess.py                     # 7 步预处理（高通、谱减降噪、双分支频谱、分帧、VAD）
│   ├── features.py                       # librosa + 纯 NumPy/SciPy 端侧双后端 58 维特征引擎
│   ├── acoustic_verifier.py              # 居家干扰音过滤与“视觉为主、音频为辅”防误报校验
│   ├── contracts.py                      # 跨组 CSV / JSONL 脱敏导出与 30FPS 声画对齐工具
│   └── cli.py                            # 命令行入口（yian-audio）
├── scripts/
│   ├── quick_verify.py                   # 新环境 1 分钟一键自检脚本
│   ├── prepare_samples.py                # 开源真实音频 + 5 类居家仿真音频生成（离线复用已有样例）
│   ├── run_experiments.py                # 全量样本评估、三组消融实验与高清图表生成
│   └── build_dashboard.py                # 离线单文件交互式 HTML 看板生成器
├── tests/
│   └── test_pipeline.py                  # 11 项自动化单元测试
├── data/                                 # 内置 7 条开源真实 + 仿真测试音频及清单
├── outputs/samples/                      # 各样本实测导出的标准 CSV / JSONL / NPZ 样例
└── reports/
    ├── interactive_dashboard.html        # 离线交互式可视化看板
    ├── experiment_results.json           # 全量实测实验数据
    └── figures/                          # 高清架构图与三组消融/一致性实验图
```
