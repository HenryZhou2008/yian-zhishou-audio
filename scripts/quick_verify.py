"""一键环境自检与复现验证脚本（适合团队成员克隆仓库后 1 分钟内验证全链路）。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_cmd(label: str, cmd: list[str]) -> None:
    print(f"\n>>> [{label}] {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        raise SystemExit(f"[FAIL] {label} exited with code {res.returncode}")
    print(f"[PASS] {label}")


def main() -> int:
    print(f"Python: {sys.executable} ({sys.version.split()[0]})")
    print(f"Repo root: {ROOT}")

    # 1. 校验核心依赖均可正常导入
    for pkg in ["numpy", "scipy", "pydantic", "soundfile", "librosa", "matplotlib", "av", "yian_audio"]:
        __import__(pkg)
    print("[PASS] Core packages & yian_audio imported successfully.")

    # 2. 运行全部单元测试
    run_cmd("Unit Tests (pytest)", [sys.executable, "-m", "pytest", "-v"])

    # 3. 使用仓库自带样本跑通 CLI 端到端特征提取（完全离线可用）
    sample = ROOT / "data" / "synthetic" / "sim_elderly_help_call.wav"
    out_dir = ROOT / "outputs" / "my_test"
    run_cmd(
        "CLI End-to-End Extract",
        [
            sys.executable,
            "-m",
            "yian_audio.cli",
            "extract",
            "--input",
            str(sample),
            "--backend",
            "both",
            "--out",
            str(out_dir),
        ],
    )

    print("\n============================================================")
    print("ALL CHECKS PASSED! 音频组流水线在当前环境运行完全正常。")
    print(f"已导出测试特征文件至: {out_dir}")
    print(f"离线可视化看板路径:   {ROOT / 'reports' / 'interactive_dashboard.html'}")
    print("============================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
