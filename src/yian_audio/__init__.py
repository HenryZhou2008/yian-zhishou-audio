"""“颐安智守”大创项目音频组核心包。

提供端云协同音频预处理、双后端（librosa 科研参考 / NumPy+SciPy 端侧轻量）
58 维特征提取、居家干扰音过滤、声动辅助校验与跨组毫秒时间戳契约。
"""

from .config import AudioPipelineConfig
from .io_utils import AudioClip, load_audio, save_wav
from .preprocess import PreprocessedAudio, PreprocessStats, AudioPreprocessor
from .features import (
    FEATURE_NAMES,
    FEATURE_DIM,
    FeatureExtractionResult,
    extract_features,
    compare_backends,
)
from .acoustic_verifier import (
    AcousticEvidence,
    VisualEventCandidate,
    MultimodalVerificationResult,
    MultimodalAudioVerifier,
    analyze_acoustic_segment,
)
from .contracts import (
    AudioWindowPacket,
    export_features_csv,
    build_sliding_window_packets,
    export_window_jsonl,
    align_audio_to_visual_window,
)

__all__ = [
    "AudioPipelineConfig",
    "AudioClip",
    "load_audio",
    "save_wav",
    "PreprocessedAudio",
    "PreprocessStats",
    "AudioPreprocessor",
    "FEATURE_NAMES",
    "FEATURE_DIM",
    "FeatureExtractionResult",
    "extract_features",
    "compare_backends",
    "AcousticEvidence",
    "VisualEventCandidate",
    "MultimodalVerificationResult",
    "MultimodalAudioVerifier",
    "analyze_acoustic_segment",
    "AudioWindowPacket",
    "export_features_csv",
    "build_sliding_window_packets",
    "export_window_jsonl",
    "align_audio_to_visual_window",
]
