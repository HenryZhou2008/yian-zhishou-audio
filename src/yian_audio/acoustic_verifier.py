"""居家干扰音过滤与“视觉为主、音频为辅”声动协同防误报校验原型。

严格落实立项申请书核心创新点：
1. 提取人声基频 F0、浊音置信度、音色与频谱形态特征，区分人声呼救、摔倒撞击、重物落地/宠物电视干扰与平稳家电底噪；
2. 遵循“音频作为辅助校验而非必要触发条件”原则：
   - 无视觉异常时，单靠重物撞击声绝不独立触发紧急报警（suppress_audio_only）；
   - 视觉高置信度跌倒但音频静音（如软毯无声跌倒）仍放行告警，不造成漏报；
   - 视觉中等置信度或疑似长时间静止时，借助音频辅助确认或发起本地双向语音问询（initiate_voice_inquiry）。
"""

from __future__ import annotations

from typing import Literal
import numpy as np
from pydantic import BaseModel, Field, model_validator

from .features import FeatureExtractionResult


AcousticClass = Literal[
    "human_help_call",
    "fall_impact_with_vocal",
    "fall_impact",
    "interference_tv_pet",
    "ambient_appliance",
    "silence",
]

VisualEventType = Literal[
    "none",
    "fall",
    "prolonged_stillness",
    "help_gesture",
    "dangerous_gesture",
]

FusionDecision = Literal[
    "confirm_alert",
    "initiate_voice_inquiry",
    "suppress_audio_only",
    "monitor_normal",
]


class AcousticEvidence(BaseModel):
    """音频片段物理声学证据与分类结论。"""

    predicted_class: AcousticClass
    confidence: float = Field(ge=0.0, le=1.0)
    is_non_human_interference: bool
    active_frame_ratio: float
    voiced_frame_ratio: float
    median_f0_hz: float
    peak_rms: float
    mean_active_rms: float
    rms_crest_factor: float
    mean_low_band_ratio: float
    mean_mid_band_ratio: float
    mean_high_band_ratio: float
    mean_spectral_flatness: float
    mean_spectral_centroid_hz: float
    impulsive_burst_detected: bool
    post_impact_vocal_detected: bool
    class_scores: dict[str, float] = Field(default_factory=dict)
    rationale: str


class VisualEventCandidate(BaseModel):
    """视觉组输入的候选异常事件滑动窗口。"""

    event_type: VisualEventType
    visual_confidence: float = Field(ge=0.0, le=1.0)
    start_timestamp_ms: int
    end_timestamp_ms: int
    multi_frame_consistent: bool = True

    @model_validator(mode="after")
    def _validate_window(self) -> "VisualEventCandidate":
        if self.end_timestamp_ms < self.start_timestamp_ms:
            raise ValueError("end_timestamp_ms must be >= start_timestamp_ms")
        return self


class MultimodalVerificationResult(BaseModel):
    """“视觉为主、音频为辅”联合校验输出。"""

    visual_event: VisualEventType
    visual_confidence: float
    acoustic_class: AcousticClass
    acoustic_confidence: float
    fused_confidence: float = Field(ge=0.0, le=1.0)
    decision: FusionDecision
    matched_audio_frames: int
    window_start_timestamp_ms: int
    window_end_timestamp_ms: int
    audio_assisted_delta: float
    reason: str


def _feature_col_index(result: FeatureExtractionResult, name: str) -> int:
    return result.feature_names.index(name)


def analyze_acoustic_segment(
    result: FeatureExtractionResult,
    frame_indices: np.ndarray | None = None,
) -> AcousticEvidence:
    """对整段或指定时间窗内的 58 维音频特征进行声学事件分析与干扰音过滤。"""
    feats = result.features
    vad = result.vad_mask
    if frame_indices is not None:
        if len(frame_indices) == 0:
            return AcousticEvidence(
                predicted_class="silence",
                confidence=1.0,
                is_non_human_interference=False,
                active_frame_ratio=0.0,
                voiced_frame_ratio=0.0,
                median_f0_hz=0.0,
                peak_rms=0.0,
                mean_active_rms=0.0,
                rms_crest_factor=0.0,
                mean_low_band_ratio=0.0,
                mean_mid_band_ratio=0.0,
                mean_high_band_ratio=0.0,
                mean_spectral_flatness=0.0,
                mean_spectral_centroid_hz=0.0,
                impulsive_burst_detected=False,
                post_impact_vocal_detected=False,
                class_scores={"silence": 1.0},
                rationale="时间窗内无匹配音频帧，按静音处理。",
            )
        feats = feats[frame_indices]
        vad = vad[frame_indices]

    idx_rms = _feature_col_index(result, "rms")
    idx_centroid = _feature_col_index(result, "spectral_centroid_hz")
    idx_flat = _feature_col_index(result, "spectral_flatness")
    idx_f0 = _feature_col_index(result, "f0_hz")
    idx_vconf = _feature_col_index(result, "voiced_conf")
    idx_low = _feature_col_index(result, "low_band_ratio")
    idx_mid = _feature_col_index(result, "mid_band_ratio")
    idx_high = _feature_col_index(result, "high_band_ratio")

    rms = feats[:, idx_rms].astype(np.float64)
    centroid = feats[:, idx_centroid].astype(np.float64)
    flatness = feats[:, idx_flat].astype(np.float64)
    f0 = feats[:, idx_f0].astype(np.float64)
    vconf = feats[:, idx_vconf].astype(np.float64)
    low_r = feats[:, idx_low].astype(np.float64)
    mid_r = feats[:, idx_mid].astype(np.float64)
    high_r = feats[:, idx_high].astype(np.float64)

    n_total = len(rms)
    active_mask = vad.astype(bool)
    active_ratio = float(np.mean(active_mask)) if n_total > 0 else 0.0
    peak_rms = float(np.max(rms)) if n_total > 0 else 0.0
    global_rms = float(np.sqrt(np.mean(rms ** 2) + 1e-12))
    crest = float(peak_rms / max(global_rms, 1e-6))

    # 判定静音：若存在明显高能量瞬态脉冲（如短促撞击），即使活跃帧占比 < 3% 也不误判为静音
    if peak_rms < 0.012 or (active_ratio < 0.03 and peak_rms < 0.08):
        return AcousticEvidence(
            predicted_class="silence",
            confidence=round(float(np.clip(1.0 - active_ratio * 5.0, 0.7, 0.99)), 4),
            is_non_human_interference=False,
            active_frame_ratio=round(active_ratio, 4),
            voiced_frame_ratio=0.0,
            median_f0_hz=0.0,
            peak_rms=round(peak_rms, 5),
            mean_active_rms=0.0,
            rms_crest_factor=round(crest, 3),
            mean_low_band_ratio=0.0,
            mean_mid_band_ratio=0.0,
            mean_high_band_ratio=0.0,
            mean_spectral_flatness=round(float(np.mean(flatness)), 5),
            mean_spectral_centroid_hz=0.0,
            impulsive_burst_detected=False,
            post_impact_vocal_detected=False,
            class_scores={"silence": 0.95, "ambient_appliance": 0.05},
            rationale="能量低于静默门限，判定为安静环境（如正常午睡/静息状态）。",
        )

    sel = active_mask if np.any(active_mask) else np.ones(n_total, dtype=bool)
    mean_active_rms = float(np.mean(rms[sel]))
    mean_low = float(np.mean(low_r[sel]))
    mean_mid = float(np.mean(mid_r[sel]))
    mean_high = float(np.mean(high_r[sel]))
    mean_flat = float(np.mean(flatness[sel]))
    mean_cent = float(np.mean(centroid[sel]))

    # 有效人声浊音帧：满足人声基频区间(75~300Hz，排除高频乐器/尖鸣)且具一定中低频人声结构
    voiced_mask = sel & (vconf >= 0.55) & (f0 >= 75.0) & (f0 <= 300.0) & (centroid < 2200.0)
    voiced_ratio = float(np.sum(voiced_mask) / max(1, int(np.sum(sel))))
    median_f0 = float(np.median(f0[voiced_mask])) if np.any(voiced_mask) else 0.0

    # 突发撞击脉冲检测：高波峰因子 + 峰值附近连续突发持续时长短 + 低频冲击占优或无基频瞬态
    peak_idx = int(np.argmax(rms))
    rms_p50 = float(np.percentile(rms, 50))
    burst_thresh = max(0.06, peak_rms * 0.40)
    left_i = peak_idx
    while left_i > 0 and rms[left_i - 1] >= burst_thresh:
        left_i -= 1
    right_i = peak_idx
    while right_i + 1 < n_total and rms[right_i + 1] >= burst_thresh:
        right_i += 1
    burst_frames = right_i - left_i + 1
    burst_dur_ms = burst_frames * result.hop_length_ms
    peak_low_r = float(low_r[peak_idx])
    peak_vconf = float(vconf[peak_idx])
    impulsive = (
        crest >= 2.6
        and peak_rms >= max(0.05, rms_p50 * 3.5)
        and burst_dur_ms <= 550.0
        and (peak_low_r >= 0.30 or peak_vconf < 0.50)
    )

    # 检测撞击后 120ms ~ 2500ms 是否出现持续人声呻吟/呼救
    post_vocal = False
    if impulsive:
        start_after = min(n_total, peak_idx + int(round(120.0 / max(result.hop_length_ms, 1.0))))
        end_after = min(n_total, peak_idx + int(round(2500.0 / max(result.hop_length_ms, 1.0))))
        if end_after > start_after:
            post_voiced_count = int(np.sum(voiced_mask[start_after:end_after]))
            if post_voiced_count * result.hop_length_ms >= 180.0:
                post_vocal = True

    # 可解释多类别软评分
    scores: dict[str, float] = {
        "human_help_call": 0.0,
        "fall_impact_with_vocal": 0.0,
        "fall_impact": 0.0,
        "interference_tv_pet": 0.0,
        "ambient_appliance": 0.0,
        "silence": 0.0,
    }

    # 1. 摔倒撞击 + 后续人声呼痛
    if impulsive and post_vocal:
        scores["fall_impact_with_vocal"] = 0.86 + min(0.12, 0.025 * crest)
    # 2. 单纯瞬态撞击（可能是摔倒或重物落地）
    if impulsive:
        scores["fall_impact"] = 0.76 + min(0.20, 0.03 * crest + 0.25 * peak_low_r)
        if post_vocal:
            scores["fall_impact"] *= 0.60

    # 判定是否为纯乐器/高亮度电视管乐声（超低谱平坦度 + 偏高基频或极低浊音占比，缺乏人声清浊音交替）
    musical_instrument_like = (
        mean_flat < 0.008 and mean_cent > 1000.0 and (median_f0 >= 245.0 or voiced_ratio < 0.35)
    )

    # 3. 持续人声呼救（成人/老人有效基频 75-300Hz，具中低频共振峰而非纯乐器/尖鸣）
    if (
        voiced_ratio >= 0.30
        and (75.0 <= median_f0 <= 290.0)
        and mean_cent < 2000.0
        and (mean_low + mean_mid >= 0.72)
        and not musical_instrument_like
    ):
        scores["human_help_call"] = min(
            0.96, 0.48 + 0.48 * voiced_ratio + 0.14 * mean_mid - (0.30 if impulsive else 0.0)
        )

    # 4. 居家高频/无基频/乐器电视干扰（宠物叫声、餐具碰撞、电视音乐/管乐）
    high_freq_or_unvoiced = (
        (mean_high >= 0.30)
        or (mean_cent >= 2000.0)
        or (voiced_ratio < 0.22)
        or musical_instrument_like
    )
    if high_freq_or_unvoiced and not impulsive:
        scores["interference_tv_pet"] = min(
            0.93,
            0.40
            + 0.65 * mean_high
            + (0.25 if mean_cent >= 2000.0 else 0.0)
            + (0.35 if musical_instrument_like else 0.0)
            + 0.18 * (1.0 - voiced_ratio),
        )

    # 5. 平稳家电底噪（空调/风扇/冰箱：低波峰因子、低浊音率、中低频持续能量）
    if crest < 2.2 and voiced_ratio < 0.20 and mean_high < 0.35:
        scores["ambient_appliance"] = min(
            0.90, 0.50 + 0.30 * (1.0 - voiced_ratio) + 0.40 * min(mean_flat, 0.6)
        )

    # 兜底确保非零总分
    if max(scores.values()) <= 0.01:
        scores["interference_tv_pet"] = 0.55

    best_class = max(scores, key=lambda k: scores[k])  # type: ignore[assignment]
    total_s = sum(scores.values()) + 1e-12
    norm_scores = {k: round(v / total_s, 4) for k, v in scores.items()}
    best_conf = round(float(np.clip(scores[best_class], 0.0, 0.99)), 4)

    rationale_map: dict[str, str] = {
        "human_help_call": (
            f"检测到连续人声谐波（浊音占比 {voiced_ratio:.1%}，中位基频 F0={median_f0:.1f} Hz，"
            f"中频占比 {mean_mid:.1%}），符合老人语音呼救/应答声学特征。"
        ),
        "fall_impact_with_vocal": (
            f"检测到高冲击瞬态声（波峰因子 {crest:.2f}，低频冲击占比 {peak_low_r:.1%}）"
            f"且随后出现人声发声（中位 F0={median_f0:.1f} Hz），高度疑似跌倒复合声学事件。"
        ),
        "fall_impact": (
            f"检测到短促撞击瞬态脉冲（波峰因子 {crest:.2f}，持续约 {burst_dur_ms:.0f} ms，"
            f"未检测到后续人声呼喊），需与视觉姿态联动核验以排除重物落地误报。"
        ),
        "interference_tv_pet": (
            f"高频能量或谱质心偏高（谱质心 {mean_cent:.0f} Hz，高频占比 {mean_high:.1%}，"
            f"人声浊音率仅 {voiced_ratio:.1%}），判定为宠物/电视/餐具等非目标干扰音并过滤。"
        ),
        "ambient_appliance": (
            f"信号平稳无突跃（波峰因子 {crest:.2f}，谱平坦度 {mean_flat:.3f}，浊音率 {voiced_ratio:.1%}），"
            f"判定为空调/风扇等居家平稳家电底噪。"
        ),
        "silence": "静默环境。",
    }

    is_interference = best_class in ("interference_tv_pet", "ambient_appliance")
    return AcousticEvidence(
        predicted_class=best_class,  # type: ignore[arg-type]
        confidence=best_conf,
        is_non_human_interference=is_interference,
        active_frame_ratio=round(active_ratio, 4),
        voiced_frame_ratio=round(voiced_ratio, 4),
        median_f0_hz=round(median_f0, 2),
        peak_rms=round(peak_rms, 5),
        mean_active_rms=round(mean_active_rms, 5),
        rms_crest_factor=round(crest, 3),
        mean_low_band_ratio=round(mean_low, 4),
        mean_mid_band_ratio=round(mean_mid, 4),
        mean_high_band_ratio=round(mean_high, 4),
        mean_spectral_flatness=round(mean_flat, 5),
        mean_spectral_centroid_hz=round(mean_cent, 2),
        impulsive_burst_detected=impulsive,
        post_impact_vocal_detected=post_vocal,
        class_scores=norm_scores,
        rationale=rationale_map[best_class],
    )


class MultimodalAudioVerifier:
    """“视觉为主、音频为辅”时序滑动窗口辅助校验器。"""

    def __init__(self, align_margin_ms: int = 1500) -> None:
        self.align_margin_ms = int(align_margin_ms)

    def verify(
        self,
        visual_candidate: VisualEventCandidate,
        audio_result: FeatureExtractionResult,
    ) -> MultimodalVerificationResult:
        win_start = visual_candidate.start_timestamp_ms - self.align_margin_ms
        win_end = visual_candidate.end_timestamp_ms + self.align_margin_ms
        matched = np.where(
            (audio_result.timestamps_ms >= win_start)
            & (audio_result.timestamps_ms <= win_end)
        )[0]

        evidence = analyze_acoustic_segment(audio_result, frame_indices=matched)
        v_type = visual_candidate.event_type
        v_conf = float(visual_candidate.visual_confidence)
        a_cls = evidence.predicted_class
        a_conf = float(evidence.confidence)

        # 规则 1：无视觉异常时，音频绝不独立触发告警（防重物落地/电视误报）
        if v_type == "none":
            if a_cls in ("fall_impact", "fall_impact_with_vocal", "human_help_call"):
                decision: FusionDecision = "suppress_audio_only"
                fused = round(min(0.45, 0.35 * a_conf), 4)
                reason = (
                    f"视觉画面未检测到异常姿态，尽管音频出现 {a_cls}（置信度 {a_conf:.2f}），"
                    "按“视觉为主、音频为辅”原则抑制独立报警，防止重物落地或电视声误报。"
                )
            else:
                decision = "monitor_normal"
                fused = 0.05
                reason = f"视觉正常且音频判定为 {a_cls}，保持常规监护。"
            return MultimodalVerificationResult(
                visual_event=v_type,
                visual_confidence=v_conf,
                acoustic_class=a_cls,
                acoustic_confidence=a_conf,
                fused_confidence=fused,
                decision=decision,
                matched_audio_frames=int(len(matched)),
                window_start_timestamp_ms=win_start,
                window_end_timestamp_ms=win_end,
                audio_assisted_delta=round(fused - v_conf, 4),
                reason=reason,
            )

        # 规则 2：视觉疑似跌倒
        delta = 0.0
        if v_type == "fall":
            if a_cls in ("fall_impact_with_vocal", "human_help_call"):
                delta = +0.18 * a_conf
            elif a_cls == "fall_impact":
                delta = +0.12 * a_conf
            elif a_cls in ("interference_tv_pet", "ambient_appliance"):
                delta = -0.10 * a_conf
            # silence 保持 delta=0，不因软地毯无声跌倒而降权漏报

            fused = float(np.clip(v_conf + delta, 0.0, 0.99))
            if fused >= 0.78 and visual_candidate.multi_frame_consistent:
                decision = "confirm_alert"
                reason = f"视觉跌倒候选({v_conf:.2f})与音频证据({a_cls})联合校验通过，融合置信度 {fused:.2f}，确认险情并触发告警/推送。"
            else:
                decision = "initiate_voice_inquiry"
                reason = f"视觉跌倒候选({v_conf:.2f})经音频校验({a_cls})后融合置信度为 {fused:.2f}，发起本地双向语音问询确认（支持老人撤销误报）。"

        # 规则 3：视觉疑似长时间静止（区分正常午睡 vs 异常昏厥）
        elif v_type == "prolonged_stillness":
            if a_cls in ("human_help_call", "fall_impact_with_vocal"):
                delta = +0.20 * a_conf
            elif a_cls in ("silence", "ambient_appliance"):
                delta = -0.05  # 可能是正常安静午睡，优先双向问询
            fused = float(np.clip(v_conf + delta, 0.0, 0.99))
            if a_cls in ("human_help_call", "fall_impact_with_vocal") and fused >= 0.80 and visual_candidate.multi_frame_consistent:
                decision = "confirm_alert"
                reason = f"长时间静止伴随呼救/异常人声({a_cls})，融合置信度 {fused:.2f}，直接确认告警。"
            else:
                decision = "initiate_voice_inquiry"
                reason = f"长时间静止期间音频为 {a_cls}，可能为正常午睡休息或未满足视觉多帧一致性，优先触发本地语音问询核验。"

        # 规则 4：求助手势 / 危险手势
        else:
            if a_cls == "human_help_call":
                delta = +0.15 * a_conf
            elif a_cls in ("interference_tv_pet",):
                delta = -0.06 * a_conf
            fused = float(np.clip(v_conf + delta, 0.0, 0.99))
            if fused >= 0.75 and visual_candidate.multi_frame_consistent:
                decision = "confirm_alert"
                reason = f"视觉 {v_type}({v_conf:.2f}) 结合音频证据({a_cls})，融合置信度 {fused:.2f}，确认告警。"
            else:
                decision = "initiate_voice_inquiry"
                reason = f"视觉 {v_type}({v_conf:.2f}) 融合置信度 {fused:.2f}，发起本地双向确认。"

        return MultimodalVerificationResult(
            visual_event=v_type,
            visual_confidence=round(v_conf, 4),
            acoustic_class=a_cls,
            acoustic_confidence=round(a_conf, 4),
            fused_confidence=round(fused, 4),
            decision=decision,
            matched_audio_frames=int(len(matched)),
            window_start_timestamp_ms=win_start,
            window_end_timestamp_ms=win_end,
            audio_assisted_delta=round(fused - v_conf, 4),
            reason=reason,
        )
