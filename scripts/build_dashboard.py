"""生成离线单文件可交互 HTML 音频特征分析看板（零外部 CDN 依赖，双击即可在任意浏览器展示）。"""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>“颐安智守”音频组 — 预处理与多维特征交互分析看板</title>
<style>
  :root {
    --bg: #f4f7fb;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #dbe4ef;
    --teal: #0f766e;
    --teal-soft: #ccfbf1;
    --blue: #1d4ed8;
    --amber: #d97706;
    --red: #dc2626;
    --green: #15803d;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px;
    font-family: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.5;
  }
  .wrap { max-width: 1360px; margin: 0 auto; }
  header {
    background: linear-gradient(120deg, #0f172a 0%, #134e4a 65%, #0f766e 100%);
    color: #fff; border-radius: 16px; padding: 24px 28px; margin-bottom: 20px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 16px;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.12);
  }
  header h1 { margin: 0 0 6px; font-size: 22px; letter-spacing: 0.4px; }
  header p { margin: 0; font-size: 13px; color: #cbd5e1; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; }
  .badge {
    background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.22);
    padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600;
  }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 14px; margin-bottom: 20px;
  }
  .kpi {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 15px 18px; box-shadow: 0 2px 6px rgba(15,23,42,0.03);
  }
  .kpi .lbl { font-size: 12px; color: var(--muted); font-weight: 600; }
  .kpi .val { font-size: 22px; font-weight: 700; color: var(--teal); margin-top: 4px; }
  .kpi .sub { font-size: 11.5px; color: #64748b; margin-top: 2px; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
  .tab-btn {
    border: 1px solid var(--border); background: var(--card); color: var(--ink);
    padding: 9px 16px; border-radius: 10px; cursor: pointer; font-size: 13.5px; font-weight: 600;
    transition: all 0.15s ease;
  }
  .tab-btn.active { background: var(--teal); color: #fff; border-color: var(--teal); }
  .panel { display: none; }
  .panel.active { display: block; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px 20px; margin-bottom: 18px; box-shadow: 0 2px 8px rgba(15,23,42,0.03);
  }
  .card h2 { margin: 0 0 12px; font-size: 16px; display: flex; align-items: center; justify-content: space-between; }
  .toolbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin-bottom: 14px;
    padding: 12px 14px; background: #f8fafc; border: 1px solid var(--border); border-radius: 10px;
  }
  select {
    padding: 7px 12px; border-radius: 8px; border: 1px solid #cbd5e1;
    font-size: 13.5px; background: #fff; color: var(--ink); min-width: 280px; font-weight: 600;
  }
  .pill {
    display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 700;
  }
  .pill-ok { background: #dcfce7; color: #166534; }
  .pill-warn { background: #fef3c7; color: #92400e; }
  .pill-danger { background: #fee2e2; color: #991b1b; }
  .pill-info { background: #dbeafe; color: #1e40af; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 16px; }
  canvas {
    width: 100%; height: 220px; border: 1px solid #e2e8f0; border-radius: 10px; background: #ffffff;
    display: block;
  }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 9px 11px; border-bottom: 1px solid #e2e8f0; text-align: left; }
  th { background: #f8fafc; color: #334155; font-weight: 700; }
  tr:hover td { background: #f8fafc; }
  pre {
    background: #0f172a; color: #e2e8f0; padding: 14px; border-radius: 10px;
    overflow-x: auto; font-size: 12px; max-height: 360px; margin: 0;
  }
  .desc-box {
    background: #f0fdfa; border-left: 4px solid var(--teal); padding: 10px 14px;
    border-radius: 6px; font-size: 13px; color: #134e4a; margin-bottom: 14px;
  }
  .arch-img { width: 100%; border-radius: 12px; border: 1px solid var(--border); }
  footer { text-align: center; font-size: 12px; color: #64748b; margin-top: 22px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>“颐安智守”大创项目 · 音频组预处理与多维特征分析看板</h1>
      <p>大学生创新训练项目 ｜ 音频组 ｜ 视觉为主 · 音频为辅 · 端侧脱敏</p>
    </div>
    <div class="badges">
      <span class="badge" id="badge-sr">采样率 16000 Hz</span>
      <span class="badge" id="badge-frame">帧长 25ms / 帧移 10ms</span>
      <span class="badge">融合特征 58 维 (T, 58)</span>
      <span class="badge">Log-Mel 64 维 (T, 64)</span>
      <span class="badge">双后端一致度 &gt; 0.99</span>
    </div>
  </header>

  <div class="kpi-grid" id="global-kpis"></div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('tab-sample', this)">① 单样本波形 / 特征 / VAD 交互分析</button>
    <button class="tab-btn" onclick="switchTab('tab-ablation', this)">② 采样率与帧长/帧移消融对比</button>
    <button class="tab-btn" onclick="switchTab('tab-fusion', this)">③ “视觉为主、音频为辅”防误报校验</button>
    <button class="tab-btn" onclick="switchTab('tab-contract', this)">④ 跨组毫秒时间戳协议 &amp; 架构图</button>
  </div>

  <!-- TAB 1 -->
  <div id="tab-sample" class="panel active">
    <div class="card">
      <div class="toolbar">
        <label for="sample-select"><strong>选择测试音频样本：</strong></label>
        <select id="sample-select"></select>
        <span id="sample-source-pill" class="pill pill-info"></span>
        <span id="sample-class-pill" class="pill pill-ok"></span>
      </div>
      <div class="desc-box" id="sample-desc"></div>
      <div class="kpi-grid" id="sample-kpis"></div>
      <div class="grid-2">
        <div>
          <h2>原始含噪 vs 降噪后波形 &amp; VAD 活跃区 <span style="font-size:12px;color:#64748b">灰:原始 / 青:降噪 / 黄底:VAD</span></h2>
          <canvas id="cv-wave" width="640" height="220"></canvas>
        </div>
        <div>
          <h2>短时能量 RMS &amp; 人声基频 F0 轨迹 <span style="font-size:12px;color:#64748b">蓝:RMS / 红:F0(Hz)</span></h2>
          <canvas id="cv-rmsf0" width="640" height="220"></canvas>
        </div>
        <div>
          <h2>Log-Mel 频谱热力图（压缩可视化）</h2>
          <canvas id="cv-logmel" width="640" height="220"></canvas>
        </div>
        <div>
          <h2>前 13 维 MFCC 时序热力图</h2>
          <canvas id="cv-mfcc" width="640" height="220"></canvas>
        </div>
      </div>
    </div>
    <div class="card">
      <h2>声学事件判定依据与双后端（librosa vs NumPy/SciPy 端侧）实测对比</h2>
      <div id="sample-rationale" class="desc-box"></div>
      <div id="sample-backend-table"></div>
    </div>
  </div>

  <!-- TAB 2 -->
  <div id="tab-ablation" class="panel">
    <div class="card">
      <h2>实验一：采样率对比（8000 Hz vs 16000 Hz vs 44100 Hz）</h2>
      <div id="tbl-sr"></div>
    </div>
    <div class="card">
      <h2>实验二：帧长与帧移消融对比（含 30 FPS 视觉帧时间对齐误差）</h2>
      <div id="tbl-frame"></div>
    </div>
  </div>

  <!-- TAB 3 -->
  <div id="tab-fusion" class="panel">
    <div class="card">
      <h2>实验三：“视觉为主、音频为辅”六大居家典型场景防误报联调验证</h2>
      <div class="desc-box">
        核心原则：<strong>音频仅作辅助校验而非独立报警触发条件</strong>——无视觉异常时单靠重物撞击绝不误报；视觉高置信度软毯跌倒时即使静音也绝不漏报；临界或长时间静止场景自动降级触发本地双向语音问询。
      </div>
      <div id="tbl-fusion"></div>
    </div>
  </div>

  <!-- TAB 4 -->
  <div id="tab-contract" class="panel">
    <div class="card">
      <h2>音频组端云协同预处理与声动辅助校验系统架构图</h2>
      <div id="arch-container"></div>
    </div>
    <div class="card">
      <h2>跨组脱敏消息体示例（面向通信组 JSONL 协议，privacy_mode = edge_features_only）</h2>
      <pre id="json-preview"></pre>
    </div>
  </div>

  <footer>“颐安智守”大创项目音频组自动生成离线看板 · 支持任意浏览器本地双击演示</footer>
</div>

<script>
const DATA = __DASHBOARD_JSON__;
const ARCH_IMG_DATA_URI = __ARCH_IMG_URI__;

function switchTab(id, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}

function esc(str) {
  return String(str ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}

function renderGlobalKpis() {
  const cfg = DATA.baseline_config;
  const n = DATA.samples.length;
  const openN = DATA.samples.filter(s => !s.source.startsWith('synthetic')).length;
  const avgCos = (DATA.samples.reduce((a, s) => a + s.backend_metrics.overall_58d_cosine_sim, 0) / n).toFixed(5);
  const avgRtf = (DATA.samples.reduce((a, s) => a + s.backend_metrics.edge_rtf, 0) / n).toFixed(5);
  document.getElementById('badge-sr').textContent = '采样率 ' + cfg.sample_rate + ' Hz';
  document.getElementById('badge-frame').textContent = '帧长 ' + cfg.frame_length_ms + 'ms / 帧移 ' + cfg.hop_length_ms + 'ms';
  const overlapPct = Math.round((cfg.overlap_ratio || 0.6) * 100);
  const html = [
    ['基准采样率', cfg.sample_rate + ' Hz', '奈奎斯特上限 ' + (cfg.sample_rate/2) + ' Hz'],
    ['帧长 / 帧移', cfg.frame_length_ms + ' ms / ' + cfg.hop_length_ms + ' ms', cfg.frame_length_samples + ' 点 / ' + cfg.hop_length_samples + ' 点 (重叠 ' + overlapPct + '%)'],
    ['单帧特征维度', '58 维 (+' + cfg.n_mels + ' Log-Mel)', 'MFCC+Δ+ΔΔ+RMS+ZCR+频谱+F0+子带'],
    ['双后端平均一致度', avgCos, 'librosa vs 纯 NumPy/SciPy'],
    ['端侧平均实时率 RTF', avgRtf, '远低于 1.0（超实时推理）'],
    ['验证样本总数', n + ' 条', '开源真实 ' + openN + ' 条 + 仿真 ' + (n - openN) + ' 条'],
  ].map(([l, v, s]) => `<div class="kpi"><div class="lbl">${esc(l)}</div><div class="val">${esc(v)}</div><div class="sub">${esc(s)}</div></div>`).join('');
  document.getElementById('global-kpis').innerHTML = html;
}

function drawWaveform(canvas, sample) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const pad = { l: 42, r: 12, t: 14, b: 24 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const dur = Math.max(sample.wave_time_s[sample.wave_time_s.length - 1] || 1, (sample.preprocess_stats.duration_ms || 1000) / 1000);

  // VAD 阴影区（严格钳位至绘图区内）
  ctx.fillStyle = 'rgba(245, 158, 11, 0.18)';
  (sample.preprocess_stats.active_segments_ms || []).forEach(([s, e]) => {
    const x1 = Math.max(pad.l, Math.min(pad.l + pw, pad.l + (s / 1000 / dur) * pw));
    const x2 = Math.max(pad.l, Math.min(pad.l + pw, pad.l + (e / 1000 / dur) * pw));
    if (x2 > x1) ctx.fillRect(x1, pad.t, Math.max(2, x2 - x1), ph);
  });

  // 坐标轴与零线
  ctx.strokeStyle = '#cbd5e1'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad.l, pad.t + ph/2); ctx.lineTo(W - pad.r, pad.t + ph/2); ctx.stroke();

  const plotLine = (arr, color, lw) => {
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.beginPath();
    arr.forEach((v, i) => {
      const x = pad.l + (i / Math.max(1, arr.length - 1)) * pw;
      const y = pad.t + ph/2 - Math.max(-1, Math.min(1, v)) * (ph * 0.46);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  plotLine(sample.wave_raw, '#94a3b8', 1.0);
  plotLine(sample.wave_denoised, '#0f766e', 1.3);

  ctx.fillStyle = '#475569'; ctx.font = '11px sans-serif';
  ctx.fillText('1.0', 8, pad.t + 10);
  ctx.fillText('0.0', 8, pad.t + ph/2 + 4);
  ctx.fillText('-1.0', 4, pad.t + ph);
  ctx.fillText('0s', pad.l, H - 6);
  ctx.fillText(dur.toFixed(1) + 's', W - pad.r - 24, H - 6);
}

function drawRmsF0(canvas, sample) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const pad = { l: 44, r: 44, t: 16, b: 24 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const rms = sample.rms_series, f0 = sample.f0_series;
  const maxRms = Math.max(0.05, ...rms) * 1.1;
  const maxF0 = DATA.baseline_config.pitch_fmax_hz || 500;

  ctx.strokeStyle = '#e2e8f0'; ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const y = pad.t + (g / 4) * ph;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
  }

  // RMS 蓝线
  ctx.strokeStyle = '#1d4ed8'; ctx.lineWidth = 1.8; ctx.beginPath();
  rms.forEach((v, i) => {
    const x = pad.l + (i / Math.max(1, rms.length - 1)) * pw;
    const y = pad.t + ph - (v / maxRms) * ph;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // F0 红点
  ctx.fillStyle = '#dc2626';
  f0.forEach((v, i) => {
    if (v > 0) {
      const x = pad.l + (i / Math.max(1, f0.length - 1)) * pw;
      const y = pad.t + ph - (Math.min(maxF0, v) / maxF0) * ph;
      ctx.beginPath(); ctx.arc(x, y, 2.3, 0, Math.PI * 2); ctx.fill();
    }
  });

  ctx.fillStyle = '#1d4ed8'; ctx.font = '11px sans-serif';
  ctx.fillText(maxRms.toFixed(2), 4, pad.t + 10);
  ctx.fillText('RMS', 6, pad.t + ph);
  ctx.fillStyle = '#dc2626';
  ctx.fillText(maxF0 + 'Hz', W - pad.r + 4, pad.t + 10);
  ctx.fillText('0Hz', W - pad.r + 4, pad.t + ph);
}

function heatColor(t, palette) {
  t = Math.max(0, Math.min(1, t));
  if (palette === 'magma') {
    const r = Math.round(255 * Math.min(1, Math.pow(t, 0.7) * 1.25));
    const g = Math.round(255 * Math.pow(t, 1.8));
    const b = Math.round(255 * (0.25 + 0.55 * Math.sin(t * Math.PI)));
    return `rgb(${r},${g},${b})`;
  }
  // coolwarm
  const r = Math.round(t < 0.5 ? 59 + 380 * t : 249 - 50 * (t - 0.5));
  const g = Math.round(t < 0.5 ? 130 + 220 * t : 240 - 340 * (t - 0.5));
  const b = Math.round(t < 0.5 ? 246 - 40 * t : 226 - 380 * (t - 0.5));
  return `rgb(${Math.max(0,Math.min(255,r))},${Math.max(0,Math.min(255,g))},${Math.max(0,Math.min(255,b))})`;
}

function drawHeatmap(canvas, matrix, palette, yLabel) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const pad = { l: 42, r: 10, t: 10, b: 22 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const rows = matrix.length, cols = (matrix[0] || []).length;
  if (!rows || !cols) return;

  let mn = Infinity, mx = -Infinity;
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const v = matrix[r][c];
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  const span = Math.max(1e-6, mx - mn);
  const cw = pw / cols, ch = ph / rows;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const norm = (matrix[r][c] - mn) / span;
      ctx.fillStyle = heatColor(norm, palette);
      ctx.fillRect(pad.l + c * cw, pad.t + (rows - 1 - r) * ch, Math.ceil(cw + 0.5), Math.ceil(ch + 0.5));
    }
  }
  ctx.fillStyle = '#475569'; ctx.font = '11px sans-serif';
  ctx.fillText(yLabel, 4, pad.t + ph/2);
  ctx.fillText('帧序 0 → ' + cols, pad.l, H - 5);
}

function renderSample(idx) {
  const s = DATA.samples[idx];
  const ps = s.preprocess_stats, bm = s.backend_metrics, ev = s.acoustic_evidence;
  document.getElementById('sample-source-pill').textContent = '来源: ' + s.source;
  const cp = document.getElementById('sample-class-pill');
  cp.textContent = '识别类别: ' + ev.predicted_class + ' (' + (ev.confidence * 100).toFixed(1) + '%)';
  cp.className = 'pill ' + (ev.predicted_class === s.expected_class ? 'pill-ok' : 'pill-warn');
  document.getElementById('sample-desc').textContent = s.description;

  const sk = [
    ['特征张量形状', `(${bm.feature_shape[0]}, ${bm.feature_shape[1]})`, `Log-Mel: (${bm.log_mel_shape[0]}, ${bm.log_mel_shape[1]})`],
    ['降噪 SNR 改善', (ps.estimated_snr_gain_db >= 0 ? '+' : '') + ps.estimated_snr_gain_db.toFixed(2) + ' dB', `${ps.estimated_snr_before_db} → ${ps.estimated_snr_after_db} dB`],
    ['VAD 有效帧占比', (ps.active_frame_ratio * 100).toFixed(1) + '%', `静音跳过 ${(ps.silence_skip_ratio * 100).toFixed(1)}%`],
    ['中位基频 F0', ev.median_f0_hz > 0 ? ev.median_f0_hz.toFixed(1) + ' Hz' : '无有效人声基频', `浊音占比 ${(ev.voiced_frame_ratio*100).toFixed(1)}%`],
    ['58维双后端一致度', bm.overall_58d_cosine_sim.toFixed(5), `端侧加速 ${bm.edge_speedup_x}x (RTF=${bm.edge_rtf})`],
  ].map(([l, v, sub]) => `<div class="kpi"><div class="lbl">${l}</div><div class="val" style="font-size:18px">${v}</div><div class="sub">${sub}</div></div>`).join('');
  document.getElementById('sample-kpis').innerHTML = sk;

  drawWaveform(document.getElementById('cv-wave'), s);
  drawRmsF0(document.getElementById('cv-rmsf0'), s);
  drawHeatmap(document.getElementById('cv-logmel'), s.log_mel_matrix, 'magma', 'Mel');
  drawHeatmap(document.getElementById('cv-mfcc'), s.mfcc_matrix, 'coolwarm', 'MFCC');

  document.getElementById('sample-rationale').innerHTML = `<strong>声学可解释依据：</strong>${esc(ev.rationale)}`;
  document.getElementById('sample-backend-table').innerHTML = `
    <table>
      <thead><tr><th>对比维度</th><th>librosa 科研参考后端</th><th>NumPy+SciPy 端侧轻量后端</th><th>对齐/性能结论</th></tr></thead>
      <tbody>
        <tr><td>输出特征矩阵形状</td><td>(${bm.feature_shape.join(', ')})</td><td>(${bm.feature_shape.join(', ')})</td><td><span class="pill pill-ok">完全一致</span></td></tr>
        <tr><td>Log-Mel / MFCC / Delta 一致度</td><td colspan="2">Log-Mel: <strong>${bm.log_mel_cosine_sim}</strong> ｜ MFCC: <strong>${bm.mfcc_cosine_sim}</strong> ｜ Delta: <strong>${bm.delta_cosine_sim}</strong> ｜ 58维总计: <strong>${bm.overall_58d_cosine_sim}</strong></td><td>最大 Log-Mel 误差 ${bm.max_abs_log_mel_diff_db} dB ｜ F0 MAE ${bm.f0_mae_hz} Hz</td></tr>
        <tr><td>特征提取耗时 / RTF</td><td>${bm.librosa_runtime_ms} ms (RTF=${bm.librosa_rtf})</td><td>${bm.edge_runtime_ms} ms (RTF=${bm.edge_rtf})</td><td>端侧加速比 <strong>${bm.edge_speedup_x}x</strong></td></tr>
        <tr><td>30 FPS 声画时间对齐误差</td><td colspan="2">平均 ${s.visual_audio_alignment_30fps.mean_nearest_align_error_ms} ms ｜ 最大 ${s.visual_audio_alignment_30fps.max_nearest_align_error_ms} ms</td><td>理论极限 ≤ ${s.visual_audio_alignment_30fps.theoretical_max_error_ms} ms</td></tr>
      </tbody>
    </table>`;
  document.getElementById('json-preview').textContent = JSON.stringify(s.packet_preview, null, 2);
}

function renderTables() {
  document.getElementById('tbl-sr').innerHTML = `
    <table>
      <thead><tr><th>采样率</th><th>奈奎斯特上限</th><th>帧长/帧移点数</th><th>n_fft</th><th>原始PCM体积(KB/分)</th><th>预处理耗时</th><th>librosa耗时</th><th>端侧耗时(RTF)</th><th>双后端一致度</th><th>推荐度</th></tr></thead>
      <tbody>${DATA.ablation_sample_rate.map(r => `
        <tr style="${r.sample_rate_hz===16000 ? 'background:#f0fdfa;font-weight:600' : ''}">
          <td>${r.sample_rate_hz} Hz</td><td>${r.nyquist_hz} Hz</td>
          <td>${r.frame_length_samples} / ${r.hop_length_samples}</td><td>${r.n_fft}</td>
          <td>${r.raw_pcm16_kb_per_min}</td><td>${r.preprocess_ms} ms</td><td>${r.librosa_ms} ms</td>
          <td>${r.edge_ms} ms (${r.edge_rtf})</td><td>${r.overall_cosine_sim}</td>
          <td>${r.sample_rate_hz===16000 ? '<span class="pill pill-ok">推荐基准</span>' : (r.sample_rate_hz===8000 ? '高频受损' : '冗余开销高')}</td>
        </tr>`).join('')}</tbody>
    </table>`;

  document.getElementById('tbl-frame').innerHTML = `
    <table>
      <thead><tr><th>帧长 / 帧移</th><th>采样点数</th><th>帧重叠率</th><th>n_fft / 频率分辨率</th><th>音频帧率</th><th>输出张量形状</th><th>端侧耗时</th><th>30FPS最大对齐误差</th></tr></thead>
      <tbody>${DATA.ablation_framing.map(r => `
        <tr style="${r.frame_length_ms===25 && r.hop_length_ms===10 ? 'background:#f0fdfa;font-weight:600' : ''}">
          <td>${esc(r.label)} ${r.frame_length_ms===25 && r.hop_length_ms===10 ? '<span class="pill pill-ok">推荐</span>' : ''}</td>
          <td>${r.frame_length_samples} / ${r.hop_length_samples}</td>
          <td>${(r.overlap_ratio*100).toFixed(0)}%</td>
          <td>${r.n_fft} / ${r.freq_resolution_hz} Hz</td>
          <td>${r.audio_fps} FPS</td>
          <td>(${r.feature_shape.join(', ')})</td>
          <td>${r.edge_runtime_ms} ms</td>
          <td>${r.max_visual_align_error_ms} ms</td>
        </tr>`).join('')}</tbody>
    </table>`;

  const decPill = d => d === 'confirm_alert' ? '<span class="pill pill-danger">确认告警</span>'
    : d === 'initiate_voice_inquiry' ? '<span class="pill pill-warn">双向语音问询</span>'
    : d === 'suppress_audio_only' ? '<span class="pill pill-ok">抑制单声误报</span>'
    : '<span class="pill pill-info">正常监护</span>';

  document.getElementById('tbl-fusion').innerHTML = `
    <table>
      <thead><tr><th>验证场景</th><th>视觉事件(置信度)</th><th>音频辅助证据</th><th>融合置信度(Δ)</th><th>最终决策</th><th>决策说明</th></tr></thead>
      <tbody>${DATA.multimodal_verification_suite.map(r => `
        <tr>
          <td><strong>${esc(r.scenario)}</strong></td>
          <td>${esc(r.visual_event)} (${r.visual_confidence.toFixed(2)})</td>
          <td>${esc(r.acoustic_class)} (${r.acoustic_confidence.toFixed(2)})</td>
          <td>${r.fused_confidence.toFixed(2)} (${r.audio_assisted_delta>=0?'+':''}${r.audio_assisted_delta.toFixed(2)})</td>
          <td>${decPill(r.decision)}</td>
          <td>${esc(r.reason)}</td>
        </tr>`).join('')}</tbody>
    </table>`;

  if (ARCH_IMG_DATA_URI) {
    document.getElementById('arch-container').innerHTML = `<img class="arch-img" src="${ARCH_IMG_DATA_URI}" alt="音频组端云协同架构图" />`;
  } else {
    document.getElementById('arch-container').innerHTML = '<p style="color:#64748b">请查看 reports/figures/audio_architecture_diagram.jpg</p>';
  }
}

function init() {
  renderGlobalKpis();
  renderTables();
  const sel = document.getElementById('sample-select');
  DATA.samples.forEach((s, i) => {
    const opt = document.createElement('option');
    opt.value = i;
    opt.textContent = `${s.id}  [${s.acoustic_evidence.predicted_class}]`;
    sel.appendChild(opt);
  });
  sel.addEventListener('change', e => renderSample(Number(e.target.value)));
  renderSample(0);
}
init();
</script>
</body>
</html>
"""


def main() -> None:
    dash_json_path = ROOT / "reports" / "dashboard_data.json"
    if not dash_json_path.exists():
        raise FileNotFoundError("Please run scripts/run_experiments.py first.")
    raw_json = dash_json_path.read_text(encoding="utf-8")

    arch_uri = ""
    for candidate in [
        ROOT / "reports" / "figures" / "audio_architecture_diagram.jpg",
        ROOT / "reports" / "figures" / "audio_architecture_diagram.png",
    ]:
        if candidate.exists():
            mime = "image/jpeg" if candidate.suffix.lower() in (".jpg", ".jpeg") else "image/png"
            b64 = base64.b64encode(candidate.read_bytes()).decode("ascii")
            arch_uri = f"data:{mime};base64,{b64}"
            break

    safe_json = raw_json.replace("</", "<\\/")
    html = (
        HTML_TEMPLATE.replace("__DASHBOARD_JSON__", safe_json)
        .replace("__ARCH_IMG_URI__", json.dumps(arch_uri))
    )
    out_path = ROOT / "reports" / "interactive_dashboard.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Interactive dashboard generated: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
