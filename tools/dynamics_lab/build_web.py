"""Build the standalone offline interactive HTML web app ``t1_dynamics_lab.html``.

Usage:
    python tools/dynamics_lab/build_web.py          # uses existing data/t1_analysis.json (or runs analyze.py)
    python tools/dynamics_lab/build_web.py --fresh  # forces fresh 300k MC analysis before building
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .analyze import OUT_JSON, run_all
except ImportError:
    from analyze import OUT_JSON, run_all

LAB_DIR = Path(__file__).resolve().parent
HTML_OUT = LAB_DIR / "t1_dynamics_lab.html"

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Booster T1 运动学与动力学姿态实验室</title>
<style>
  :root, [data-theme="dark"] {
    --bg: #0b1120;
    --card: #111827;
    --secondary: #1e293b;
    --foreground: #f1f5f9;
    --muted-foreground: #94a3b8;
    --border: rgba(148, 163, 184, 0.22);
    --primary: #3b82f6;
    --primary-foreground: #ffffff;
    --success: #22c55e;
    --warning: #f59e0b;
    --destructive: #ef4444;
    --info: #38bdf8;
    --radius: 10px;
    --font-sans: system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  [data-theme="light"] {
    --bg: #f8fafc;
    --card: #ffffff;
    --secondary: #f1f5f9;
    --foreground: #0f172a;
    --muted-foreground: #475569;
    --border: rgba(15, 23, 42, 0.14);
    --primary: #2563eb;
    --primary-foreground: #ffffff;
    --success: #16a34a;
    --warning: #d97706;
    --destructive: #dc2626;
    --info: #0284c7;
  }
  *, *::before, *::after { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--foreground);
    font-family: var(--font-sans);
    font-size: 13px;
    line-height: 1.48;
  }
  .page {
    max-width: 1120px;
    margin: 0 auto;
    padding: 16px 18px 28px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }
  .brand h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
  .brand p { margin: 2px 0 0; font-size: 12px; color: var(--muted-foreground); }
  .top-actions { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }

  .tabs { display: flex; gap: 6px; flex-wrap: wrap; }
  .tab-btn {
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--muted-foreground);
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 12.5px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .tab-btn:hover { color: var(--foreground); border-color: var(--primary); }
  .tab-btn.active {
    background: var(--primary);
    color: var(--primary-foreground);
    border-color: var(--primary);
  }

  .panel { display: none; flex-direction: column; gap: 12px; }
  .panel.active { display: flex; }

  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px;
  }
  .card-title {
    font-size: 13.5px;
    font-weight: 600;
    margin: 0 0 8px 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }
  .sub { font-size: 11.5px; color: var(--muted-foreground); font-weight: 400; }

  .preset-bar { display: flex; flex-wrap: wrap; gap: 6px; }
  .pill {
    border: 1px solid var(--border);
    background: var(--secondary);
    color: var(--foreground);
    padding: 5px 10px;
    border-radius: 999px;
    font-size: 11.5px;
    cursor: pointer;
    transition: all 0.12s ease;
  }
  .pill:hover { border-color: var(--primary); }
  .pill.active { background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); font-weight: 600; }
  .pill.trap { border-color: rgba(239,68,68,0.5); }
  .pill.forehand { border-color: rgba(34,197,94,0.45); }

  .pose-desc {
    font-size: 12px;
    color: var(--muted-foreground);
    padding: 8px 11px;
    background: var(--secondary);
    border-left: 3px solid var(--primary);
    border-radius: 5px;
    margin-top: 8px;
  }

  .sim-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.3fr) minmax(0, 1fr);
    gap: 12px;
  }
  @media (max-width: 780px) { .sim-grid { grid-template-columns: 1fr; } }

  .viewport-wrap {
    position: relative;
    background: var(--secondary);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
  }
  canvas#view3d { width: 100%; height: 470px; display: block; cursor: grab; touch-action: none; }
  canvas#view3d:active { cursor: grabbing; }
  .cam-bar { position: absolute; top: 8px; left: 8px; display: flex; gap: 4px; flex-wrap: wrap; }
  .cam-btn, .sm-btn {
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--foreground);
    font-size: 11px;
    padding: 4px 8px;
    border-radius: 6px;
    cursor: pointer;
  }
  .cam-btn:hover, .sm-btn:hover { border-color: var(--primary); }
  .legend-overlay {
    position: absolute; bottom: 8px; left: 8px; right: 8px;
    display: flex; justify-content: space-between; align-items: flex-end;
    pointer-events: none; font-size: 11px; color: var(--muted-foreground); gap: 8px; flex-wrap: wrap;
  }
  .legend-pills { display: flex; gap: 8px; flex-wrap: wrap; }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }

  .kpi-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; margin-bottom: 10px; }
  .kpi { background: var(--secondary); border: 1px solid var(--border); border-radius: 7px; padding: 6px 9px; }
  .kpi-label { font-size: 10.5px; color: var(--muted-foreground); }
  .kpi-val { font-family: var(--font-mono); font-size: 12px; font-weight: 600; margin-top: 2px; }
  .ok { color: var(--success); }
  .warn { color: var(--warning); }
  .bad { color: var(--destructive); }

  .slider-list { display: flex; flex-direction: column; gap: 6px; }
  .srow { display: grid; grid-template-columns: 104px 1fr 54px; align-items: center; gap: 6px; font-size: 11.5px; }
  .srow label { color: var(--muted-foreground); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .srow input[type=range] { width: 100%; accent-color: var(--primary); cursor: pointer; }
  .srow .sval { font-family: var(--font-mono); font-size: 11px; text-align: right; }

  .tbar-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px 12px; margin-top: 10px; }
  .tbar-item { display: flex; flex-direction: column; gap: 2px; }
  .tbar-head { display: flex; justify-content: space-between; font-size: 10.5px; color: var(--muted-foreground); }
  .tbar-head span:last-child { font-family: var(--font-mono); color: var(--foreground); }
  .tbar-track { height: 6px; border-radius: 3px; background: var(--secondary); overflow: hidden; }
  .tbar-fill { height: 100%; border-radius: 3px; transition: width 0.12s ease; }

  .export-bar { display: flex; gap: 6px; margin-top: 10px; flex-wrap: wrap; align-items: center; }
  .toast { font-size: 11px; color: var(--success); }

  .two-col { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
  @media (max-width: 720px) { .two-col { grid-template-columns: 1fr; } }
  canvas.ws-canvas { width: 100%; height: 300px; display: block; border-radius: 6px; }
  canvas.chart-cv { width: 100%; height: 225px; display: block; }
  .chip-row { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }
  .chip {
    font-family: var(--font-mono); font-size: 11.5px; padding: 4px 9px;
    border-radius: 6px; background: var(--secondary); border: 1px solid var(--border);
  }
  .callout {
    padding: 10px 12px; border-radius: 7px; background: var(--secondary);
    border-left: 3px solid var(--warning); font-size: 12px; line-height: 1.55;
  }
  table.diag-tbl { width: 100%; border-collapse: collapse; font-size: 11.5px; font-family: var(--font-mono); }
  table.diag-tbl th, table.diag-tbl td { padding: 5px 8px; border-bottom: 1px solid var(--border); text-align: right; }
  table.diag-tbl th:first-child, table.diag-tbl td:first-child { text-align: left; font-family: var(--font-sans); }
</style>
</head>
<body>
<div class="page">
  <div class="topbar">
    <div class="brand">
      <h1>Booster T1 运动学与动力学姿态实验室 (Dynamics Lab)</h1>
      <p>数据源: robots/T1/T1_23dof.urdf + booster.py / actuator.py (31.83 kg · 23 DOF · 4 Hz 过阻尼 PD)</p>
    </div>
    <div class="top-actions">
      <button class="sm-btn" id="btnTheme">切换浅/深色</button>
    </div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" data-tab="sim">1. 交互式 3D 姿态定义与静力学</button>
    <button class="tab-btn" data-tab="cliff">2. Stage 2 正手抬臂引拍悬崖诊断</button>
    <button class="tab-btn" data-tab="ws">3. 正手 vs 反手真实可达空间</button>
    <button class="tab-btn" data-tab="dyn">4. 蹲起力矩 / 电机拐点 / 起跳与倾角边界</button>
  </div>

  <!-- TAB 1: Interactive 3D Simulator -->
  <div class="panel active" id="panel-sim">
    <div class="card">
      <div class="card-title">
        <span>动作库预设 (tools/dynamics_lab/poses.json)</span>
        <span class="sub">先在这里把目标动作的几何和力矩看清，再定奖励函数 · 拖拽画布 360° 旋转</span>
      </div>
      <div class="preset-bar" id="presetBar"></div>
      <div class="pose-desc" id="poseDesc"></div>
    </div>

    <div class="sim-grid">
      <div class="viewport-wrap">
        <canvas id="view3d"></canvas>
        <div class="cam-bar">
          <button class="cam-btn" data-cam="iso">斜45°</button>
          <button class="cam-btn" data-cam="front">正面(看网)</button>
          <button class="cam-btn" data-cam="side">右侧面</button>
          <button class="cam-btn" data-cam="top">俯视(CoM)</button>
        </div>
        <div class="legend-overlay">
          <div class="legend-pills">
            <span><i class="dot" style="background:#22c55e"></i>正手 +X</span>
            <span><i class="dot" style="background:#ef4444"></i>反手 -X</span>
            <span><i class="dot" style="background:#f59e0b"></i>质心 CoM</span>
            <span><i class="dot" style="background:#38bdf8"></i>甜区 Sweet</span>
          </div>
          <span>球网 1.52m · 发球限 1.15m · 跌倒 0.40m</span>
        </div>
      </div>

      <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
        <div>
          <div class="kpi-grid">
            <div class="kpi">
              <div class="kpi-label">骨盆 root_z / 拍尖 tip_z</div>
              <div class="kpi-val" id="kpiHeight">-</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">握把 grip_z / 肘 elbow_z</div>
              <div class="kpi-val" id="kpiArmH">-</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">甜区 (x, y, z) m</div>
              <div class="kpi-val" id="kpiSweet">-</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">正手 +X 朝网 nx / 仰角</div>
              <div class="kpi-val" id="kpiFace">-</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">静平衡 CoM 余量 (前/侧)</div>
              <div class="kpi-val" id="kpiCom">-</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">过网/软限位状态</div>
              <div class="kpi-val" id="kpiStatus">-</div>
            </div>
          </div>

          <div class="slider-list" id="sliderList"></div>
        </div>

        <div>
          <div class="tbar-grid" id="torqueBars"></div>
          <div class="export-bar">
            <button class="sm-btn" id="btnCopyJson">复制当前姿态 JSON</button>
            <button class="sm-btn" id="btnCopyPy">复制 Python 字典</button>
            <span class="toast" id="copyToast"></span>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2: Stage 2 Forehand Lift Cliff Diagnostic -->
  <div class="panel" id="panel-cliff">
    <div class="card">
      <div class="card-title">
        <span>为什么 Stage 2 必须先“挑臂引拍”？—— 基于 30 万采样与梯度上升的定量证明</span>
        <span class="sub">对比目标: 右侧中位来球 (0.35, -0.40, 1.05), 目标法向仰角 +38.2°</span>
      </div>
      <div class="chip-row" id="cliffChips"></div>
      <div class="two-col">
        <div>
          <div class="sub" style="margin-bottom:4px;font-weight:600;">不同大臂上抬角度(ShPitch)下，正手朝网姿态的“朝下扣 vs 朝上过网”比例</div>
          <canvas class="chart-cv" id="cvLiftBuckets"></canvas>
        </div>
        <div>
          <div class="sub" style="margin-bottom:4px;font-weight:600;">默认垂手(DEFAULT_Q)处 racket_target 梯度 vs 真实合法正手需求方向</div>
          <canvas class="chart-cv" id="cvGradCliff"></canvas>
        </div>
      </div>
      <div class="callout" style="margin-top:10px;" id="cliffTakeaway"></div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>中位正手过网流形特征表（可直接用于定义引拍阶段奖励 / 预备姿态）</span>
      </div>
      <table class="diag-tbl" id="manifoldTable"></table>
    </div>
  </div>

  <!-- TAB 3: Workspace Heatmaps -->
  <div class="panel" id="panel-ws">
    <div class="card">
      <div class="card-title">
        <span>右臂 + 球拍真实工作空间切片（默认站高 0.68 m，已剔除自碰撞与触地）</span>
        <div class="preset-bar">
          <button class="pill active" id="btnWaistOn">扭腰 Waist ±90°</button>
          <button class="pill" id="btnWaistOff">锁腰 Waist = 0°</button>
          <button class="pill active" id="btnViewYZ">正面 Y-Z 切片</button>
          <button class="pill" id="btnViewXZ">侧面 X-Z 切片</button>
        </div>
      </div>
      <div class="chip-row" id="wsStatRow"></div>
      <div class="two-col">
        <div>
          <div class="sub" style="margin-bottom:4px;font-weight:600;color:var(--success);">正手面 (+X 朝网, nx ≥ 0.45) 可达密度</div>
          <canvas class="ws-canvas" id="wsFH"></canvas>
        </div>
        <div>
          <div class="sub" style="margin-bottom:4px;font-weight:600;color:var(--destructive);">反手面 (-X 朝网, -nx ≥ 0.45) 可达密度</div>
          <canvas class="ws-canvas" id="wsBH"></canvas>
        </div>
      </div>
      <div class="sub" style="margin-top:8px;">
        正面 Y-Z 视图为机器人第一人称视角（<b>左侧 y&gt;0 在左，右侧 y&lt;0 在右</b>）。注意如果策略退化为纯反手，相当于白白放弃右半侧大片绿色高密度进攻区，被迫把整个人横移到球右侧再回拉。
      </div>
    </div>
  </div>

  <!-- TAB 4: Lower-body & Actuator Dynamics -->
  <div class="panel" id="panel-dyn">
    <div class="two-col">
      <div class="card">
        <div class="card-title"><span>下蹲深度 vs 静态重力力矩占比</span><span class="sub">平脚双支撑静平衡</span></div>
        <canvas class="chart-cv" id="cvSquat"></canvas>
      </div>
      <div class="card">
        <div class="card-title"><span>电机力矩-转速拐点 (仿真真实参数)</span><span class="sub">过拐点即线性掉力矩</span></div>
        <canvas class="chart-cv" id="cvMotor"></canvas>
      </div>
      <div class="card">
        <div class="card-title"><span>PD 超调倍数 vs 起跳净抬升上限</span><span class="sub">4Hz 过阻尼 + 25ms 延迟</span></div>
        <canvas class="chart-cv" id="cvJump"></canvas>
      </div>
      <div class="card">
        <div class="card-title"><span>冲刺加速度必选前倾角 vs 门控冲突</span><span class="sub">θ = arctan(a/g)</span></div>
        <canvas class="chart-cv" id="cvLean"></canvas>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = __EMBED_JSON__;
const G = 9.81;

function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

// Theme toggle
document.getElementById("btnTheme").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
  redrawAll();
});

// --- Math helpers ---
function rpyToMat(rpy) {
  const [r, p, y] = rpy;
  const cr = Math.cos(r), sr = Math.sin(r);
  const cp = Math.cos(p), sp = Math.sin(p);
  const cy = Math.cos(y), sy = Math.sin(y);
  return [
    [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
    [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
    [-sp,   cp*sr,            cp*cr]
  ];
}
function rotAxis(axis, ang) {
  const n = Math.hypot(axis[0], axis[1], axis[2]) || 1;
  const x = axis[0]/n, y = axis[1]/n, z = axis[2]/n;
  const s = Math.sin(ang), c = Math.cos(ang), t = 1 - c;
  return [
    [t*x*x + c,   t*x*y - s*z, t*x*z + s*y],
    [t*x*y + s*z, t*y*y + c,   t*y*z - s*x],
    [t*x*z - s*y, t*y*z + s*x, t*z*z + c]
  ];
}
function matMul(A, B) {
  const C = [[0,0,0],[0,0,0],[0,0,0]];
  for (let i=0;i<3;i++) for (let j=0;j<3;j++) C[i][j] = A[i][0]*B[0][j] + A[i][1]*B[1][j] + A[i][2]*B[2][j];
  return C;
}
function matVec(R, v) {
  return [
    R[0][0]*v[0] + R[0][1]*v[1] + R[0][2]*v[2],
    R[1][0]*v[0] + R[1][1]*v[1] + R[1][2]*v[2],
    R[2][0]*v[0] + R[2][1]*v[1] + R[2][2]*v[2]
  ];
}
function add3(a, b) { return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]; }
function sub3(a, b) { return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
function scale3(a, s) { return [a[0]*s, a[1]*s, a[2]*s]; }
function dot3(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
function cross3(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }

const SOLE_CORNERS = [
  [0.0101079 - 0.112434, -0.05, -0.0432508],
  [0.0101079 - 0.112434,  0.05, -0.0432508],
  [0.0101079 + 0.112434,  0.05, -0.0432508],
  [0.0101079 + 0.112434, -0.05, -0.0432508],
];

const CHILDREN = {};
for (const lname of Object.keys(DATA.urdf.links)) CHILDREN[lname] = [];
for (const j of DATA.urdf.joints) CHILDREN[j.parent].push(j);
const SUBTREE = {};
function getSubtree(link) {
  if (SUBTREE[link]) return SUBTREE[link];
  const arr = [link];
  for (const j of (CHILDREN[link] || [])) arr.push(...getSubtree(j.child));
  SUBTREE[link] = arr;
  return arr;
}
for (const lname of Object.keys(DATA.urdf.links)) getSubtree(lname);
const JOINT_META = {};
for (const j of DATA.urdf.joints) JOINT_META[j.name] = j;

function solveFK(qMap, rootRpy, zLift) {
  function runAt(rootZ) {
    const R0 = rpyToMat(rootRpy);
    const poses = { Trunk: { R: R0, p: [0, 0, rootZ] } };
    const jWorld = {};
    for (const j of DATA.urdf.joints) {
      const par = poses[j.parent];
      const pj = add3(par.p, matVec(par.R, j.xyz));
      const Rpre = matMul(par.R, rpyToMat(j.rpy));
      let Rj = Rpre;
      if (j.type === "revolute") {
        const ang = qMap[j.name] || 0;
        const axW = matVec(Rpre, j.axis);
        Rj = matMul(Rpre, rotAxis(j.axis, ang));
        jWorld[j.name] = { p: pj, axis: axW, meta: j };
      }
      poses[j.child] = { R: Rj, p: pj };
    }
    return { poses, jWorld };
  }
  const tmp = runAt(0);
  let minZ = 1e9;
  for (const foot of ["left_foot_link", "right_foot_link"]) {
    const f = tmp.poses[foot];
    for (const c of SOLE_CORNERS) {
      const w = add3(f.p, matVec(f.R, c));
      if (w[2] < minZ) minZ = w[2];
    }
  }
  const rootZ = -minZ + (zLift || 0);
  const { poses, jWorld } = runAt(rootZ);

  let mTot = 0, cx = 0, cy = 0, cz = 0;
  const linkCom = {};
  for (const [ln, info] of Object.entries(DATA.urdf.links)) {
    const lp = poses[ln];
    const cw = add3(lp.p, matVec(lp.R, info.com));
    linkCom[ln] = cw;
    mTot += info.mass;
    cx += info.mass * cw[0]; cy += info.mass * cw[1]; cz += info.mass * cw[2];
  }
  const com = [cx/mTot, cy/mTot, cz/mTot];

  const lPts = SOLE_CORNERS.map(c => add3(poses.left_foot_link.p, matVec(poses.left_foot_link.R, c)));
  const rPts = SOLE_CORNERS.map(c => add3(poses.right_foot_link.p, matVec(poses.right_foot_link.R, c)));
  const lOn = Math.min(...lPts.map(p => p[2])) < 0.03;
  const rOn = Math.min(...rPts.map(p => p[2])) < 0.03;

  const gPts = [];
  if (lOn) gPts.push(...lPts);
  if (rOn) gPts.push(...rPts);
  const supPts = gPts.length ? gPts : [...lPts, ...rPts];
  const supXmin = Math.min(...supPts.map(p => p[0])), supXmax = Math.max(...supPts.map(p => p[0]));
  const supYmin = Math.min(...supPts.map(p => p[1])), supYmax = Math.max(...supPts.map(p => p[1]));
  const marginX = Math.min(com[0] - supXmin, supXmax - com[0]);
  const marginY = Math.min(com[1] - supYmin, supYmax - com[1]);

  let wL = 0.5, wR = 0.5;
  if (lOn && rOn) {
    const ly = lPts.reduce((s,p)=>s+p[1],0)/4, ry = rPts.reduce((s,p)=>s+p[1],0)/4;
    wL = Math.abs(ly - ry) > 1e-4 ? Math.max(0.1, Math.min(0.9, (com[1]-ry)/(ly-ry))) : 0.5;
    wR = 1 - wL;
  } else if (lOn) { wL = 1; wR = 0; } else if (rOn) { wL = 0; wR = 1; }

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const lCop = [
    clamp(com[0], Math.min(...lPts.map(p=>p[0])), Math.max(...lPts.map(p=>p[0]))),
    clamp(com[1], Math.min(...lPts.map(p=>p[1])), Math.max(...lPts.map(p=>p[1]))), 0
  ];
  const rCop = [
    clamp(com[0], Math.min(...rPts.map(p=>p[0])), Math.max(...rPts.map(p=>p[0]))),
    clamp(com[1], Math.min(...rPts.map(p=>p[1])), Math.max(...rPts.map(p=>p[1]))), 0
  ];

  const torques = {};
  for (const jname of ["Left_Knee_Pitch", "Left_Hip_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll", "Right_Shoulder_Pitch", "Right_Elbow_Pitch"]) {
    const jw = jWorld[jname];
    const sub = SUBTREE[jw.meta.child];
    let tg = [0,0,0];
    for (const ln of sub) {
      const m = DATA.urdf.links[ln].mass;
      tg = add3(tg, cross3(sub3(linkCom[ln], jw.p), [0, 0, -m*G]));
    }
    let tgrf = [0,0,0];
    if (lOn || rOn) {
      if (sub.includes("left_foot_link") && wL > 0) tgrf = add3(tgrf, cross3(sub3(lCop, jw.p), [0, 0, wL*mTot*G]));
      if (sub.includes("right_foot_link") && wR > 0) tgrf = add3(tgrf, cross3(sub3(rCop, jw.p), [0, 0, wR*mTot*G]));
    }
    torques[jname] = -dot3(add3(tg, tgrf), jw.axis);
  }

  // Soft limit check
  const softViol = [];
  for (const j of DATA.urdf.joints) {
    if (j.type !== "revolute") continue;
    const v = qMap[j.name] || 0;
    const mid = 0.5*(j.lower + j.upper), half = 0.45*(j.upper - j.lower);
    if (v < mid - half - 1e-3 || v > mid + half + 1e-3) softViol.push(j.name);
  }

  const rk = poses.racket_link;
  const nx = [rk.R[0][0], rk.R[1][0], rk.R[2][0]];
  const ny = [rk.R[0][1], rk.R[1][1], rk.R[2][1]];
  const nz = [rk.R[0][2], rk.R[1][2], rk.R[2][2]];
  const sweet = add3(rk.p, scale3(nz, 0.52));
  const tip = add3(rk.p, scale3(nz, 0.62));

  return {
    rootZ, poses, com, lPts, rPts, lOn, rOn,
    supBox: [supXmin, supXmax, supYmin, supYmax],
    marginX, marginY, torques, sweet, tip, nx, ny, nz,
    grip: rk.p, elbow: poses.AR3.p, softViol
  };
}

// --- Interactive state ---
let currentQ = {};
let currentPitch = 0.0, currentRoll = 0.0, currentLift = 0.0;
let camAz = -0.78, camEl = 0.26, camDist = 2.60;

const SLIDERS = [
  { id: "squat", label: "下蹲屈膝 (°)", min: 0, max: 115, step: 1, val: 23, type: "squat" },
  { id: "pitch", label: "躯干前倾 (°)", min: -12, max: 28, step: 1, val: 0, type: "pitch" },
  { id: "Waist", label: "扭腰 Waist", min: -1.57, max: 1.57, step: 0.02, val: 0, type: "joint" },
  { id: "Right_Shoulder_Pitch", label: "右肩 Pitch", min: -3.29, max: 1.18, step: 0.02, val: 0.2, type: "joint" },
  { id: "Right_Shoulder_Roll", label: "右肩 Roll", min: 0.0, max: 1.57, step: 0.02, val: 1.3, type: "joint" },
  { id: "Right_Elbow_Pitch", label: "右肘 Pitch", min: -2.23, max: 2.23, step: 0.02, val: 0.0, type: "joint" },
  { id: "Right_Elbow_Yaw", label: "右肘 Yaw", min: -1.68, max: 2.14, step: 0.02, val: 0.5, type: "joint" },
  { id: "lift", label: "起跳腾空 (cm)", min: 0, max: 20, step: 1, val: 0, type: "lift" },
];

const sliderEls = {};
const sliderList = document.getElementById("sliderList");
for (const s of SLIDERS) {
  const row = document.createElement("div");
  row.className = "srow";
  row.innerHTML = `<label>${s.label}</label><input type="range" min="${s.min}" max="${s.max}" step="${s.step}" value="${s.val}"><span class="sval">${s.val}</span>`;
  const inp = row.querySelector("input"), valEl = row.querySelector(".sval");
  inp.addEventListener("input", () => {
    const v = parseFloat(inp.value);
    if (s.type === "squat") {
      const qk = v * Math.PI / 180;
      const qa = Math.max(-0.87, Math.min(0.35, -0.52 * qk));
      currentQ.Left_Knee_Pitch = currentQ.Right_Knee_Pitch = qk;
      currentQ.Left_Ankle_Pitch = currentQ.Right_Ankle_Pitch = qa;
      currentQ.Left_Hip_Pitch = currentQ.Right_Hip_Pitch = -currentPitch - qk - qa;
      valEl.textContent = v.toFixed(0) + "°";
    } else if (s.type === "pitch") {
      currentPitch = v * Math.PI / 180;
      const qk = currentQ.Left_Knee_Pitch || 0.4, qa = currentQ.Left_Ankle_Pitch || -0.2;
      currentQ.Left_Hip_Pitch = currentQ.Right_Hip_Pitch = -currentPitch - qk - qa;
      valEl.textContent = v.toFixed(0) + "°";
    } else if (s.type === "lift") {
      currentLift = v / 100;
      valEl.textContent = "+" + v.toFixed(0) + "cm";
    } else {
      currentQ[s.id] = v;
      valEl.textContent = v.toFixed(2);
    }
    document.querySelectorAll("#presetBar .pill").forEach(b => b.classList.remove("active"));
    renderSim();
  });
  sliderList.appendChild(row);
  sliderEls[s.id] = { inp, valEl };
}

function loadPreset(p) {
  currentQ = Object.assign({}, p.q);
  currentRoll = p.root_rpy[0];
  currentPitch = p.root_rpy[1];
  currentLift = p.z_lift || 0;
  document.getElementById("poseDesc").textContent = p.desc;
  document.querySelectorAll("#presetBar .pill").forEach(b => b.classList.toggle("active", b.dataset.id === p.id));

  const kDeg = Math.round(((currentQ.Right_Knee_Pitch || 0.4) * 180) / Math.PI);
  sliderEls.squat.inp.value = kDeg; sliderEls.squat.valEl.textContent = kDeg + "°";
  const pDeg = Math.round((currentPitch * 180) / Math.PI);
  sliderEls.pitch.inp.value = pDeg; sliderEls.pitch.valEl.textContent = pDeg + "°";
  const lCm = Math.round(currentLift * 100);
  sliderEls.lift.inp.value = lCm; sliderEls.lift.valEl.textContent = "+" + lCm + "cm";
  for (const jn of ["Waist", "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw"]) {
    const v = currentQ[jn] || 0;
    sliderEls[jn].inp.value = v; sliderEls[jn].valEl.textContent = v.toFixed(2);
  }
  renderSim();
}

const presetBar = document.getElementById("presetBar");
for (const p of DATA.presets) {
  const b = document.createElement("button");
  b.className = "pill " + (p.category || "");
  b.dataset.id = p.id;
  b.textContent = p.name;
  b.addEventListener("click", () => loadPreset(p));
  presetBar.appendChild(b);
}

// Copy export buttons
function showToast(msg) {
  const t = document.getElementById("copyToast");
  t.textContent = msg;
  setTimeout(() => { if (t.textContent === msg) t.textContent = ""; }, 2200);
}
document.getElementById("btnCopyJson").addEventListener("click", () => {
  const obj = {
    id: "custom_pose",
    name: "自定义动作",
    q: Object.fromEntries(Object.entries(currentQ).map(([k,v]) => [k, Number(v.toFixed(3))])),
    root_rpy: [Number(currentRoll.toFixed(3)), Number(currentPitch.toFixed(3)), 0.0],
    z_lift: Number(currentLift.toFixed(3)),
  };
  navigator.clipboard?.writeText(JSON.stringify(obj, null, 2));
  showToast("已复制 JSON (可直接贴入 poses.json)");
});
document.getElementById("btnCopyPy").addEventListener("click", () => {
  const lines = Object.entries(currentQ).map(([k,v]) => `    "${k}": ${v.toFixed(3)},`).join("\\n");
  navigator.clipboard?.writeText(`POSE_Q = {\\n${lines}\\n}`);
  showToast("已复制 Python 关节角字典");
});

// Camera controls
document.querySelectorAll(".cam-btn").forEach(b => {
  b.addEventListener("click", () => {
    const c = b.dataset.cam;
    if (c === "iso")   { camAz = -0.78; camEl = 0.26; camDist = 2.60; }
    if (c === "front") { camAz = 0.0;   camEl = 0.08; camDist = 2.60; }
    if (c === "side")  { camAz = -1.57; camEl = 0.08; camDist = 2.60; }
    if (c === "top")   { camAz = -1.57; camEl = 1.48; camDist = 2.35; }
    renderSim();
  });
});

const cv3d = document.getElementById("view3d");
let dragging = false, lastX = 0, lastY = 0;
cv3d.addEventListener("pointerdown", e => { dragging = true; lastX = e.clientX; lastY = e.clientY; cv3d.setPointerCapture(e.pointerId); });
cv3d.addEventListener("pointermove", e => {
  if (!dragging) return;
  camAz -= (e.clientX - lastX) * 0.008;
  camEl = Math.max(-0.2, Math.min(1.52, camEl + (e.clientY - lastY) * 0.008));
  lastX = e.clientX; lastY = e.clientY;
  renderSim();
});
cv3d.addEventListener("pointerup", () => { dragging = false; });

function renderSim() {
  const yaw = -(currentQ.Waist || 0);
  const res = solveFK(currentQ, [currentRoll, currentPitch, yaw], currentLift);

  const tipWarn = res.tip[2] < 0.04 ? "bad" : (res.tip[2] < 0.15 ? "warn" : "ok");
  const rzWarn = res.rootZ < 0.42 ? "bad" : "ok";
  document.getElementById("kpiHeight").innerHTML = `<span class="${rzWarn}">${res.rootZ.toFixed(2)}m</span> / <span class="${tipWarn}">${res.tip[2].toFixed(2)}m</span>`;

  const gzCls = res.grip[2] >= 0.75 ? "ok" : "warn";
  document.getElementById("kpiArmH").innerHTML = `<span class="${gzCls}">${res.grip[2].toFixed(2)}m</span> / ${res.elbow[2].toFixed(2)}m`;
  document.getElementById("kpiSweet").textContent = `(${res.sweet[0].toFixed(2)}, ${res.sweet[1].toFixed(2)}, ${res.sweet[2].toFixed(2)})`;

  const fhElev = Math.asin(Math.max(-1, Math.min(1, res.nx[2]))) * 180 / Math.PI;
  const fhCls = res.nx[0] >= 0.5 ? (fhElev >= 0 || res.sweet[2] > 1.45 ? "ok" : "warn") : "bad";
  document.getElementById("kpiFace").innerHTML = `<span class="${fhCls}">nx=${res.nx[0].toFixed(2)}</span> / ${fhElev>=0?"+":""}${fhElev.toFixed(0)}°`;

  const comEl = document.getElementById("kpiCom");
  if (!res.lOn && !res.rOn) {
    comEl.innerHTML = `<span class="warn">双脚腾空</span>`;
  } else {
    const ok = res.marginX >= 0 && res.marginY >= 0;
    comEl.innerHTML = `<span class="${ok ? "ok" : "bad"}">${ok ? "稳" : "失衡"} ${(res.marginX*100).toFixed(1)}/${(res.marginY*100).toFixed(1)}cm</span>`;
  }

  const stEl = document.getElementById("kpiStatus");
  if (res.tip[2] < 0.03) {
    stEl.innerHTML = `<span class="bad">球拍触地!</span>`;
  } else if (res.nx[0] >= 0.35 && fhElev < -5 && res.sweet[2] < 1.35) {
    stEl.innerHTML = `<span class="bad">低位压网(${fhElev.toFixed(0)}°)</span>`;
  } else if (res.softViol.length > 0) {
    stEl.innerHTML = `<span class="warn">超0.9软限(${res.softViol.length})</span>`;
  } else {
    stEl.innerHTML = `<span class="ok">姿态物理安全</span>`;
  }

  const items = [
    ["膝 Knee", Math.abs(res.torques.Left_Knee_Pitch), 130.5],
    ["髋 HipP", Math.abs(res.torques.Left_Hip_Pitch), 98.8],
    ["踝 AnkP", Math.abs(res.torques.Left_Ankle_Pitch), 129.2],
    ["踝侧 AnkR", Math.abs(res.torques.Left_Ankle_Roll), 30.4],
    ["右肩 ShP", Math.abs(res.torques.Right_Shoulder_Pitch), 38.3],
    ["右肘 ElP", Math.abs(res.torques.Right_Elbow_Pitch), 38.3],
  ];
  document.getElementById("torqueBars").innerHTML = items.map(([name, val, lim]) => {
    const pct = Math.min(100, (val / lim) * 100);
    const col = pct > 70 ? "#ef4444" : (pct > 35 ? "#f59e0b" : "#22c55e");
    return `<div class="tbar-item"><div class="tbar-head"><span>${name}</span><span>${val.toFixed(1)}/${lim.toFixed(0)}Nm (${pct.toFixed(0)}%)</span></div><div class="tbar-track"><div class="tbar-fill" style="width:${Math.max(2,pct)}%;background:${col}"></div></div></div>`;
  }).join("");

  // Draw 3D
  const dpr = window.devicePixelRatio || 1;
  const W = cv3d.clientWidth || 500, H = cv3d.clientHeight || 470;
  cv3d.width = Math.round(W * dpr); cv3d.height = Math.round(H * dpr);
  const ctx = cv3d.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const target = [0.10, -0.05, 0.85];
  const eye = [
    target[0] + camDist * Math.cos(camEl) * Math.cos(camAz),
    target[1] + camDist * Math.cos(camEl) * Math.sin(camAz),
    target[2] + camDist * Math.sin(camEl),
  ];
  const fwd = sub3(target, eye);
  const fl = Math.hypot(...fwd); fwd[0]/=fl; fwd[1]/=fl; fwd[2]/=fl;
  const upRef = Math.abs(fwd[2]) > 0.98 ? [1,0,0] : [0,0,1];
  const right = cross3(fwd, upRef);
  const rl = Math.hypot(...right); right[0]/=rl; right[1]/=rl; right[2]/=rl;
  const up = cross3(right, fwd);
  const focal = H * 1.15;

  function proj(pt) {
    const d = sub3(pt, eye);
    const z = dot3(d, fwd);
    if (z < 0.08) return null;
    return [W/2 + (dot3(d, right) / z) * focal, H/2 - (dot3(d, up) / z) * focal, z];
  }

  const colBorder = cssVar("--border", "rgba(148,163,184,0.22)");
  const colFg = cssVar("--foreground", "#f1f5f9");
  const colMuted = cssVar("--muted-foreground", "#94a3b8");

  ctx.strokeStyle = colBorder; ctx.lineWidth = 1;
  for (let g = -1.0; g <= 1.01; g += 0.25) {
    const a1 = proj([g,-1,0]), b1 = proj([g,1,0]);
    if (a1 && b1) { ctx.beginPath(); ctx.moveTo(a1[0],a1[1]); ctx.lineTo(b1[0],b1[1]); ctx.stroke(); }
    const a2 = proj([-1,g,0]), b2 = proj([1,g,0]);
    if (a2 && b2) { ctx.beginPath(); ctx.moveTo(a2[0],a2[1]); ctx.lineTo(b2[0],b2[1]); ctx.stroke(); }
  }
  const netA = proj([0.25,0,0.005]), netB = proj([0.95,0,0.005]);
  if (netA && netB) {
    ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(netA[0],netA[1]); ctx.lineTo(netB[0],netB[1]); ctx.stroke();
    ctx.fillStyle = "#38bdf8"; ctx.font = "11px sans-serif";
    ctx.fillText("球网方向 +X", netB[0]+4, netB[1]+4);
  }
  for (const [hz, col] of [[1.524,"rgba(56,189,248,0.55)"],[1.15,"rgba(245,158,11,0.55)"],[0.40,"rgba(239,68,68,0.45)"]]) {
    const p1 = proj([-0.75,-0.75,hz]), p2 = proj([-0.75,0.75,hz]);
    if (p1 && p2) {
      ctx.save(); ctx.setLineDash([4,4]); ctx.strokeStyle = col; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(p1[0],p1[1]); ctx.lineTo(p2[0],p2[1]); ctx.stroke(); ctx.restore();
    }
  }

  function drawQuad(pts, fill, stroke) {
    const ps = pts.map(proj);
    if (ps.some(p => !p)) return;
    ctx.beginPath(); ctx.moveTo(ps[0][0], ps[0][1]);
    for (let i=1;i<ps.length;i++) ctx.lineTo(ps[i][0], ps[i][1]);
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke(); }
  }
  const [sx0, sx1, sy0, sy1] = res.supBox;
  const supOk = (res.lOn || res.rOn) && res.marginX >= 0 && res.marginY >= 0;
  if (res.lOn || res.rOn) {
    drawQuad([[sx0,sy0,0.002],[sx1,sy0,0.002],[sx1,sy1,0.002],[sx0,sy1,0.002]],
      supOk ? "rgba(34,197,94,0.14)" : "rgba(239,68,68,0.18)",
      supOk ? "rgba(34,197,94,0.65)" : "rgba(239,68,68,0.85)");
  }
  drawQuad(res.lPts, res.lOn ? "rgba(99,102,241,0.45)" : "rgba(148,163,184,0.2)", "#818cf8");
  drawQuad(res.rPts, res.rOn ? "rgba(99,102,241,0.45)" : "rgba(148,163,184,0.2)", "#818cf8");

  const comP = proj(res.com), comG = proj([res.com[0], res.com[1], 0.004]);
  if (comP && comG) {
    ctx.save(); ctx.setLineDash([3,3]); ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(comP[0],comP[1]); ctx.lineTo(comG[0],comG[1]); ctx.stroke(); ctx.restore();
    ctx.fillStyle = "#f59e0b";
    ctx.beginPath(); ctx.arc(comG[0],comG[1],5,0,Math.PI*2); ctx.fill();
    ctx.beginPath(); ctx.arc(comP[0],comP[1],4,0,Math.PI*2); ctx.fill();
  }

  function seg(pA, pB, color, w) {
    const a = proj(pA), b = proj(pB);
    if (!a || !b) return;
    ctx.strokeStyle = color; ctx.lineWidth = w; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]); ctx.stroke();
  }
  const P = res.poses;
  const chestTop = add3(P.Trunk.p, matVec(P.Trunk.R, [0.06, 0, 0.24]));
  seg(P.Waist.p, chestTop, colFg, 9);
  seg(P.AL1.p, P.AR1.p, colFg, 7);
  seg(P.Hip_Pitch_Left.p, P.Hip_Pitch_Right.p, colFg, 6);

  const headCenter = add3(P.H2.p, matVec(P.H2.R, [0.01, 0, 0.11]));
  seg(chestTop, headCenter, colMuted, 4);
  const hp = proj(headCenter);
  if (hp) { ctx.fillStyle = colFg; ctx.beginPath(); ctx.arc(hp[0],hp[1],Math.max(7,26/hp[2]),0,Math.PI*2); ctx.fill(); }

  for (const [side, col] of [["Left","#60a5fa"],["Right","#818cf8"]]) {
    seg(P["Hip_Pitch_"+side].p, P["Shank_"+side].p, col, 6);
    seg(P["Shank_"+side].p, P["Ankle_Cross_"+side].p, col, 5.5);
    seg(P["Ankle_Cross_"+side].p, P[side.toLowerCase()+"_foot_link"].p, col, 4);
  }
  const lhEnd = add3(P.left_hand_link.p, matVec(P.left_hand_link.R, [0, 0.19, 0]));
  seg(P.AL1.p, P.AL3.p, "#94a3b8", 4.5);
  seg(P.AL3.p, P.left_hand_link.p, "#94a3b8", 4.2);
  seg(P.left_hand_link.p, lhEnd, "#94a3b8", 3.5);

  seg(P.AR1.p, P.AR3.p, "#fb923c", 5);
  seg(P.AR3.p, P.right_hand_link.p, "#fb923c", 4.5);
  seg(P.right_hand_link.p, res.grip, "#f97316", 4);

  const headBase = add3(res.grip, scale3(res.nz, 0.42));
  seg(res.grip, headBase, "#cbd5e1", 2.5);
  const headPts = [];
  for (let i=0;i<24;i++) {
    const th = (i / 24) * Math.PI * 2;
    headPts.push(add3(res.sweet, add3(scale3(res.ny, 0.075*Math.cos(th)), scale3(res.nz, 0.105*Math.sin(th)))));
  }
  const camSide = dot3(sub3(eye, res.sweet), res.nx) >= 0;
  drawQuad(headPts, camSide ? "rgba(34,197,94,0.38)" : "rgba(239,68,68,0.38)", camSide ? "#22c55e" : "#ef4444");
  seg(add3(res.sweet, scale3(res.ny,-0.07)), add3(res.sweet, scale3(res.ny,0.07)), camSide?"rgba(34,197,94,0.6)":"rgba(239,68,68,0.6)", 1);
  seg(add3(res.sweet, scale3(res.nz,-0.095)), add3(res.sweet, scale3(res.nz,0.095)), camSide?"rgba(34,197,94,0.6)":"rgba(239,68,68,0.6)", 1);

  const sP = proj(res.sweet);
  const fhTip = proj(add3(res.sweet, scale3(res.nx, 0.25)));
  const bhTip = proj(add3(res.sweet, scale3(res.nx, -0.18)));
  if (sP && fhTip) {
    ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 2.6;
    ctx.beginPath(); ctx.moveTo(sP[0],sP[1]); ctx.lineTo(fhTip[0],fhTip[1]); ctx.stroke();
    ctx.fillStyle = "#22c55e"; ctx.font = "bold 11px sans-serif"; ctx.fillText("+X 正", fhTip[0]+3, fhTip[1]);
  }
  if (sP && bhTip) {
    ctx.strokeStyle = "#ef4444"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(sP[0],sP[1]); ctx.lineTo(bhTip[0],bhTip[1]); ctx.stroke();
  }
  if (sP) { ctx.fillStyle = "#38bdf8"; ctx.beginPath(); ctx.arc(sP[0],sP[1],4.5,0,Math.PI*2); ctx.fill(); }
}

// --- TAB 2: Forehand Cliff ---
function initCanvas(id, defH) {
  const cv = document.getElementById(id);
  const dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth || 400, H = cv.clientHeight || defH || 225;
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  const ctx = cv.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);
  return { ctx, W, H };
}

function drawCliffPanel() {
  const fc = DATA.forehand_cliff;
  const trap = fc.local_ascent_trap;
  const gm = fc.good_manifold;

  document.getElementById("cliffChips").innerHTML = `
    <span class="chip">DEFAULT_Q 正手初始仰角: <b class="bad">${fc.default_fh_elev_deg}° (朝下)</b></span>
    <span class="chip">DEFAULT_Q 反手初始仰角: <b class="ok">+${fc.default_bh_elev_deg}° (天生朝上)</b></span>
    <span class="chip">起点得分 正 vs 反: <b>${fc.default_fh_score} vs ${fc.default_bh_score}</b></span>
    <span class="chip">局部梯度卡死: <b class="bad">score=${trap.score}, dist=${trap.dist_m}m (ShRoll=1.58)</b></span>
  `;

  document.getElementById("cliffTakeaway").innerHTML = `
    <b>动力学悬崖根因：</b>在 Stage 1 默认垂手站姿下，正手拍面 +X 天然朝向左下方 (<b>${fc.default_fh_elev_deg}°</b>)，反手拍面 -X 天然朝上 (<b>+${fc.default_bh_elev_deg}°</b>)。
    若手臂不先挑起 (ShPitch ≥ -0.3)，强行朝网的正手姿态中 <b>${fc.lift_buckets[0].down_pct}% 拍面朝下压网</b>，仅 <b>${fc.lift_buckets[0].up15_pct}%</b> 能挑过网！
    更致命的是：直接对当前 <code>racket_target_score</code> 做局部梯度爬升，在默认位姿处对 <b>ShRoll</b> 与 <b>Waist</b> 的梯度符号都与真实正手流形<b>相反</b>，会把右臂锁死在体侧下方 (dist=${trap.dist_m}m)，而反手只需极小微动就能拿到更高初始分，导致策略滑向反手替代解。
  `;

  // Chart 1: Lift Buckets
  {
    const { ctx, W, H } = initCanvas("cvLiftBuckets", 225);
    const pad = { l: 38, r: 12, t: 22, b: 42 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const bs = fc.lift_buckets;
    const grpW = pw / bs.length;
    const yMap = v => pad.t + ((100 - v) / 100) * ph;

    bs.forEach((b, i) => {
      const gx = pad.l + i * grpW;
      const bw = grpW * 0.30;
      const yD = yMap(b.down_pct), yU = yMap(b.up15_pct);
      ctx.fillStyle = "rgba(239,68,68,0.8)";
      ctx.fillRect(gx + grpW*0.16, yD, bw, pad.t + ph - yD);
      ctx.fillStyle = "rgba(34,197,94,0.85)";
      ctx.fillRect(gx + grpW*0.52, yU, bw, pad.t + ph - yU);

      ctx.fillStyle = cssVar("--foreground", "#f1f5f9");
      ctx.font = "bold 10px monospace";
      ctx.fillText(b.down_pct+"%", gx + grpW*0.14, yD - 4);
      ctx.fillText(b.up15_pct+"%", gx + grpW*0.50, yU - 4);

      const parts = b.label.split("\\n");
      ctx.fillStyle = cssVar("--muted-foreground", "#94a3b8");
      ctx.font = "10px sans-serif";
      ctx.fillText(parts[0], gx + grpW*0.14, H - 22);
      if (parts[1]) ctx.fillText(parts[1], gx + grpW*0.14, H - 9);
    });
    ctx.strokeStyle = cssVar("--border", "#334155"); ctx.strokeRect(pad.l, pad.t, pw, ph);
    ctx.fillStyle = "#ef4444"; ctx.font = "10.5px sans-serif"; ctx.fillText("■ 朝下扣(el<0°)", pad.l+6, 13);
    ctx.fillStyle = "#22c55e"; ctx.fillText("■ 朝上过网(el≥15°)", pad.l+105, 13);
    ctx.fillStyle = cssVar("--muted-foreground", "#94a3b8"); ctx.font = "10px monospace";
    for (const v of [0, 50, 100]) ctx.fillText(v+"%", 4, yMap(v)+3);
  }

  // Chart 2: Gradient sign conflict bars
  {
    const { ctx, W, H } = initCanvas("cvGradCliff", 225);
    const pad = { l: 86, r: 18, t: 22, b: 26 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const jns = ["Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw", "Waist"];
    const lbls = ["右肩 Pitch", "右肩 Roll", "右肘 Pitch", "右肘 Yaw", "扭腰 Waist"];
    const defs = { Right_Shoulder_Pitch: 0.20, Right_Shoulder_Roll: 1.30, Right_Elbow_Pitch: 0.0, Right_Elbow_Yaw: 0.50, Waist: 0.0 };
    const rh = ph / jns.length;
    const midX = pad.l + pw / 2;

    ctx.strokeStyle = cssVar("--border", "#475569");
    ctx.beginPath(); ctx.moveTo(midX, pad.t); ctx.lineTo(midX, pad.t + ph); ctx.stroke();

    jns.forEach((jn, i) => {
      const cy = pad.t + i * rh + rh * 0.5;
      const dqNeed = (gm.p50_q[jn] || 0) - defs[jn];
      const grad = fc.default_grad_fh[jn] || 0;
      const needW = Math.max(-pw*0.45, Math.min(pw*0.45, (dqNeed / 2.0) * (pw * 0.45)));
      const gradW = Math.max(-pw*0.45, Math.min(pw*0.45, (grad / 0.07) * (pw * 0.45)));
      const conflict = dqNeed * grad < -0.002;

      ctx.fillStyle = "rgba(34,197,94,0.85)";
      ctx.fillRect(needW >= 0 ? midX : midX + needW, cy - 10, Math.abs(needW), 8);
      ctx.fillStyle = conflict ? "rgba(239,68,68,0.9)" : "rgba(56,189,248,0.85)";
      ctx.fillRect(gradW >= 0 ? midX : midX + gradW, cy + 1, Math.abs(gradW), 8);

      ctx.fillStyle = conflict ? "#ef4444" : cssVar("--foreground", "#f1f5f9");
      ctx.font = (conflict ? "bold " : "") + "11px sans-serif";
      ctx.fillText(lbls[i] + (conflict ? " ⚠反向" : ""), 4, cy + 4);
    });
    ctx.strokeStyle = cssVar("--border", "#334155"); ctx.strokeRect(pad.l, pad.t, pw, ph);
    ctx.fillStyle = "#22c55e"; ctx.font = "10.5px sans-serif"; ctx.fillText("■ 合法正手所需 Δq", pad.l+4, 13);
    ctx.fillStyle = "#ef4444"; ctx.fillText("■ 当前梯度方向(红=反向推入悬崖)", pad.l+118, 13);
  }

  // Table
  const defs = { Right_Shoulder_Pitch: 0.20, Right_Shoulder_Roll: 1.30, Right_Elbow_Pitch: 0.0, Right_Elbow_Yaw: 0.50, Waist: 0.0 };
  const rows = [
    ["关节 / 物理特征", "默认垂手", "局部梯度卡死点", "合法正手中位流形 (P50)", "动作设计含义"],
    ["右肩 Pitch (rad)", "+0.20", trap.q.Right_Shoulder_Pitch.toFixed(2), gm.p50_q.Right_Shoulder_Pitch.toFixed(2), "必须往前上方抬起大臂(负向)"],
    ["右肩 Roll (rad)", "+1.30", trap.q.Right_Shoulder_Roll.toFixed(2)+" (撞限!)", gm.p50_q.Right_Shoulder_Roll.toFixed(2), "梯度反向往下压，引拍需外展抬离体侧"],
    ["右肘 Pitch (rad)", "0.00", trap.q.Right_Elbow_Pitch.toFixed(2), gm.p50_q.Right_Elbow_Pitch.toFixed(2), "核心翻拍关节！大幅负向翻肘才能朝上过网"],
    ["右肘 Yaw (rad)", "+0.50", trap.q.Right_Elbow_Yaw.toFixed(2), gm.p50_q.Right_Elbow_Yaw.toFixed(2), "拍面内横扫调位置(对法向拍速贡献=0)"],
    ["扭腰 Waist (rad)", "0.00", trap.q.Waist.toFixed(2)+" (反拧!)", gm.p50_q.Waist.toFixed(2), "必须向右拧腰蓄力(负值)，梯度却推向左拧"],
    ["握把高度 grip_z (m)", "0.50", "-", gm.p50_grip_z.toFixed(2), "先把握把挑高 ≥ 0.78m 即可避开低位压网区"],
  ];
  document.getElementById("manifoldTable").innerHTML =
    "<thead><tr>" + rows[0].map(c => `<th>${c}</th>`).join("") + "</tr></thead><tbody>" +
    rows.slice(1).map(r => "<tr>" + r.map(c => `<td>${c}</td>`).join("") + "</tr>").join("") + "</tbody>";
}

// --- TAB 3: Workspace Heatmaps ---
let wsUseWaist = true, wsPlane = "yz";
document.getElementById("btnWaistOn").addEventListener("click", () => { wsUseWaist = true; syncWsBtns(); drawWorkspaces(); });
document.getElementById("btnWaistOff").addEventListener("click", () => { wsUseWaist = false; syncWsBtns(); drawWorkspaces(); });
document.getElementById("btnViewYZ").addEventListener("click", () => { wsPlane = "yz"; syncWsBtns(); drawWorkspaces(); });
document.getElementById("btnViewXZ").addEventListener("click", () => { wsPlane = "xz"; syncWsBtns(); drawWorkspaces(); });
function syncWsBtns() {
  document.getElementById("btnWaistOn").classList.toggle("active", wsUseWaist);
  document.getElementById("btnWaistOff").classList.toggle("active", !wsUseWaist);
  document.getElementById("btnViewYZ").classList.toggle("active", wsPlane === "yz");
  document.getElementById("btnViewXZ").classList.toggle("active", wsPlane === "xz");
}

function drawHeatmap(canvasId, grid, rgb, plane) {
  const { ctx, W, H } = initCanvas(canvasId, 300);
  const pad = { l: 38, r: 12, t: 12, b: 28 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const nx = grid.length, nz = grid[0].length;
  const cw = pw / nx, ch = ph / nz;

  ctx.fillStyle = cssVar("--secondary", "#1e293b");
  ctx.fillRect(pad.l, pad.t, pw, ph);

  for (let ix = 0; ix < nx; ix++) {
    for (let iz = 0; iz < nz; iz++) {
      const v = grid[ix][iz];
      if (v <= 0) continue;
      ctx.fillStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${(0.08 + 0.85*(v/100)).toFixed(2)})`;
      const x = plane === "yz" ? pad.l + (nx - 1 - ix) * cw : pad.l + ix * cw;
      const y = pad.t + (nz - 1 - iz) * ch;
      ctx.fillRect(x, y, cw + 0.6, ch + 0.6);
    }
  }
  const zToY = zv => pad.t + ((1.95 - zv) / 1.95) * ph;
  const hToX = plane === "yz"
    ? yv => pad.l + ((1.1 - yv) / 2.2) * pw
    : xv => pad.l + ((xv + 0.7) / 1.75) * pw;

  if (plane === "yz") {
    ctx.fillStyle = "rgba(148,163,184,0.12)";
    ctx.fillRect(hToX(0.15), pad.t, hToX(-0.15) - hToX(0.15), ph);
    ctx.strokeStyle = cssVar("--foreground", "#cbd5e1"); ctx.globalAlpha = 0.45; ctx.lineWidth = 1.6;
    ctx.strokeRect(hToX(0.10), zToY(0.92), hToX(-0.10) - hToX(0.10), zToY(0.56) - zToY(0.92));
    ctx.beginPath(); ctx.arc(hToX(0), zToY(1.06), 7, 0, Math.PI*2); ctx.stroke();
    ctx.globalAlpha = 1.0;
  } else {
    ctx.strokeStyle = cssVar("--foreground", "#cbd5e1"); ctx.globalAlpha = 0.45; ctx.lineWidth = 1.6;
    ctx.strokeRect(hToX(-0.03), zToY(0.92), hToX(0.15) - hToX(-0.03), zToY(0.56) - zToY(0.92));
    ctx.beginPath(); ctx.arc(hToX(0.07), zToY(1.06), 7, 0, Math.PI*2); ctx.stroke();
    ctx.globalAlpha = 1.0;
  }

  ctx.font = "10px monospace";
  for (const [zv, lbl, col] of [[1.80,"站立极限 1.80m","#a78bfa"],[1.524,"球网 1.52m","#38bdf8"],[1.40,"预览上限 1.40m","#94a3b8"],[1.15,"发球限 1.15m","#f59e0b"]]) {
    const yy = zToY(zv);
    ctx.save(); ctx.setLineDash([3,3]); ctx.strokeStyle = col;
    ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(pad.l+pw, yy); ctx.stroke(); ctx.restore();
    ctx.fillStyle = col; ctx.fillText(lbl, pad.l + 4, yy - 3);
  }

  ctx.fillStyle = cssVar("--muted-foreground", "#94a3b8");
  for (const zv of [0, 0.5, 1.0, 1.5]) ctx.fillText(zv.toFixed(1)+"m", 4, zToY(zv) + 3);
  const xTicks = plane === "yz"
    ? [[1.0,"左+1m"],[0.5,"+0.5"],[0,"中0"],[-0.5,"-0.5"],[-1.0,"右-1m"]]
    : [[-0.5,"后-0.5"],[0,"身0"],[0.5,"前+0.5"],[1.0,"网前+1m"]];
  for (const [hv, lbl] of xTicks) ctx.fillText(lbl, hToX(hv) - 14, H - 8);
  ctx.strokeStyle = cssVar("--border", "#334155"); ctx.strokeRect(pad.l, pad.t, pw, ph);
}

function drawWorkspaces() {
  const key = wsUseWaist ? "with_waist" : "no_waist";
  const st = DATA.ws_stats[key];
  const gr = DATA.ws_grid[key];
  document.getElementById("wsStatRow").innerHTML = `
    <span class="chip">左侧极限: <b>+${Math.max(st.fh_y_range[1], st.bh_y_range[1]).toFixed(2)} m</b></span>
    <span class="chip">右侧极限: <b>${Math.min(st.fh_y_range[0], st.bh_y_range[0]).toFixed(2)} m</b></span>
    <span class="chip">站立最高甜区: <b>${st.sweet_z_max.toFixed(2)} m</b></span>
    <span class="chip">高位(≥1.4m) 正/反: <b>${st.fh_high_pct}% / ${st.bh_high_pct}%</b></span>
  `;
  drawHeatmap("wsFH", wsPlane === "yz" ? gr.fh_yz : gr.fh_xz, [34, 197, 94], wsPlane);
  drawHeatmap("wsBH", wsPlane === "yz" ? gr.bh_yz : gr.bh_xz, [239, 68, 68], wsPlane);
}

// --- TAB 4: Dynamics Charts ---
function drawDynamicsCharts() {
  const colMuted = cssVar("--muted-foreground", "#94a3b8");
  const colBorder = cssVar("--border", "rgba(148,163,184,0.25)");
  const colFg = cssVar("--foreground", "#f1f5f9");

  {
    const { ctx, W, H } = initCanvas("cvSquat", 225);
    const pad = { l: 38, r: 12, t: 16, b: 28 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const xMap = rz => pad.l + ((rz - 0.38) / (0.72 - 0.38)) * pw;
    const yMap = pct => pad.t + ((25 - pct) / 25) * ph;
    ctx.fillStyle = "rgba(34,197,94,0.12)";
    ctx.fillRect(xMap(0.50), pad.t, xMap(0.68) - xMap(0.50), ph);
    ctx.strokeStyle = "#ef4444"; ctx.setLineDash([4,3]);
    ctx.beginPath(); ctx.moveTo(xMap(0.40), pad.t); ctx.lineTo(xMap(0.40), pad.t+ph); ctx.stroke();
    ctx.strokeStyle = "#38bdf8";
    ctx.beginPath(); ctx.moveTo(xMap(0.63), pad.t); ctx.lineTo(xMap(0.63), pad.t+ph); ctx.stroke();
    ctx.setLineDash([]);
    for (const [key, col] of [["tau_knee_pct","#f97316"],["tau_ankle_pct","#38bdf8"],["tau_hip_pct","#a78bfa"]]) {
      ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath();
      DATA.squat_curve.forEach((p, i) => { const x = xMap(p.root_z), y = yMap(p[key]); i===0?ctx.moveTo(x,y):ctx.lineTo(x,y); });
      ctx.stroke();
    }
    ctx.strokeStyle = colBorder; ctx.strokeRect(pad.l, pad.t, pw, ph);
    ctx.fillStyle = colMuted; ctx.font = "10px monospace";
    for (const v of [0, 10, 20]) ctx.fillText(v+"%", 6, yMap(v)+3);
    for (const z of [0.40, 0.50, 0.60, 0.70]) ctx.fillText(z.toFixed(2)+"m", xMap(z)-14, H-8);
    ctx.fillStyle = "#f97316"; ctx.fillText("膝 Knee", pad.l+6, pad.t+12);
    ctx.fillStyle = "#38bdf8"; ctx.fillText("踝 Ankle", pad.l+58, pad.t+12);
    ctx.fillStyle = "#22c55e"; ctx.fillText("推荐弹性带 0.50–0.68m", xMap(0.50)+3, pad.t+ph-6);
  }
  {
    const { ctx, W, H } = initCanvas("cvMotor", 225);
    const pad = { l: 38, r: 12, t: 14, b: 28 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const xMap = v => pad.l + (v / 18) * pw, yMap = t => pad.t + ((140 - t) / 140) * ph;
    const cols = ["#f97316", "#38bdf8", "#a78bfa", "#ef4444", "#22c55e", "#f59e0b"];
    DATA.motors.forEach((m, i) => {
      ctx.strokeStyle = cols[i]; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(xMap(0),yMap(m.tau)); ctx.lineTo(xMap(m.vk),yMap(m.tau)); ctx.lineTo(xMap(m.vm),yMap(0)); ctx.stroke();
      ctx.fillStyle = cols[i]; ctx.beginPath(); ctx.arc(xMap(m.vk),yMap(m.tau),3,0,Math.PI*2); ctx.fill();
      ctx.font = "9.5px sans-serif";
      const ly = pad.t + 10 + i * 14, lx = pad.l + pw - 135;
      ctx.fillRect(lx, ly - 6, 7, 7);
      ctx.fillStyle = colFg;
      ctx.fillText(`${m.name.split(" ")[0]} (${m.tau.toFixed(0)}Nm, k=${m.vk})`, lx + 10, ly);
    });
    ctx.strokeStyle = colBorder; ctx.strokeRect(pad.l, pad.t, pw, ph);
    ctx.fillStyle = colMuted; ctx.font = "10px monospace";
    for (const t of [0, 50, 100, 130]) ctx.fillText(t+"", 6, yMap(t)+3);
    for (const v of [0, 5, 10, 15]) ctx.fillText(v+" rad/s", xMap(v)-12, H-8);
  }
  {
    const { ctx, W, H } = initCanvas("cvJump", 225);
    const pad = { l: 38, r: 14, t: 16, b: 28 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const bw = pw / DATA.jump_curve.length, yMap = cm => pad.t + ((32 - cm) / 32) * ph;
    ctx.fillStyle = "rgba(56,189,248,0.14)";
    ctx.fillRect(pad.l, yMap(16), pw, yMap(12) - yMap(16));
    ctx.fillStyle = "#38bdf8"; ctx.font = "10px sans-serif";
    ctx.fillText("实测 3D 稳定起跳带 (13–15cm)", pad.l+6, yMap(16)-3);
    DATA.jump_curve.forEach((d, i) => {
      const x = pad.l + i * bw + bw * 0.18, w = bw * 0.64, y = yMap(d.dz_cm);
      ctx.fillStyle = d.ov === 0 ? "#ef4444" : (d.ov === 1.5 ? "#22c55e" : "#818cf8");
      ctx.fillRect(x, y, w, pad.t + ph - y);
      ctx.fillStyle = colFg; ctx.font = "bold 10px monospace"; ctx.fillText(d.dz_cm.toFixed(1)+"cm", x+2, y-4);
      ctx.fillStyle = colMuted; ctx.font = "10px monospace"; ctx.fillText(d.ov.toFixed(1)+"x", x+w*0.25, H-8);
    });
    ctx.strokeStyle = colBorder; ctx.strokeRect(pad.l, pad.t, pw, ph);
    ctx.fillStyle = colMuted; ctx.font = "10px monospace";
    for (const c of [0, 10, 20, 30]) ctx.fillText(c+"cm", 4, yMap(c)+3);
  }
  {
    const { ctx, W, H } = initCanvas("cvLean", 225);
    const pad = { l: 38, r: 14, t: 16, b: 28 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const xMap = a => pad.l + (a / 4.5) * pw, yMap = deg => pad.t + ((28 - deg) / 28) * ph;
    ctx.fillStyle = "rgba(245,158,11,0.14)";
    ctx.fillRect(pad.l, yMap(24.1), pw, yMap(10.3) - yMap(24.1));
    ctx.strokeStyle = "#f59e0b"; ctx.setLineDash([4,3]);
    ctx.beginPath(); ctx.moveTo(pad.l,yMap(10.3)); ctx.lineTo(pad.l+pw,yMap(10.3)); ctx.stroke();
    ctx.strokeStyle = "#ef4444";
    ctx.beginPath(); ctx.moveTo(pad.l,yMap(24.1)); ctx.lineTo(pad.l+pw,yMap(24.1)); ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 2.5; ctx.beginPath();
    for (let a = 0; a <= 4.5; a += 0.1) {
      const deg = Math.atan2(a, G) * 180 / Math.PI;
      a === 0 ? ctx.moveTo(xMap(a), yMap(deg)) : ctx.lineTo(xMap(a), yMap(deg));
    }
    ctx.stroke();
    ctx.strokeStyle = colBorder; ctx.strokeRect(pad.l, pad.t, pw, ph);
    ctx.fillStyle = "#f59e0b"; ctx.font = "10px sans-serif"; ctx.fillText("upright_tilt_full = 10.3° (仅容 a≤1.8m/s²)", pad.l+4, yMap(10.3)-4);
    ctx.fillStyle = "#ef4444"; ctx.fillText("upright_tilt_zero = 24.1° (门控归零)", pad.l+4, yMap(24.1)+11);
    ctx.fillStyle = colMuted; ctx.font = "10px monospace";
    for (const d of [0, 10, 20]) ctx.fillText(d+"°", 8, yMap(d)+3);
    for (const a of [0, 1, 2, 3, 4]) ctx.fillText(a+"m/s²", xMap(a)-14, H-8);
  }
}

function redrawAll() {
  renderSim();
  drawCliffPanel();
  drawWorkspaces();
  drawDynamicsCharts();
}

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    const t = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "panel-" + t));
    redrawAll();
  });
});

loadPreset(DATA.presets[1] || DATA.presets[0]);
window.addEventListener("resize", redrawAll);
</script>
</body>
</html>
"""


def build(fresh: bool = False) -> Path:
    if fresh or not OUT_JSON.exists():
        data = run_all()
    else:
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    embed = {
        "total_mass": data["total_mass"],
        "mass_summary": data["mass_summary"],
        "motors": data["motors"],
        "squat_curve": data["squat_curve"],
        "jump_curve": data["jump_curve"],
        "ws_stats": data["ws_stats"],
        "ws_grid": data["ws_grid"],
        "forehand_cliff": data["forehand_cliff"],
        "presets": data["presets"],
        "urdf": data["urdf"],
    }
    html = HTML_TEMPLATE.replace("__EMBED_JSON__", json.dumps(embed, ensure_ascii=False))
    HTML_OUT.write_text(html, encoding="utf-8")
    return HTML_OUT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Re-run full Monte Carlo & statics analysis first.")
    args = parser.parse_args()
    out = build(fresh=args.fresh)
    print(f"Built standalone web app -> {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
