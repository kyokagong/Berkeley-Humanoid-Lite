#!/usr/bin/env python3
"""Local web control for Berkeley Humanoid Lite left-leg joints 12-15."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
from pathlib import Path
import secrets
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np


LOGGER = logging.getLogger("left_leg_web")

REPO_ROOT = Path(__file__).resolve().parents[1]
MJCF_DIR = (
    REPO_ROOT
    / "source/berkeley_humanoid_lite_assets/data/robots/berkeley_humanoid/berkeley_humanoid_lite/mjcf"
)

JOINTS = (
    {"joint_id": 12, "name": "left_hip_pitch", "model_name": "leg_left_hip_pitch_joint", "can_id": 5,
     "direction": -1.0, "lower_deg": -108.75, "upper_deg": 56.25},
    {"joint_id": 13, "name": "left_knee_pitch", "model_name": "leg_left_knee_pitch_joint", "can_id": 7,
     "direction": -1.0, "lower_deg": 0.0, "upper_deg": 140.0},
    {"joint_id": 14, "name": "left_ankle_pitch", "model_name": "leg_left_ankle_pitch_joint", "can_id": 11,
     "direction": -1.0, "lower_deg": -45.0, "upper_deg": 45.0},
    {"joint_id": 15, "name": "left_ankle_roll", "model_name": "leg_left_ankle_roll_joint", "can_id": 13,
     "direction": 1.0, "lower_deg": -15.0, "upper_deg": 15.0},
)

SIM_DOWN = np.array([-0.2, 0.4, -0.3, 0.0], dtype=np.float64)
SIM_ALL_DOWN = np.array([0.0, 0.0, -0.2, 0.4, -0.3, 0.0] * 2, dtype=np.float64)
MAX_DELTA_DEG = np.array([45.0, 70.0, 30.0, 10.0], dtype=np.float64)


def interpolate(start: np.ndarray, goal: np.ndarray, elapsed: float, duration: float) -> tuple[np.ndarray, float]:
    progress = min(max(elapsed / duration, 0.0), 1.0)
    return start + (goal - start) * progress, progress


def load_fixed_biped_model():
    """Load the generated MuJoCo model without editing generated asset files."""
    import mujoco

    xml_path = MJCF_DIR / "berkeley_humanoid_lite_biped.xml"
    root = ET.parse(xml_path).getroot()
    root.find("compiler").set("meshdir", "")

    free_joint = root.find(".//freejoint")
    if free_joint is None:
        raise RuntimeError("MuJoCo biped model has no base freejoint")
    next(element for element in root.iter() if free_joint in list(element)).remove(free_joint)

    mesh_dir = MJCF_DIR.parent / "meshes"
    assets = {}
    for mesh in root.findall(".//mesh"):
        name = Path(mesh.get("file", "")).name
        mesh.set("file", name)
        assets[name] = (mesh_dir / name).read_bytes()

    return mujoco, mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)


class LeftLegController:
    def __init__(
        self,
        mode: str,
        duration: float,
        delta_deg: list[float],
        can_channel: str,
        torque_limit: float,
    ):
        self.mode = mode
        self.duration = duration
        self.delta = np.deg2rad(np.asarray(delta_deg, dtype=np.float64))
        self.can_channel = can_channel
        self.torque_limit = torque_limit
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.armed = mode == "simulation"
        self.moving = False
        self.status = "仿真已就绪" if self.armed else "现实模式待解锁"
        self.fault = ""
        self.last_browser_contact = time.monotonic()
        self.motion_started = 0.0
        self.motion_start = np.zeros(4, dtype=np.float64)
        self.motion_goal = np.zeros(4, dtype=np.float64)
        self.measured = SIM_DOWN.copy() if self.armed else np.zeros(4, dtype=np.float64)
        self.commanded = self.measured.copy()
        self.down = self.measured.copy()
        self.up = self.down + self.delta
        self.raw_down = np.zeros(4, dtype=np.float64)
        self.real_zero_captured = False
        self.missed_frames = np.zeros(4, dtype=np.int32)
        self.bus = None

        LOGGER.info("initializing controller mode=%s duration=%.2fs", mode, duration)
        if mode == "simulation":
            self._init_simulation()
        else:
            self._init_real()

        self.worker = threading.Thread(target=self._run, name="left-leg-control", daemon=True)
        self.worker.start()
        LOGGER.info("control worker started")

    def _init_simulation(self) -> None:
        LOGGER.info("loading fixed MuJoCo biped model")
        self.mujoco, self.model = load_fixed_biped_model()
        self.model.opt.timestep = 0.005
        self.data = self.mujoco.MjData(self.model)
        self.data.qpos[:] = SIM_ALL_DOWN
        self.data.qvel[:] = 0.0
        self.mujoco.mj_forward(self.model, self.data)
        self.sim_target = SIM_ALL_DOWN.copy()
        self.controlled_indices = np.array([2, 3, 4, 5])
        LOGGER.info("MuJoCo simulation ready")

    def _init_real(self) -> None:
        import berkeley_humanoid_lite_lowlevel.recoil as recoil

        self.recoil = recoil
        LOGGER.info("opening SocketCAN channel=%s bitrate=1000000", self.can_channel)
        self.bus = recoil.Bus(self.can_channel)
        LOGGER.info("SocketCAN channel %s opened", self.can_channel)
        for joint in JOINTS:
            LOGGER.info("setting joint=%s CAN_ID=%d to IDLE", joint["name"], joint["can_id"])
            self.bus.set_mode(joint["can_id"], recoil.Mode.IDLE)
        LOGGER.info("real controller initialized; waiting for browser unlock")

    def _run(self) -> None:
        period = 0.005 if self.mode == "simulation" else 0.02
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                with self.lock:
                    if self.mode == "real" and self.armed and started - self.last_browser_contact > 3.0:
                        LOGGER.warning("browser heartbeat timed out")
                        self._emergency_locked("浏览器连接超时，已进入阻尼模式")
                    self._advance_motion_locked(started)
                    if self.mode == "simulation":
                        self._step_simulation_locked()
                    elif self.armed:
                        self._step_real_locked()
            except Exception as exc:  # Hardware/simulator failures must fail closed.
                LOGGER.exception("control loop failed")
                with self.lock:
                    self.fault = str(exc)
                    self.status = "控制故障"
                    self._emergency_locked(self.fault)
            self.stop_event.wait(max(0.0, period - (time.monotonic() - started)))

    def _advance_motion_locked(self, now: float) -> None:
        if not self.moving:
            return
        self.commanded, progress = interpolate(
            self.motion_start, self.motion_goal, now - self.motion_started, self.duration
        )
        if progress >= 1.0:
            self.moving = False
            self.status = "已抬起" if np.allclose(self.motion_goal, self.up) else "已放下"

    def _step_simulation_locked(self) -> None:
        self.sim_target[self.controlled_indices] = self.commanded
        torque = 50.0 * (self.sim_target - self.data.qpos) - 2.0 * self.data.qvel
        self.data.ctrl[:] = np.clip(torque, -6.0, 6.0) if self.armed else 0.0
        self.mujoco.mj_step(self.model, self.data)
        self.measured = self.data.qpos[self.controlled_indices].copy()

    def _step_real_locked(self) -> None:
        directions = np.array([joint["direction"] for joint in JOINTS])
        raw_targets = self.raw_down + self.commanded * directions
        for index, (joint, raw_target) in enumerate(zip(JOINTS, raw_targets, strict=True)):
            measured, _ = self.bus.write_read_pdo_2(joint["can_id"], float(raw_target), 0.0)
            if measured is None:
                self.missed_frames[index] += 1
                if self.missed_frames[index] >= 3:
                    raise RuntimeError(f"CAN ID {joint['can_id']} 连续三次无响应")
                continue
            self.missed_frames[index] = 0
            self.measured[index] = (measured - self.raw_down[index]) * directions[index]

    def heartbeat(self) -> None:
        with self.lock:
            self.last_browser_contact = time.monotonic()

    def arm(self) -> None:
        with self.lock:
            LOGGER.info("unlock requested mode=%s", self.mode)
            if self.armed:
                LOGGER.info("unlock ignored: controller is already armed")
                return
            if self.mode == "simulation":
                self.fault = ""
                self.status = "仿真已重新启用"
                self.armed = True
                return

            raw_positions = []
            for joint in JOINTS:
                can_id = joint["can_id"]
                LOGGER.info("unlock check joint=%s CAN_ID=%d: ping", joint["name"], can_id)
                self.bus.set_mode(can_id, self.recoil.Mode.IDLE)
                if not self.bus.ping(can_id):
                    LOGGER.error("unlock failed: joint=%s CAN_ID=%d did not respond to ping", joint["name"], can_id)
                    raise RuntimeError(f"CAN ID {can_id} 无响应，未解锁")
                LOGGER.info("unlock check joint=%s CAN_ID=%d: reading position", joint["name"], can_id)
                # The public helper blocks forever; first activation must have a bounded read.
                raw = self.bus._read_parameter_f32(
                    can_id,
                    self.recoil.Parameter.POSITION_CONTROLLER_POSITION_MEASURED,
                    timeout=0.1,
                )
                if raw is None:
                    LOGGER.error("unlock failed: joint=%s CAN_ID=%d position read timed out", joint["name"], can_id)
                    raise RuntimeError(f"无法读取 CAN ID {can_id} 的当前位置")
                LOGGER.info("unlock check joint=%s CAN_ID=%d: position=%.6f rad", joint["name"], can_id, raw)
                raw_positions.append(raw)

            raw_positions = np.asarray(raw_positions, dtype=np.float64)
            directions = np.array([joint["direction"] for joint in JOINTS])
            if not self.real_zero_captured:
                self.raw_down = raw_positions
                self.real_zero_captured = True
                self.down = np.zeros(4, dtype=np.float64)
                self.up = self.delta.copy()
                self.measured = self.down.copy()
            else:
                self.measured = (raw_positions - self.raw_down) * directions

            self.commanded = self.measured.copy()
            self.motion_start = self.commanded.copy()
            self.motion_goal = self.commanded.copy()
            self.moving = False
            for joint, raw in zip(JOINTS, raw_positions, strict=True):
                can_id = joint["can_id"]
                LOGGER.info("configuring joint=%s CAN_ID=%d for position control", joint["name"], can_id)
                self.bus.write_position_kp(can_id, 20.0)
                self.bus.write_position_kd(can_id, 2.0)
                self.bus.write_torque_limit(can_id, self.torque_limit)
                self.bus.write_velocity_limit(can_id, 1.0)
                self.bus.transmit_pdo_2(can_id, float(raw), 0.0)
                self.bus.feed(can_id)
                self.bus.set_mode(can_id, self.recoil.Mode.POSITION)

            self.fault = ""
            self.status = "现实控制已解锁；当前位置已记录为放下位"
            self.last_browser_contact = time.monotonic()
            self.armed = True
            LOGGER.info("real controller unlocked successfully")

    def command(self, action: str) -> None:
        with self.lock:
            LOGGER.info("command requested action=%s armed=%s", action, self.armed)
            if action == "emergency":
                self._emergency_locked("用户急停")
                return
            if not self.armed:
                raise RuntimeError("控制器尚未解锁")
            if action == "stop":
                self.commanded = self.measured.copy()
                self.motion_start = self.commanded.copy()
                self.motion_goal = self.commanded.copy()
                self.moving = False
                self.status = "已停止并保持当前位置"
                return
            if action not in {"up", "down"}:
                raise ValueError("未知命令")

            self._advance_motion_locked(time.monotonic())
            self.motion_start = self.commanded.copy()
            self.motion_goal = (self.up if action == "up" else self.down).copy()
            self.motion_started = time.monotonic()
            self.moving = not np.allclose(self.motion_start, self.motion_goal)
            self.status = "正在匀速抬起" if action == "up" else "正在匀速放下"

    def _emergency_locked(self, reason: str) -> None:
        LOGGER.warning("entering safe state: %s", reason)
        self.moving = False
        self.commanded = self.measured.copy()
        if self.mode == "real" and self.bus is not None:
            for joint in JOINTS:
                try:
                    self.bus.set_mode(joint["can_id"], self.recoil.Mode.DAMPING)
                except Exception:
                    pass
        self.armed = False
        self.status = reason

    def state(self) -> dict:
        with self.lock:
            delta_norm = float(np.dot(self.delta, self.delta))
            progress = float(np.dot(self.commanded - self.down, self.delta) / delta_norm) if delta_norm else 0.0
            return {
                "mode": self.mode,
                "armed": self.armed,
                "moving": self.moving,
                "status": self.status,
                "fault": self.fault,
                "duration": self.duration,
                "progress": min(max(progress, 0.0), 1.0),
                "can_channel": self.can_channel if self.mode == "real" else "MuJoCo",
                "joints": [
                    {
                        **joint,
                        "position_deg": math.degrees(float(self.measured[index])),
                        "target_deg": math.degrees(float(self.commanded[index])),
                        "delta_deg": math.degrees(float(self.delta[index])),
                    }
                    for index, joint in enumerate(JOINTS)
                ],
            }

    def close(self) -> None:
        LOGGER.info("stopping controller")
        self.stop_event.set()
        self.worker.join(timeout=1.0)
        with self.lock:
            self._emergency_locked("服务已停止")
            if self.bus is not None:
                self.bus.stop()
        LOGGER.info("controller stopped")


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="color-scheme" content="dark">
  <title>Berkeley Humanoid Lite · 左腿控制</title>
  <style>
    :root { --bg:#071017; --panel:#0d1a23; --line:#203746; --text:#edf7fb; --muted:#89a4b3;
      --cyan:#48d9e8; --green:#4ae3a5; --red:#ff5f66; --amber:#ffc857; }
    * { box-sizing:border-box; }
    body { margin:0; min-height:100vh; color:var(--text); background:
      radial-gradient(circle at 10% -10%,#12394a 0,transparent 32rem),var(--bg);
      font:15px/1.5 Inter,"Noto Sans SC",system-ui,sans-serif; }
    button { font:inherit; }
    .shell { width:min(1100px,calc(100% - 28px)); margin:auto; padding:28px 0 38px; }
    header { display:flex; align-items:center; justify-content:space-between; gap:18px; margin-bottom:20px; }
    .eyebrow { color:var(--cyan); font-size:12px; font-weight:800; letter-spacing:.15em; text-transform:uppercase; }
    h1 { margin:4px 0 0; font-size:clamp(25px,4vw,38px); line-height:1.08; }
    .badge { display:flex; align-items:center; gap:8px; padding:9px 13px; border:1px solid var(--line);
      border-radius:999px; background:#0a151d; font-weight:700; white-space:nowrap; }
    .dot { width:9px; height:9px; border-radius:50%; background:var(--amber); box-shadow:0 0 14px currentColor; }
    .dot.ok { background:var(--green); } .dot.bad { background:var(--red); }
    .layout { display:grid; grid-template-columns:minmax(280px,.85fr) minmax(380px,1.15fr); gap:18px; }
    .card { border:1px solid var(--line); border-radius:20px; background:linear-gradient(145deg,#10212c,#0b171f);
      box-shadow:0 16px 42px #0006; overflow:hidden; }
    .visual { min-height:470px; padding:22px; display:flex; flex-direction:column; }
    .card-title { display:flex; justify-content:space-between; align-items:start; gap:12px; }
    h2 { margin:0; font-size:18px; } .sub { margin:4px 0 0; color:var(--muted); font-size:13px; }
    .channel { padding:5px 9px; border-radius:8px; color:var(--cyan); background:#48d9e812; font:700 12px monospace; }
    svg { width:100%; flex:1; min-height:290px; margin:12px 0; overflow:visible; }
    .bone { stroke:#d5e9ef; stroke-width:14; stroke-linecap:round; filter:url(#glow); }
    .foot { stroke:var(--cyan); stroke-width:12; stroke-linecap:round; }
    .joint { fill:#0b171f; stroke:var(--cyan); stroke-width:5; }
    .joint.knee { stroke:var(--green); } .base { fill:#18313f; stroke:#547181; stroke-width:2; }
    .progress-label { display:flex; justify-content:space-between; color:var(--muted); font-size:12px; }
    .track { height:8px; border-radius:99px; margin-top:7px; background:#182a35; overflow:hidden; }
    .bar { width:0; height:100%; border-radius:inherit; background:linear-gradient(90deg,var(--cyan),var(--green));
      transition:width .12s linear; }
    .control { padding:22px; display:flex; flex-direction:column; gap:18px; }
    .notice { display:flex; gap:12px; align-items:flex-start; padding:13px 14px; border:1px solid #ffc85744;
      border-radius:12px; color:#ffe3a0; background:#ffc8570c; }
    .notice strong { display:block; color:var(--amber); }
    .status { padding:15px 16px; border-radius:14px; background:#071118; border:1px solid #1c303d; }
    .status small { display:block; color:var(--muted); margin-bottom:3px; }
    #statusText { font-weight:750; }
    .controls { display:grid; grid-template-columns:1fr 1fr; gap:11px; }
    .btn { min-height:70px; border:0; border-radius:14px; color:#061017; font-weight:900; cursor:pointer;
      transition:transform .12s,filter .12s,opacity .12s; }
    .btn:hover:not(:disabled) { filter:brightness(1.08); transform:translateY(-1px); }
    .btn:active:not(:disabled) { transform:translateY(1px); }
    .btn:focus-visible { outline:3px solid white; outline-offset:3px; }
    .btn:disabled { cursor:not-allowed; opacity:.35; }
    .up { background:var(--cyan); } .down { background:var(--green); }
    .stop { color:var(--text); background:#28404f; } .emergency { color:white; background:var(--red); }
    .arm { grid-column:1/-1; color:#151007; background:var(--amber); }
    .key { display:block; margin-top:4px; font:600 11px monospace; opacity:.68; }
    .joint-list { display:grid; grid-template-columns:1fr 1fr; gap:9px; }
    .joint-row { padding:11px 12px; border-radius:12px; background:#09151d; border:1px solid #1b303c; }
    .joint-head,.joint-value { display:flex; justify-content:space-between; gap:8px; }
    .joint-head { color:var(--muted); font-size:11px; }
    .joint-head b { color:var(--text); font-size:12px; }
    .joint-value { margin-top:7px; align-items:end; font-family:monospace; }
    .joint-value strong { color:var(--cyan); font-size:18px; }
    footer { margin-top:16px; color:var(--muted); text-align:center; font-size:12px; }
    @media (max-width:760px) { .layout { grid-template-columns:1fr; } .visual { min-height:390px; }
      header { align-items:flex-start; } .joint-list { grid-template-columns:1fr; } }
    @media (prefers-reduced-motion:reduce) { *,*::before,*::after { transition:none!important; } }
  </style>
</head>
<body>
  <main class="shell">
    <header>
      <div><div class="eyebrow">Berkeley Humanoid Lite</div><h1>左腿控制台</h1></div>
      <div class="badge"><span id="connectionDot" class="dot"></span><span id="modeText">连接中</span></div>
    </header>
    <section class="layout">
      <article class="card visual">
        <div class="card-title"><div><h2>关节姿态</h2><p class="sub">数据来自实际 MuJoCo / CAN 反馈</p></div>
          <span id="channel" class="channel">—</span></div>
        <svg viewBox="0 0 320 340" role="img" aria-label="左腿当前姿态示意">
          <defs><filter id="glow"><feGaussianBlur stdDeviation="2" result="b"/>
            <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>
          <rect class="base" x="105" y="24" width="110" height="34" rx="12"/>
          <line id="thigh" class="bone" x1="160" y1="58" x2="160" y2="150"/>
          <line id="shin" class="bone" x1="160" y1="150" x2="160" y2="255"/>
          <line id="foot" class="foot" x1="160" y1="255" x2="215" y2="255"/>
          <circle class="joint" cx="160" cy="58" r="11"/>
          <circle id="knee" class="joint knee" cx="160" cy="150" r="11"/>
          <circle id="ankle" class="joint" cx="160" cy="255" r="10"/>
        </svg>
        <div class="progress-label"><span>放下</span><span id="progressText">0%</span><span>抬起</span></div>
        <div class="track"><div id="progress" class="bar"></div></div>
      </article>
      <article class="card control">
        <div id="realNotice" class="notice" hidden><span>⚠</span><div><strong>现实模式</strong>
          解锁前确认机器人已吊装、关节可自由运动、周围无人，并准备好实体急停。</div></div>
        <div class="status"><small>控制器状态</small><div id="statusText">正在连接本地服务…</div></div>
        <div class="controls">
          <button id="arm" class="btn arm" data-command="arm" hidden>解锁现实控制<span class="key">记录当前位置为放下位</span></button>
          <button class="btn up motion" data-command="up">抬起<span class="key">W / ↑</span></button>
          <button class="btn down motion" data-command="down">放下<span class="key">S / ↓</span></button>
          <button class="btn stop motion" data-command="stop">停止并保持<span class="key">Space</span></button>
          <button class="btn emergency" data-command="emergency">急停 / 降阻尼<span class="key">Esc</span></button>
        </div>
        <div id="jointList" class="joint-list"></div>
      </article>
    </section>
    <footer>按一次自动匀速完成 · 页面无法切换仿真/现实 · 现实断联 3 秒自动降阻尼</footer>
  </main>
  <script>
    const token=__TOKEN__;
    const $=selector=>document.querySelector(selector);
    let connected=false;

    async function api(action) {
      if (action==='arm' && !confirm('确认机器人已吊装、周围无人、实体急停可用，并将当前位置记录为放下位？')) return;
      if (action==='arm') $('#statusText').textContent='正在检查 CAN 设备并解锁…';
      try {
        const response=await fetch('/api/command',{
          method:'POST',
          headers:{'Content-Type':'application/json','X-Control-Token':token},
          body:JSON.stringify({action})
        });
        const result=await response.json();
        if (!response.ok) throw new Error(result.error||'命令失败');
        render(result);
      } catch (error) { $('#statusText').textContent=error.message; }
    }

    function leg(points) {
      if (points.length<3) return;
      const hip=points[0].position_deg*Math.PI/180;
      const knee=points[1].position_deg*Math.PI/180;
      const anklePitch=points[2].position_deg*Math.PI/180;
      const h={x:160,y:58}, t=92, s=105, f=56;
      const thighAngle=Math.PI/2+hip;
      const k={x:h.x+t*Math.cos(thighAngle),y:h.y+t*Math.sin(thighAngle)};
      const shinAngle=thighAngle-knee;
      const a={x:k.x+s*Math.cos(shinAngle),y:k.y+s*Math.sin(shinAngle)};
      const footAngle=shinAngle+anklePitch-Math.PI/2;
      const toe={x:a.x+f*Math.cos(footAngle),y:a.y+f*Math.sin(footAngle)};
      $('#thigh').setAttribute('x2',k.x); $('#thigh').setAttribute('y2',k.y);
      $('#shin').setAttribute('x1',k.x); $('#shin').setAttribute('y1',k.y);
      $('#shin').setAttribute('x2',a.x); $('#shin').setAttribute('y2',a.y);
      $('#foot').setAttribute('x1',a.x); $('#foot').setAttribute('y1',a.y);
      $('#foot').setAttribute('x2',toe.x); $('#foot').setAttribute('y2',toe.y);
      $('#knee').setAttribute('cx',k.x); $('#knee').setAttribute('cy',k.y);
      $('#ankle').setAttribute('cx',a.x); $('#ankle').setAttribute('cy',a.y);
    }

    function render(state) {
      connected=true;
      $('#connectionDot').className='dot '+(state.armed?'ok':'bad');
      $('#modeText').textContent=state.mode==='simulation'?'MuJoCo 仿真':'现实控制';
      $('#channel').textContent=state.can_channel;
      $('#statusText').textContent=state.fault?`${state.status}：${state.fault}`:state.status;
      $('#realNotice').hidden=state.mode!=='real';
      $('#arm').hidden=state.mode!=='real'||state.armed;
      document.querySelectorAll('.motion').forEach(button=>button.disabled=!state.armed);
      $('.emergency').disabled=!state.armed;
      const percent=Math.round(state.progress*100);
      $('#progress').style.width=`${percent}%`; $('#progressText').textContent=`${percent}%`;
      $('#jointList').innerHTML=state.joints.map(j=>`<div class="joint-row">
        <div class="joint-head"><b>ID ${j.joint_id} · ${j.name.replace('left_','')}</b>
          <span>CAN ${j.can_id}</span></div>
        <div class="joint-value"><strong>${j.position_deg.toFixed(1)}°</strong>
          <span>目标 ${j.target_deg.toFixed(1)}°<br>抬起 Δ ${j.delta_deg.toFixed(1)}°</span></div>
      </div>`).join('');
      leg(state.joints);
    }

    async function poll() {
      try {
        const response=await fetch('/api/state',{headers:{'X-Control-Token':token},cache:'no-store'});
        if (!response.ok) throw new Error('状态请求失败');
        render(await response.json());
      } catch (_) {
        connected=false; $('#connectionDot').className='dot bad'; $('#statusText').textContent='与本地控制服务断开';
        document.querySelectorAll('button').forEach(button=>button.disabled=true);
      }
    }

    document.querySelectorAll('[data-command]').forEach(
      button=>button.addEventListener('click',()=>api(button.dataset.command))
    );
    addEventListener('keydown',event=>{
      if (event.repeat||event.target.matches('input,textarea,select')) return;
      const action=({w:'up',ArrowUp:'up',s:'down',ArrowDown:'down',' ':'stop',Escape:'emergency'})[event.key];
      if (action) { event.preventDefault(); api(action); }
    });
    poll(); setInterval(poll,250);
  </script>
</body>
</html>
"""


class ControlHandler(BaseHTTPRequestHandler):
    controller: LeftLegController
    token: str

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        return secrets.compare_digest(self.headers.get("X-Control-Token", ""), self.token)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/":
            body = HTML.replace("__TOKEN__", json.dumps(self.token)).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'",
            )
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/api/state" and self._authorized():
            self.controller.heartbeat()
            self._send_json(self.controller.state())
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/command" or not self._authorized():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if self.headers.get_content_type() != "application/json":
            self._send_json({"error": "Content-Type 必须是 application/json"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024:
                raise ValueError("请求大小无效")
            action = json.loads(self.rfile.read(length))["action"]
            LOGGER.info("HTTP command client=%s action=%s", self.client_address[0], action)
            self.controller.heartbeat()
            if action == "arm":
                self.controller.arm()
            else:
                self.controller.command(action)
            self._send_json(self.controller.state())
            LOGGER.info("HTTP command completed action=%s", action)
        except (KeyError, json.JSONDecodeError, ValueError) as exc:
            LOGGER.warning("invalid HTTP command from %s: %s", self.client_address[0], exc)
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            with self.controller.lock:
                self.controller.fault = str(exc)
                self.controller.status = "命令失败"
            LOGGER.error("HTTP command failed: %s", exc)
            self._send_json({"error": str(exc)}, HTTPStatus.CONFLICT)
        except Exception as exc:
            LOGGER.exception("unexpected HTTP command failure")
            with self.controller.lock:
                self.controller.fault = str(exc)
                self.controller._emergency_locked("命令异常，已进入安全状态")
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def log_message(self, format: str, *args) -> None:
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(format, *args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("simulation", "real"), default="simulation")
    parser.add_argument("--host", default="127.0.0.1", help="listen address; use 0.0.0.0 for remote access")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--duration", type=float, default=2.0, help="motion duration in seconds")
    parser.add_argument("--hip-delta-deg", type=float, default=-20.0)
    parser.add_argument("--knee-delta-deg", type=float, default=35.0)
    parser.add_argument("--ankle-pitch-delta-deg", type=float, default=-10.0)
    parser.add_argument("--ankle-roll-delta-deg", type=float, default=0.0)
    parser.add_argument("--can-channel", default="can2")
    parser.add_argument("--torque-limit", type=float, default=3.0)
    parser.add_argument("--confirm-hardware", action="store_true")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> list[float]:
    if not 0 < args.port < 65536:
        raise ValueError("port must be between 1 and 65535")
    if not 0.5 <= args.duration <= 10.0:
        raise ValueError("duration must be between 0.5 and 10 seconds")
    if not 0.5 <= args.torque_limit <= 6.0:
        raise ValueError("torque-limit must be between 0.5 and 6.0 Nm")
    delta = np.array([
        args.hip_delta_deg,
        args.knee_delta_deg,
        args.ankle_pitch_delta_deg,
        args.ankle_roll_delta_deg,
    ])
    if np.any(np.abs(delta) > MAX_DELTA_DEG):
        raise ValueError(f"motion delta exceeds hard limits {MAX_DELTA_DEG.tolist()} degrees")
    up = SIM_DOWN + np.deg2rad(delta)
    for value, joint in zip(np.rad2deg(up), JOINTS, strict=True):
        if not joint["lower_deg"] <= value <= joint["upper_deg"]:
            raise ValueError(f"simulation target for joint {joint['joint_id']} exceeds its documented range")
    if args.mode == "real" and not args.confirm_hardware:
        raise ValueError("real mode requires --confirm-hardware")
    return delta.tolist()


def self_test() -> None:
    start = np.array([0.0, 1.0])
    goal = np.array([2.0, 3.0])
    midpoint, progress = interpolate(start, goal, 1.0, 2.0)
    assert progress == 0.5 and np.allclose(midpoint, [1.0, 2.0])
    end, progress = interpolate(start, goal, 3.0, 2.0)
    assert progress == 1.0 and np.array_equal(end, goal)
    assert [(joint["joint_id"], joint["can_id"]) for joint in JOINTS] == [(12, 5), (13, 7), (14, 11), (15, 13)]
    print("left_leg_web self-test: OK")


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(threadName)s %(message)s",
    )
    if args.self_test:
        self_test()
        return
    try:
        delta = validate_args(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    LOGGER.info(
        "starting left-leg web service mode=%s host=%s port=%d channel=%s",
        args.mode,
        args.host,
        args.port,
        args.can_channel,
    )
    controller = LeftLegController(args.mode, args.duration, delta, args.can_channel, args.torque_limit)
    token = secrets.token_urlsafe(24)
    handler = type("LocalControlHandler", (ControlHandler,), {"controller": controller, "token": token})
    server = ThreadingHTTPServer((args.host, args.port), handler)
    LOGGER.info("left-leg control listening on http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("keyboard interrupt received")
    finally:
        server.server_close()
        controller.close()


if __name__ == "__main__":
    main()
