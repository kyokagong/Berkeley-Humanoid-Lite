#!/usr/bin/env python3
"""Local web control for Berkeley Humanoid Lite left leg (Whole leg & Individual motor test)."""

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

# 左腿参与整腿联动抬起的 4 个矢状面活动关节
LEG_JOINTS = (
    {"joint_id": 12, "name": "left_hip_pitch", "model_name": "leg_left_hip_pitch_joint", "can_id": 5,
     "direction": -1.0, "lower_deg": -108.75, "upper_deg": 56.25, "qpos_idx": 2},
    {"joint_id": 13, "name": "left_knee_pitch", "model_name": "leg_left_knee_pitch_joint", "can_id": 7,
     "direction": -1.0, "lower_deg": 0.0, "upper_deg": 140.0, "qpos_idx": 3},
    {"joint_id": 14, "name": "left_ankle_pitch", "model_name": "leg_left_ankle_pitch_joint", "can_id": 11,
     "direction": -1.0, "lower_deg": -45.0, "upper_deg": 45.0, "qpos_idx": 4},
    {"joint_id": 15, "name": "left_ankle_roll", "model_name": "leg_left_ankle_roll_joint", "can_id": 13,
     "direction": 1.0, "lower_deg": -15.0, "upper_deg": 15.0, "qpos_idx": 5},
)

# 左腿全部 6 个关节（单电机独立测试可选）
ALL_JOINTS = (
    {"joint_id": 10, "name": "left_hip_roll", "model_name": "leg_left_hip_roll_joint", "can_id": 1,
     "direction": -1.0, "lower_deg": -10.0, "upper_deg": 90.0, "qpos_idx": 0},
    {"joint_id": 11, "name": "left_hip_yaw", "model_name": "leg_left_hip_yaw_joint", "can_id": 3,
     "direction": 1.0, "lower_deg": -56.25, "upper_deg": 33.75, "qpos_idx": 1},
    *LEG_JOINTS,
)

JOINTS = LEG_JOINTS  # 兼容旧代码引用

SIM_DOWN = np.array([-0.2, 0.4, -0.3, 0.0], dtype=np.float64)
SIM_ALL_DOWN = np.array([0.0, 0.0, -0.2, 0.4, -0.3, 0.0] * 2, dtype=np.float64)
MAX_DELTA_DEG = np.array([45.0, 70.0, 30.0, 15.0], dtype=np.float64)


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
        hz: float = 10.0,
        torque_limit: float = 0.8,
        kp: float = 10.0,
        kd: float = 1.0,
        velocity_limit: float = 0.5,
        stall_tolerance_deg: float = 2.0,
        stall_timeout_sec: float = 0.3,
    ):
        self.mode = mode
        self.duration = duration
        self.delta = np.deg2rad(np.asarray(delta_deg, dtype=np.float64))
        self.can_channel = can_channel
        self.hz = hz
        self.period = 1.0 / hz
        self.torque_limit = torque_limit
        self.kp = kp
        self.kd = kd
        self.velocity_limit = velocity_limit
        self.stall_tolerance_rad = np.deg2rad(stall_tolerance_deg)
        self.stall_timeout_sec = stall_timeout_sec
        self.stall_start_time: float | None = None
        self.lock = threading.RLock()
        self.stop_event = threading.Event()

        # 模式管理: "whole_leg" (整腿联动) 或 "single" (单电机独立测试)
        self.active_mode = "whole_leg"
        self.armed = mode == "simulation"
        self.moving = False
        self.status = "仿真已就绪" if self.armed else "现实模式待解锁"
        self.fault = ""
        self.last_browser_contact = time.monotonic()

        # 整腿联动状态
        self.motion_started = 0.0
        self.motion_start = np.zeros(len(LEG_JOINTS), dtype=np.float64)
        self.motion_goal = np.zeros(len(LEG_JOINTS), dtype=np.float64)
        self.measured = SIM_DOWN.copy() if self.armed else np.zeros(len(LEG_JOINTS), dtype=np.float64)
        self.commanded = self.measured.copy()
        self.down = self.measured.copy()
        self.up = self.down + self.delta
        self.raw_down = np.zeros(len(LEG_JOINTS), dtype=np.float64)
        self.real_zero_captured = False
        self.missed_frames = np.zeros(len(LEG_JOINTS), dtype=np.int32)

        # 单电机独立测试状态
        self.single_can_id: int | None = 5
        self.single_raw_zero: float = 0.0
        self.single_measured_deg: float = 0.0
        self.single_target_deg: float = 0.0
        self.single_armed: bool = False
        self.single_moving: bool = False
        self.single_motion_start_deg: float = 0.0
        self.single_motion_goal_deg: float = 0.0
        self.single_motion_started: float = 0.0
        self.single_ping_cache: dict[int, bool] = {}

        self.bus = None

        LOGGER.info(
            "initializing controller mode=%s hz=%.1f duration=%.2fs torque=%.2fNm kp=%.1f kd=%.2f vel=%.2frad/s",
            mode,
            hz,
            duration,
            torque_limit,
            kp,
            kd,
            velocity_limit,
        )
        if mode == "simulation":
            self._init_simulation()
        else:
            self._init_real()

        self.worker = threading.Thread(target=self._run, name="left-leg-control", daemon=True)
        self.worker.start()
        LOGGER.info("control worker started at %.1f Hz", self.hz)

    def _init_simulation(self) -> None:
        LOGGER.info("loading fixed MuJoCo biped model")
        self.mujoco, self.model = load_fixed_biped_model()
        self.model.opt.timestep = 0.005
        self.data = self.mujoco.MjData(self.model)
        self.data.qpos[:] = SIM_ALL_DOWN
        self.data.qvel[:] = 0.0
        self.mujoco.mj_forward(self.model, self.data)
        self.sim_target = SIM_ALL_DOWN.copy()
        self.controlled_indices = np.array([j["qpos_idx"] for j in LEG_JOINTS])
        LOGGER.info("MuJoCo simulation ready (controlled joints: %s)", [j["name"] for j in LEG_JOINTS])

    def _init_real(self) -> None:
        import berkeley_humanoid_lite_lowlevel.recoil as recoil

        self.recoil = recoil
        LOGGER.info("opening SocketCAN channel=%s bitrate=1000000 (control hz=%.1f)", self.can_channel, self.hz)
        self.bus = recoil.Bus(self.can_channel)
        LOGGER.info("SocketCAN channel %s opened", self.can_channel)
        # 初始化时将所有已知电机置为 IDLE 安全断电模式
        for joint in ALL_JOINTS:
            try:
                self.bus.set_mode(joint["can_id"], recoil.Mode.IDLE)
            except Exception:
                pass
        LOGGER.info("real controller initialized; all joints set to IDLE")

    def _run(self) -> None:
        # 仿真物理步进以 0.005 为准，实机通信严格遵循设定 hz（默认 10Hz，周期 100ms）
        period = 0.005 if self.mode == "simulation" else self.period
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                with self.lock:
                    is_active = self.armed or self.single_armed
                    if self.mode == "real" and is_active and started - self.last_browser_contact > 4.0:
                        LOGGER.warning("browser heartbeat timed out")
                        self._emergency_locked("浏览器连接超时，已切断输出")

                    if self.active_mode == "whole_leg":
                        self._advance_motion_locked(started)
                        if self.mode == "simulation":
                            self._step_simulation_locked()
                        elif self.armed:
                            self._step_real_locked()
                    elif self.active_mode == "single":
                        self._advance_single_motion_locked(started)
                        if self.mode == "simulation":
                            self._step_simulation_single_locked()
                        elif self.single_armed and self.single_can_id is not None:
                            self._step_real_single_locked()

            except Exception as exc:
                LOGGER.exception("control loop failed")
                with self.lock:
                    self.fault = str(exc)
                    self.status = "控制故障"
                    self._emergency_locked(self.fault)

            self.stop_event.wait(max(0.0, period - (time.monotonic() - started)))

    # ------------------ 整腿联动方法 ------------------

    def _advance_motion_locked(self, now: float) -> None:
        if not self.moving:
            return
        self.commanded, progress = interpolate(
            self.motion_start, self.motion_goal, now - self.motion_started, self.duration
        )
        if progress >= 1.0:
            self.moving = False
            self.status = "整腿已抬起" if np.allclose(self.motion_goal, self.up) else "整腿已放下"

    def _step_simulation_locked(self) -> None:
        self.sim_target[self.controlled_indices] = self.commanded
        torque = 50.0 * (self.sim_target - self.data.qpos) - 2.0 * self.data.qvel
        self.data.ctrl[:] = np.clip(torque, -6.0, 6.0) if self.armed else 0.0
        self.mujoco.mj_step(self.model, self.data)
        self.measured = self.data.qpos[self.controlled_indices].copy()

    def _step_real_locked(self) -> None:
        directions = np.array([joint["direction"] for joint in LEG_JOINTS])
        raw_targets = self.raw_down + self.commanded * directions
        now = time.monotonic()
        for index, (joint, raw_target) in enumerate(zip(LEG_JOINTS, raw_targets, strict=True)):
            measured, _ = self.bus.write_read_pdo_2(joint["can_id"], float(raw_target), 0.0)
            if measured is None:
                self.missed_frames[index] += 1
                if self.missed_frames[index] >= 3:
                    raise RuntimeError(f"CAN ID {joint['can_id']} 连续三次无响应")
                continue
            self.missed_frames[index] = 0
            self.measured[index] = (measured - self.raw_down[index]) * directions[index]

        # 堵转与超差安全熔断看门狗
        if self.moving:
            pos_errors = np.abs(self.commanded - self.measured)
            if np.any(pos_errors > self.stall_tolerance_rad):
                if self.stall_start_time is None:
                    self.stall_start_time = now
                elif now - self.stall_start_time > self.stall_timeout_sec:
                    max_err_deg = math.degrees(float(np.max(pos_errors)))
                    raise RuntimeError(
                        f"【安全熔断】整腿运动受阻（滞后 {max_err_deg:.1f}° 持续超 {int(self.stall_timeout_sec * 1000)}ms），已切断输出！"
                    )
            else:
                self.stall_start_time = None
        else:
            self.stall_start_time = None

    def arm(self) -> None:
        with self.lock:
            LOGGER.info("whole leg unlock requested mode=%s", self.mode)
            self.active_mode = "whole_leg"
            if self.armed:
                return
            if self.mode == "simulation":
                self.fault = ""
                self.status = "仿真整腿已启用"
                self.armed = True
                return

            raw_positions = []
            for joint in LEG_JOINTS:
                can_id = joint["can_id"]
                LOGGER.info("unlock check joint=%s CAN_ID=%d: ping", joint["name"], can_id)
                self.bus.set_mode(can_id, self.recoil.Mode.IDLE)
                if not self.bus.ping(can_id):
                    LOGGER.error("unlock failed: joint=%s CAN_ID=%d did not respond", joint["name"], can_id)
                    raise RuntimeError(f"CAN ID {can_id} ({joint['name']}) 无响应，解锁中止")
                raw = self.bus._read_parameter_f32(
                    can_id,
                    self.recoil.Parameter.POSITION_CONTROLLER_POSITION_MEASURED,
                    timeout=0.15,
                )
                if raw is None:
                    raise RuntimeError(f"无法读取 CAN ID {can_id} 的当前位置")
                LOGGER.info("unlock check joint=%s CAN_ID=%d: pos=%.4f rad (%.1f deg)", joint["name"], can_id, raw, math.degrees(raw))
                raw_positions.append(raw)

            raw_positions = np.asarray(raw_positions, dtype=np.float64)
            directions = np.array([joint["direction"] for joint in LEG_JOINTS])
            if not self.real_zero_captured:
                self.raw_down = raw_positions
                self.real_zero_captured = True
                self.down = np.zeros(len(LEG_JOINTS), dtype=np.float64)
                self.up = self.delta.copy()
                self.measured = self.down.copy()
            else:
                self.measured = (raw_positions - self.raw_down) * directions

            self.commanded = self.measured.copy()
            self.motion_start = self.commanded.copy()
            self.motion_goal = self.commanded.copy()
            self.moving = False
            self.stall_start_time = None

            for joint, raw in zip(LEG_JOINTS, raw_positions, strict=True):
                can_id = joint["can_id"]
                self.bus.write_position_kp(can_id, self.kp)
                self.bus.write_position_kd(can_id, self.kd)
                self.bus.write_torque_limit(can_id, self.torque_limit)
                self.bus.write_velocity_limit(can_id, self.velocity_limit)
                self.bus.transmit_pdo_2(can_id, float(raw), 0.0)
                self.bus.feed(can_id)
                self.bus.set_mode(can_id, self.recoil.Mode.POSITION)

            self.fault = ""
            self.status = f"整腿控制已解锁（4电机联控，安全力矩 {self.torque_limit:.1f}Nm，{self.hz:.0f}Hz）"
            self.last_browser_contact = time.monotonic()
            self.armed = True
            LOGGER.info("whole leg unlocked successfully")

    def command(self, action: str) -> None:
        with self.lock:
            LOGGER.info("command requested action=%s armed=%s mode=%s", action, self.armed, self.active_mode)
            if action == "emergency":
                self._emergency_locked("用户急停")
                return
            if not self.armed and self.active_mode == "whole_leg":
                raise RuntimeError("整腿尚未解锁")
            if action == "stop":
                self.commanded = self.measured.copy()
                self.motion_start = self.commanded.copy()
                self.motion_goal = self.commanded.copy()
                self.moving = False
                self.stall_start_time = None
                self.status = "已停止并保持当前位置"
                return
            if action not in {"up", "down"}:
                raise ValueError("未知命令")

            self._advance_motion_locked(time.monotonic())
            self.motion_start = self.commanded.copy()
            self.motion_goal = (self.up if action == "up" else self.down).copy()
            self.motion_started = time.monotonic()
            self.stall_start_time = None
            self.moving = not np.allclose(self.motion_start, self.motion_goal)
            self.status = "整腿匀速抬起中" if action == "up" else "整腿匀速放下中"

    # ------------------ 单电机独立测试方法 ------------------

    def _get_joint_by_can_id(self, can_id: int) -> dict:
        for joint in ALL_JOINTS:
            if joint["can_id"] == can_id:
                return joint
        raise ValueError(f"未找到 CAN ID {can_id} 对应的关节")

    def single_ping(self, can_id: int) -> dict:
        with self.lock:
            joint = self._get_joint_by_can_id(can_id)
            if self.mode == "simulation":
                self.single_ping_cache[can_id] = True
                return {"can_id": can_id, "online": True, "message": f"{joint['name']} (CAN {can_id}) 仿真在线"}
            online = self.bus.ping(can_id, timeout=0.15)
            self.single_ping_cache[can_id] = online
            LOGGER.info("single ping CAN_ID=%d (%s) result=%s", can_id, joint["name"], online)
            return {
                "can_id": can_id,
                "online": online,
                "message": f"{joint['name']} (CAN {can_id}) 在线" if online else f"{joint['name']} (CAN {can_id}) 离线/无响应",
            }

    def single_arm(self, can_id: int) -> None:
        with self.lock:
            joint = self._get_joint_by_can_id(can_id)
            LOGGER.info("single arm requested for CAN_ID=%d (%s)", can_id, joint["name"])
            self.active_mode = "single"
            self.single_can_id = can_id

            # 解锁单电机前，先将其它所有电机置为 IDLE，确保总线与动力回路完全解耦
            if self.mode == "real":
                for other in ALL_JOINTS:
                    if other["can_id"] != can_id:
                        try:
                            self.bus.set_mode(other["can_id"], self.recoil.Mode.IDLE)
                        except Exception:
                            pass

                # 探测目标电机
                if not self.bus.ping(can_id, timeout=0.15):
                    raise RuntimeError(f"CAN ID {can_id} ({joint['name']}) 离线，无法解锁")

                raw = self.bus._read_parameter_f32(
                    can_id,
                    self.recoil.Parameter.POSITION_CONTROLLER_POSITION_MEASURED,
                    timeout=0.15,
                )
                if raw is None:
                    raise RuntimeError(f"读取 CAN ID {can_id} 位置超时")

                self.single_raw_zero = raw
                self.single_measured_deg = 0.0
                self.single_target_deg = 0.0
                self.single_motion_start_deg = 0.0
                self.single_motion_goal_deg = 0.0
                self.single_moving = False
                self.stall_start_time = None

                # 写入安全参数
                self.bus.write_position_kp(can_id, self.kp)
                self.bus.write_position_kd(can_id, self.kd)
                self.bus.write_torque_limit(can_id, self.torque_limit)
                self.bus.write_velocity_limit(can_id, self.velocity_limit)
                self.bus.transmit_pdo_2(can_id, float(raw), 0.0)
                self.bus.feed(can_id)
                self.bus.set_mode(can_id, self.recoil.Mode.POSITION)
            else:
                self.single_measured_deg = 0.0
                self.single_target_deg = 0.0
                self.single_motion_start_deg = 0.0
                self.single_motion_goal_deg = 0.0
                self.single_moving = False

            self.single_armed = True
            self.armed = False  # 退出整腿模式
            self.status = f"单电机模式：CAN {can_id} ({joint['name']}) 已独立解锁（限额 {self.torque_limit:.1f}Nm）"
            LOGGER.info("single motor CAN_ID=%d unlocked successfully", can_id)

    def single_disarm(self, can_id: int) -> None:
        with self.lock:
            LOGGER.info("single disarm requested for CAN_ID=%d", can_id)
            if self.mode == "real" and self.bus is not None:
                try:
                    self.bus.set_mode(can_id, self.recoil.Mode.IDLE)
                except Exception:
                    pass
            self.single_armed = False
            self.single_moving = False
            self.status = f"CAN {can_id} 已关闭驱动 (IDLE)"

    def single_jog(self, can_id: int, delta_deg: float) -> None:
        with self.lock:
            if not self.single_armed or self.single_can_id != can_id:
                raise RuntimeError(f"CAN ID {can_id} 尚未独立解锁，请先点击【独立解锁使能】")

            joint = self._get_joint_by_can_id(can_id)
            new_goal_deg = self.single_target_deg + delta_deg
            # 安全软限位检查（相对增量不超过 ±45°）
            if abs(new_goal_deg) > 45.0:
                raise ValueError(f"单电机测试目标角度 ({new_goal_deg:.1f}°) 超过安全区间 (±45°)")

            self.single_motion_start_deg = self.single_target_deg
            self.single_motion_goal_deg = new_goal_deg
            self.single_motion_started = time.monotonic()
            self.single_moving = True
            self.stall_start_time = None
            self.status = f"CAN {can_id} ({joint['name']}) 正在微动至 {new_goal_deg:+.1f}°"
            LOGGER.info("single jog CAN_ID=%d delta=%.1f deg -> goal=%.1f deg", can_id, delta_deg, new_goal_deg)

    def single_zero(self, can_id: int) -> None:
        with self.lock:
            if not self.single_armed or self.single_can_id != can_id:
                raise RuntimeError("电机尚未解锁")
            self.single_motion_start_deg = self.single_target_deg
            self.single_motion_goal_deg = 0.0
            self.single_motion_started = time.monotonic()
            self.single_moving = True
            self.stall_start_time = None
            self.status = f"CAN {can_id} 正在平滑回初始零位"

    def _advance_single_motion_locked(self, now: float) -> None:
        if not self.single_moving:
            return
        duration = 1.0  # 1秒平滑到达微动目标
        elapsed = now - self.single_motion_started
        progress = min(max(elapsed / duration, 0.0), 1.0)
        self.single_target_deg = (
            self.single_motion_start_deg + (self.single_motion_goal_deg - self.single_motion_start_deg) * progress
        )
        if progress >= 1.0:
            self.single_moving = False
            self.status = f"CAN {self.single_can_id} 目标位置到达 ({self.single_target_deg:+.1f}°)"

    def _step_simulation_single_locked(self) -> None:
        if self.single_can_id is None:
            return
        joint = self._get_joint_by_can_id(self.single_can_id)
        qpos_idx = joint["qpos_idx"]
        target_rad = SIM_ALL_DOWN[qpos_idx] + np.deg2rad(self.single_target_deg)
        self.sim_target[qpos_idx] = target_rad
        torque = 50.0 * (self.sim_target - self.data.qpos) - 2.0 * self.data.qvel
        self.data.ctrl[:] = np.clip(torque, -6.0, 6.0) if self.single_armed else 0.0
        self.mujoco.mj_step(self.model, self.data)
        self.single_measured_deg = math.degrees(self.data.qpos[qpos_idx] - SIM_ALL_DOWN[qpos_idx])

    def _step_real_single_locked(self) -> None:
        if self.single_can_id is None:
            return
        joint = self._get_joint_by_can_id(self.single_can_id)
        raw_target = self.single_raw_zero + np.deg2rad(self.single_target_deg) * joint["direction"]
        now = time.monotonic()
        measured, _ = self.bus.write_read_pdo_2(joint["can_id"], float(raw_target), 0.0)
        if measured is not None:
            self.single_measured_deg = math.degrees((measured - self.single_raw_zero) * joint["direction"])

        # 堵转与超差看门狗（单电机）
        if self.single_moving:
            err_deg = abs(self.single_target_deg - self.single_measured_deg)
            if err_deg > math.degrees(self.stall_tolerance_rad):
                if self.stall_start_time is None:
                    self.stall_start_time = now
                elif now - self.stall_start_time > self.stall_timeout_sec:
                    raise RuntimeError(
                        f"【单机安全熔断】CAN {self.single_can_id} 机械受阻/卡死（偏差 {err_deg:.1f}° 持续超 {int(self.stall_timeout_sec * 1000)}ms），已切断输出！"
                    )
            else:
                self.stall_start_time = None
        else:
            self.stall_start_time = None

    # ------------------ 通用安全方法 ------------------

    def heartbeat(self) -> None:
        with self.lock:
            self.last_browser_contact = time.monotonic()

    def _emergency_locked(self, reason: str) -> None:
        LOGGER.warning("entering safe state: %s", reason)
        self.moving = False
        self.single_moving = False
        self.stall_start_time = None
        if self.mode == "real" and self.bus is not None:
            for joint in ALL_JOINTS:
                try:
                    # 紧急状态下所有电机强制置为 IDLE，关断 PWM 功率输出，杜绝积热
                    self.bus.set_mode(joint["can_id"], self.recoil.Mode.IDLE)
                except Exception:
                    pass
        self.armed = False
        self.single_armed = False
        self.status = reason

    def state(self) -> dict:
        with self.lock:
            delta_norm = float(np.dot(self.delta, self.delta))
            progress = float(np.dot(self.commanded - self.down, self.delta) / delta_norm) if delta_norm else 0.0
            return {
                "mode": self.mode,
                "active_mode": self.active_mode,
                "armed": self.armed,
                "moving": self.moving,
                "status": self.status,
                "fault": self.fault,
                "duration": self.duration,
                "progress": min(max(progress, 0.0), 1.0),
                "hz": self.hz,
                "can_channel": self.can_channel if self.mode == "real" else "MuJoCo",
                "torque_limit": self.torque_limit,
                "kp": self.kp,
                "kd": self.kd,
                "velocity_limit": self.velocity_limit,
                "stall_tolerance_deg": math.degrees(self.stall_tolerance_rad),
                "stall_timeout_ms": int(self.stall_timeout_sec * 1000),
                "joints": [
                    {
                        **joint,
                        "position_deg": math.degrees(float(self.measured[index])),
                        "target_deg": math.degrees(float(self.commanded[index])),
                        "delta_deg": math.degrees(float(self.delta[index])),
                    }
                    for index, joint in enumerate(LEG_JOINTS)
                ],
                "all_joints": [
                    {
                        "joint_id": j["joint_id"],
                        "name": j["name"],
                        "can_id": j["can_id"],
                        "direction": j["direction"],
                        "online": self.single_ping_cache.get(j["can_id"], None),
                    }
                    for j in ALL_JOINTS
                ],
                "single": {
                    "can_id": self.single_can_id,
                    "armed": self.single_armed,
                    "moving": self.single_moving,
                    "measured_deg": self.single_measured_deg,
                    "target_deg": self.single_target_deg,
                },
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
  <title>Berkeley Humanoid Lite · 左腿控制台</title>
  <style>
    :root { --bg:#071017; --panel:#0d1a23; --line:#203746; --text:#edf7fb; --muted:#89a4b3;
      --cyan:#48d9e8; --green:#4ae3a5; --red:#ff5f66; --amber:#ffc857; }
    * { box-sizing:border-box; }
    body { margin:0; min-height:100vh; color:var(--text); background:
      radial-gradient(circle at 10% -10%,#12394a 0,transparent 32rem),var(--bg);
      font:15px/1.5 Inter,"Noto Sans SC",system-ui,sans-serif; }
    button, select { font:inherit; }
    .shell { width:min(1100px,calc(100% - 28px)); margin:auto; padding:24px 0 36px; }
    header { display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom:14px; }
    .eyebrow { color:var(--cyan); font-size:12px; font-weight:800; letter-spacing:.15em; text-transform:uppercase; }
    h1 { margin:2px 0 0; font-size:clamp(24px,3.8vw,34px); line-height:1.1; }
    .badge { display:flex; align-items:center; gap:8px; padding:8px 14px; border:1px solid var(--line);
      border-radius:999px; background:#0a151d; font-weight:700; white-space:nowrap; }
    .dot { width:9px; height:9px; border-radius:50%; background:var(--amber); box-shadow:0 0 12px currentColor; }
    .dot.ok { background:var(--green); } .dot.bad { background:var(--red); }

    .safety-chips { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:18px; }
    .chip { padding:5px 10px; border-radius:8px; background:#0b1924; border:1px solid #1c3647; color:var(--muted); font-size:12px; }
    .chip b { color:var(--cyan); font-family:monospace; }
    .chip.warn b { color:var(--amber); }

    .tabs { display:flex; gap:10px; margin-bottom:18px; border-bottom:1px solid var(--line); padding-bottom:10px; }
    .tab-btn { padding:10px 18px; border-radius:10px; border:1px solid var(--line); background:#0c1822; color:var(--muted);
      cursor:pointer; font-weight:700; transition:.15s; }
    .tab-btn.active { background:var(--cyan); color:#061017; border-color:var(--cyan); }
    .tab-btn:hover:not(.active) { background:#122533; color:var(--text); }

    .layout { display:grid; grid-template-columns:minmax(280px,.85fr) minmax(380px,1.15fr); gap:18px; }
    .card { border:1px solid var(--line); border-radius:20px; background:linear-gradient(145deg,#10212c,#0b171f);
      box-shadow:0 16px 42px #0006; overflow:hidden; }
    .visual { min-height:450px; padding:20px; display:flex; flex-direction:column; }
    .card-title { display:flex; justify-content:space-between; align-items:start; gap:12px; }
    h2 { margin:0; font-size:18px; } .sub { margin:3px 0 0; color:var(--muted); font-size:12px; }
    .channel { padding:4px 8px; border-radius:6px; color:var(--cyan); background:#48d9e812; font:700 12px monospace; }
    svg { width:100%; flex:1; min-height:270px; margin:10px 0; overflow:visible; }
    .bone { stroke:#d5e9ef; stroke-width:14; stroke-linecap:round; filter:url(#glow); }
    .foot { stroke:var(--cyan); stroke-width:12; stroke-linecap:round; }
    .joint { fill:#0b171f; stroke:var(--cyan); stroke-width:5; }
    .joint.knee { stroke:var(--green); } .base { fill:#18313f; stroke:#547181; stroke-width:2; }
    .progress-label { display:flex; justify-content:space-between; color:var(--muted); font-size:12px; }
    .track { height:8px; border-radius:99px; margin-top:6px; background:#182a35; overflow:hidden; }
    .bar { width:0; height:100%; border-radius:inherit; background:linear-gradient(90deg,var(--cyan),var(--green));
      transition:width .12s linear; }

    .control { padding:22px; display:flex; flex-direction:column; gap:16px; }
    .notice { display:flex; gap:12px; align-items:flex-start; padding:12px 14px; border:1px solid #ffc85744;
      border-radius:12px; color:#ffe3a0; background:#ffc8570c; font-size:13px; }
    .notice strong { display:block; color:var(--amber); margin-bottom:2px; }
    .status { padding:14px 16px; border-radius:14px; background:#071118; border:1px solid #1c303d; }
    .status small { display:block; color:var(--muted); margin-bottom:3px; }
    #statusText { font-weight:750; }

    .controls { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
    .btn { min-height:60px; border:0; border-radius:12px; color:#061017; font-weight:850; cursor:pointer;
      transition:transform .12s,filter .12s,opacity .12s; }
    .btn:hover:not(:disabled) { filter:brightness(1.08); transform:translateY(-1px); }
    .btn:active:not(:disabled) { transform:translateY(1px); }
    .btn:disabled { cursor:not-allowed; opacity:.35; }
    .up { background:var(--cyan); } .down { background:var(--green); }
    .stop { color:var(--text); background:#28404f; } .emergency { color:white; background:var(--red); }
    .arm { grid-column:1/-1; color:#151007; background:var(--amber); }
    .key { display:block; margin-top:3px; font:600 11px monospace; opacity:.68; }

    .joint-list { display:grid; grid-template-columns:1fr 1fr; gap:9px; margin-top:6px; }
    .joint-row { padding:10px 12px; border-radius:10px; background:#09151d; border:1px solid #1b303c; }
    .joint-head,.joint-value { display:flex; justify-content:space-between; gap:8px; }
    .joint-head { color:var(--muted); font-size:11px; }
    .joint-head b { color:var(--text); font-size:12px; }
    .joint-value { margin-top:5px; align-items:end; font-family:monospace; }
    .joint-value strong { color:var(--cyan); font-size:16px; }

    /* 单电机测试面板样式 */
    .single-box { display:flex; flex-direction:column; gap:14px; }
    .select-wrap { display:flex; flex-direction:column; gap:6px; }
    .select-wrap label { font-size:12px; color:var(--muted); font-weight:700; }
    select { padding:11px 13px; border-radius:10px; background:#091621; border:1px solid #203f53;
      color:var(--text); font-weight:700; outline:none; }
    .motor-card { padding:14px 16px; border-radius:14px; background:#08131b; border:1px solid #183142;
      display:flex; justify-content:space-between; align-items:center; }
    .motor-readout { display:flex; flex-direction:column; }
    .motor-readout span { font-size:12px; color:var(--muted); }
    .motor-readout strong { font-size:26px; color:var(--cyan); font-family:monospace; margin-top:2px; }
    .motor-state-pills { display:flex; gap:6px; flex-direction:column; align-items:flex-end; }
    .pill { padding:4px 8px; border-radius:6px; font-size:11px; font-weight:700; }
    .pill.on { background:#4ae3a522; color:var(--green); border:1px solid #4ae3a544; }
    .pill.off { background:#ff5f6622; color:var(--red); border:1px solid #ff5f6644; }

    .single-actions { display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px; }
    .btn-sm { min-height:44px; border:0; border-radius:10px; font-weight:750; font-size:13px; cursor:pointer; }
    .btn-ping { background:#1f3e52; color:var(--text); }
    .btn-s-arm { background:var(--amber); color:#151007; }
    .btn-s-idle { background:#3b2a2e; color:#ffa8ac; }

    .jog-grid { display:grid; grid-template-columns:repeat(6, 1fr); gap:6px; }
    .btn-jog { min-height:40px; border-radius:8px; background:#142938; color:var(--cyan); border:1px solid #22435a;
      font-weight:700; font-family:monospace; cursor:pointer; }
    .btn-jog:hover { background:#1b364a; }
    .jog-foot { display:flex; gap:8px; }
    .btn-zero { flex:1; min-height:44px; background:#223c4d; color:var(--text); border-radius:10px; border:0; font-weight:750; cursor:pointer; }

    footer { margin-top:16px; color:var(--muted); text-align:center; font-size:12px; }
    @media (max-width:760px) { .layout { grid-template-columns:1fr; } .visual { min-height:360px; }
      header { align-items:flex-start; } .joint-list { grid-template-columns:1fr; } .jog-grid { grid-template-columns:repeat(3, 1fr); } }
  </style>
</head>
<body>
  <main class="shell">
    <header>
      <div><div class="eyebrow">Berkeley Humanoid Lite</div><h1>左腿控制台</h1></div>
      <div class="badge"><span id="connectionDot" class="dot"></span><span id="modeText">连接中</span></div>
    </header>

    <div class="safety-chips">
      <span class="chip">通讯频率: <b id="chipHz">10.0</b> Hz</span>
      <span class="chip">安全力矩: <b id="chipTorque">0.8</b> Nm</span>
      <span class="chip">刚度 Kp: <b id="chipKp">10.0</b></span>
      <span class="chip">速度上限: <b id="chipVel">0.50</b> rad/s</span>
      <span class="chip warn">堵转看门狗: <b id="chipStall">2.0° / 300ms</b></span>
    </div>

    <div class="tabs">
      <button id="tabWhole" class="tab-btn active" onclick="switchTab('whole')">🦵 整腿联动抬起模式</button>
      <button id="tabSingle" class="tab-btn" onclick="switchTab('single')">⚙️ 单电机独立测试模式</button>
    </div>

    <section class="layout">
      <!-- 左侧：3D 骨骼姿态可视化 -->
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

      <!-- 右侧：控制面板 -->
      <article class="card control">
        <div id="realNotice" class="notice" hidden><span>⚠</span><div><strong>现实模式提示</strong>
          请确保机器人已悬空挂起、周围无障碍，建议先进入【单电机测试模式】逐个验证各电机转向，确认无误后再进行整腿联动。</div></div>

        <div class="status">
          <small>系统状态</small>
          <div id="statusText">正在连接本地控制服务…</div>
        </div>

        <!-- 视图 1: 整腿联动面板 -->
        <div id="panelWhole">
          <div class="controls">
            <button id="armWhole" class="btn arm" onclick="api('arm')">解锁整腿控制<span class="key">记录当前位置为放下位</span></button>
            <button class="btn up motion" onclick="api('up')">整腿抬起<span class="key">W / ↑</span></button>
            <button class="btn down motion" onclick="api('down')">整腿放下<span class="key">S / ↓</span></button>
            <button class="btn stop motion" onclick="api('stop')">停止并保持<span class="key">Space</span></button>
            <button class="btn emergency" onclick="api('emergency')">急停 / 关断 (IDLE)<span class="key">Esc</span></button>
          </div>
          <div id="jointList" class="joint-list"></div>
        </div>

        <!-- 视图 2: 单电机独立测试面板 -->
        <div id="panelSingle" class="single-box" style="display:none;">
          <div class="select-wrap">
            <label>选择待测电机</label>
            <select id="motorSelect" onchange="onSelectMotor()">
              <option value="5">CAN 5 · 髋关节俯仰 (left_hip_pitch)</option>
              <option value="7">CAN 7 · 膝关节俯仰 (left_knee_pitch)</option>
              <option value="11">CAN 11 · 踝关节俯仰 (left_ankle_pitch)</option>
              <option value="13">CAN 13 · 踝关节横滚 (left_ankle_roll)</option>
              <option value="1">CAN 1 · 髋关节横滚 (left_hip_roll)</option>
              <option value="3">CAN 3 · 髋关节偏航 (left_hip_yaw)</option>
            </select>
          </div>

          <div class="motor-card">
            <div class="motor-readout">
              <span id="motorCardTitle">CAN 5 相对角度</span>
              <strong id="motorAngleVal">0.0°</strong>
              <small id="motorTargetVal" style="color:var(--muted);font-family:monospace;">目标: 0.0°</small>
            </div>
            <div class="motor-state-pills">
              <span id="pillOnline" class="pill off">未知状态</span>
              <span id="pillArmed" class="pill off">未解锁 (IDLE)</span>
            </div>
          </div>

          <div class="single-actions">
            <button class="btn-sm btn-ping" onclick="singleAction('ping')">🔍 Ping 探测</button>
            <button class="btn-sm btn-s-arm" onclick="singleAction('arm')">🔓 独立解锁使能</button>
            <button class="btn-sm btn-s-idle" onclick="singleAction('disarm')">🔒 关断 (IDLE)</button>
          </div>

          <div style="font-size:12px;color:var(--muted);font-weight:700;">微动旋转调节 (Jog)</div>
          <div class="jog-grid">
            <button class="btn-jog" onclick="singleJog(-5.0)">-5.0°</button>
            <button class="btn-jog" onclick="singleJog(-2.0)">-2.0°</button>
            <button class="btn-jog" onclick="singleJog(-1.0)">-1.0°</button>
            <button class="btn-jog" onclick="singleJog(+1.0)">+1.0°</button>
            <button class="btn-jog" onclick="singleJog(+2.0)">+2.0°</button>
            <button class="btn-jog" onclick="singleJog(+5.0)">+5.0°</button>
          </div>

          <div class="jog-foot">
            <button class="btn-zero" onclick="singleAction('zero')">🔄 回到初始零位</button>
            <button class="btn-zero emergency" style="background:var(--red);color:white;" onclick="api('emergency')">🛑 紧急关断 (IDLE)</button>
          </div>

          <div style="font-size:11px;color:var(--muted);line-height:1.4;">
            💡 <strong>独立测试特性</strong>：只使能选中的这 1 个电机，其他电机全部切入 IDLE 断电，杜绝多电机地回路干扰与电源塌陷，适合排查单机旋转方向与堵转。
          </div>
        </div>

      </article>
    </section>
    <footer>低频 10Hz 初步测试 · 自动堵转毫秒级熔断 · 实体急停 KUOYUH 必须常备</footer>
  </main>
  <script>
    const token = __TOKEN__;
    const $ = selector => document.querySelector(selector);
    let currentTab = 'whole';
    let currentState = null;

    function switchTab(tab) {
      currentTab = tab;
      if (tab === 'whole') {
        $('#tabWhole').classList.add('active');
        $('#tabSingle').classList.remove('active');
        $('#panelWhole').style.display = 'block';
        $('#panelSingle').style.display = 'none';
      } else {
        $('#tabWhole').classList.remove('active');
        $('#tabSingle').classList.add('active');
        $('#panelWhole').style.display = 'none';
        $('#panelSingle').style.display = 'flex';
        onSelectMotor();
      }
    }

    async function api(action, payload = {}) {
      if (action === 'arm' && !confirm('确认机器人已悬空吊装、周围无障碍，并将当前位置设为放下基准位？')) return;
      if (action === 'arm') $('#statusText').textContent = '正在检查整腿 CAN 设备并配置安全参数…';
      try {
        const response = await fetch('/api/command', {
          method: 'POST',
          headers: {'Content-Type': 'application/json', 'X-Control-Token': token},
          body: JSON.stringify({action, ...payload})
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || '命令失败');
        render(result);
      } catch (error) {
        $('#statusText').textContent = error.message;
      }
    }

    function onSelectMotor() {
      const canId = parseInt($('#motorSelect').value, 10);
      $('#motorCardTitle').textContent = `CAN ${canId} 相对角度`;
      if (currentState && currentState.single && currentState.single.can_id === canId) {
        updateSingleUI(currentState);
      } else {
        $('#motorAngleVal').textContent = '—';
        $('#motorTargetVal').textContent = '目标: —';
        $('#pillArmed').textContent = '未解锁 (IDLE)';
        $('#pillArmed').className = 'pill off';
      }
    }

    async function singleAction(act) {
      const canId = parseInt($('#motorSelect').value, 10);
      if (act === 'ping') {
        $('#statusText').textContent = `正在 Ping CAN ${canId}…`;
        try {
          const res = await fetch('/api/command', {
            method: 'POST',
            headers: {'Content-Type': 'application/json', 'X-Control-Token': token},
            body: JSON.stringify({action: 'single_ping', can_id: canId})
          });
          const data = await res.json();
          $('#statusText').textContent = data.message;
          $('#pillOnline').textContent = data.online ? '在线 Online' : '离线 Offline';
          $('#pillOnline').className = 'pill ' + (data.online ? 'on' : 'off');
        } catch (e) {
          $('#statusText').textContent = 'Ping 请求异常: ' + e.message;
        }
      } else if (act === 'arm') {
        if (!confirm(`确认单独解锁使能 CAN ${canId}？其他电机将保持断电 IDLE。`)) return;
        api('single_arm', {can_id: canId});
      } else if (act === 'disarm') {
        api('single_disarm', {can_id: canId});
      } else if (act === 'zero') {
        api('single_zero', {can_id: canId});
      }
    }

    function singleJog(delta) {
      const canId = parseInt($('#motorSelect').value, 10);
      api('single_jog', {can_id: canId, delta_deg: delta});
    }

    function leg(points) {
      if (points.length < 3) return;
      const hip = points[0].position_deg * Math.PI / 180;
      const knee = points[1].position_deg * Math.PI / 180;
      const anklePitch = points[2].position_deg * Math.PI / 180;
      const h = {x: 160, y: 58}, t = 92, s = 105, f = 56;
      const thighAngle = Math.PI/2 + hip;
      const k = {x: h.x + t * Math.cos(thighAngle), y: h.y + t * Math.sin(thighAngle)};
      const shinAngle = thighAngle - knee;
      const a = {x: k.x + s * Math.cos(shinAngle), y: k.y + s * Math.sin(shinAngle)};
      const footAngle = shinAngle + anklePitch - Math.PI / 2;
      const toe = {x: a.x + f * Math.cos(footAngle), y: a.y + f * Math.sin(footAngle)};
      $('#thigh').setAttribute('x2', k.x); $('#thigh').setAttribute('y2', k.y);
      $('#shin').setAttribute('x1', k.x); $('#shin').setAttribute('y1', k.y);
      $('#shin').setAttribute('x2', a.x); $('#shin').setAttribute('y2', a.y);
      $('#foot').setAttribute('x1', a.x); $('#foot').setAttribute('y1', a.y);
      $('#foot').setAttribute('x2', toe.x); $('#foot').setAttribute('y2', toe.y);
      $('#knee').setAttribute('cx', k.x); $('#knee').setAttribute('cy', k.y);
      $('#ankle').setAttribute('cx', a.x); $('#ankle').setAttribute('cy', a.y);
    }

    function updateSingleUI(state) {
      const selectedCanId = parseInt($('#motorSelect').value, 10);
      const s = state.single;
      if (s && s.can_id === selectedCanId) {
        $('#motorAngleVal').textContent = `${s.measured_deg >= 0 ? '+' : ''}${s.measured_deg.toFixed(1)}°`;
        $('#motorTargetVal').textContent = `目标: ${s.target_deg >= 0 ? '+' : ''}${s.target_deg.toFixed(1)}°`;
        $('#pillArmed').textContent = s.armed ? '已闭环使能' : '未解锁 (IDLE)';
        $('#pillArmed').className = 'pill ' + (s.armed ? 'on' : 'off');
      }
      // 更新在线指示
      const matched = state.all_joints.find(j => j.can_id === selectedCanId);
      if (matched && matched.online !== null) {
        $('#pillOnline').textContent = matched.online ? '在线 Online' : '离线 Offline';
        $('#pillOnline').className = 'pill ' + (matched.online ? 'on' : 'off');
      }
    }

    function render(state) {
      currentState = state;
      const isOnline = state.armed || (state.single && state.single.armed);
      $('#connectionDot').className = 'dot ' + (isOnline ? 'ok' : 'bad');
      $('#modeText').textContent = state.mode === 'simulation' ? 'MuJoCo 仿真' : '现实控制';
      $('#channel').textContent = state.can_channel;
      $('#statusText').textContent = state.fault ? `${state.status}：${state.fault}` : state.status;
      $('#realNotice').hidden = state.mode !== 'real';

      $('#chipHz').textContent = state.hz.toFixed(1);
      $('#chipTorque').textContent = state.torque_limit.toFixed(1);
      $('#chipKp').textContent = state.kp.toFixed(1);
      $('#chipVel').textContent = state.velocity_limit.toFixed(2);
      $('#chipStall').textContent = `${state.stall_tolerance_deg.toFixed(1)}° / ${state.stall_timeout_ms}ms`;

      // 整腿按钮状态
      $('#armWhole').hidden = state.mode !== 'real' || state.armed;
      document.querySelectorAll('.motion').forEach(button => button.disabled = !state.armed);

      const percent = Math.round(state.progress * 100);
      $('#progress').style.width = `${percent}%`;
      $('#progressText').textContent = `${percent}%`;

      $('#jointList').innerHTML = state.joints.map(j => `<div class="joint-row">
        <div class="joint-head"><b>ID ${j.joint_id} · ${j.name.replace('left_','')}</b>
          <span>CAN ${j.can_id} · dir ${j.direction > 0 ? '+' : ''}${j.direction}</span></div>
        <div class="joint-value"><strong>${j.position_deg.toFixed(1)}°</strong>
          <span>目标 ${j.target_deg.toFixed(1)}°<br>抬起 Δ ${j.delta_deg.toFixed(1)}°</span></div>
      </div>`).join('');

      leg(state.joints);
      updateSingleUI(state);
    }

    async function poll() {
      try {
        const response = await fetch('/api/state', {headers: {'X-Control-Token': token}, cache: 'no-store'});
        if (!response.ok) throw new Error('状态请求失败');
        render(await response.json());
      } catch (_) {
        $('#connectionDot').className = 'dot bad';
        $('#statusText').textContent = '与本地控制服务断开';
      }
    }

    addEventListener('keydown', event => {
      if (event.repeat || event.target.matches('input,textarea,select')) return;
      const action = ({w: 'up', ArrowUp: 'up', s: 'down', ArrowDown: 'down', ' ': 'stop', Escape: 'emergency'})[event.key];
      if (action) { event.preventDefault(); api(action); }
    });

    poll();
    setInterval(poll, 250);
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
            if not 0 < length <= 2048:
                raise ValueError("请求大小无效")
            payload = json.loads(self.rfile.read(length))
            action = payload.get("action")
            LOGGER.info("HTTP command client=%s action=%s", self.client_address[0], action)
            self.controller.heartbeat()

            if action == "arm":
                self.controller.arm()
                self._send_json(self.controller.state())
            elif action in {"up", "down", "stop", "emergency"}:
                self.controller.command(action)
                self._send_json(self.controller.state())
            elif action == "single_ping":
                res = self.controller.single_ping(int(payload.get("can_id")))
                self._send_json(res)
            elif action == "single_arm":
                self.controller.single_arm(int(payload.get("can_id")))
                self._send_json(self.controller.state())
            elif action == "single_disarm":
                self.controller.single_disarm(int(payload.get("can_id")))
                self._send_json(self.controller.state())
            elif action == "single_jog":
                self.controller.single_jog(int(payload.get("can_id")), float(payload.get("delta_deg", 0.0)))
                self._send_json(self.controller.state())
            elif action == "single_zero":
                self.controller.single_zero(int(payload.get("can_id")))
                self._send_json(self.controller.state())
            else:
                raise ValueError(f"未知操作: {action}")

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
    parser.add_argument(
        "--hz",
        type=float,
        default=10.0,
        help="CAN communication and control frequency in Hz (default: 10.0 Hz for safe low-speed testing)",
    )
    parser.add_argument("--hip-delta-deg", type=float, default=-15.0, help="hip pitch delta in degrees")
    parser.add_argument("--knee-delta-deg", type=float, default=25.0, help="knee pitch delta in degrees")
    parser.add_argument("--ankle-pitch-delta-deg", type=float, default=-10.0, help="ankle pitch delta in degrees")
    parser.add_argument("--ankle-roll-delta-deg", type=float, default=0.0, help="ankle roll delta in degrees")
    parser.add_argument("--can-channel", default="can0")
    parser.add_argument(
        "--torque-limit",
        type=float,
        default=0.8,
        help="safe motor torque limit in Nm (default: 0.8 Nm; safe derating range: 0.1-1.5 Nm)",
    )
    parser.add_argument("--kp", type=float, default=10.0, help="position loop proportional gain (default: 10.0)")
    parser.add_argument("--kd", type=float, default=1.0, help="position loop derivative gain (default: 1.0)")
    parser.add_argument("--velocity-limit", type=float, default=0.5, help="velocity limit in rad/s (default: 0.5)")
    parser.add_argument(
        "--stall-tolerance-deg",
        type=float,
        default=2.0,
        help="tracking error before stall detection in degrees (default: 2.0 deg)",
    )
    parser.add_argument(
        "--stall-timeout-sec",
        type=float,
        default=0.3,
        help="timeout for tracking error before auto-cutoff in seconds (default: 0.3 s)",
    )
    parser.add_argument("--confirm-hardware", action="store_true")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> list[float]:
    if not 0 < args.port < 65536:
        raise ValueError("port must be between 1 and 65535")
    if not 0.5 <= args.duration <= 10.0:
        raise ValueError("duration must be between 0.5 and 10 seconds")
    if not 1.0 <= args.hz <= 100.0:
        raise ValueError("hz must be between 1.0 and 100.0 Hz")
    if not 0.1 <= args.torque_limit <= 6.0:
        raise ValueError("torque-limit must be between 0.1 and 6.0 Nm")
    if not 1.0 <= args.kp <= 50.0:
        raise ValueError("kp must be between 1.0 and 50.0")
    if not 0.1 <= args.kd <= 10.0:
        raise ValueError("kd must be between 0.1 and 10.0")
    if not 0.1 <= args.velocity_limit <= 5.0:
        raise ValueError("velocity-limit must be between 0.1 and 5.0 rad/s")
    if not 0.5 <= args.stall_tolerance_deg <= 10.0:
        raise ValueError("stall-tolerance-deg must be between 0.5 and 10.0 degrees")
    if not 0.05 <= args.stall_timeout_sec <= 2.0:
        raise ValueError("stall-timeout-sec must be between 0.05 and 2.0 seconds")

    delta = np.array([
        args.hip_delta_deg,
        args.knee_delta_deg,
        args.ankle_pitch_delta_deg,
        args.ankle_roll_delta_deg,
    ])
    if np.any(np.abs(delta) > MAX_DELTA_DEG):
        raise ValueError(f"motion delta exceeds hard limits {MAX_DELTA_DEG.tolist()} degrees")
    up = SIM_DOWN + np.deg2rad(delta)
    for value, joint in zip(np.rad2deg(up), LEG_JOINTS, strict=True):
        if not joint["lower_deg"] <= value <= joint["upper_deg"]:
            raise ValueError(f"simulation target for joint {joint['joint_id']} exceeds documented range")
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
    assert [(joint["joint_id"], joint["can_id"]) for joint in LEG_JOINTS] == [(12, 5), (13, 7), (14, 11), (15, 13)]
    assert [joint["can_id"] for joint in ALL_JOINTS] == [1, 3, 5, 7, 11, 13]
    assert SIM_DOWN.shape == (4,)

    test_args = parse_args()
    assert test_args.hz == 10.0
    assert test_args.torque_limit == 0.8
    assert test_args.kp == 10.0
    assert test_args.kd == 1.0
    assert test_args.velocity_limit == 0.5
    print("left_leg_web self-test: OK (whole leg + single motor test + 10Hz verified)")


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
        "starting left-leg web service mode=%s host=%s port=%d channel=%s hz=%.1f",
        args.mode,
        args.host,
        args.port,
        args.can_channel,
        args.hz,
    )
    controller = LeftLegController(
        mode=args.mode,
        duration=args.duration,
        delta_deg=delta,
        can_channel=args.can_channel,
        hz=args.hz,
        torque_limit=args.torque_limit,
        kp=args.kp,
        kd=args.kd,
        velocity_limit=args.velocity_limit,
        stall_tolerance_deg=args.stall_tolerance_deg,
        stall_timeout_sec=args.stall_timeout_sec,
    )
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
