"""
侦察状态 —— 在侦察区域上方双线扫描 (仅航线, 无 USB 相机推理)
==============================================================
不进行机载 YOLO/OpenCV 推理。侦察使用 FPV 相机，由地面站人员观看视频判读。
系统层自动录制全局视频 + 遥测日志。

航线几何:
  侦察区中心前向 59m, 半宽 3m (总宽 6m), 高度 5m, 速度 1 m/s
  线1: N=59,  E(-3 → +3)
  线2: N=56,  E(+3 → -3)   (后退 3m)

  坐标系: 场地 NED (north=前, east=右, down=下)

用法 (build_mission 中):
  TransitState → ReconState → LandState

与当前项目适配:
  - vision_enabled 保持 False (无 YOLO/OpenCV)
  - 系统层仍全局录制视频 (flight_record.mp4)
"""

import math
import time

from mavsdk.offboard import PositionNedYaw

from .base_state import BaseState, ExecutionResult
from config import (RECON_ALTITUDE_M, RECON_SPEED_MPS,
                    ARRIVAL_THRESHOLD_M)

# ── 侦察航线几何 ────────────────────────────────────
RECON_START_DISTANCE_M = 59.0   # 起飞点到侦察扫描起点距离 (m)
RECON_RIGHT_HALF = 3.0          # 半宽 (m), 总宽 6m
RECON_LINE_SPACING = 3.0        # 双线间距 (m)
RECON_POST_HOVER_S = 1.0        # 扫描后悬停 (s)
# ────────────────────────────────────────────────────


class ReconState(BaseState):
    """侦察区双线扫描 — 仅航线飞行, 无 USB 相机推理。"""

    def __init__(self, timeout_s: float = 120):
        super().__init__("Recon", timeout_s)
        self._waypoints_ned = []   # 真北 NED 航点 (field_to_ned 转换后)
        self._wp_index = 0
        self._original_vel_max = None

        # 阶段: "transit" → "scan" → "stabilize"
        self._phase = "transit"
        self._phase_start = 0.0
        self._seg_start = 0.0

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    async def enter(self, interface):
        await super().enter(interface)

        # 侦察已由 DropState 链执行过，跳过
        if interface.shared.get("recon_done"):
            self.is_completed = True
            return

        fwd = RECON_START_DISTANCE_M
        half = RECON_RIGHT_HALF
        gap = RECON_LINE_SPACING
        alt = -(RECON_ALTITUDE_M)  # down 为正

        # 场地 NED 航点 (north=前, east=右, down=下)
        # Line 1: E(-3→+3) @ N=59
        # Line 2: E(+3→-3) @ N=56 (后退 3m)
        wp_field = [
            PositionNedYaw(fwd,       -half, alt, 0.0),   # WP0: 线1起点 (左, 59,-3)
            PositionNedYaw(fwd,       +half, alt, 0.0),   # WP1: 线1终点 (右, 59,+3)
            PositionNedYaw(fwd - gap, +half, alt, 0.0),   # WP2: 线2起点 (右, 56,+3)
            PositionNedYaw(fwd - gap, -half, alt, 0.0),   # WP3: 线2终点 (左)
        ]

        # 转换到真北 NED
        self._waypoints_ned = [interface.field_to_ned(wp) for wp in wp_field]

        self._wp_index = 0
        self._phase = "transit"
        self._phase_start = 0.0
        self._seg_start = 0.0

        # -- 启动 PX4 原生位置飞行, 飞向 WP0 --
        self._original_vel_max = await interface.start_position_flight(
            self._waypoints_ned[0], RECON_SPEED_MPS)

        # 估算 transit 距离
        pos = await interface.get_position_ned()
        wp0 = self._waypoints_ned[0]
        transit_dist = math.hypot(
            wp0.north_m - pos.north_m,
            wp0.east_m - pos.east_m,
        )
        self._transit_est = transit_dist / RECON_SPEED_MPS if RECON_SPEED_MPS > 0 else 10

        print(f"[侦察] 飞向扫描起点 "
              f"N({fwd:.0f}) E({-half:.0f}) H({RECON_ALTITUDE_M:.0f}m), "
              f"距离约 {transit_dist:.1f}m, 预计 {self._transit_est:.1f}s",
              flush=True)
        print(f"[侦察] 线1: E({-half:.0f}→{+half:.0f}) @ N({fwd:.0f}), "
              f"线2: E({+half:.0f}→{-half:.0f}) @ N({fwd - gap:.0f}), "
              f"速度 {RECON_SPEED_MPS:.1f} m/s",
              flush=True)

    async def execute(self, interface):
        if self.is_completed:
            return ExecutionResult(done=True)

        if self.is_timed_out():
            self.error = "侦察超时"
            return ExecutionResult(done=True)

        # ═══════════════════════════════════════════════
        # 阶段 1: transit — 飞向扫描起点
        # ═══════════════════════════════════════════════
        if self._phase == "transit":
            pos = await interface.get_position_ned()
            wp0 = self._waypoints_ned[0]
            h_dist = math.hypot(
                wp0.north_m - pos.north_m,
                wp0.east_m - pos.east_m,
            )
            alt = await interface.get_altitude()

            phase_elapsed = self.elapsed() - self._phase_start
            arrived = (h_dist < ARRIVAL_THRESHOLD_M
                       and abs(alt - RECON_ALTITUDE_M) < 0.5)
            timed_out = phase_elapsed > self._transit_est * 1.5

            if arrived or timed_out:
                if timed_out:
                    print(f"[侦察] transit 超时 (距离 {h_dist:.1f}m), "
                          f"强制开始扫描", flush=True)
                else:
                    print(f"[侦察] 到达起点 (距离 {h_dist:.1f}m), "
                          f"开始扫描", flush=True)
                self._phase = "scan"
                self._seg_start = self.elapsed()

                # 刷新心跳: 飞向 WP0 (也是线1起点)
                interface.update_setpoint(wp0)

            return ExecutionResult()

        # ═══════════════════════════════════════════════
        # 阶段 2: scan — 航点推进 (时间驱动)
        # ═══════════════════════════════════════════════
        if self._phase == "scan":
            total_wps = len(self._waypoints_ned)

            # 计算本航段距离和预期时间
            if self._wp_index == 0:
                seg_dist = 0
            else:
                prev = self._waypoints_ned[self._wp_index - 1]
                cur = self._waypoints_ned[self._wp_index]
                seg_dist = math.hypot(
                    cur.north_m - prev.north_m,
                    cur.east_m - prev.east_m,
                )
            est_time = seg_dist / RECON_SPEED_MPS if seg_dist > 0 else 0.5
            seg_elapsed = self.elapsed() - self._seg_start

            alt = await interface.get_altitude()
            alt_ok = abs(alt - RECON_ALTITUDE_M) < 0.5

            if seg_elapsed > est_time and alt_ok:
                self._wp_index += 1

                if self._wp_index < total_wps:
                    # 推进到下一航点 — 刷新心跳 setpoint
                    next_wp = self._waypoints_ned[self._wp_index]
                    interface.update_setpoint(next_wp)
                    self._seg_start = self.elapsed()
                    print(f"[侦察] 航点 {self._wp_index}/{total_wps}",
                          flush=True)
                else:
                    print("[侦察] 扫描完成, 悬停稳定 1s...", flush=True)
                    self._phase = "stabilize"
                    self._phase_start = self.elapsed()

            return ExecutionResult()

        # ═══════════════════════════════════════════════
        # 阶段 3: stabilize — 扫描后悬停
        # ═══════════════════════════════════════════════
        if self._phase == "stabilize":
            if self.elapsed() - self._phase_start > RECON_POST_HOVER_S:
                print("[侦察] 完成", flush=True)
                self.is_completed = True
                return ExecutionResult(done=True)
            return ExecutionResult()

        return ExecutionResult()

    async def exit(self, interface):
        interface.shared["recon_done"] = True
        await interface.restore_cruise_speed(self._original_vel_max)
        await super().exit(interface)
