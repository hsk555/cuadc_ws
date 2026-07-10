"""
采集状态 —— 矩形航线飞行 + 消费系统层 YOLO 推理结果
====================================================
系统层 (main_fsm.py) 每 tick 自动:
  1. capture → write_video → feed(VisionWorker)
  2. sync latest_dets → interface.shared
  3. VisionWorker 后台写入 infer_{source}.csv

SearchVideoCap 仅:
  - 飞矩形航线 (与 SearchState 相同)
  - 读取 shared 推理结果用于统计打印
  - 固定飞行 laps 圈后正常完成

与 SearchState 的区别:
  SearchState:     无限巡逻 + 直径匹配 → 抢占 AlignState
  SearchVideoCap:  固定圈数 + 仅统计打印 → 正常完成
"""

import math
import time
from typing import TYPE_CHECKING

from mavsdk.offboard import PositionNedYaw

from .base_state import BaseState, ExecutionResult
from config import (CRUISE_ALTITUDE_M, ARRIVAL_THRESHOLD_M,
                    SEARCH_SPEED_MPS,
                    SEARCH_RECT_HALF_N_M, SEARCH_RECT_HALF_E_M,
                    SEARCH_RECT_CENTER_N_M, SEARCH_RECT_CENTER_E_M)

if TYPE_CHECKING:
    from interface import PX4Interface


class SearchVideoCapState(BaseState):
    """
    采集模式: 固定圈矩形航线 + 系统层 YOLO 推理已在后台自动运行。

    参数:
      laps:      飞行圈数 (默认 2)
      timeout_s: 超时秒数 (默认 120)
    """

    def __init__(self, laps: int = 2, timeout_s: float = 120):
        super().__init__("SearchVideoCap", timeout_s)
        self.laps = laps
        self._rect_waypoints = []
        self._wp_index = 0
        self._lap_count = 0
        self._original_vel_max = None
        self._debug_counter = 0
        self._debug_t0 = 0.0
        self._det_total = 0

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    async def enter(self, interface: "PX4Interface"):
        await super().enter(interface)

        # ---- 启用系统层视觉 (仅 YOLO, 不做圆检测) ----
        interface.shared["vision_enabled"] = True
        interface.shared["vision_mode"] = "yolo"
        interface.shared["vision_source"] = self.name

        # ---- 矩形航线四顶点 (与 SearchState 一致) ----
        cn = SEARCH_RECT_CENTER_N_M
        ce = SEARCH_RECT_CENTER_E_M
        hn = SEARCH_RECT_HALF_N_M
        he = SEARCH_RECT_HALF_E_M
        self._rect_waypoints = [
            PositionNedYaw(cn - hn, ce + he, -CRUISE_ALTITUDE_M, 0.0),
            PositionNedYaw(cn + hn, ce + he, -CRUISE_ALTITUDE_M, 0.0),
            PositionNedYaw(cn + hn, ce - he, -CRUISE_ALTITUDE_M, 0.0),
            PositionNedYaw(cn - hn, ce - he, -CRUISE_ALTITUDE_M, 0.0),
        ]
        for i in range(len(self._rect_waypoints)):
            prev = self._rect_waypoints[(i - 1) % len(self._rect_waypoints)]
            dn = self._rect_waypoints[i].north_m - prev.north_m
            de = self._rect_waypoints[i].east_m - prev.east_m
            yaw = math.degrees(math.atan2(de, dn))
            self._rect_waypoints[i] = PositionNedYaw(
                self._rect_waypoints[i].north_m,
                self._rect_waypoints[i].east_m,
                self._rect_waypoints[i].down_m,
                yaw,
            )
        self._wp_index = 0
        self._lap_count = 0

        target = interface.field_to_ned(self._rect_waypoints[0])
        self._original_vel_max = await interface.start_position_flight(
            target, SEARCH_SPEED_MPS)

        total_wps = len(self._rect_waypoints)
        print(f"[采集] {self.laps} 圈矩形航线, "
              f"{total_wps}×{self.laps}={total_wps * self.laps} 段, "
              f"高度 {CRUISE_ALTITUDE_M:.1f}m, 速度 {SEARCH_SPEED_MPS:.1f} m/s, "
              f"超时 {self.timeout_s}s",
              flush=True)
        self._debug_t0 = time.monotonic()

    async def execute(self, interface: "PX4Interface"):
        # ---- 超时 ----
        if self.is_timed_out():
            print(f"[采集] 超时 ({self.timeout_s}s), "
                  f"完成 {self._lap_count} 圈",
                  flush=True)
            self.is_completed = True
            return ExecutionResult(done=True)

        # ---- 圈数完成 ----
        total_wps = len(self._rect_waypoints)
        if self._lap_count >= self.laps:
            print(f"[采集] {self.laps} 圈完成", flush=True)
            self.is_completed = True
            return ExecutionResult(done=True)

        # ---- 飞到当前航点 ----
        arrived = await self._fly_to_target(interface, self._wp_index)

        # ---- 消费系统层推理结果 (仅统计) ----
        dets = interface.shared.get("latest_dets", [])
        if dets:
            self._det_total += len(dets)

        # 调试输出 (~1 Hz)
        self._debug_counter += 1
        if self._debug_counter % 20 == 0:
            elapsed = time.monotonic() - self._debug_t0
            lag = interface.shared.get("vision_lag", -1)
            print(f"[采集] t+{elapsed:.0f}s  "
                  f"圈 {self._lap_count + 1}/{self.laps}  "
                  f"航点 {self._wp_index + 1}/{total_wps}  "
                  f"lag={lag}f  dets={len(dets)}  "
                  f"累计检测 {self._det_total}",
                  flush=True)

        if not arrived:
            return ExecutionResult()

        # ---- 到达 → 推进 ----
        self._wp_index += 1
        if self._wp_index >= total_wps:
            self._wp_index = 0
            self._lap_count += 1
            print(f"[采集] 第 {self._lap_count}/{self.laps} 圈完成", flush=True)

        if self._lap_count < self.laps:
            target = interface.field_to_ned(
                self._rect_waypoints[self._wp_index])
            interface.update_setpoint(target)

        return ExecutionResult()

    async def exit(self, interface: "PX4Interface"):
        await interface.restore_cruise_speed(self._original_vel_max)
        interface.shared["vision_enabled"] = False
        interface.shared["vision_mode"] = "off"
        await super().exit(interface)

    # ------------------------------------------------------------------
    # 航点飞行
    # ------------------------------------------------------------------

    async def _fly_to_target(self, interface: "PX4Interface",
                              wp_idx: int) -> bool:
        target = interface.field_to_ned(self._rect_waypoints[wp_idx])
        interface.update_setpoint(target)
        pos = await interface.get_position_ned()
        dn = target.north_m - pos.north_m
        de = target.east_m - pos.east_m
        return math.hypot(dn, de) < ARRIVAL_THRESHOLD_M
