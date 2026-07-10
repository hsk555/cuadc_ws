"""
搜索状态 —— 矩形航线巡逻 + 消费系统层 YOLO+OpenCV 推理结果。
==============================================================
不再自行相机捕获/推理。系统层 (main_fsm.py) 每 tick 自动:
  1. capture → write_video → feed(VisionWorker)
  2. sync latest_dets / latest_circles → interface.shared

SearchState 仅从 shared 读取推理结果，做直径匹配和目标决策。

飞行模式：
  沿矩形航线四顶点循环飞行。检测到目标圆柱体后，
  匹配直径判断瓶型（15cm / 20cm），通过栈式抢占切入 AlignState。

坐标系：
  图像上方 = 场地北，图像右方 = 场地东
  pixel_to_ned_offset 将圆心像素坐标转换为场地 NED 偏移量。
"""

import math
from dataclasses import dataclass
from typing import Tuple, TYPE_CHECKING

from mavsdk.offboard import PositionNedYaw

from mavsdk.offboard import PositionNedYaw

from .base_state import BaseState, ExecutionResult
from .align import AlignState
from .align_precise import AlignPreciseState
from .drop import DropState
from .post_drop_nav import PostDropNavState
from .recon import ReconState
from config import (CRUISE_ALTITUDE_M, ARRIVAL_THRESHOLD_M,
                    EPSILON_DIAMETER_CM,
                    SEARCH_SPEED_MPS,
                    SEARCH_RECT_HALF_N_M, SEARCH_RECT_HALF_E_M,
                    SEARCH_RECT_CENTER_N_M, SEARCH_RECT_CENTER_E_M)
from vision.circle_detector import DEFAULT_CAMERA_MATRIX

if TYPE_CHECKING:
    from interface import PX4Interface

_FX = float(DEFAULT_CAMERA_MATRIX[0, 0])
_FY = float(DEFAULT_CAMERA_MATRIX[1, 1])
_CX = float(DEFAULT_CAMERA_MATRIX[0, 2])
_CY = float(DEFAULT_CAMERA_MATRIX[1, 2])
_BUCKET_HEIGHT_M = 0.30


# ---------------------------------------------------------------------------
# 像素 → NED
# ---------------------------------------------------------------------------

def pixel_to_ned_offset(cx_px: float, cy_px: float, alt_rel_m: float,
                        fx: float = _FX, fy: float = _FY,
                        cx: float = _CX, cy: float = _CY,
                        bucket_h: float = _BUCKET_HEIGHT_M) -> Tuple[float, float]:
    """下视相机像素坐标 → 场地 NED 偏移 (north_m, east_m)。"""
    z_c = alt_rel_m - bucket_h
    if z_c <= 0:
        return (0.0, 0.0)
    dx = cx_px - cx
    dy = cy_px - cy
    dx = cx_px - cx
    dy = cy_px - cy
    east_m = dx * z_c / fx
    north_m = -dy * z_c / fy
    north_m = -dy * z_c / fy
    return (north_m, east_m)


@dataclass
class CylinderTarget:
    """SearchState 检测目标，AlignState 通过 .ned_offset[0/1] 消费。"""
    ned_offset: Tuple[float, float]
    diameter_m: float
    conf: float
    circle_cx_px: int
    circle_cy_px: int


class SearchState(BaseState):
    """矩形航线搜索 —— 消费系统层 YOLO+OpenCV 推理结果。"""

    def __init__(self, timeout_s: float = 120):
        super().__init__("Search", timeout_s)
        self.goal = [0, 0]          # 0=未找到, 1=已找到
        self._rect_waypoints = []
        self._wp_index = 0
        self._original_vel_max = None
        self._debug_counter = 0
        self._debug_t0 = 0.0

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    async def enter(self, interface: "PX4Interface"):
        await super().enter(interface)

        # ---- 启用系统层视觉 (YOLO + OpenCV) ----
        interface.shared["vision_enabled"] = True
        interface.shared["vision_mode"] = "yolo+opencv"
        interface.shared["vision_source"] = self.name

        # ---- 矩形航线四顶点 ----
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

        target = interface.field_to_ned(self._rect_waypoints[0])
        self._original_vel_max = await interface.start_position_flight(
            target, SEARCH_SPEED_MPS)

        print(f"[搜索] 矩形航线, {len(self._rect_waypoints)} 航点, "
              f"高度 {CRUISE_ALTITUDE_M:.1f}m, 速度 {SEARCH_SPEED_MPS:.1f} m/s",
              flush=True)
        self._debug_t0 = __import__("time").monotonic()

    async def execute(self, interface: "PX4Interface"):
        if self.is_timed_out():
            self.error = "搜索超时"
            return ExecutionResult(done=True)

        # ---- 飞到当前航点 ----
        arrived = await self._fly_to_target(interface, self._wp_index)

        # ---- 消费系统层推理结果 (Worker 后台异步处理) ----
        alt = interface.health.altitude_m
        circles = interface.shared.get("latest_circles", [])
        result_frame = interface.shared.get("latest_frame_idx", -1)
        current_frame = interface.shared.get("recorder").frame_idx
        lag = current_frame - result_frame if result_frame >= 0 else -1

        for circle_data in circles:
            if not circle_data.get("edge_success"):
                continue

            diameter_cm = circle_data["diameter_m"] * 100

            # 匹配 15cm 瓶
            if (abs(diameter_cm - 15) <= EPSILON_DIAMETER_CM
                    and self.goal[0] == 0):
                self.goal[0] = 1
                self._save_detection(
                    interface, bottle=1, circle_data=circle_data, alt_m=alt)
                return ExecutionResult(interrupt=AlignState(bottle_index=1))

            # 匹配 20cm 瓶
            if (abs(diameter_cm - 20) <= EPSILON_DIAMETER_CM
                    and self.goal[1] == 0):
                self.goal[1] = 1
                self._save_detection(
                    interface, bottle=2, circle_data=circle_data, alt_m=alt)
                return ExecutionResult(interrupt=AlignState(bottle_index=2))

        # 调试输出
        self._debug_counter += 1
        if self._debug_counter % 20 == 0:
            import time as _time
            elapsed = _time.monotonic() - self._debug_t0
            print(f"[搜索] t+{elapsed:.0f}s  "
                  f"lag={lag}f  dets={len(circles)}  "
                  f"goal=[{self.goal[0]},{self.goal[1]}]",
                  flush=True)

        if not arrived:
            return ExecutionResult()
            return ExecutionResult()

        self._wp_index = (self._wp_index + 1) % len(self._rect_waypoints)
        target = interface.field_to_ned(self._rect_waypoints[self._wp_index])
        interface.update_setpoint(target)
        return ExecutionResult()

    async def exit(self, interface: "PX4Interface"):
        await interface.restore_cruise_speed(self._original_vel_max)
        # 关闭视觉 (Worker 停止推理当前 source)
        interface.shared["vision_enabled"] = False
        interface.shared["vision_mode"] = "off"
        await super().exit(interface)

    # ------------------------------------------------------------------
    # 航点飞行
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

    # ------------------------------------------------------------------
    # 检测结果 → 共享缓存
    # ------------------------------------------------------------------

    def _save_detection(self, interface: "PX4Interface", bottle: int,
                        circle_data: dict, alt_m: float):
        """将检测结果写入 interface.shared，供 AlignState 读取。"""
        det = circle_data.get("det", {})
        circle_result = circle_data.get("circle")
        if circle_result is None:
            return

        ned = pixel_to_ned_offset(
            circle_result.cx_px, circle_result.cy_px, alt_m)
        target = CylinderTarget(
            ned_offset=ned,
            diameter_m=circle_data["diameter_m"],
            conf=det.get("conf", 0.0),
            circle_cx_px=circle_result.cx_px,
            circle_cy_px=circle_result.cy_px,
        )
        if "drop_targets" not in interface.shared:
            interface.shared["drop_targets"] = [None, None]
        interface.shared["drop_targets"][bottle - 1] = target
