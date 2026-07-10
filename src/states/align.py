"""
粗对准状态 —— 位置控制飞去目标 + 速度P伺服微调 + 编排下游链。

由 SearchState 在 investigate 验证通过后 push 进来。

内部阶段:
  transit          → 位置控制飞向目标（视觉跟踪持续更新）
  servo            → 速度 P 控制精调
  [下游链]         → descend → fine_align → drop
  done             → SearchState resume

参数:
  bottle_index: 1 或 2，由 SearchState 传入
"""

import math

from mavsdk.offboard import PositionNedYaw, VelocityNedYaw

from .base_state import BaseState, ExecutionResult
from .align_precise import AlignPreciseState
from .drop import DropState
from config import (
    DROP_ALIGN_ALTITUDE_M,
    ALIGN_THRESHOLD_M,
    ARRIVAL_THRESHOLD_M,
    BUCKET_HEIGHT_M,
    VISUAL_SERVO_KP,
    EPSILON_DIAMETER_CM,
    YOLO_CONFIDENCE_THRESHOLD, CIRCLE_CONF_THRESHOLD,
)
from vision.camera import capture_frame_async
from vision.circle_detector import DEFAULT_CAMERA_MATRIX
from vision.pipeline import VisionPipeline


class AlignState(BaseState):
    """粗对准 + 编排 descend→fine_align→drop 链。"""

    def __init__(self, bottle_index: int, timeout_s: float = 90):
        super().__init__("Align", timeout_s)
        self.bottle_index = bottle_index

        # ---- 内部阶段 ----
        self._phase: str = "transit"  # transit → servo → [chain]

        # ---- 下游链 ----
        self._chain_step: str = ""    # "descend" → "fine_align" → "drop" → "done"

        # ---- 目标追踪 ----
        self._target = None
        self._enter_position = None
        self._enter_alt: float = 0.0

        # ---- 视觉流水线 (与 search.py 一致的 OpenCV 管道) ----
        self._pipeline = VisionPipeline(
            model_path=None,
            yolo_conf=YOLO_CONFIDENCE_THRESHOLD,
            circle_conf_threshold=CIRCLE_CONF_THRESHOLD,
        )
        # 相机内参 — 用于 pixel→NED
        self._fx = float(DEFAULT_CAMERA_MATRIX[0, 0])
        self._fy = float(DEFAULT_CAMERA_MATRIX[1, 1])
        self._cx = float(DEFAULT_CAMERA_MATRIX[0, 2])
        self._cy = float(DEFAULT_CAMERA_MATRIX[1, 2])

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    async def enter(self, interface):
        await super().enter(interface)

        # 记录进入位置
        pos = await interface.get_position_ned()
        self._enter_position = pos
        self._enter_alt = await interface.get_altitude()

        # 自行检测目标 — VisionPipeline (YOLO → Canny → Contour+fitEllipse)
        try:
            frame = await capture_frame_async()
            alt = await interface.get_altitude()
            results = self._pipeline.process_frame(frame, alt_rel_m=alt)

            # 筛选匹配 15cm/20cm 的最近有效圆
            best, best_dist = None, float('inf')
            for r in results:
                if not r["edge_success"]:
                    continue
                dia_cm = r["diameter_m"] * 100
                if not (abs(dia_cm - 15) < EPSILON_DIAMETER_CM
                        or abs(dia_cm - 20) < EPSILON_DIAMETER_CM):
                    continue
                circle = r["circle"]
                z_c = alt - BUCKET_HEIGHT_M
                if z_c <= 0:
                    continue
                e = (circle.cx_px - self._cx) * z_c / self._fx
                n = -(circle.cy_px - self._cy) * z_c / self._fy
                d = n**2 + e**2
                if d < best_dist:
                    best_dist = d
                    best = {"ned_offset": (n, e), "cx_px": circle.cx_px,
                            "cy_px": circle.cy_px, "diameter_m": r["diameter_m"]}

            if best is None:
                self.error = "未检测到 15cm/20cm 目标桶"
                print(f"[粗对准] 错误: {self.error}")
                return

            self._target = best
            print(f"[粗对准] 目标 NED 偏移: "
                  f"N({best['ned_offset'][0]:.3f}) E({best['ned_offset'][1]:.3f}) "
                  f"米, dia={best['diameter_m']*100:.1f}cm")

        except Exception as e:
            self.error = f"视觉检测失败: {e}"
            print(f"[粗对准] 错误: {self.error}")
            return

        # 初始位置 setpoint
        n, e = self._target["ned_offset"]
        dn, de = self._rotate_offset(n, e, interface.FIELD_YAW_DEG)
        sp = PositionNedYaw(
            self._enter_position.north_m + dn,
            self._enter_position.east_m + de,
            -self._enter_alt, interface.get_yaw())
        interface.update_setpoint(sp)

        self._phase = "transit"
        print("[粗对准] 进入 transit (位置控制)")

    async def execute(self, interface):
        if self.error:
            print(f"[粗对准] 错误退出: {self.error}")
            return ExecutionResult(done=True)

        if self.is_timed_out():
            self.error = "粗对准超时"
            print("[粗对准] 超时退出")
            return ExecutionResult(done=True)

        # ---- 下游链编排 ----
        if self._chain_step == "descend":
            self._chain_step = "fine_align"
            print(f"[粗对准] 调度: 下降至 {DROP_ALIGN_ALTITUDE_M}m")
            return ExecutionResult(interrupt=DescendState(self.bottle_index))

        elif self._chain_step == "fine_align":
            self._chain_step = "drop"
            print(f"[粗对准] 调度: 精细对准 (瓶子 {self.bottle_index})")
            return ExecutionResult(interrupt=AlignPreciseState(
                bottle_index=self.bottle_index, skip_descend=True))

        elif self._chain_step == "drop":
            self._chain_step = "done"
            print(f"[粗对准] 调度: 投放 (瓶子 {self.bottle_index})")
            return ExecutionResult(interrupt=DropState(
                bottle_index=self.bottle_index))

        elif self._chain_step == "done":
            print("[粗对准] 链完成 → 退出")
            self.is_completed = True
            return ExecutionResult(done=True)

        # ---- 视觉跟踪 — VisionPipeline (YOLO → Canny → Contour+fitEllipse) ----
        try:
            frame = await capture_frame_async()
            alt = await interface.get_altitude()
            results = self._pipeline.process_frame(frame, alt_rel_m=alt)

            if results:
                t_n, t_e = self._target["ned_offset"]
                best_match, best_dist = None, float('inf')
                for r in results:
                    if not r["edge_success"]:
                        continue
                    circle = r["circle"]
                    z_c = alt - BUCKET_HEIGHT_M
                    if z_c <= 0:
                        continue
                    e = (circle.cx_px - self._cx) * z_c / self._fx
                    n = -(circle.cy_px - self._cy) * z_c / self._fy
                    d = (n - t_n)**2 + (e - t_e)**2
                    if d < best_dist:
                        best_dist = d
                        best_match = {"ned_offset": (n, e)}

                if best_match and best_dist < 1.0:
                    self._target["ned_offset"] = best_match["ned_offset"]

        except Exception as e:
            print(f"[粗对准] 视觉异常: {e}")

        # ---- 阶段分发 ----
        if self._phase == "transit":
            return await self._do_transit(interface)
        elif self._phase == "servo":
            return await self._do_servo(interface)

        return ExecutionResult()

    async def _do_transit(self, interface):
        if self._target is None:
            return ExecutionResult()

        n, e = self._target["ned_offset"]
        if abs(n) < ARRIVAL_THRESHOLD_M and abs(e) < ARRIVAL_THRESHOLD_M:
            self._phase = "servo"
            print(f"[粗对准] 到达目标附近 → 速度P伺服")
            return ExecutionResult()

        dn, de = self._rotate_offset(n, e, interface.FIELD_YAW_DEG)
        pos = await interface.get_position_ned()
        sp = PositionNedYaw(
            pos.north_m + dn,
            pos.east_m + de,
            pos.down_m, interface.get_yaw())
        interface.update_setpoint(sp)
        return ExecutionResult()

    async def _do_servo(self, interface):
        if self._target is None:
            return ExecutionResult()

        n, e = self._target["ned_offset"]
        if abs(n) < ALIGN_THRESHOLD_M and abs(e) < ALIGN_THRESHOLD_M:
            interface.clear_velocity()
            self._chain_step = "descend"
            self._phase = ""
            print("[粗对准] 对准成功 → 启动下游链")
            return ExecutionResult()

        vn = VISUAL_SERVO_KP * n
        ve = VISUAL_SERVO_KP * e
        vn, ve = self._rotate_offset(vn, ve, interface.FIELD_YAW_DEG)
        vel = VelocityNedYaw(vn, ve, 0.0, interface.get_yaw())
        interface.update_velocity_setpoint(vel)
        return ExecutionResult()

    async def exit(self, interface):
        interface.clear_velocity()
        await super().exit(interface)

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------

    @staticmethod
    def _rotate_offset(n, e, yaw_deg):
        theta = math.radians(yaw_deg)
        dn = n * math.cos(theta) - e * math.sin(theta)
        de = n * math.sin(theta) + e * math.cos(theta)
        return dn, de


class DescendState(BaseState):
    """下降到投放高度。"""

    def __init__(self, bottle_index: int, timeout_s: float = 30):
        super().__init__("Descend", timeout_s)
        self.bottle_index = bottle_index

    async def execute(self, interface):
        alt = await interface.get_altitude()
        if alt <= DROP_ALIGN_ALTITUDE_M:
            print(f"[下降] 到达投放高度: {alt:.2f}m")
            self.is_completed = True
            return ExecutionResult(done=True)

        if self.is_timed_out():
            self.error = "下降超时"
            return ExecutionResult(done=True)

        # 保持当前水平位置，只降高度
        pos = await interface.get_position_ned()
        sp = PositionNedYaw(
            pos.north_m, pos.east_m,
            -DROP_ALIGN_ALTITUDE_M, interface.get_yaw())
        interface.update_setpoint(sp)
        return ExecutionResult()

    async def exit(self, interface):
        interface.clear_velocity()
        await super().exit(interface)
