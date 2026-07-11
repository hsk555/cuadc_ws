"""
粗对准状态 —— 位置控制飞去目标 + 速度P伺服微调 + 编排下游链。

由 SearchState 在 investigate 验证通过后 push 进来。

内部阶段:
  transit          → 位置控制飞向目标（视觉跟踪持续更新）
  servo            → 速度 P 控制精调
  [下游链]         → descend → fine_align → drop
  done             → SearchState resume

视觉: 消费系统层 VisionWorker 后台推理结果 (shared["latest_circles"])。

参数:
  bottle_index: 1 或 2，由 SearchState 传入
"""

import math

from mavsdk.offboard import PositionNedYaw, VelocityNedYaw

from .base_state import BaseState, ExecutionResult
from .align_precise import AlignPreciseState
from .drop import DropState
from .search import pixel_to_ned_offset
from config import (
    DROP_ALIGN_ALTITUDE_M,
    ALIGN_THRESHOLD_M,
    ARRIVAL_THRESHOLD_M,
    VISUAL_SERVO_KP,
    EPSILON_DIAMETER_CM,
)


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

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    async def enter(self, interface):
        await super().enter(interface)

        # ---- 启用系统层视觉 ----
        interface.shared["vision_enabled"] = True
        interface.shared["vision_mode"] = "yolo+opencv"
        interface.shared["vision_source"] = self.name

        # 记录进入位置
        pos = await interface.get_position_ned()
        self._enter_position = pos
        self._enter_alt = await interface.get_altitude()

        # 从系统层获取初始目标检测
        await self._try_lock_target(interface)
        if self._target is not None:
            self._publish_setpoint(interface)
            self._phase = "transit"
            print("[粗对准] 进入 transit (位置控制)")
        else:
            print("[粗对准] 等待系统层视觉结果...")

    async def execute(self, interface):
        if self.error:
            print(f"[粗对准] 错误退出: {self.error}")
            return ExecutionResult(done=True)

        if self.is_timed_out():
            self.error = "粗对准超时"
            print("[粗对准] 超时退出")
            return ExecutionResult(done=True)

        # ---- 重试初始目标锁定 ----
        if self._target is None:
            await self._try_lock_target(interface)
            if self._target is not None:
                self._publish_setpoint(interface)
                self._phase = "transit"
                print("[粗对准] 目标已锁定, 进入 transit")
            return ExecutionResult()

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

        # ---- 视觉跟踪: 从系统层更新目标偏移 ----
        await self._track_target(interface)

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
    # 视觉 (系统层)
    # ------------------------------------------------------------------

    async def _try_lock_target(self, interface) -> bool:
        """从 shared 读取圆检测结果, 匹配 15cm/20cm, 锁定目标。"""
        circles = interface.shared.get("latest_circles", [])
        if not circles:
            return False

        alt = await interface.get_altitude()
        best, best_dist = None, float('inf')
        for r in circles:
            if not r["edge_success"]:
                continue
            dia_cm = r["diameter_m"] * 100
            if not (abs(dia_cm - 15) < EPSILON_DIAMETER_CM
                    or abs(dia_cm - 20) < EPSILON_DIAMETER_CM):
                continue
            circle = r["circle"]
            off_n, off_e = pixel_to_ned_offset(circle.cx_px, circle.cy_px, alt)
            d = off_n**2 + off_e**2
            if d < best_dist:
                best_dist = d
                best = {"ned_offset": (off_n, off_e),
                        "cx_px": circle.cx_px,
                        "cy_px": circle.cy_px,
                        "diameter_m": r["diameter_m"]}

        if best is not None:
            self._target = best
            print(f"[粗对准] 目标 NED 偏移: "
                  f"N({best['ned_offset'][0]:.3f}) E({best['ned_offset'][1]:.3f}) "
                  f"米, dia={best['diameter_m']*100:.1f}cm")
            return True
        return False

    async def _track_target(self, interface):
        """从 shared 更新目标偏移 (匹配距离最近检测)。"""
        circles = interface.shared.get("latest_circles", [])
        if not circles:
            return

        alt = await interface.get_altitude()
        t_n, t_e = self._target["ned_offset"]
        best_match, best_dist = None, float('inf')
        for r in circles:
            if not r["edge_success"]:
                continue
            circle = r["circle"]
            off_n, off_e = pixel_to_ned_offset(circle.cx_px, circle.cy_px, alt)
            d = (off_n - t_n)**2 + (off_e - t_e)**2
            if d < best_dist:
                best_dist = d
                best_match = {"ned_offset": (off_n, off_e)}

        if best_match and best_dist < 1.0:
            self._target["ned_offset"] = best_match["ned_offset"]

    def _publish_setpoint(self, interface):
        """根据当前目标偏移发出初始位置 setpoint。"""
        n, e = self._target["ned_offset"]
        dn, de = self._rotate_offset(n, e, interface.FIELD_YAW_DEG)
        sp = PositionNedYaw(
            self._enter_position.north_m + dn,
            self._enter_position.east_m + de,
            -self._enter_alt, interface.get_yaw())
        interface.update_setpoint(sp)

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
