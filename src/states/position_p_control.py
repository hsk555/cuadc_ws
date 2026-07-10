"""
P 控制器 + PX4 内置位置控制 —— 串联位置修正状态。

控制链:
    视觉误差 (px)
        → [针孔模型] px_to_m()
        → 真实距离误差 (m)
        → [P 增益] correction = kp * error_m
        → base_position + correction = target_position
        → interface.update_setpoint(target_position)
        → 心跳 20Hz → PX4 Position Controller (200Hz+)
        → PX4 Velocity Controller → 加速度 → 推力

与 PID 速度控制的区别:
    - PID 速度版: Python 侧计算速度指令，PX4 只管速度跟踪
    - 本状态:    Python 侧只发位置 setpoint，PX4 负责全部运动控制
    - 优势:      即使 FSM 只有 0.25Hz，PX4 在 setpoint 间自主飞行
                 无积分饱和/过冲/震荡问题
    - 劣势:      依赖于 PX4 内置控制器性能
"""

import math
import time

from mavsdk.offboard import PositionNedYaw

from .base_state import BaseState, ExecutionResult
from pinhole_model import px_to_m, DEFAULT_CAMERA, PinholeCamera
from config import CRUISE_ALTITUDE_M
from logger_manager import get_logger


class PositionPControllerState(BaseState):
    """
    P 控制器: 误差(m) × kp → 位置修正量 → PX4 自主飞行。

    可工作在两种模式:
      A) 直接米制误差 (SITL 测试): 设置 use_pinhole=False
      B) 像素误差 + 针孔模型 (实机视觉): 设置 use_pinhole=True

    参数:
        target_n_m, target_e_m: 目标位置(场地坐标系, 米), 仅 SITL 模式使用
        kp:             P 增益 (无量纲)
                        < 1.0: 阻尼收敛, 无超调
                        = 1.0: 直接飞向目标
                        > 1.0: 可能超调但更快
        use_pinhole:    是否启用针孔模型转换 (实机模式)
        camera:         针孔相机参数 (仅 use_pinhole=True 时使用)
        arrive_threshold: 到达判据 (m)
        arrive_cycles:  连续到达周期数
        timeout_s:      超时 (s)
    """

    def __init__(self,
                 target_n_m: float = 0.0,
                 target_e_m: float = 0.0,
                 kp: float = 0.5,
                 use_pinhole: bool = False,
                 camera: PinholeCamera | None = None,
                 arrive_threshold: float = 0.5,
                 arrive_cycles: int = 10,
                 timeout_s: float = 60):
        super().__init__("PositionPControl", timeout_s)
        self._target_field = PositionNedYaw(
            target_n_m, target_e_m, -CRUISE_ALTITUDE_M, 0.0)
        self._kp = kp
        self._use_pinhole = use_pinhole
        self._camera = camera or DEFAULT_CAMERA
        self._arrive_threshold = arrive_threshold
        self._arrive_cycles = arrive_cycles

        # 运行时状态
        self._target_ned: PositionNedYaw | None = None
        self._arrive_counter: int = 0
        self._cycle_count: int = 0
        self._last_print_time: float = 0.0
        self._debug_t0: float = 0.0

        # 视觉误差输入（由外部更新，如 vision pipeline）
        # 在 SITL 模式下，execute() 内部根据 target 自行计算
        self.visual_dx_px: float = 0.0
        self.visual_dy_px: float = 0.0
        self.visual_valid: bool = False

        self.log: list[dict] = []

    # ------------------------------------------------------------------
    async def enter(self, interface):
        await super().enter(interface)

        self._target_ned = interface.field_to_ned(self._target_field)
        self._arrive_counter = 0
        self._cycle_count = 0
        self._last_print_time = 0.0
        self._debug_t0 = time.monotonic()
        self.log.clear()

        pos = await interface.get_position_ned()
        dx = self._target_ned.north_m - pos.north_m
        dy = self._target_ned.east_m - pos.east_m
        dist = math.hypot(dx, dy)

        print(f"\n{'='*60}")
        print(f"[P位置控制] 串联控制诊断")
        print(f"  模式: {'针孔模型(实机)' if self._use_pinhole else '直接米制(SITL)'}")
        print(f"  P 增益 kp = {self._kp}")
        print(f"  FIELD_YAW_DEG = {interface.FIELD_YAW_DEG:.1f}°")
        print(f"  目标 (场地): N={self._target_field.north_m:+.2f}  "
              f"E={self._target_field.east_m:+.2f}")
        print(f"  目标 (真北): N={self._target_ned.north_m:+.2f}  "
              f"E={self._target_ned.east_m:+.2f}")
        print(f"  当前位置:    N={pos.north_m:+.2f}  "
              f"E={pos.east_m:+.2f}")
        print(f"  初始误差:    dN={dx:+.2f}m  dE={dy:+.2f}m  "
              f"距离={dist:.2f}m")
        print(f"  相机参数:    fx={self._camera.fx:.1f}  "
              f"fy={self._camera.fy:.1f}  "
              f"obj_h={self._camera.object_height_m:.2f}m")
        print(f"{'='*60}\n", flush=True)

        get_logger().log_message(
            "position_p_control",
            f"模式={'pinhole' if self._use_pinhole else 'metric'} "
            f"kp={self._kp} "
            f"目标 场地N({self._target_field.north_m:.1f})"
            f"E({self._target_field.east_m:.1f}) "
            f"初始误差 dN({dx:.1f})dE({dy:.1f}) 距离{dist:.1f}m")

    # ------------------------------------------------------------------
    async def execute(self, interface):
        if self.is_timed_out():
            self.error = "P 位置控制超时"
            get_logger().log_message(
                "position_p_control", "超时", "timeout")
            return ExecutionResult(done=True)

        pos = await interface.get_position_ned()

        # ---- 获取误差 ----
        if self._use_pinhole:
            # 实机模式: 使用外部传入的像素误差 + 针孔模型
            if not self.visual_valid:
                # 暂无视觉数据，保持当前 setpoint 继续等待
                return ExecutionResult()
            alt = await interface.get_altitude()
            dx_m, dy_m = px_to_m(
                self.visual_dx_px, self.visual_dy_px, alt, self._camera)
        else:
            # SITL 模式: 直接从已知目标位置计算米制误差
            dx_m = self._target_ned.north_m - pos.north_m
            dy_m = self._target_ned.east_m - pos.east_m

        dist_m = math.hypot(dx_m, dy_m)

        # ---- P 控制器: correction = kp * error ----
        correction_n = self._kp * dx_m
        correction_e = self._kp * dy_m

        # 目标 setpoint = 当前位置 + 修正量
        target = PositionNedYaw(
            pos.north_m + correction_n,
            pos.east_m + correction_e,
            pos.down_m,                # 保持当前高度
            interface.FIELD_YAW_DEG,
        )
        interface.update_setpoint(target)

        # ---- 记录 ----
        entry = {
            't': self.elapsed(),
            'cy': self._cycle_count,
            'pos_n': pos.north_m, 'pos_e': pos.east_m,
            'err_n': dx_m, 'err_e': dy_m, 'dist': dist_m,
            'corr_n': correction_n, 'corr_e': correction_e,
            'sp_n': target.north_m, 'sp_e': target.east_m,
        }
        self.log.append(entry)

        # ---- CSV 每周期记录 ----
        get_logger().log_message(
            "pc_detail",
            f"cy={self._cycle_count} t={self.elapsed():.1f}s "
            f"pos=({pos.north_m:.2f},{pos.east_m:.2f}) "
            f"err=({dx_m:.3f},{dy_m:.3f}) dist={dist_m:.2f} "
            f"kp×err=({correction_n:.3f},{correction_e:.3f}) "
            f"setpoint=({target.north_m:.2f},{target.east_m:.2f})")

        # ---- 到达判据 ----
        if dist_m < self._arrive_threshold:
            self._arrive_counter += 1
        else:
            self._arrive_counter = 0

        if self._arrive_counter >= self._arrive_cycles:
            self.is_completed = True
            print(f"[P位置控制] 到达目标 (距离 {dist_m:.2f}m, "
                  f"周期 {self._cycle_count})", flush=True)
            get_logger().log_message(
                "position_p_control",
                f"到达目标 距离{dist_m:.2f}m 周期{self._cycle_count}")
            return ExecutionResult(done=True)

        # ---- 终端打印 (每 2s) ----
        self._cycle_count += 1
        elapsed = time.monotonic() - self._debug_t0
        if elapsed - self._last_print_time >= 2.0:
            self._last_print_time = elapsed
            print(f"[P pos ctrl cy={self._cycle_count} t+{elapsed:4.1f}s] "
                  f"err=({dx_m:+.3f},{dy_m:+.3f}) dist={dist_m:.2f}  "
                  f"kp×err=({correction_n:+.3f},{correction_e:+.3f})  "
                  f"→ SP=({target.north_m:+.2f},{target.east_m:+.2f})",
                  flush=True)

        return ExecutionResult()

    # ------------------------------------------------------------------
    async def exit(self, interface):
        # 无需特殊清理 — 位置 setpoint 已通过心跳维持
        # PX4 会继续保持在上次发送的位置
        print(f"[P位置控制] 退出 (共 {self._cycle_count} 周期)", flush=True)
        get_logger().log_message(
            "position_p_control",
            f"退出 共{self._cycle_count}周期")
        await super().exit(interface)
