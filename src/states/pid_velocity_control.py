"""
PID 速度控制状态 —— 位置误差 → PID → 速度指令。

控制架构:
    目标位置 (field NED)
        → 转为真北 NED
        → 与当前位置比较 → 水平误差 (dx, dy)
        → PID → 速度指令 (vx, vy)
        → interface.update_velocity_setpoint()
        → 心跳 20Hz → PX4 Velocity Controller (200Hz+) → 加速度 → 推力

与 TransitState (PX4 原生位置控制) 的区别:
    - Transit: 发目标位置给 PX4，PX4 内部 Position Controller 自主控速
    - 本状态: Python 侧 PID 计算速度，直接发速度指令给 PX4
    - 优势: 可自定义 PID 参数、抗风策略、收敛行为
    - 劣势: 无位置边界保护，退出前必须 clear_velocity()

用法:
    state = PIDVelocityControlState(
        target=PositionNedYaw(5.0, 0.0, -5.0, 0.0),  # 前飞 5m
    )
    # 进入前确保已在 offboard 模式、已悬停
"""

import math
import time

from mavsdk.offboard import PositionNedYaw, VelocityNedYaw

from .base_state import BaseState, ExecutionResult
from pid import PID
from config import CRUISE_ALTITUDE_M
from logger_manager import get_logger


class PIDVelocityControlState(BaseState):
    """
    使用自定义 PID 将位置误差转为速度指令，飞向目标位置。

    参数:
        target:  目标位置（场地坐标系 PositionNedYaw）
        speed_limit: 最大水平速度 (m/s)，同时作为 PID max_out
        kp, ki, kd: PID 增益
        max_i:  积分项最大贡献 (m/s)
        arrive_threshold: 到达判据距离阈值 (m)
        arrive_cycles: 连续满足到达判据的周期数
        timeout_s: 超时时间 (s)
    """

    def __init__(self,
                 target: PositionNedYaw,
                 speed_limit: float = 0.5,
                 kp: float = 0.25,
                 ki: float = 0.08,
                 kd: float = 0.08,
                 max_i: float = 0.22,
                 arrive_threshold: float = 0.5,
                 arrive_cycles: int = 10,
                 timeout_s: float = 60):
        super().__init__("PIDVelocityControl", timeout_s)
        self._target_field = target
        self._speed_limit = speed_limit
        self._kp = kp
        self._ki = ki
        self._kd = kd
        self._max_i = max_i
        self._arrive_threshold = arrive_threshold
        self._arrive_cycles = arrive_cycles

        # 在 enter 中初始化
        self._target_ned: PositionNedYaw | None = None
        self._pid_north: PID | None = None
        self._pid_east: PID | None = None
        self._arrive_counter: int = 0
        self._cycle_count: int = 0
        self._last_print_time: float = 0.0   # 上次终端打印时间
        self._debug_t0: float = 0.0

        # 数据记录（用于事后分析）
        self.log: list[dict] = []

    # ------------------------------------------------------------------
    async def enter(self, interface):
        await super().enter(interface)

        # 转换目标到真北 NED
        self._target_ned = interface.field_to_ned(self._target_field)

        # 初始化两个轴的 PID
        self._pid_north = PID(
            kp=self._kp, ki=self._ki, kd=self._kd,
            max_i=self._max_i, max_out=self._speed_limit,
            d_cutoff_hz=5.0,
        )
        self._pid_east = PID(
            kp=self._kp, ki=self._ki, kd=self._kd,
            max_i=self._max_i, max_out=self._speed_limit,
            d_cutoff_hz=5.0,
        )
        self._pid_north.reset()
        self._pid_east.reset()

        self._arrive_counter = 0
        self.log.clear()
        self._cycle_count = 0
        self._last_print_time = 0.0
        self._debug_t0 = time.monotonic()

        pos = await interface.get_position_ned()
        dx = self._target_ned.north_m - pos.north_m
        dy = self._target_ned.east_m - pos.east_m
        dist = math.hypot(dx, dy)
        bearing = math.degrees(math.atan2(dy, dx))  # 目标方位角

        # ---- 坐标调试输出 ----
        print(f"\n{'='*60}")
        print(f"[PID速度控制] 坐标诊断")
        print(f"  FIELD_YAW_DEG = {interface.FIELD_YAW_DEG:.1f}°")
        print(f"  目标 (场地):   N={self._target_field.north_m:+.2f}  "
              f"E={self._target_field.east_m:+.2f}")
        print(f"  目标 (真北):   N={self._target_ned.north_m:+.2f}  "
              f"E={self._target_ned.east_m:+.2f}")
        print(f"  当前位置(真北): N={pos.north_m:+.2f}  "
              f"E={pos.east_m:+.2f}")
        print(f"  水平误差:      dN={dx:+.2f}m  dE={dy:+.2f}m  "
              f"距离={dist:.2f}m  方位={bearing:.0f}°")
        print(f"  PID: kp={self._kp} ki={self._ki} kd={self._kd}  "
              f"max_i={self._max_i} max_out={self._speed_limit}")
        print(f"{'='*60}\n", flush=True)

        get_logger().log_message(
            "pid_velocity_control",
            f"FIELD_YAW={interface.FIELD_YAW_DEG:.1f}° "
            f"目标 场地N({self._target_field.north_m:.1f})"
            f"E({self._target_field.east_m:.1f}) "
            f"→ 真北N({self._target_ned.north_m:.1f})"
            f"E({self._target_ned.east_m:.1f}) "
            f"当前位置 N({pos.north_m:.1f})E({pos.east_m:.1f}) "
            f"误差 dN({dx:.1f})dE({dy:.1f}) 方位{bearing:.0f}°")

    # ------------------------------------------------------------------
    async def execute(self, interface):
        if self.is_timed_out():
            self.error = "PID 速度控制超时"
            get_logger().log_message(
                "pid_velocity_control", "超时", "timeout")
            return ExecutionResult(done=True)

        # 获取当前位置（真北 NED）
        pos = await interface.get_position_ned()

        # 计算水平误差
        dx = self._target_ned.north_m - pos.north_m   # >0: 目标偏北，需北飞
        dy = self._target_ned.east_m - pos.east_m      # >0: 目标偏东，需东飞
        dist = math.hypot(dx, dy)

        # PID 步进 → 速度指令
        now = time.monotonic()
        vx = self._pid_north.update(dx, now)   # 北向速度 (m/s)
        vy = self._pid_east.update(dy, now)     # 东向速度 (m/s)

        # 发送速度 setpoint（心跳以 20Hz 流式传输）
        vel = VelocityNedYaw(
            vx, vy, 0.0,             # down=0 → 保持高度
            interface.FIELD_YAW_DEG,  # 保持场地前方朝向
        )
        interface.update_velocity_setpoint(vel)

        # ---- 完整数据记录（事后分析） ----
        entry = {
            't': self.elapsed(),
            'pos_n': pos.north_m, 'pos_e': pos.east_m,
            'dx': dx, 'dy': dy, 'dist': dist,
            'vx': vx, 'vy': vy,
            'N_p': self._pid_north.last_p,
            'N_i': self._pid_north.last_i,
            'N_d': self._pid_north.last_d,
            'E_p': self._pid_east.last_p,
            'E_i': self._pid_east.last_i,
            'E_d': self._pid_east.last_d,
        }
        self.log.append(entry)

        # ---- 诊断日志 ----
        self._cycle_count += 1
        elapsed = time.monotonic() - self._debug_t0

        # ★ CSV 日志：每个周期都记录（确保 SITL 慢速时也有数据） ★
        get_logger().log_message(
            "pid_detail",
            f"cy={self._cycle_count} t={elapsed:.1f}s "
            f"pos=({pos.north_m:.2f},{pos.east_m:.2f}) "
            f"err=({dx:.3f},{dy:.3f}) dist={dist:.2f} "
            f"vcmd=({vx:.3f},{vy:.3f}) "
            f"N(P={self._pid_north.last_p:.3f} "
            f"I={self._pid_north.last_i:.3f} "
            f"D={self._pid_north.last_d:.3f}) "
            f"E(P={self._pid_east.last_p:.3f} "
            f"I={self._pid_east.last_i:.3f} "
            f"D={self._pid_east.last_d:.3f})")

        # 终端打印：按时间间隔（每 2 秒），而非周期计数
        if elapsed - self._last_print_time >= 2.0:
            self._last_print_time = elapsed
            print(f"[PID cy={self._cycle_count} t+{elapsed:4.1f}s] "
                  f"pos=({pos.north_m:+.2f},{pos.east_m:+.2f})  "
                  f"err=({dx:+.3f},{dy:+.3f}) dist={dist:.2f}  "
                  f"→ Vcmd=({vx:+.3f},{vy:+.3f}) m/s")
            print(f"           "
                  f"N轴 P={self._pid_north.last_p:+.3f} "
                  f"I={self._pid_north.last_i:+.3f} "
                  f"D={self._pid_north.last_d:+.3f}  |  "
                  f"E轴 P={self._pid_east.last_p:+.3f} "
                  f"I={self._pid_east.last_i:+.3f} "
                  f"D={self._pid_east.last_d:+.3f}",
                  flush=True)

        # 到达判据（连续 N 个周期在阈值内）
        if dist < self._arrive_threshold:
            self._arrive_counter += 1
        else:
            self._arrive_counter = 0

        if self._arrive_counter >= self._arrive_cycles:
            self.is_completed = True
            print(f"[PID速度控制] 到达目标 (距离 {dist:.2f}m)", flush=True)
            get_logger().log_message(
                "pid_velocity_control",
                f"到达目标 (距离 {dist:.2f}m)")
            return ExecutionResult(done=True)

        return ExecutionResult()

    # ------------------------------------------------------------------
    async def exit(self, interface):
        """
        退出前必须：
        1. 将位置 setpoint 更新为当前位置（防止切回位置模式后飞向旧 setpoint）
        2. 清除速度指令（切回位置保持模式）
        """
        # 获取当前位置，更新位置 setpoint
        try:
            current_pos = await interface.get_position_ned()
            interface.update_setpoint(current_pos)
        except Exception:
            pass  # 尽力而为，连接可能已断开

        # 清除速度 → 切回位置模式
        interface.clear_velocity()

        print(f"[PID速度控制] 退出，已切回位置保持", flush=True)
        get_logger().log_message(
            "pid_velocity_control", "退出，已切回位置保持")

        await super().exit(interface)
