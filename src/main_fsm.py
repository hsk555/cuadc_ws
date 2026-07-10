"""
任务有限状态机引擎 —— 栈式抢占架构 + 系统层视觉管线。

管理状态栈，循环执行栈顶状态。
每次迭代执行:
  1. 全局健康检查
  2. 系统层: 相机捕获 → 视频录制 → 推理入队 → 结果同步到 shared
  3. 状态 execute
支持抢占（suspend/resume）和不可恢复中断（清空栈）。

系统层视觉管线:
  主循环每 tick 无条件捕获帧并写入视频 (全飞行周期覆盖)。
  推理仅当 interface.shared["vision_enabled"]=True 时入队。
  VisionWorker 在后台异步执行 YOLO + OpenCV,
  状态通过 interface.shared["latest_dets"] / ["latest_circles"] 消费。
"""

import asyncio
import time

from mavsdk.offboard import PositionNedYaw
from interface import PX4Interface
from config import (CRUISE_ALTITUDE_M, FSM_LOOP_HZ, MAX_STACK_DEPTH,
                    TRANSIT_SPEED_MPS,
                    VISION_DETECT_FRAME_LAG_WARN)
from logger_manager import get_logger
from states.base_state import BaseState
from states.transit import TransitState
from states.land_in_place import LandInPlaceState
from states.land import PrecisionLandState
from states.search import SearchState
from states.search_video_cap import SearchVideoCapState
from states.recon import ReconState
from states.hover import HoverState
from states.pid_velocity_control import PIDVelocityControlState
from states.position_p_control import PositionPControllerState


class MissionFSM:
    """栈式抢占任务状态机引擎 (内置系统层视觉管线)。"""

    def __init__(self, interface: PX4Interface,
                 pid_test: bool = False, pc_test: bool = False):
        self.interface = interface
        self._stack: list[BaseState] = []
        self._pid_test = pid_test
        self._pc_test = pc_test

        # 注册不健康回调
        interface._on_unhealthy = self._handle_unhealthy

    def build_mission(self):
        """
        构建任务栈。

        起飞已由 PX4 内建 takeoff 在 FSM 启动前完成，
        因此任务栈从 HoverState 开始（稳定悬停后执行后续任务）。

        栈顶（list[-1]）先执行，完成弹出后下一层接管。
        所以构建顺序与执行顺序相反。

        --pid-test 模式: Hover → PID前飞5m → Hover → Land
        --pc-test  模式: Hover → P位置控制前飞5m → Hover → Land
        正常模式:         Transit → Search → Land
        """
        if self._pid_test:
            self._build_pid_test_mission()
        elif self._pc_test:
            self._build_pc_test_mission()
        else:
            self._build_normal_mission()

    # ==================================================================
    # PID 速度控制测试 (--pid-test)
    # ==================================================================

    def _build_pid_test_mission(self):
        """PID 速度控制测试任务栈。

        PID 增益设计 (针对 0.5m/s 限速):
          kp=0.25: 1m误差→0.25m/s — 巡航阶段 P 项不独自饱和(需>2m误差才到0.5)
                   让积分在更早阶段就开始积累
          ki=0.08: 积分增长速度适中，配合 dt-cap 防止过冲
          kd=0.08: 适度阻尼
          max_i=0.22: 积分最多贡献 0.22m/s, 到达目标后残量小→过冲少
        """
        self._stack = [
            PrecisionLandState(timeout_s=30),
            HoverState(hover_time=3.0),
            PIDVelocityControlState(
                target=PositionNedYaw(
                    5.0, 0.0, -CRUISE_ALTITUDE_M, 0.0   # 前飞 5m (场地前方)
                ),
                speed_limit=0.5,
                kp=0.25, ki=0.08, kd=0.08,
                max_i=0.22,
                arrive_threshold=0.5,
                timeout_s=60,
            ),
            HoverState(hover_time=3.0),
        ]

    # ==================================================================
    # P 位置控制测试 (--pc-test)
    # ==================================================================

    def _build_pc_test_mission(self):
        """P 控制器位置修正测试任务栈。

        控制链:
          位置误差(m) × kp → 位置修正量 → PX4 set_position_ned()
          → PX4 Position Controller (200Hz+) 自主完成飞行

        kp=0.5: 每步只移动一半误差, 指数收敛, 无超调
        """
        self._stack = [
            PrecisionLandState(timeout_s=30),
            HoverState(hover_time=3.0),
            PositionPControllerState(
                target_n_m=5.0, target_e_m=0.0,  # 前飞 5m (场地前方)
                kp=0.5,
                use_pinhole=False,               # SITL 模式: 直接米制误差
                arrive_threshold=0.5,
                timeout_s=60,
            ),
            HoverState(hover_time=3.0),
        ]

    # ==================================================================
    # 正常任务
    # ==================================================================

    def _build_normal_mission(self):
        """正常任务栈。"""
        self._stack = [
            PrecisionLandState(timeout_s=30),
            SearchState(timeout_s=60),
            TransitState(
                target=PositionNedYaw(
                    31.0, 0.0, -CRUISE_ALTITUDE_M, 0.0
                ), speed=TRANSIT_SPEED_MPS, timeout_s=30),
        ]

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------

    async def run(self, vision_worker=None, tel_reader=None):
        """
        主状态机循环。

        启动流程（方案B）：
            连接 → Arm（锁定HOME点）→ PX4内建起飞至巡航高度
            → 切换到Offboard模式 → 启动任务状态机

        系统层: 每 tick 在状态执行前捕获帧 + 写视频 + 推理入队。
        """
        self.build_mission()
        await self.interface.connect_and_setup()
        await self.interface.arm()
        await self.interface.takeoff(CRUISE_ALTITUDE_M)
        await self.interface.switch_to_offboard()

        while self._stack:
            state = self._stack[-1]

            # ---- 首次进入 ----
            if not state._entered:
                prev_name = self._stack[-2].name \
                    if len(self._stack) >= 2 and self._stack[-2]._entered \
                    else "start"
                get_logger().log_state_transition(prev_name, state.name)

                if not await self.interface.global_guard_check(
                        allow_disarmed=state.allow_disarmed):
                    await self._handle_unhealthy(
                        f"进入 {state.name} 前全局守卫失败")
                    return

                await state.enter(self.interface)
                # 状态可能在 enter() 中设置了 vision 参数
                self._sync_vision_mode_change(vision_worker)

            # ---- 全局健康检查 ----
            if not await self.interface.global_guard_check(
                    allow_disarmed=state.allow_disarmed):
                await self._handle_unhealthy(
                    f"{state.name} 执行中健康检查失败")
                return

            # ═══════════════════════════════════════════════════
            # 系统层: 遥测日志 → 相机 → 视频 → 推理入队 → 结果同步
            # ═══════════════════════════════════════════════════
            await self._system_tick(vision_worker, tel_reader)

            # ═══════════════════════════════════════════════════
            # 状态执行
            # ═══════════════════════════════════════════════════
            try:
                result = await state.execute(self.interface)
            except Exception as e:
                state.error = str(e)
                await self._handle_state_error(state, e)
                return

            # ---- 错误 ----
            if result.error:
                await self._handle_state_error(
                    state, RuntimeError(result.error))
                return

            # ---- 抢占 ----
            if result.interrupt is not None:
                if len(self._stack) >= MAX_STACK_DEPTH:
                    print(f"[警告] 状态栈已达最大深度 {MAX_STACK_DEPTH}，"
                          f"拒绝抢占 {state.name} → {result.interrupt.name}")
                    get_logger().log_message(
                        "warning",
                        f"状态栈已达最大深度 {MAX_STACK_DEPTH}，"
                        f"拒绝抢占 {state.name} → {result.interrupt.name}")
                    continue

                print(f"[状态机] {state.name} 被 {result.interrupt.name} 抢占")
                get_logger().log_message(
                    "state_machine",
                    f"{state.name} 被 {result.interrupt.name} 抢占")
                await state.suspend(self.interface)
                self._stack.append(result.interrupt)
                continue

            # ---- 完成：弹出 ----
            if result.done:
                if state.is_timed_out() and not state.is_completed:
                    print(f"[警告] {state.name} 超时 ({state.timeout_s}秒)，跳过")
                    get_logger().log_message(
                        "warning",
                        f"{state.name} 超时 ({state.timeout_s}秒)，跳过",
                        "timeout")

                await state.exit(self.interface)
                # 状态退出时写丢帧记录 + 清 vision 设置
                self._flush_vision_on_exit(state, vision_worker)
                self.interface.shared["vision_enabled"] = False
                self.interface.shared["vision_mode"] = "off"

                self._stack.pop()
                if self._stack:
                    await self._stack[-1].resume(self.interface)
                continue

            await asyncio.sleep(1.0 / FSM_LOOP_HZ)

        await self._ensure_disarmed()

    # ------------------------------------------------------------------
    # 系统层视觉管线
    # ------------------------------------------------------------------

    async def _system_tick(self, vision_worker, tel_reader=None):
        """
        每 tick 执行: 遥测日志 → 捕获帧 → 写视频 → 推理入队 → 结果同步。

        遥测通过 TelemetryReader.snapshot() O(1) 获取 (后台线程持续缓存)。
        视频录制全飞行周期无条件执行。
        推理仅当 vision_enabled=True 时入队。
        """
        rec = self.interface.shared.get("recorder")

        # ═══ 遥测日志 (CUADC 模式: 后台线程缓存 → O(1) 快照) ═══
        if rec:
            if tel_reader is not None:
                try:
                    from telemetry_reader import build_telem_row
                    snap = tel_reader.snapshot()
                    if snap:
                        # 诊断: 前 5 次检查遥测是否为空数据
                        if not getattr(self, "_tel_diag_count", 0):
                            self._tel_diag_count = 0
                            self._tel_diag_empty = 0
                        self._tel_diag_count += 1
                        telem = build_telem_row(snap)
                        rec.tick_telem(telem)
                        # 前 30 次每 10 次报告一次遥测状态
                        if self._tel_diag_count <= 30 and self._tel_diag_count % 10 == 0:
                            has_pos = snap.get("pos") is not None
                            has_gps = snap.get("gps") is not None
                            print(f"[系统层] 遥测第{self._tel_diag_count}次 "
                                  f"pos={'✓' if has_pos else '✗'} "
                                  f"gps={'✓' if has_gps else '✗'} "
                                  f"keys={list(snap.keys())[:6]}...")
                    else:
                        self._tel_diag_empty = getattr(self, "_tel_diag_empty", 0) + 1
                        if self._tel_diag_empty == 1:
                            print("[系统层] ⚠ tel_reader.snapshot() 返回空数据, "
                                  "TelemetryReader 可能未收到遥测")
                except Exception as e:
                    if not getattr(self, "_tel_err_count", 0):
                        self._tel_err_count = 0
                    self._tel_err_count += 1
                    if self._tel_err_count <= 3:
                        print(f"[系统层] ⚠ 遥测记录异常 ({type(e).__name__}): {e}")
            elif not getattr(self, "_warned_no_tel", False):
                print("[系统层] ⚠ TelemetryReader 未就绪, log.csv 不会记录遥测!")
                self._warned_no_tel = True

        # ═══ 视觉管线 ═══
        if vision_worker is None:
            return

        vision_enabled = self.interface.shared.get("vision_enabled", False)

        try:
            frame = await vision_worker.capture()
            if rec:
                # 视频仅在 arm 后录制 (write_video 内部延迟创建)
                if self.interface.health.is_armed:
                    rec.write_video(frame)
                rec.advance_frame()
                self._system_frame_idx = rec.frame_idx

            if vision_enabled:
                vision_worker.set_altitude(
                    self.interface.health.altitude_m)
                vision_worker.feed(
                    frame,
                    frame_idx=self._system_frame_idx,
                    mono_ns=time.monotonic_ns(),
                )
        except Exception as e:
            print(f"[系统层] 视觉捕获异常: {e}", flush=True)

        # 同步推理结果到 shared
        latest = vision_worker.latest
        if vision_enabled and latest.frame_idx >= 0:
            self.interface.shared["latest_dets"] = latest.dets
            self.interface.shared["latest_circles"] = latest.circles
            self.interface.shared["latest_frame_idx"] = latest.frame_idx
            lag = self._system_frame_idx - latest.frame_idx
            self.interface.shared["vision_lag"] = lag
            if lag > VISION_DETECT_FRAME_LAG_WARN:
                print(f"[系统层] ⚠ 推理延迟 {lag} 帧", flush=True)
        else:
            self.interface.shared["latest_dets"] = []
            self.interface.shared["latest_circles"] = []
            self.interface.shared["latest_frame_idx"] = -1
            self.interface.shared["vision_lag"] = -1

    def _sync_vision_mode_change(self, vision_worker):
        """检测 vision source 切换, 执行丢帧刷写 + 统计重置。"""
        if vision_worker is None:
            return

        new_source = self.interface.shared.get("vision_source", "")
        if new_source and new_source != self._prev_source:
            # source 切换 → 刷写旧 source 的丢帧记录
            if self._prev_source:
                rec = self.interface.shared.get("recorder")
                vision_worker.write_drops(rec)
            vision_worker.source = new_source
            vision_worker.mode = self.interface.shared.get(
                "vision_mode", "off")
            vision_worker.reset_drops()
            self._prev_source = new_source

    def _flush_vision_on_exit(self, state, vision_worker):
        """状态退出时: 写该 source 的丢帧记录。"""
        if vision_worker is None:
            return
        rec = self.interface.shared.get("recorder")
        dropped = vision_worker.write_drops(rec)
        if dropped > 0:
            src = vision_worker.source or state.name
            get_logger().log_message(
                "vision_drops",
                f"{src}: 丢弃 {dropped} 帧",
            )
        vision_worker.source = ""
        vision_worker.mode = "off"
        self._prev_source = ""

    # ------------------------------------------------------------------
    # 安全收尾
    # ------------------------------------------------------------------

    async def _ensure_disarmed(self):
        if not await self._is_armed():
            self.interface.stop_heartbeat()
            print("[信息] 任务完成，飞控已断开上锁")
            get_logger().log_message("info", "任务完成，飞控已断开上锁")
            return

        print("[信息] 发送 disarm 指令...")
        await self.interface.disarm()

        if await self._wait_for_disarm(timeout=5.0):
            print("[信息] 任务完成，飞控已断开上锁")
            get_logger().log_message("info", "任务完成，飞控已断开上锁")
            return

        print("[错误] disarm 失败，飞控未响应 —— 尝试 RTL 作为最后手段")
        get_logger().log_message(
            "error", "disarm 失败，飞控未响应，尝试 RTL", "fail")
        try:
            await self.interface.drone.action.return_to_launch()
        except Exception as e:
            print(f"[致命错误] RTL 也失败了: {e}")
            get_logger().log_message("fatal", f"RTL 失败: {e}", "fail")

    async def _is_armed(self) -> bool:
        async for armed in self.interface.drone.telemetry.armed():
            return armed

    async def _wait_for_disarm(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not await self._is_armed():
                return True
            await asyncio.sleep(0.1)
        return False

    async def _handle_unhealthy(self, reason: str):
        detail = self.interface.health.health_detail()
        print(f"[紧急] 全局健康检查失败: {reason}")
        print(f"[紧急] 健康详情: {detail}")
        print("[紧急] 触发 RTL 返航 —— PX4 将自主爬升、返航、降落")
        get_logger().log_message(
            "emergency",
            f"全局健康检查失败: {reason} | 详情: {detail}",
            "fail")
        get_logger().log_message(
            "emergency", "触发 RTL 返航 —— PX4 将自主爬升、返航、降落")
        self._stack.clear()
        await self.interface.drone.action.return_to_launch()

    async def _handle_state_error(self, state: BaseState, error: Exception):
        print(f"[错误] {state.name} 抛出异常: {error}")
        print("[紧急] 触发 RTL 返航")
        get_logger().log_message(
            "error", f"{state.name} 抛出异常: {error}", "fail")
        get_logger().log_message("emergency", "触发 RTL 返航")
        self._stack.clear()
        await self.interface.drone.action.return_to_launch()
