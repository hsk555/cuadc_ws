"""
TelemetryReader —— 后台线程持续读取飞控遥测 (CUADC 验证模式)
==============================================================
与 CUADC dataset_recorder/time_recorder.py 中的 TelemetryReader 完全一致：

  - 独立 MAVSDK 连接 (不与 PX4Interface 共享, 避免流竞争)
  - 后台 daemon 线程运行独立 asyncio event loop
  - 6 个并发 Task 持续消费: position, attitude, velocity, heading, gps, mode
  - snapshot() → O(1) 返回缓存的最新遥测快照

主循环每 tick 调用 snapshot(), 由 tick_telem() 内部限频决定是否写入。

用法:
  from telemetry_reader import TelemetryReader

  tel = TelemetryReader("serial:///dev/ttyTHS1:115200")
  tel.start()
  ...
  snap = tel.snapshot()          # → dict
  rec.tick_telem(snap)
  ...
  tel.stop()
"""

import asyncio
import math
import threading
import time
from typing import Dict, Any, Optional


class TelemetryReader:
    """后台遥测读取器 (独立 MAVSDK 连接, 持续缓存最新值)。"""

    def __init__(self, system_address: str):
        self._address = system_address
        self._latest: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="telemetry_reader")
        self._thread.start()
        print(f"[TEL] 遥测读取器已启动 → {self._address}")

    def stop(self):
        self._running = False
        # 不给太长时间 —— daemon 线程会随进程退出

    # ------------------------------------------------------------------
    # 快照 (主循环调用, O(1))
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        """返回最新遥测快照的副本。线程安全。"""
        with self._lock:
            return dict(self._latest)

    # ------------------------------------------------------------------
    # 后台线程
    # ------------------------------------------------------------------

    def _run(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._async_run())
        except Exception as e:
            print(f"[TEL] 后台线程异常: {e}")

    async def _async_run(self):
        from mavsdk import System

        drone = System()
        try:
            await drone.connect(system_address=self._address)
        except Exception as e:
            print(f"[TEL] 连接失败: {e}")
            return

        # 等待连接
        try:
            async for state in drone.core.connection_state():
                if state.is_connected:
                    print(f"[TEL] 已连接")
                    break
        except Exception:
            print(f"[TEL] 连接超时")
            return

        # ── 持续读取各遥测流 ──────────────────────────
        tasks = [
            asyncio.create_task(self._read_stream(
                drone.telemetry.position(), "pos")),
            asyncio.create_task(self._read_stream(
                drone.telemetry.attitude_euler(), "att")),
            asyncio.create_task(self._read_stream(
                drone.telemetry.velocity_ned(), "vel")),
            asyncio.create_task(self._read_stream(
                drone.telemetry.heading(), "hdg")),
            asyncio.create_task(self._read_stream(
                drone.telemetry.gps_info(), "gps")),
            asyncio.create_task(self._read_stream(
                drone.telemetry.flight_mode(), "mode")),
            asyncio.create_task(self._read_stream(
                drone.telemetry.armed(), "armed")),
        ]

        try:
            await asyncio.gather(*tasks)
        except (asyncio.CancelledError, Exception):
            pass

    async def _read_stream(self, stream, key: str):
        """持续消费一个遥测流, 将最新值缓存到 self._latest。"""
        try:
            async for val in stream:
                if not self._running:
                    return
                with self._lock:
                    self._latest[key] = val
        except Exception:
            pass  # 流关闭, 静默退出


# ---------------------------------------------------------------------------
# 工具函数: 从 snapshot 组装 tick_telem 所需的 dict
# ---------------------------------------------------------------------------


def build_telem_row(snap: dict) -> dict:
    """
    将 TelemetryReader.snapshot() 的原始数据组装为
    SessionRecorder.tick_telem() 所需的 dict。

    TelemetryReader 缓存的是 MAVSDK 原始对象,
    tick_telem 期望的是 dict 形式的数。
    """

    pos = snap.get("pos")
    att = snap.get("att")
    vel = snap.get("vel")
    hdg = snap.get("hdg")
    gps = snap.get("gps")
    mode_val = snap.get("mode")
    armed_val = snap.get("armed")

    # 地速 = sqrt(north² + east²)
    gs = 0.0
    if vel:
        gs = math.sqrt(vel.north_m_s ** 2 + vel.east_m_s ** 2)

    return {
        "lat_deg": pos.latitude_deg if pos else 0.0,
        "lon_deg": pos.longitude_deg if pos else 0.0,
        "alt_rel_m": pos.relative_altitude_m if pos else 0.0,
        "roll_deg": att.roll_deg if att else 0.0,
        "pitch_deg": att.pitch_deg if att else 0.0,
        "yaw_deg": att.yaw_deg if att else 0.0,
        "heading_deg": hdg.heading_deg if hdg else 0.0,
        "groundspeed_mps": gs,
        "hdop": gps.hdop if gps and gps.hdop < 99 else 0.0,
        "vdop": gps.vdop if gps and gps.vdop < 99 else 0.0,
        "flight_mode": str(mode_val) if mode_val else "",
        "armed": bool(armed_val) if armed_val is not None else False,
        "gps_fix": gps.fix_type.value if gps else 0,
    }
