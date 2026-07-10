"""
TelemetryReader —— 后台线程持续读取飞控遥测 (CUADC 验证模式)
==============================================================
与 CUADC dataset_recorder/time_recorder.py 中的 TelemetryReader 完全一致：

  - 独立 MAVSDK 连接 (不与 PX4Interface 共享, 避免流竞争)
  - 后台 daemon 线程运行独立 asyncio event loop
  - 9 路遥测流 + mission 航点流持续消费
  - snapshot() → O(1) 返回缓存的最新遥测快照

覆盖 log.csv 全部 19 列：
  monotonic_ns, timestamp          ← tick_telem() 自动填充
  lat_deg, lon_deg, alt_rel_m      ← pos   (Position)
  roll_deg, pitch_deg, yaw_deg     ← att   (EulerAngle)
  heading_deg                      ← hdg   (Heading)
  groundspeed_mps                  ← vel   (VelocityNed, √(north²+east²))
  hdop, vdop, gps_fix              ← gps   (GpsInfo)
  flight_mode                      ← mode  (FlightMode)
  armed                            ← armed (bool)
  wp_index, wp_command, wp_params, wp_source  ← mission_raw

用法:
  from telemetry_reader import TelemetryReader

  tel = TelemetryReader("serial:///dev/ttyTHS1:115200")
  tel.start()
  ...
  snap = tel.snapshot()          # → dict
  rec.tick_telem(build_telem_row(snap))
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
        self._mission_lookup: Dict[int, dict] = {}  # {seq: {command, x, y, z, param4}}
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
        # daemon 线程会随进程退出

    # ------------------------------------------------------------------
    # 快照 (主循环调用, O(1))
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        """返回最新遥测快照的副本 + 航点查表。线程安全。"""
        with self._lock:
            return {
                **dict(self._latest),
                "_mission_lookup": dict(self._mission_lookup),
            }

    def mission_lookup(self) -> dict:
        """返回航点查表 {seq: {command, x, y, z, param4}}。"""
        with self._lock:
            return dict(self._mission_lookup)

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

        # ── 一次性下载航点任务 ──────────────────────────
        try:
            raw_items = await drone.mission_raw.download_mission()
            if raw_items:
                for item in raw_items:
                    self._mission_lookup[item.seq] = {
                        "command": item.command,
                        "x": item.x,          # lat * 1e7
                        "y": item.y,          # lon * 1e7
                        "z": item.z,          # alt (m)
                        "param4": item.param4,  # heading (for WAYPOINT)
                    }
                print(f"[TEL] 任务已下载: {len(raw_items)} 个航点")
        except Exception as e:
            print(f"[TEL] 任务下载失败 (可能无任务): {e}")

        # ── 持续读取各遥测流 ──────────────────────────
        # 覆盖 log.csv 19 列 + 健康检查所需全部字段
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
            asyncio.create_task(self._read_stream(
                drone.core.connection_state(), "conn")),
            asyncio.create_task(self._read_stream(
                drone.telemetry.health(), "health")),
            # 航点进度
            asyncio.create_task(self._read_mission_progress(drone)),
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

    async def _read_mission_progress(self, drone):
        """持续读取当前航点进度。"""
        try:
            async for progress in drone.mission_raw.mission_progress():
                if not self._running:
                    return
                with self._lock:
                    self._latest["mission_current"] = progress.current
                    self._latest["mission_total"] = progress.total
                    self._latest["mission_source"] = "raw"
        except Exception:
            # 回退: 无 mission_progress 支持
            with self._lock:
                self._latest["mission_source"] = "none"


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def build_telem_row(snap: dict) -> dict:
    """
    将 TelemetryReader.snapshot() 的原始数据组装为
    SessionRecorder.tick_telem() 所需的 19 列 dict。

    每列含义:
      monotonic_ns, timestamp    — tick_telem() 内部自动填充
      lat_deg, lon_deg           — WGS84 纬度/经度 (position)
      alt_rel_m                  — 相对起飞点高度 (position.relative_altitude_m)
      roll_deg, pitch_deg, yaw_deg — 欧拉角 (attitude_euler)
      heading_deg                — GPS 航向角 (heading)
      groundspeed_mps            — 地速 = √(v_north² + v_east²) (velocity_ned)
      hdop, vdop                 — 水平/垂直精度因子 (gps_info, <99 有效)
      wp_index                   — 当前航点序号, -1=无任务 (mission_progress)
      wp_command                 — MAV_CMD 命令编号 (mission_raw 查表)
      wp_params                  — 航点参数字符串 (mission_raw 查表)
      wp_source                  — 数据来源: raw|none (mission_progress)
      flight_mode                — 飞行模式 (flight_mode)
      armed                      — 上锁状态 (armed)
      gps_fix                    — GPS 定位类型 0=无,3=3D (gps_info.fix_type)
    """

    pos = snap.get("pos")
    att = snap.get("att")
    vel = snap.get("vel")
    hdg = snap.get("hdg")
    gps = snap.get("gps")
    mode_val = snap.get("mode")
    armed_val = snap.get("armed")

    # 地速 = √(north² + east²)
    gs = 0.0
    if vel:
        gs = math.sqrt(vel.north_m_s ** 2 + vel.east_m_s ** 2)

    # ── 航点 ──────────────────────────────────────
    mission_current = snap.get("mission_current")
    mission_lookup = snap.get("_mission_lookup", {})
    wp_source = snap.get("mission_source", "none")
    wp_index = mission_current if mission_current is not None else -1
    wp_command = 0
    wp_params = ""

    if mission_current is not None and mission_current in mission_lookup:
        mi = mission_lookup[mission_current]
        wp_command = mi["command"]
        lat = mi["x"] / 1e7
        lon = mi["y"] / 1e7
        alt = mi["z"]
        heading = mi.get("param4", 0)
        wp_params = f"{lat:.7f} {lon:.7f} {alt:.2f} {heading:.1f}"

    return {
        "lat_deg": pos.latitude_deg if pos else 0.0,
        "lon_deg": pos.longitude_deg if pos else 0.0,
        "alt_rel_m": pos.relative_altitude_m if pos else 0.0,
        "roll_deg": att.roll_deg if att else 0.0,
        "pitch_deg": att.pitch_deg if att else 0.0,
        "yaw_deg": att.yaw_deg if att else 0.0,
        "heading_deg": hdg.heading_deg if hdg else 0.0,
        "groundspeed_mps": gs,
        # 当前 MAVSDK 版本 GpsInfo 只有 num_satellites / fix_type,
        # 不含 hdop/vdop。设为 0.0，后续升级 MAVSDK 后可恢复
        "hdop": 0.0,
        "vdop": 0.0,
        "wp_index": wp_index,
        "wp_command": wp_command,
        "wp_params": wp_params,
        "wp_source": wp_source,
        "flight_mode": str(mode_val) if mode_val else "",
        "armed": bool(armed_val) if armed_val is not None else False,
        "gps_fix": gps.fix_type.value if gps else 0,
    }


def update_health_from_snapshot(snap: dict, health):
    """
    从 TelemetryReader.snapshot() 更新 HealthStatus，不碰 MAVSDK。

    替代 global_guard_check() 中的逐个 async-for 读取。
    daemon 线程已持续缓存 conn/health/gps/pos/armed,
    主循环只需 O(1) 拷贝到 HealthStatus。
    """
    conn = snap.get("conn")
    if conn:
        health.is_connected = conn.is_connected

    h = snap.get("health")
    if h:
        health.is_global_position_ok = h.is_global_position_ok
        health.is_home_position_ok = h.is_home_position_ok

    gps = snap.get("gps")
    if gps:
        health.gps_fix_type = gps.fix_type.value

    pos = snap.get("pos")
    if pos:
        health.altitude_m = pos.relative_altitude_m

    armed_val = snap.get("armed")
    if armed_val is not None:
        health.is_armed = bool(armed_val)
