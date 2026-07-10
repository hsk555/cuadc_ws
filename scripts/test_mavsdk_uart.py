#!/usr/bin/env python3
"""
MAVSDK 飞控连接测试 — UART1 (无 GPS 模式)
===========================================
测试通过 UART1 (/dev/ttyTHS1) 连接飞控，读取遥测数据。

飞控当前无 GPS 信号，本脚本仅验证:
  1. MAVSDK 串口连接是否正常
  2. 遥测数据是否可达 (心跳、姿态、IMU、电池、GPS 状态)
  3. 飞控当前状态 (模式、上锁状态、固件版本)

用法:
    python scripts/test_mavsdk_uart.py
    python scripts/test_mavsdk_uart.py --port /dev/ttyTHS1 --baud 115200

参考:
    CUADC/connect_test/test_mavsdk.py — MAVSDK 连接测试
    CUADC/dataset_recorder/time_recorder.py — TelemetryReader 异步遥测读取
"""

import asyncio
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mavsdk import System


# ── 可配置 ──────────────────────────────────────────────
DEFAULT_PORT = "/dev/ttyTHS1"
DEFAULT_BAUD = 115200
# ────────────────────────────────────────────────────────

SEPARATOR = "=" * 55


def _safe_attr(obj, attr, default="?"):
    """安全取属性，避免 MAVSDK 版本差异导致 AttributeError。"""
    try:
        val = getattr(obj, attr)
        # 处理可能的 enum
        if hasattr(val, "value"):
            return val.value
        return val
    except Exception:
        return default


async def read_one(coro, label: str, timeout: float = 2.0):
    """通用单次遥测读取, 带超时。"""
    try:
        result = await asyncio.wait_for(coro, timeout=timeout)
        return result
    except asyncio.TimeoutError:
        if label:
            print(f"  ⚠ {label}: 超时 ({timeout}s)")
        return None
    except Exception as e:
        if label:
            print(f"  ⚠ {label}: {e}")
        return None


async def test_uart(port: str = DEFAULT_PORT, baud: int = DEFAULT_BAUD):
    system_address = f"serial://{port}:{baud}"
    print(SEPARATOR)
    print("  MAVSDK UART 飞控连接测试")
    print(f"  端口: {system_address}")
    print(SEPARATOR)

    drone = System()

    # ── 1. 连接 ─────────────────────────────────────────
    print("\n[1] 连接飞控 ...")
    try:
        await drone.connect(system_address=system_address)
    except Exception as e:
        print(f"  ❌ 连接失败: {e}")
        print(f"  请检查:")
        print(f"     - 设备是否存在: ls -la {port}")
        print(f"     - 用户是否在 dialout 组: groups")
        print(f"     - 串口是否被占用: sudo lsof {port}")
        return

    print("  等待连接状态 ...")
    connected = False
    try:
        async for state in drone.core.connection_state():
            if state.is_connected:
                connected = True
                print(f"  ✅ 已连接")
                break
    except Exception as e:
        print(f"  ❌ 连接状态检查失败: {e}")
        return

    if not connected:
        print("  ❌ 超时: 未能建立连接")
        return

    # ── 2. 固件信息 ─────────────────────────────────────
    print(f"\n[2] 固件与硬件信息 ...")
    info = await read_one(drone.info.get_version(), "版本信息")
    if info:
        print(f"  飞控: {_safe_attr(info, 'flight_sw_major')}."
              f"{_safe_attr(info, 'flight_sw_minor')}."
              f"{_safe_attr(info, 'flight_sw_patch')}")
        print(f"  OS:   {_safe_attr(info, 'os_sw_major')}."
              f"{_safe_attr(info, 'os_sw_minor')}."
              f"{_safe_attr(info, 'os_sw_patch')}")

    # ── 3. 遥测快照 ─────────────────────────────────────
    print(f"\n[3] 遥测快照 ...")

    # 3a. 飞行模式 & 上锁状态
    mode = await read_one(drone.telemetry.flight_mode().__anext__(), "飞行模式")
    armed = await read_one(drone.telemetry.armed().__anext__(), "上锁状态")
    print(f"  飞行模式: {mode if mode else '?'}")
    print(f"  上锁状态: {'ARMED' if armed else 'DISARMED'}")

    # 3b. 健康状态
    health = await read_one(drone.telemetry.health().__anext__(), "健康状态")
    if health:
        print(f"  GPS 定位正常: {_safe_attr(health, 'is_global_position_ok')}")
        print(f"  家点位置正常: {_safe_attr(health, 'is_home_position_ok')}")

    # 3c. GPS
    gps = await read_one(drone.telemetry.gps_info().__anext__(), "GPS 信息")
    gps_fix = None
    if gps:
        gps_fix = _safe_attr(gps, "fix_type")
        num_sat = _safe_attr(gps, "num_satellites")
        fix_names = {0: "无定位", 1: "无定位", 2: "2D", 3: "3D",
                     4: "RTK float", 5: "RTK fixed"}
        fix_name = fix_names.get(gps_fix, f"未知({gps_fix})")
        print(f"  GPS 定位类型: {fix_name} (fix={gps_fix})")
        print(f"  可见卫星: {num_sat}")

    # 3d. 电池
    battery = await read_one(drone.telemetry.battery().__anext__(), "电池")
    if battery:
        print(f"  电池: {_safe_attr(battery, 'remaining_percent'):.1f}% "
              f"({_safe_attr(battery, 'voltage_v'):.1f}V)")

    # 3e. 姿态
    attitude = await read_one(
        drone.telemetry.attitude_euler().__anext__(), "姿态")
    if attitude:
        print(f"  姿态: roll={_safe_attr(attitude, 'roll_deg'):.1f}°  "
              f"pitch={_safe_attr(attitude, 'pitch_deg'):.1f}°  "
              f"yaw={_safe_attr(attitude, 'yaw_deg'):.1f}°")

    # 3f. 航向
    heading = await read_one(drone.telemetry.heading().__anext__(), "航向")
    if heading:
        print(f"  航向: {_safe_attr(heading, 'heading_deg'):.1f}°")

    # ── 4. 参数检查 ─────────────────────────────────────
    print(f"\n[4] TELEM2 数据流参数 (SR2_*) ...")
    for param_name in ["SR2_EXTRA1", "SR2_EXTRA2", "SR2_EXTRA3",
                       "SR2_POSITION", "SR2_RAW_SENS"]:
        try:
            val = await drone.param.get_param_float(param_name)
            print(f"  {param_name}: {val}")
        except Exception:
            print(f"  {param_name}: (读取失败)")

    # ── 5. 持续遥测流 (5 秒) ────────────────────────────
    print(f"\n[5] 持续遥测流 (5 秒) ...")
    print(f"    {'Time':>8s} {'Alt(m)':>8s} {'Roll':>7s} {'Pitch':>7s} {'Yaw':>7s}")

    start = time.monotonic()
    count = 0
    while time.monotonic() - start < 5.0:
        alt = await read_one(
            drone.telemetry.position().__anext__(), "", timeout=0.5)
        att = await read_one(
            drone.telemetry.attitude_euler().__anext__(), "", timeout=0.5)

        alt_val = _safe_attr(alt, "relative_altitude_m", float("nan")) if alt else float("nan")
        if att:
            print(f"    {time.monotonic() - start:7.2f}s "
                  f"{alt_val:8.2f} "
                  f"{_safe_attr(att, 'roll_deg', 0):7.1f} "
                  f"{_safe_attr(att, 'pitch_deg', 0):7.1f} "
                  f"{_safe_attr(att, 'yaw_deg', 0):7.1f}")
        count += 1
        await asyncio.sleep(0.5)

    # ── 6. 总结 ─────────────────────────────────────────
    print(f"\n{SEPARATOR}")
    print("  测试总结")
    print(f"{SEPARATOR}")
    print(f"  连接:     {'✅ 正常' if connected else '❌ 异常'}")
    print(f"  遥测数据: {'✅ 可达' if count > 0 else '❌ 不可达'} ({count} 次读取)")
    if gps_fix is not None and gps_fix < 3:
        print(f"  GPS:      ⚠ 预期无信号 (室内/无天线)")
    print(f"  结论:     飞控 UART 通信正常，可进入后续开发。" if connected and count > 0
          else f"  结论:     请检查飞控连接和配置。")
    print(f"{SEPARATOR}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="MAVSDK UART 飞控连接测试"
    )
    parser.add_argument("--port", default=DEFAULT_PORT,
                        help=f"串口路径 (默认: {DEFAULT_PORT})")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD,
                        help=f"波特率 (默认: {DEFAULT_BAUD})")
    args = parser.parse_args()

    try:
        asyncio.run(test_uart(args.port, args.baud))
    except KeyboardInterrupt:
        print("\n  用户中断")
