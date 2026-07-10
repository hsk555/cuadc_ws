#!/usr/bin/env python3
"""
PID 速度控制 SITL 仿真测试。

测试流程:
    1. 连接 PX4 SITL
    2. 上锁 (Arm)
    3. PX4 内建起飞至巡航高度
    4. 切换到 Offboard 模式
    5. 悬停 3 秒（稳定初始状态）
    6. ★ PID 速度控制: 前飞 5m（场地前方） ★
    7. 悬停 3 秒（观察位置保持）
    8. 降落并断开上锁

用法:
    # 先在另一个终端启动 SITL:
    #   cd ~/PX4-Autopilot && make px4_sitl gz_x500

    python scripts/test_pid_velocity.py [--address udp://:14540]

输出:
    - 终端: 实时状态打印
    - logs/ 目录: CSV 飞行日志
    - 退出前打印 PID 误差-时间汇总（便于分析收敛性能）
"""

import argparse
import asyncio
import math
import os
import sys
import time

# 确保 src/ 包可以被导入
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mavsdk.offboard import PositionNedYaw

from interface import PX4Interface
from logger_manager import init_logger, get_logger
from states.pid_velocity_control import PIDVelocityControlState
from config import CRUISE_ALTITUDE_M, FSM_LOOP_HZ


# ---------------------------------------------------------------------------
# 测试配置
# ---------------------------------------------------------------------------
PID_FLIGHT_DISTANCE = 5.0         # PID 前飞距离 (m)，场地前方方向
PID_SPEED_LIMIT = 2.0              # PID 控制最大速度 (m/s)
HOVER_BEFORE_S = 3.0               # PID 飞行前悬停时间 (s)
HOVER_AFTER_S = 3.0                # PID 飞行后悬停时间 (s)
ARRIVE_THRESHOLD_M = 0.5           # 到达判据距离 (m)


# ---------------------------------------------------------------------------
# 辅助：手动悬停
# ---------------------------------------------------------------------------
async def hover_for_seconds(interface: PX4Interface, seconds: float,
                            label: str = "悬停"):
    """保持当前位置悬停指定秒数。"""
    print(f"[{label}] 悬停 {seconds:.0f} 秒...", flush=True)
    t0 = time.monotonic()
    counter = 0
    while time.monotonic() - t0 < seconds:
        # 确保位置 setpoint 锁定在当前位置
        if counter % 20 == 0:  # 约每秒刷新一次
            pos = await interface.get_position_ned()
            interface.update_setpoint(pos)
        counter += 1
        await asyncio.sleep(1.0 / FSM_LOOP_HZ)
    print(f"[{label}] 悬停完成", flush=True)


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
async def main(system_address: str):
    print("=" * 60)
    print("PID 速度控制 — SITL 仿真测试")
    print(f"前飞距离: {PID_FLIGHT_DISTANCE}m")
    print(f"限速:     {PID_SPEED_LIMIT} m/s")
    print(f"PX4 地址: {system_address}")
    print("=" * 60)

    # 初始化日志
    logger = init_logger()
    logger.log_message("info", "PID 速度控制 SITL 仿真测试")
    logger.log_event("pid_test_start",
                     distance=PID_FLIGHT_DISTANCE,
                     speed_limit=PID_SPEED_LIMIT)

    interface = PX4Interface(system_address=system_address)

    try:
        # ---- 阶段 1: 连接 ----
        await interface.connect_and_setup()

        # ---- 阶段 2: 上锁 ----
        await interface.arm()

        # ---- 阶段 3: 起飞 ----
        await interface.takeoff(CRUISE_ALTITUDE_M)

        # ---- 阶段 4: 切换到 Offboard ----
        await interface.switch_to_offboard()

        # ---- 阶段 5: 悬停稳定 ----
        await hover_for_seconds(interface, HOVER_BEFORE_S, "测试前悬停")

        # 记录 PID 飞行起始位置（用于事后验证）
        start_pos = await interface.get_position_ned()
        print(f"\n[PID测试] 起始位置 (真北): "
              f"N({start_pos.north_m:.2f}) E({start_pos.east_m:.2f}) "
              f"D({start_pos.down_m:.2f})", flush=True)
        logger.log_message(
            "pid_test",
            f"起始位置 N({start_pos.north_m:.2f}) "
            f"E({start_pos.east_m:.2f})")

        # ---- 阶段 6: ★ PID 速度控制前飞 5m ★ ----
        # 目标: 在场地坐标系中前飞 5m（保持当前高度和航向）
        # 注意: 场地 N 轴 = 场地前方方向，所以 target.north_m = 5.0
        target_field = PositionNedYaw(
            PID_FLIGHT_DISTANCE, 0.0,    # 前飞 5m, E 不变
            -CRUISE_ALTITUDE_M,          # 保持巡航高度
            0.0,                          # 场地航向 0°
        )

        pid_state = PIDVelocityControlState(
            target=target_field,
            speed_limit=PID_SPEED_LIMIT,
            arrive_threshold=ARRIVE_THRESHOLD_M,
            arrive_cycles=10,            # 连续 10 周期 (0.5s) 在阈值内
            timeout_s=30,
        )

        print(f"\n{'='*60}")
        print(f"★ 开始 PID 速度控制飞行 ★")
        print(f"{'='*60}\n", flush=True)

        await pid_state.enter(interface)

        # 手动状态循环（模拟 FSM 主循环）
        cycle = 0
        t_start = time.monotonic()
        while True:
            # 健康检查
            if not await interface.global_guard_check():
                print("[PID测试] 健康检查失败，中止", flush=True)
                logger.log_message("pid_test", "健康检查失败，中止", "fail")
                break

            result = await pid_state.execute(interface)

            if result.error:
                print(f"[PID测试] 状态错误: {result.error}", flush=True)
                logger.log_message(
                    "pid_test", f"状态错误: {result.error}", "fail")
                break

            if result.done:
                break

            cycle += 1
            await asyncio.sleep(1.0 / FSM_LOOP_HZ)

        elapsed = time.monotonic() - t_start

        await pid_state.exit(interface)

        # ---- 阶段 7: 悬停验证 ----
        end_pos = await interface.get_position_ned()
        actual_dist = math.hypot(
            end_pos.north_m - start_pos.north_m,
            end_pos.east_m - start_pos.east_m,
        )

        print(f"\n{'='*60}")
        print(f"★ PID 飞行完成 ★")
        print(f"  飞行时间:     {elapsed:.1f}s")
        print(f"  起始位置:     N({start_pos.north_m:.2f}) "
              f"E({start_pos.east_m:.2f})")
        print(f"  终点位置:     N({end_pos.north_m:.2f}) "
              f"E({end_pos.east_m:.2f})")
        print(f"  实际位移:     {actual_dist:.2f}m "
              f"(目标 {PID_FLIGHT_DISTANCE}m, "
              f"误差 {abs(actual_dist - PID_FLIGHT_DISTANCE):.2f}m)")
        print(f"  终点高度:     {-end_pos.down_m:.2f}m "
              f"(目标 {CRUISE_ALTITUDE_M}m)")
        print(f"  执行周期数:   {cycle}")
        print(f"{'='*60}\n", flush=True)

        logger.log_message(
            "pid_test",
            f"飞行完成: 时间{elapsed:.1f}s, "
            f"位移{actual_dist:.2f}m, 误差"
            f"{abs(actual_dist-PID_FLIGHT_DISTANCE):.2f}m, "
            f"周期{cycle}")

        # 打印误差/速度/PID分解 时间序列
        if pid_state.log:
            print("误差/速度/PID分解 时间序列 (每秒采样):")
            has_pid = 'N_p' in pid_state.log[0]
            if has_pid:
                print(f"  {'t(s)':>6} | {'err(dN,dE)':>16} | "
                      f"{'vcmd(vN,vE)':>16} | "
                      f"{'N(P,I,D)':>22} | {'E(P,I,D)':>22} |")
            else:
                print(f"  {'t(s)':>6} | {'dx(m)':>8} | {'dy(m)':>8} | "
                      f"{'dist(m)':>8} | {'vx(m/s)':>8} | {'vy(m/s)':>8} |")
            print("  " + "-" * (100 if has_pid else 68))
            last_printed_t = -1.0
            for entry in pid_state.log:
                t = entry['t']
                if t - last_printed_t >= 1.0:
                    if has_pid:
                        print(f"  {t:6.1f} | ({entry['dx']:+.2f},{entry['dy']:+.2f})    "
                              f"| ({entry['vx']:+.3f},{entry['vy']:+.3f})    "
                              f"| ({entry['N_p']:+.3f},{entry['N_i']:+.3f},{entry['N_d']:+.3f})     "
                              f"| ({entry['E_p']:+.3f},{entry['E_i']:+.3f},{entry['E_d']:+.3f}) |")
                    else:
                        print(f"  {t:6.1f} | {entry['dx']:8.2f} | "
                              f"{entry['dy']:8.2f} | {entry['dist']:8.2f} | "
                              f"{entry['vx']:8.2f} | {entry['vy']:8.2f} |")
                    last_printed_t = t

            # 分析收敛性能
            steady_errors = [
                e['dist'] for e in pid_state.log
                if e['t'] > elapsed * 0.7  # 最后 30% 时间视为稳态
            ]
            if steady_errors:
                avg_steady = sum(steady_errors) / len(steady_errors)
                max_steady = max(steady_errors)
                print(f"\n  稳态分析 (最后 30% 时间):")
                print(f"    平均误差: {avg_steady:.3f}m")
                print(f"    最大误差: {max_steady:.3f}m")
                logger.log_message(
                    "pid_test",
                    f"稳态: 平均误差{avg_steady:.3f}m, "
                    f"最大误差{max_steady:.3f}m")

        # ---- 阶段 8: 悬停 ----
        await hover_for_seconds(interface, HOVER_AFTER_S, "测试后悬停")

        # ---- 阶段 9: 降落 ----
        print("\n[PID测试] 任务完成，开始降落", flush=True)
        logger.log_message("pid_test", "开始降落")
        await interface.land()

        # 等待着陆
        print("[PID测试] 等待着陆...", flush=True)
        await asyncio.sleep(5)

        logger.log_event("pid_test_complete",
                         actual_distance=actual_dist,
                         elapsed=elapsed)

        print("\n[PID测试] ✅ 测试成功完成!", flush=True)

    except KeyboardInterrupt:
        print("\n[PID测试] 手动中断", flush=True)
        logger.log_message("pid_test", "手动中断", "fail")
        interface.stop_heartbeat()
        try:
            await interface.land()
        except Exception:
            pass

    except Exception as e:
        print(f"\n[PID测试] ❌ 错误: {e}", flush=True)
        logger.log_message("pid_test", f"错误: {e}", "fail")
        logger.log_event("pid_test_error", error=str(e))
        interface.stop_heartbeat()
        try:
            await interface.land()
        except Exception:
            pass

    finally:
        interface.stop_heartbeat()
        print("[PID测试] 测试结束", flush=True)
        logger.log_message("info", "PID 测试结束")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PID 速度控制 SITL 仿真测试"
    )
    parser.add_argument(
        "--address", default="udp://0.0.0.0:14540",
        help="PX4 MAVLink 地址（默认: udp://0.0.0.0:14540）"
    )
    args = parser.parse_args()

    asyncio.run(main(args.address))
