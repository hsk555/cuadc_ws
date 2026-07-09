#!/usr/bin/env python3
"""
CUADC 2026 —— 任务入口点。

用法:
    # SITL 仿真模式 (默认)
    python run_mission.py [--sim]

    # 实机模式 — 串口连接飞控
    python run_mission.py --serial
    python run_mission.py --serial --serial-port /dev/ttyTHS1 --serial-baud 115200

    # 自定义地址
    python run_mission.py --address udp://192.168.1.100:14540

程序连接到 PX4（真机或 SITL），运行完整的任务状态机，
并在完成或紧急情况下断开上锁。

日志系统 (程序启动即开始):
    logs/YYYY-MM-DD_HH-MM-SS/
    ├── meta.json         ← 录制元数据 (monotonic_ns 对齐)
    ├── log.csv           ← 飞行遥测
    ├── infer.csv         ← YOLO 推理结果
    ├── opencv.csv        ← OpenCV 圆检测结果
    ├── SDKlog.csv        ← 状态机事件日志
    └── flight_record.mp4 ← 飞行视频 (可配置)
"""

import argparse
import asyncio
import signal
import sys
import os
import time

# 确保 src/ 包可以被导入
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from interface import PX4Interface
from main_fsm import MissionFSM
from logger_manager import init_logger, get_logger
from logger import SessionRecorder
import config

# ── 全局标志 (信号处理) ─────────────────────────────────
_abort_flag = False


def _signal_handler(sig, frame):
    """SIGINT/SIGTERM → 优雅停止。finally 块保证日志保存。"""
    global _abort_flag
    sig_name = signal.Signals(sig).name
    print(f"\n[信号] 收到 {sig_name}，正在安全停止...")
    _abort_flag = True


async def main(system_address: str, sim: bool = False):
    global _abort_flag

    # ═══════════════════════════════════════════════════════
    # 1. 日志录制 — 程序启动即开始
    # ═══════════════════════════════════════════════════════
    rec = SessionRecorder()
    session_dir = rec.start()
    rec.log_message("info", "CUADC 2026 — 自主任务控制器")
    rec.log_message("info", f"PX4 地址: {system_address}")
    rec.log_message("info", f"模式: {'仿真' if sim else '实机'}")
    rec.log_message("info", f"会话目录: {session_dir}")

    # 初始化 SDK 日志代理 (现有代码的 get_logger() 自动写入 SDKlog.csv)
    init_logger(session_recorder=rec)

    print("=" * 60)
    print("CUADC 2026 — 自主任务控制器")
    print(f"PX4 地址: {system_address}")
    print(f"模式: {'仿真' if sim else '实机'}")
    print(f"日志目录: {session_dir}")
    print("=" * 60)

    # ═══════════════════════════════════════════════════════
    # 2. 初始化通信层
    # ═══════════════════════════════════════════════════════
    interface = PX4Interface(system_address=system_address)
    fsm = MissionFSM(interface)

    try:
        rec.log_event("mission_start", sim=sim,
                      address=system_address)

        await fsm.run()

        rec.log_event("mission_complete")
        rec.log_message("info", "任务正常完成")

    except KeyboardInterrupt:
        print("\n[中止] 手动中断 — 紧急降落")
        rec.log_message("abort", "手动中断 — 紧急降落", "fail")
        rec.log_event("abort", reason="keyboard_interrupt")
        interface.stop_heartbeat()
        try:
            await interface.land()
        except Exception:
            pass

    except asyncio.CancelledError:
        print("\n[中止] 任务被取消")
        rec.log_message("abort", "任务被取消", "fail")
        interface.stop_heartbeat()
        try:
            await interface.land()
        except Exception:
            pass

    except Exception as e:
        print(f"\n[致命错误] 未处理的异常: {e}")
        import traceback
        traceback.print_exc()
        rec.log_message("fatal", f"未处理的异常: {e}", "fail")
        rec.log_event("fatal", error=str(e))
        interface.stop_heartbeat()
        try:
            await interface.land()
        except Exception:
            pass

    finally:
        # ═══════════════════════════════════════════════════
        # 3. 安全收尾 — 保证日志保存 (无论如何退出都会执行)
        # ═══════════════════════════════════════════════════
        interface.stop_heartbeat()
        print("[信息] 正在保存日志...")
        rec.log_message("info", "任务结束 — 保存日志")

        # 关闭录制 (写 meta.json, 停止视频, 刷写所有 CSV)
        rec.close()

        print("[信息] 任务结束")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CUADC 2026 自主任务控制器"
    )
    # ── 连接方式 ─────────────────────────────────────
    parser.add_argument(
        "--address", default=None,
        help="PX4 MAVLink 地址 (默认 SITL: udp://0.0.0.0:14540, "
             "实机: serial:///dev/ttyTHS1:115200)"
    )
    parser.add_argument(
        "--serial", action="store_true",
        help="通过串口连接真实飞控 (UART1: /dev/ttyTHS1)"
    )
    parser.add_argument(
        "--serial-port", default=config.SERIAL_PORT,
        help=f"串口设备路径 (默认: {config.SERIAL_PORT})"
    )
    parser.add_argument(
        "--serial-baud", type=int, default=config.SERIAL_BAUD,
        help=f"串口波特率 (默认: {config.SERIAL_BAUD})"
    )
    parser.add_argument(
        "--sim", action="store_true",
        help="以仿真模式运行"
    )

    # ── 视频录制 ─────────────────────────────────────
    parser.add_argument(
        "--no-video", action="store_true",
        help="禁用视频录制 (仅 CSV 日志)"
    )

    args = parser.parse_args()

    # ── 解析连接地址 ─────────────────────────────────
    if args.address:
        system_address = args.address
    elif args.serial:
        system_address = f"serial://{args.serial_port}:{args.serial_baud}"
    else:
        system_address = config.SITL_ADDRESS

    # ── 视频开关 ─────────────────────────────────────
    if args.no_video:
        config.ENABLE_VIDEO_RECORDING = False

    # ── 信号处理 — 保证 Ctrl+C 时日志保存 ─────────────
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    try:
        asyncio.run(main(system_address, args.sim))
    except KeyboardInterrupt:
        print("\n[信息] 程序被中断")
    except Exception as e:
        print(f"\n[致命错误] 主循环异常: {e}")
        import traceback
        traceback.print_exc()
