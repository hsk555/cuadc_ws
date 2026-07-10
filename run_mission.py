#!/usr/bin/env python3
"""
CUADC 2026 —— 任务入口点。

用法:
    # SITL 仿真模式 (默认, 无视觉)
    python run_mission.py [--sim]

    # 实机模式 — 串口连接飞控 + 视觉推理
    python run_mission.py --serial
    python run_mission.py --serial --serial-port /dev/ttyTHS1 --serial-baud 115200

    # 自定义地址
    python run_mission.py --address udp://192.168.1.100:14540

    # 禁用视频录制 / 禁用视觉
    python run_mission.py --serial --no-video
    python run_mission.py --serial --no-vision

程序连接到 PX4（真机或 SITL），运行完整的任务状态机，
并在完成或紧急情况下断开上锁。

架构:
  main()
  ├─ SessionRecorder.start()          ← 日志立即开始
  ├─ VisionWorker.start()             ← 相机 + YOLO 加载
  ├─ PX4Interface → connect_and_setup → arm → takeoff
  ├─ fsm.run(vision_worker)
  │    └─ while stack:
  │         ├─ [系统层] capture → write_video → feed(worker)
  │         ├─ [系统层] sync latest_dets/latest_circles → shared
  │         └─ state.execute(interface)  ← 读 shared
  └─ finally: close worker + recorder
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


async def main(system_address: str, sim: bool = False,
               enable_vision: bool = True,
               pid_test: bool = False, pc_test: bool = False):
    global _abort_flag

    # ═══════════════════════════════════════════════════════
    # 1. 日志录制 — 程序启动即开始
    # ═══════════════════════════════════════════════════════
    rec = SessionRecorder()
    session_dir = rec.start()
    rec.log_message("info", "CUADC 2026 — 自主任务控制器")
    rec.log_message("info", f"PX4 地址: {system_address}")
    rec.log_message("info", f"模式: {'仿真' if sim else '实机'}")
    rec.log_message("info", f"视觉: {'启用' if enable_vision else '禁用'}")
    rec.log_message("info", f"会话目录: {session_dir}")

    init_logger(session_recorder=rec)

    print("=" * 60)
    print("CUADC 2026 — 自主任务控制器")
    print(f"PX4 地址: {system_address}")
    print(f"模式: {'仿真' if sim else '实机'}")
    print(f"视觉: {'启用' if enable_vision else '禁用'}")
    print(f"日志目录: {session_dir}")
    print("=" * 60)

    # ═══════════════════════════════════════════════════════
    # 2. 视觉 Worker — 相机 + YOLO + OpenCV 后台推理
    # ═══════════════════════════════════════════════════════
    vision_worker = None
    if enable_vision and not sim:
        try:
            from vision.worker import VisionWorker
            vision_worker = VisionWorker()
            vision_worker.start()
            vision_worker.set_recorder(rec)
            rec.log_message("info", "VisionWorker 已启动")
        except Exception as e:
            print(f"[警告] VisionWorker 启动失败: {e}")
            print(f"[警告] 将以无视觉模式运行")
            rec.log_message("warning",
                            f"VisionWorker 启动失败: {e}", "fail")
            vision_worker = None

    # ═══════════════════════════════════════════════════════
    # 3. 遥测读取器 — 后台独立 MAVSDK 连接 (CUADC 验证模式)
    # ═══════════════════════════════════════════════════════
    tel_reader = None
    try:
        from telemetry_reader import TelemetryReader
        tel_reader = TelemetryReader(system_address)
        tel_reader.start()
        time.sleep(1.0)   # 给 MAVSDK 连接建立时间
        rec.log_message("info", "TelemetryReader 已启动")
    except Exception as e:
        print(f"[警告] TelemetryReader 启动失败: {e}")
        rec.log_message("warning",
                        f"TelemetryReader 启动失败: {e}", "fail")

    # ═══════════════════════════════════════════════════════
    # 4. 初始化通信层
    # ═══════════════════════════════════════════════════════
    interface = PX4Interface(system_address=system_address)
    interface.shared["recorder"] = rec
    interface.shared["vision_worker"] = vision_worker
    interface.shared["tel_reader"] = tel_reader

    # 视觉默认参数 (各状态 enter 时覆盖)
    interface.shared["vision_enabled"] = False
    interface.shared["vision_mode"] = "off"
    interface.shared["vision_source"] = ""
    interface.shared["latest_dets"] = []
    interface.shared["latest_circles"] = []
    interface.shared["latest_frame_idx"] = -1
    interface.shared["vision_lag"] = -1

    fsm = MissionFSM(interface, pid_test=pid_test, pc_test=pc_test)

    try:
        rec.log_event("mission_start", sim=sim,
                      address=system_address,
                      vision=enable_vision)
        await fsm.run(vision_worker=vision_worker,
                      tel_reader=tel_reader)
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
        # 4. 安全收尾 — 日志必定保存
        # ═══════════════════════════════════════════════════
        interface.stop_heartbeat()
        print("[信息] 正在停止遥测读取器...")
        if tel_reader:
            tel_reader.stop()

        print("[信息] 正在停止视觉 Worker...")
        if vision_worker:
            try:
                await vision_worker.stop()
            except Exception as e:
                print(f"[警告] Worker 停止异常: {e}")

        print("[信息] 正在保存日志...")
        rec.log_message("info", "任务结束 — 保存日志")
        rec.close()
        print("[信息] 任务结束")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CUADC 2026 自主任务控制器"
    )
    # 连接方式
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

    # 功能开关
    parser.add_argument(
        "--no-video", action="store_true",
        help="禁用视频录制 (仅 CSV 日志)"
    )
    parser.add_argument(
        "--no-vision", action="store_true",
        help="禁用视觉推理 (相机 + YOLO + OpenCV)"
    )

    # 测试模式
    parser.add_argument(
        "--pid-test", action="store_true",
        help="PID 速度控制测试: 起飞→PID前飞5m→降落"
    )
    parser.add_argument(
        "--pc-test", action="store_true",
        help="P位置控制测试: 起飞→P控制器前飞5m→降落"
    )

    args = parser.parse_args()

    # 解析连接地址
    if args.address:
        system_address = args.address
    elif args.serial:
        system_address = f"serial://{args.serial_port}:{args.serial_baud}"
    else:
        system_address = config.SITL_ADDRESS

    # 功能开关
    if args.no_video:
        config.ENABLE_VIDEO_RECORDING = False

    enable_vision = not args.no_vision

    # 信号处理
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    try:
        asyncio.run(main(system_address, args.sim, enable_vision,
                         args.pid_test, args.pc_test))
    except KeyboardInterrupt:
        print("\n[信息] 程序被中断")
    except Exception as e:
        print(f"\n[致命错误] 主循环异常: {e}")
        import traceback
        traceback.print_exc()
