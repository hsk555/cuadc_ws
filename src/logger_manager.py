"""
黑匣子日志记录器 —— 记录任务数据用于事后分析和调试。

CSV 格式，四列：t（相对时间）, type（类型标签）, content（内容）, result（结果）。
提供模块级 init_logger() / get_logger() 单例接口。

与 SessionRecorder 集成：
  当 init_logger(session_recorder=rec) 时，SDK 日志写入会话目录的 SDKlog.csv；
  否则使用独立的 mission_*.csv 文件（向后兼容）。

用法:
  from logger_manager import init_logger, get_logger

  # 独立模式 (旧行为):
  init_logger("./logs")

  # 会话模式 (与 SessionRecorder 联动):
  from logger.session_recorder import SessionRecorder
  rec = SessionRecorder()
  rec.start()
  init_logger(session_recorder=rec)
"""

import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

_logger_instance: Optional["LoggerManager"] = None


def init_logger(log_dir: str = "./logs",
                session_recorder=None) -> "LoggerManager":
    """初始化全局日志记录器。必须在程序启动时调用一次。

    Args:
        log_dir:           独立模式的日志目录
        session_recorder:  可选的 SessionRecorder 实例,
                           设置后 SDK 日志写入会话的 SDKlog.csv
    """
    global _logger_instance
    _logger_instance = LoggerManager(log_dir, session_recorder)
    return _logger_instance


def get_logger() -> "LoggerManager":
    """获取全局日志记录器实例。需先调用 init_logger()。"""
    if _logger_instance is None:
        raise RuntimeError("日志记录器未初始化，请先调用 init_logger()")
    return _logger_instance


class LoggerManager:
    """任务黑匣子日志记录器。

    可独立写入自己的 CSV 文件，或代理到 SessionRecorder 的 SDKlog.csv。
    """

    def __init__(self, log_dir: str = "./logs", session_recorder=None):
        self._session_recorder = session_recorder

        if self._session_recorder is not None:
            # 会话模式 — 代理到 SessionRecorder
            self._csv_file = None
            self._csv = None
            self._start_time = 0.0
            self.log_dir = None
            self.log_file = None
            print("[日志] SDK 日志代理到 SessionRecorder → SDKlog.csv")
        else:
            # 独立模式 — 写入自己的 CSV
            self.log_dir = Path(log_dir)
            self.log_dir.mkdir(exist_ok=True)
            self.log_file = self.log_dir / \
                f"mission_{datetime.now():%Y%m%d_%H%M%S}.csv"
            self._start_time = time.monotonic()
            self._csv_file = open(str(self.log_file), "a", newline="")
            self._csv = csv.writer(self._csv_file)
            self._csv.writerow(["t", "type", "content", "result"])
            self._csv_file.flush()
            print(f"[日志] 记录到 {self.log_file}")

    def _now(self) -> float:
        """返回相对于启动时间的秒数。"""
        if self._session_recorder is not None:
            return round(
                (time.monotonic_ns() - self._session_recorder.start_mono_ns) / 1e9,
                3,
            )
        return round(time.monotonic() - self._start_time, 3)

    # ------------------------------------------------------------------
    # 通用消息日志
    # ------------------------------------------------------------------

    def log_message(self, msg_type: str, content: str, result: str = "ok"):
        """记录一条带类型的消息。"""
        if self._session_recorder is not None:
            self._session_recorder.log_message(msg_type, content, result)
        elif self._csv is not None:
            self._csv.writerow([self._now(), msg_type, content, result])
            self._csv_file.flush()

    # ------------------------------------------------------------------
    # 结构化事件
    # ------------------------------------------------------------------

    def log_state_transition(self, from_state: str, to_state: str):
        if self._session_recorder is not None:
            self._session_recorder.log_state_transition(from_state, to_state)
        else:
            self.log_message(
                "state_transition",
                json.dumps({"from": from_state, "to": to_state},
                           ensure_ascii=False),
            )

    def log_telemetry(self, health):
        """记录遥测快照。health 为 HealthStatus 实例。"""
        self.log_message(
            "telemetry",
            json.dumps({
                "connected": health.is_connected,
                "armed": health.is_armed,
                "offboard": health.is_offboard,
                "gps_ok": health.is_global_position_ok,
                "home_ok": health.is_home_position_ok,
                "battery_pct": health.battery_pct,
                "gps_fix": health.gps_fix_type,
            }, ensure_ascii=False),
        )

    def log_vision_result(self, state: str, num_cylinders: int):
        self.log_message(
            "vision",
            json.dumps({"state": state, "cylinders_detected": num_cylinders},
                       ensure_ascii=False),
        )

    def log_drop(self, bottle_index: int, position: Optional[tuple] = None):
        data = {"bottle": bottle_index}
        if position is not None:
            data["ned_offset"] = position
        self.log_message("drop", json.dumps(data, ensure_ascii=False))

    def log_recon(self, waypoint_index: int):
        self.log_message(
            "recon",
            json.dumps({"waypoint": waypoint_index}, ensure_ascii=False),
        )

    def log_event(self, event: str, **kwargs):
        """通用事件日志记录器。"""
        data = {"event": event}
        data.update(kwargs)
        self.log_message("event", json.dumps(data, ensure_ascii=False))
