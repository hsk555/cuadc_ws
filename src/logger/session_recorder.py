#!/usr/bin/env python3
"""
SessionRecorder — 飞行会话录制器
==================================
一次飞行对应一个 SessionRecorder 实例。
管理 4 份 CSV 日志 + 飞行视频 + meta.json。

每帧调用 tick() 写入:
  - log.csv      飞行遥测 (monotonic_ns 对齐)
  - infer.csv    YOLO 推理结果 (每检测一行)
  - opencv.csv   OpenCV 圆检测结果 (每检测一行)
  - SDKlog.csv   状态机事件日志 (沿用旧 LoggerManager 格式)
  - video        GStreamer NVENC H.264 硬件编码视频

目录结构:
  logs/2026-07-09_14-30-00/
  ├── meta.json
  ├── log.csv
  ├── infer.csv
  ├── opencv.csv
  ├── SDKlog.csv
  └── flight_record.mp4

用法:
  from logger import SessionRecorder

  rec = SessionRecorder()
  rec.start()                               # 创建目录, 打开文件, 启动视频
  rec.tick_telem(telem_dict)                # 写入 log.csv
  rec.tick_infer(frame_idx, detections)      # 写入 infer.csv
  rec.tick_opencv(frame_idx, results)        # 写入 opencv.csv
  rec.log_message("state_transition", ...)   # 写入 SDKlog.csv
  rec.write_video(frame)                     # 写入视频帧
  rec.close()                                # 关闭所有文件 + 写 meta.json
"""

import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict

import numpy as np

import config

# ---------------------------------------------------------------------------
# CSV 列定义
# ---------------------------------------------------------------------------

# log.csv — 飞行遥测 (参考 CUADC mini_log.py 17 列)
TELEM_COLUMNS = [
    "monotonic_ns",             # 系统单调时钟 (ns), 对齐桥梁
    "timestamp",                # ISO 8601 时间戳
    # 位置
    "lat_deg",                  # 纬度 (degree, WGS84)
    "lon_deg",                  # 经度 (degree, WGS84)
    "alt_rel_m",                # 相对起飞点高度 (m)
    # 姿态
    "roll_deg",                 # 滚转角 (degree)
    "pitch_deg",                # 俯仰角 (degree)
    "yaw_deg",                  # 偏航角 (degree)
    # 速度/航向
    "heading_deg",              # 航向角 (degree)
    "groundspeed_mps",          # 地速 (m/s)
    # GPS 精度
    "hdop",                     # 水平精度因子
    "vdop",                     # 垂直精度因子
    # 航点
    "wp_index",                 # 当前航点序号 (0-based, -1=无任务)
    "wp_command",               # MAV_CMD 命令编号
    "wp_params",                # 航点参数
    "wp_source",                # 数据来源
    # 状态
    "flight_mode",              # 飞行模式
    "armed",                    # 上锁状态
    "gps_fix",                  # GPS 定位类型 (0=无, 3=3D)
]

# infer.csv — YOLO 推理结果 (参考 CUADC 数据格式说明.md)
INFER_COLUMNS = [
    "monotonic_ns",             # 对齐桥梁
    "frame_idx",                # 视频帧序号 (0-based)
    "det_idx",                  # 帧内检测序号
    "cls",                      # 类别 ID (0=blue_bg, 1=bucket)
    "conf",                     # 置信度 (0~1)
    "x1", "y1", "x2", "y2",     # 边界框四角 (像素)
    "u_px", "v_px",             # 边界框中心 (像素)
    "w_px", "h_px",             # 边界框宽高 (像素)
]

# opencv.csv — OpenCV 圆检测结果
OPENCV_COLUMNS = [
    "monotonic_ns",             # 对齐桥梁
    "frame_idx",                # 视频帧序号 (0-based)
    "det_idx",                  # 对应 YOLO 检测序号
    "circle_cx_px",             # 圆心 x (全帧像素坐标)
    "circle_cy_px",             # 圆心 y (全帧像素坐标)
    "circle_radius_px",         # 像素半径
    "circle_diameter_px",       # 像素直径
    "circle_diameter_m",        # 估算真实直径 (m), -1=无法计算
    "edge_success",             # Canny+HoughCircles 是否成功
    "alt_rel_m",                # 检测时高度 (用于直径反算)
]

# SDKlog.csv — 沿用旧 LoggerManager 的四列格式
SDKLOG_COLUMNS = ["t", "type", "content", "result"]


# ---------------------------------------------------------------------------
# SessionRecorder
# ---------------------------------------------------------------------------


class SessionRecorder:
    """
    飞行会话录制器。

    管理一次飞行的所有日志文件和视频录制。
    所有 CSV 均使用 monotonic_ns 作为时间轴以实现帧间对齐。
    """

    def __init__(self, base_dir: Optional[str] = None,
                 enable_video: Optional[bool] = None):
        """
        Args:
            base_dir:     日志根目录, 默认取 config.LOG_DIR
            enable_video: 是否录制视频, 默认取 config.ENABLE_VIDEO_RECORDING
        """
        self.base_dir = Path(base_dir or config.LOG_DIR)
        self.enable_video = (
            enable_video if enable_video is not None
            else config.ENABLE_VIDEO_RECORDING
        )

        # 会话目录 — start() 时创建
        self._session_dir: Optional[Path] = None
        self._start_mono_ns: int = 0
        self._start_iso: str = ""

        # 四份 CSV
        self._telem_file = None
        self._telem_writer = None
        self._infer_file = None
        self._infer_writer = None
        self._opencv_file = None
        self._opencv_writer = None
        self._sdklog_file = None
        self._sdklog_writer = None

        # 视频
        self._video_writer = None

        # 统计
        self._frame_idx = 0
        self._telem_rows = 0
        self._infer_rows = 0
        self._opencv_rows = 0
        self._last_flush = 0.0

        # 遥测限频
        self._telem_tick = 0
        self._telem_interval = max(
            1, int(config.VIDEO_FPS / config.TELEM_LOG_RATE_HZ)
        ) if config.TELEM_LOG_RATE_HZ > 0 else 1

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def start(self) -> Path:
        """
        创建会话目录, 打开所有 CSV 文件, 启动视频录制。

        Returns:
            会话目录路径
        """
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self._session_dir = self.base_dir / ts
        self._session_dir.mkdir(parents=True, exist_ok=True)

        self._start_mono_ns = time.monotonic_ns()
        self._start_iso = datetime.now().isoformat()

        print(f"[录制] 会话目录: {self._session_dir}")

        # -- log.csv (遥测) --
        f = open(str(self._session_dir / "log.csv"), "w",
                 encoding="utf-8-sig", newline="")
        self._telem_file = f
        self._telem_writer = csv.DictWriter(
            f, fieldnames=TELEM_COLUMNS, extrasaction="ignore")
        self._telem_writer.writeheader()
        f.flush()

        # -- infer.csv (YOLO) --
        f = open(str(self._session_dir / "infer.csv"), "w",
                 encoding="utf-8-sig", newline="")
        self._infer_file = f
        self._infer_writer = csv.DictWriter(
            f, fieldnames=INFER_COLUMNS, extrasaction="ignore")
        self._infer_writer.writeheader()
        f.flush()

        # -- opencv.csv (圆检测) --
        f = open(str(self._session_dir / "opencv.csv"), "w",
                 encoding="utf-8-sig", newline="")
        self._opencv_file = f
        self._opencv_writer = csv.DictWriter(
            f, fieldnames=OPENCV_COLUMNS, extrasaction="ignore")
        self._opencv_writer.writeheader()
        f.flush()

        # -- SDKlog.csv (SDK 事件日志) --
        f = open(str(self._session_dir / "SDKlog.csv"), "w",
                 encoding="utf-8-sig", newline="")
        self._sdklog_file = f
        self._sdklog_writer = csv.writer(f)
        self._sdklog_writer.writerow(SDKLOG_COLUMNS)
        f.flush()

        # -- 视频 --
        if self.enable_video:
            from .video_writer import create_video_writer
            video_path = str(self._session_dir / "flight_record.mp4")
            self._video_writer = create_video_writer(
                video_path,
                fps=config.VIDEO_FPS,
                width=config.VIDEO_WIDTH,
                height=config.VIDEO_HEIGHT,
                bitrate=config.VIDEO_BITRATE,
            )
            if self._video_writer is None:
                print("[录制] ⚠ 视频录制不可用, 仅记录 CSV")

        self._last_flush = time.monotonic()
        print(f"[录制] 4 份 CSV 已就绪"
              f"{' + 视频' if self._video_writer else ''}")
        return self._session_dir

    def close(self):
        """关闭所有文件, 停止视频, 写入 meta.json。幂等 — 可安全重复调用。"""
        # 视频 (先停 — 刷新编码器缓冲)
        if self._video_writer:
            try:
                self._video_writer.close()
            except Exception as e:
                print(f"[录制] ⚠ 视频关闭异常: {e}")
            self._video_writer = None

        # CSV (逐文件关闭, 任一失败不影响其他)
        for attr in ["_telem_file", "_infer_file",
                     "_opencv_file", "_sdklog_file"]:
            f = getattr(self, attr, None)
            if f:
                try:
                    f.close()
                except Exception as e:
                    print(f"[录制] ⚠ {attr} 关闭异常: {e}")
                setattr(self, attr, None)

        # meta.json (仅当会话目录存在时写入)
        if self._session_dir is not None:
            try:
                self._write_meta()
            except Exception as e:
                print(f"[录制] ⚠ meta.json 写入失败: {e}")

            print(f"[录制] 会话已保存 → {self._session_dir}")
            print(f"       遥测 {self._telem_rows} 行, "
                  f"YOLO {self._infer_rows} 行, "
                  f"OpenCV {self._opencv_rows} 行")

    def _write_meta(self):
        """写入 meta.json (录制元数据)。"""
        meta = {
            "rec_start_monotonic_ns": self._start_mono_ns,
            "rec_start_iso": self._start_iso,
            "fps": config.VIDEO_FPS,
            "width": config.VIDEO_WIDTH,
            "height": config.VIDEO_HEIGHT,
            "bitrate": config.VIDEO_BITRATE,
            "total_frames": self._frame_idx,
            "telem_rows": self._telem_rows,
            "infer_rows": self._infer_rows,
            "opencv_rows": self._opencv_rows,
            "video_enabled": self.enable_video and self._video_writer is not None,
        }
        meta_path = self._session_dir / "meta.json"
        with open(str(meta_path), "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print(f"[录制] meta.json 已保存")

    # ------------------------------------------------------------------
    # 遥测 tick — 写入 log.csv
    # ------------------------------------------------------------------

    def tick_telem(self, telem: dict):
        """
        写入一行遥测数据 (受 TELEM_LOG_RATE_HZ 限频)。

        telem 字典应包含 TELEM_COLUMNS 中的字段, 缺字段填 0。
        建议从 PX4Interface 的最新遥测快照构建。
        """
        self._telem_tick += 1
        if self._telem_tick < self._telem_interval:
            return
        self._telem_tick = 0

        now_ns = time.monotonic_ns()
        row = {"monotonic_ns": now_ns, "timestamp": datetime.now().isoformat()}
        for col in TELEM_COLUMNS:
            if col in ("monotonic_ns", "timestamp"):
                continue
            row[col] = telem.get(col, 0)
        self._telem_writer.writerow(row)
        self._telem_rows += 1

    # ------------------------------------------------------------------
    # YOLO 推理 tick — 写入 infer.csv
    # ------------------------------------------------------------------

    def tick_infer(self, detections: List[dict]):
        """
        写入 YOLO 检测结果。一帧多目标 → 多行。

        detections 列表每项 dict:
            {cls, conf, x1, y1, x2, y2, u_px, v_px, w_px, h_px}
        """
        if not detections:
            return

        now_ns = time.monotonic_ns()
        for i, det in enumerate(detections):
            self._infer_writer.writerow({
                "monotonic_ns": now_ns,
                "frame_idx": self._frame_idx,
                "det_idx": i,
                "cls": det.get("cls", -1),
                "conf": round(det.get("conf", 0), 3),
                "x1": det.get("x1", 0), "y1": det.get("y1", 0),
                "x2": det.get("x2", 0), "y2": det.get("y2", 0),
                "u_px": det.get("u_px", 0), "v_px": det.get("v_px", 0),
                "w_px": det.get("w_px", 0), "h_px": det.get("h_px", 0),
            })
            self._infer_rows += 1

    # ------------------------------------------------------------------
    # OpenCV 处理 tick — 写入 opencv.csv
    # ------------------------------------------------------------------

    def tick_opencv(self, results: List[dict], alt_rel_m: float = 0.0):
        """
        写入 OpenCV 圆检测结果。

        results 列表每项 dict (来自 VisionPipeline.process_frame):
            {det, circle (CircleResult|None), diameter_m, edge_success}
        """
        if not results:
            return

        now_ns = time.monotonic_ns()
        for i, r in enumerate(results):
            det = r.get("det", {})
            circle_r = r.get("circle")
            self._opencv_writer.writerow({
                "monotonic_ns": now_ns,
                "frame_idx": self._frame_idx,
                "det_idx": i,
                "circle_cx_px": circle_r.cx_px if circle_r else -1,
                "circle_cy_px": circle_r.cy_px if circle_r else -1,
                "circle_radius_px": circle_r.radius_px if circle_r else -1,
                "circle_diameter_px": (
                    round(circle_r.diameter_px, 2) if circle_r else -1.0
                ),
                "circle_diameter_m": (
                    round(r.get("diameter_m", -1.0), 6)
                ),
                "edge_success": r.get("edge_success", False),
                "alt_rel_m": round(alt_rel_m, 6),
            })
            self._opencv_rows += 1

    # ------------------------------------------------------------------
    # SDK 事件日志 — 写入 SDKlog.csv
    # ------------------------------------------------------------------

    def log_message(self, msg_type: str, content: str, result: str = "ok"):
        """记录一条带类型的 SDK 消息。"""
        t = round((time.monotonic_ns() - self._start_mono_ns) / 1e9, 3)
        self._sdklog_writer.writerow([t, msg_type, content, result])

    def log_state_transition(self, from_state: str, to_state: str):
        self.log_message(
            "state_transition",
            json.dumps({"from": from_state, "to": to_state},
                       ensure_ascii=False),
        )

    def log_event(self, event: str, **kwargs):
        data = {"event": event}
        data.update(kwargs)
        self.log_message("event",
                         json.dumps(data, ensure_ascii=False))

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

    # ------------------------------------------------------------------
    # 视频帧写入
    # ------------------------------------------------------------------

    def write_video(self, frame: np.ndarray):
        """写入一帧到视频文件。"""
        if self._video_writer:
            self._video_writer.write(frame)

    # ------------------------------------------------------------------
    # 帧推进 + 自动刷写
    # ------------------------------------------------------------------

    def advance_frame(self):
        """推进帧计数器, 执行定时刷写。"""
        self._frame_idx += 1
        now = time.monotonic()
        if now - self._last_flush > config.FLUSH_INTERVAL_S:
            self.flush()
            self._last_flush = now

    def flush(self):
        """刷写所有 CSV 缓冲到磁盘。"""
        for f in [self._telem_file, self._infer_file,
                  self._opencv_file, self._sdklog_file]:
            if f:
                f.flush()

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------

    @property
    def session_dir(self) -> Optional[Path]:
        return self._session_dir

    @property
    def frame_idx(self) -> int:
        return self._frame_idx

    @property
    def start_mono_ns(self) -> int:
        return self._start_mono_ns
