#!/usr/bin/env python3
"""
SessionRecorder — 飞行会话录制器
==================================
一次飞行对应一个 SessionRecorder 实例。
管理多份 CSV 日志 + 飞行视频 + meta.json。

每帧调用 tick() 写入:
  - log.csv          飞行遥测 (monotonic_ns 对齐, 全周期)
  - infer_{source}.csv    YOLO 推理结果 (按状态名分文件)
  - opencv_{source}.csv   OpenCV 圆检测结果 (按状态名分文件)
  - drops.csv            丢帧记录
  - SDKlog.csv           状态机事件日志
  - video            GStreamer NVENC H.264 硬件编码视频

目录结构:
  logs/2026-07-09_14-30-00/
  ├── meta.json
  ├── log.csv
  ├── infer_SearchVideoCap.csv
  ├── infer_Search.csv
  ├── opencv_Search.csv
  ├── drops.csv
  ├── SDKlog.csv
  └── flight_record.mp4

用法:
  rec = SessionRecorder()
  rec.start()

  # 遥测 (全周期)
  rec.tick_telem({...})

  # YOLO 推理 (按 source 分文件, 惰性创建)
  rec.tick_infer(dets, source="Search")

  # OpenCV 圆检测 (按 source 分文件, 惰性创建)
  rec.tick_opencv(results, source="Search", alt_rel_m=5.0)

  # 丢帧记录
  rec.log_drops(source="Search", drops=3, feeds=100)

  # 视频
  rec.write_video(frame)
  rec.advance_frame()

  rec.close()
"""

import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Tuple

import numpy as np

import config

# ---------------------------------------------------------------------------
# CSV 列定义
# ---------------------------------------------------------------------------

TELEM_COLUMNS = [
    "monotonic_ns", "timestamp",
    "lat_deg", "lon_deg", "alt_rel_m",
    "roll_deg", "pitch_deg", "yaw_deg",
    "heading_deg", "groundspeed_mps",
    "hdop", "vdop",
    "wp_index", "wp_command", "wp_params", "wp_source",
    "flight_mode", "armed", "gps_fix",
]

INFER_COLUMNS = [
    "monotonic_ns", "timestamp", "frame_idx", "det_idx",
    "cls", "conf",
    "x1", "y1", "x2", "y2",
    "u_px", "v_px", "w_px", "h_px",
]

OPENCV_COLUMNS = [
    "monotonic_ns", "timestamp", "frame_idx", "det_idx",
    "circle_cx_px", "circle_cy_px",
    "circle_radius_px", "circle_diameter_px",
    "circle_diameter_m", "edge_success", "alt_rel_m",
]

DROPS_COLUMNS = [
    "monotonic_ns", "source", "drops", "feeds", "ratio",
]

SDKLOG_COLUMNS = ["monotonic_ns", "timestamp", "type", "content", "result"]


# ---------------------------------------------------------------------------
# SessionRecorder
# ---------------------------------------------------------------------------


class SessionRecorder:
    """飞行会话录制器。所有 CSV 以 monotonic_ns 对齐。"""

    def __init__(self, base_dir: Optional[str] = None,
                 enable_video: Optional[bool] = None):
        self.base_dir = Path(base_dir or config.LOG_DIR)
        self.enable_video = (
            enable_video if enable_video is not None
            else config.ENABLE_VIDEO_RECORDING
        )

        self._session_dir: Optional[Path] = None
        self._start_mono_ns: int = 0
        self._start_iso: str = ""

        # log.csv — 单文件 (全周期)
        self._telem_file = None
        self._telem_writer = None

        # SDKlog.csv — 单文件
        self._sdklog_file = None
        self._sdklog_writer = None

        # drops.csv — 单文件 (惰性创建)
        self._drops_file = None
        self._drops_writer = None

        # infer_{source}.csv — 按 source 分文件 (惰性创建)
        # {source: (file, DictWriter)}
        self._infer_writers: Dict[str, Tuple] = {}

        # opencv_{source}.csv — 按 source 分文件 (惰性创建)
        # {source: (file, DictWriter)}
        self._opencv_writers: Dict[str, Tuple] = {}

        # 视频
        self._video_writer = None

        # 统计
        self._frame_idx = 0
        self._telem_rows = 0
        self._infer_rows: Dict[str, int] = {}
        self._opencv_rows: Dict[str, int] = {}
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
        """创建会话目录, 打开常驻 CSV, 启动视频。"""
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self._session_dir = self.base_dir / ts
        self._session_dir.mkdir(parents=True, exist_ok=True)

        self._start_mono_ns = time.monotonic_ns()
        self._start_iso = datetime.now().isoformat()
        print(f"[录制] 会话目录: {self._session_dir}")

        # log.csv
        f = open(str(self._session_dir / "log.csv"), "w",
                 encoding="utf-8-sig", newline="")
        self._telem_file = f
        self._telem_writer = csv.DictWriter(
            f, fieldnames=TELEM_COLUMNS, extrasaction="ignore")
        self._telem_writer.writeheader()
        f.flush()

        # SDKlog.csv
        f = open(str(self._session_dir / "SDKlog.csv"), "w",
                 encoding="utf-8-sig", newline="")
        self._sdklog_file = f
        self._sdklog_writer = csv.writer(f)
        self._sdklog_writer.writerow(SDKLOG_COLUMNS)
        f.flush()

        # 视频 — 延迟到 arm 后创建 (避免录制地面等待画面)
        self._video_started = False

        self._last_flush = time.monotonic()
        print(f"[录制] 就绪 (视频将在 ARM 后开始)")
        return self._session_dir

    def close(self):
        """关闭所有文件 + 视频 + meta.json。幂等。"""
        # 视频
        if self._video_writer:
            try:
                self._video_writer.close()
            except Exception as e:
                print(f"[录制] ⚠ 视频关闭异常: {e}")
            self._video_writer = None

        # 关闭所有 CSV (单文件 + 多文件)
        self._close_single("_telem_file", "_telem_writer")
        self._close_single("_sdklog_file", "_sdklog_writer")
        self._close_single("_drops_file", "_drops_writer")
        self._close_dict_writers("_infer_writers")
        self._close_dict_writers("_opencv_writers")

        # meta.json
        if self._session_dir is not None:
            try:
                self._write_meta()
            except Exception as e:
                print(f"[录制] ⚠ meta.json 写入失败: {e}")

            total_infer = sum(self._infer_rows.values())
            total_opencv = sum(self._opencv_rows.values())
            print(f"[录制] 会话已保存 → {self._session_dir}")
            print(f"       遥测 {self._telem_rows} 行, "
                  f"YOLO {total_infer} 行 ({len(self._infer_rows)} 源), "
                  f"OpenCV {total_opencv} 行 ({len(self._opencv_rows)} 源)")

    def _close_single(self, file_attr: str, writer_attr: str):
        f = getattr(self, file_attr, None)
        if f:
            try:
                f.close()
            except Exception:
                pass
            setattr(self, file_attr, None)
        setattr(self, writer_attr, None)

    def _close_dict_writers(self, attr: str):
        d = getattr(self, attr, {})
        for key, (f, _w) in list(d.items()):
            try:
                f.close()
            except Exception:
                pass
        d.clear()

    def _write_meta(self):
        meta = {
            "rec_start_monotonic_ns": self._start_mono_ns,
            "rec_start_iso": self._start_iso,
            "fps": config.VIDEO_FPS,
            "width": config.VIDEO_WIDTH,
            "height": config.VIDEO_HEIGHT,
            "bitrate": config.VIDEO_BITRATE,
            "total_frames": self._frame_idx,
            "telem_rows": self._telem_rows,
            "infer_sources": dict(self._infer_rows),
            "opencv_sources": dict(self._opencv_rows),
            "video_enabled": (
                self.enable_video and self._video_writer is not None),
        }
        meta_path = self._session_dir / "meta.json"
        with open(str(meta_path), "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # 遥测 — log.csv
    # ------------------------------------------------------------------

    def tick_telem(self, telem: dict):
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
    # YOLO 推理 — infer_{source}.csv (惰性创建)
    # ------------------------------------------------------------------

    def tick_infer(self, detections: List[dict], source: str = "",
                   frame_idx: int = None, mono_ns: int = None):
        if not detections or not source:
            return

        writer = self._get_or_create_infer_writer(source)
        _ns = mono_ns if mono_ns is not None else time.monotonic_ns()
        _fi = frame_idx if frame_idx is not None else self._frame_idx
        _ts = datetime.now().isoformat()

        for i, det in enumerate(detections):
            writer.writerow({
                "monotonic_ns": _ns,
                "timestamp": _ts,
                "frame_idx": _fi,
                "det_idx": i,
                "cls": det.get("cls", -1),
                "conf": round(det.get("conf", 0), 3),
                "x1": det.get("x1", 0), "y1": det.get("y1", 0),
                "x2": det.get("x2", 0), "y2": det.get("y2", 0),
                "u_px": det.get("u_px", 0), "v_px": det.get("v_px", 0),
                "w_px": det.get("w_px", 0), "h_px": det.get("h_px", 0),
            })
            self._infer_rows[source] = self._infer_rows.get(source, 0) + 1

    def _get_or_create_infer_writer(self, source: str):
        if source not in self._infer_writers:
            path = str(self._session_dir / f"infer_{source}.csv")
            f = open(path, "w", encoding="utf-8-sig", newline="")
            w = csv.DictWriter(f, fieldnames=INFER_COLUMNS, extrasaction="ignore")
            w.writeheader()
            f.flush()
            self._infer_writers[source] = (f, w)
        return self._infer_writers[source][1]

    # ------------------------------------------------------------------
    # OpenCV 圆检测 — opencv_{source}.csv (惰性创建)
    # ------------------------------------------------------------------

    def tick_opencv(self, results: List[dict], source: str = "",
                    alt_rel_m: float = 0.0,
                    frame_idx: int = None, mono_ns: int = None):
        if not results or not source:
            return

        writer = self._get_or_create_opencv_writer(source)
        _ns = mono_ns if mono_ns is not None else time.monotonic_ns()
        _fi = frame_idx if frame_idx is not None else self._frame_idx
        _ts = datetime.now().isoformat()

        for i, r in enumerate(results):
            circle_r = r.get("circle")
            writer.writerow({
                "monotonic_ns": _ns,
                "timestamp": _ts,
                "frame_idx": _fi,
                "det_idx": i,
                "circle_cx_px": circle_r.cx_px if circle_r else -1,
                "circle_cy_px": circle_r.cy_px if circle_r else -1,
                "circle_radius_px": circle_r.radius_px if circle_r else -1,
                "circle_diameter_px": (
                    round(circle_r.diameter_px, 2) if circle_r else -1.0),
                "circle_diameter_m": round(r.get("diameter_m", -1.0), 6),
                "edge_success": r.get("edge_success", False),
                "alt_rel_m": round(alt_rel_m, 6),
            })
            self._opencv_rows[source] = self._opencv_rows.get(source, 0) + 1

    def _get_or_create_opencv_writer(self, source: str):
        if source not in self._opencv_writers:
            path = str(self._session_dir / f"opencv_{source}.csv")
            f = open(path, "w", encoding="utf-8-sig", newline="")
            w = csv.DictWriter(f, fieldnames=OPENCV_COLUMNS, extrasaction="ignore")
            w.writeheader()
            f.flush()
            self._opencv_writers[source] = (f, w)
        return self._opencv_writers[source][1]

    # ------------------------------------------------------------------
    # 丢帧记录 — drops.csv
    # ------------------------------------------------------------------

    def log_drops(self, source: str, drops: int, feeds: int):
        if drops == 0 or not source:
            return

        writer = self._get_or_create_drops_writer()
        ratio = drops / feeds if feeds > 0 else 0.0
        writer.writerow({
            "monotonic_ns": time.monotonic_ns(),
            "source": source,
            "drops": drops,
            "feeds": feeds,
            "ratio": round(ratio, 4),
        })

    def _get_or_create_drops_writer(self):
        if self._drops_writer is None:
            path = str(self._session_dir / "drops.csv")
            f = open(path, "w", encoding="utf-8-sig", newline="")
            w = csv.DictWriter(f, fieldnames=DROPS_COLUMNS, extrasaction="ignore")
            w.writeheader()
            f.flush()
            self._drops_file = f
            self._drops_writer = w
        return self._drops_writer

    # ------------------------------------------------------------------
    # SDK 事件日志 — SDKlog.csv
    # ------------------------------------------------------------------

    def log_message(self, msg_type: str, content: str, result: str = "ok"):
        self._sdklog_writer.writerow([
            time.monotonic_ns(),
            datetime.now().isoformat(),
            msg_type, content, result,
        ])

    def log_state_transition(self, from_state: str, to_state: str):
        self.log_message(
            "state_transition",
            json.dumps({"from": from_state, "to": to_state}, ensure_ascii=False),
        )

    def log_event(self, event: str, **kwargs):
        data = {"event": event}
        data.update(kwargs)
        self.log_message("event", json.dumps(data, ensure_ascii=False))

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

    # ------------------------------------------------------------------
    # 视频
    # ------------------------------------------------------------------

    def write_video(self, frame: np.ndarray):
        if not self.enable_video:
            return
        if self._video_writer is None and self._session_dir is not None:
            self._start_video_writer()
        if self._video_writer:
            self._video_writer.write(frame)

    def _start_video_writer(self):
        """延迟创建视频写入器 (arm 后首次调用)。"""
        from .video_writer import create_video_writer
        video_path = str(self._session_dir / "flight_record.mp4")
        self._video_writer = create_video_writer(
            video_path, fps=config.VIDEO_FPS,
            width=config.VIDEO_WIDTH, height=config.VIDEO_HEIGHT,
            bitrate=config.VIDEO_BITRATE,
        )
        if self._video_writer:
            self._video_started = True
            print(f"[录制] 视频录制已开始 (ARM) → {video_path}")
        else:
            print("[录制] ⚠ 视频写入器创建失败")

    def advance_frame(self):
        self._frame_idx += 1
        now = time.monotonic()
        if now - self._last_flush > config.FLUSH_INTERVAL_S:
            self.flush()
            self._last_flush = now

    def flush(self):
        """刷写所有 CSV 缓冲。"""
        for f, _w in [("_telem_file", None), ("_sdklog_file", None),
                       ("_drops_file", None)]:
            if getattr(self, f, None):
                getattr(self, f).flush()
        for _source, (f, _w) in self._infer_writers.items():
            f.flush()
        for _source, (f, _w) in self._opencv_writers.items():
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
