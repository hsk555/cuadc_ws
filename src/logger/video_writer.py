#!/usr/bin/env python3
"""
GStreamer NVENC 硬件 H.264 视频写入器 (Jetson Orin NX)
========================================================
为 SessionRecorder 提供视频录制能力。

管线:
  appsrc(RGBA) → nvvidconv(NV12) → nvv4l2h264enc → h264parse
  → mp4mux(fragment-duration=1000) → filesink → video.mp4

若 GStreamer 不可用 (非 Jetson 平台), 回退到 OpenCV VideoWriter (mp4v)。
可通过 config.ENABLE_VIDEO_RECORDING 全局开关录制。

参考:
  CUADC/dataset_recorder/time_recorder.py — GstH264Writer (已验证管线)
"""

import os
import sys
import time
import logging
from typing import Optional
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger("VIDEO_WRITER")

# ---------------------------------------------------------------------------
# OpenCV 回退编码器 (非 Jetson 平台)
# ---------------------------------------------------------------------------


class CvVideoWriter:
    """基于 OpenCV VideoWriter 的软件编码器 (回退方案)。"""

    def __init__(self, output_path: str, fps: float = 30.0,
                 width: int = 1280, height: int = 720):
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(
            output_path, fourcc, fps, (width, height)
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"OpenCV VideoWriter 创建失败: {output_path}")
        print(f"[视频] OpenCV mp4v 编码器已就绪: {width}×{height} @ {fps}fps")

    def write(self, frame: np.ndarray):
        """写入一帧 (BGR)。"""
        self._writer.write(frame)

    def close(self):
        """关闭写入器。"""
        if self._writer:
            self._writer.release()
            self._writer = None


# ---------------------------------------------------------------------------
# GStreamer NVENC 硬件编码器 (Jetson)
# ---------------------------------------------------------------------------

# GStreamer 管道模板 — CUADC time_recorder.py 验证管线。
# appsrc 输入 RGBA → nvvidconv 硬件转 NV12(NVMM) → nvv4l2h264enc 硬件编码。
# 关键: nvv4l2h264enc 需要 NVMM (硬件内存), 不能用 videoconvert (系统内存 NV12)。
GST_PIPELINE = (
    "appsrc name=src is-live=true block=true max-buffers=2 "
    "caps=video/x-raw,format=RGBA,width={width},height={height},framerate={fps}/1 ! "
    "nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! "
    "nvv4l2h264enc name=enc bitrate={bitrate} "
    "maxperf-enable=true ! "
    "video/x-h264,stream-format=avc,alignment=au ! "
    "h264parse ! "
    "mp4mux fragment-duration=1000 faststart=yes ! "
    "filesink name=sink location={output_path} sync=false"
)


class GstH264Writer:
    """GStreamer NVENC 硬件 H.264 视频写入器 (Jetson 平台)。"""

    def __init__(self, output_path: str, fps: float = 30.0,
                 width: int = 1280, height: int = 720,
                 bitrate: int = 8_000_000):
        """
        Args:
            output_path: 输出 .mp4 文件路径
            fps:         目标帧率
            width:       视频宽度
            height:      视频高度
            bitrate:     编码码率 (bps)
        """
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        self.bitrate = bitrate
        self._pipeline = None
        self._appsrc = None

        self._build_pipeline()
        print(f"[视频] GStreamer NVENC 已就绪: "
              f"{width}×{height} @ {fps}fps, {bitrate/1e6:.0f} Mbps")

    def _build_pipeline(self):
        """构建并启动 GStreamer 管道。"""
        try:
            import gi
            gi.require_version("Gst", "1.0")
            from gi.repository import Gst
        except (ImportError, ValueError) as e:
            raise RuntimeError(
                "GStreamer Python 绑定不可用。"
                "请安装: sudo apt install python3-gi gir1.2-gst-1.0"
            ) from e

        Gst.init(None)

        pipeline_str = GST_PIPELINE.format(
            width=self.width,
            height=self.height,
            fps=int(self.fps),
            bitrate=int(self.bitrate),
            output_path=self.output_path,
        )

        self._pipeline = Gst.parse_launch(pipeline_str)
        self._appsrc = self._pipeline.get_by_name("src")

        # 启动管道
        ret = self._pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("GStreamer 管道启动失败")

        print(f"[视频] GStreamer 管道已启动 → {self.output_path}")

    def write(self, frame_bgr: np.ndarray):
        """
        写入一帧 (BGR ndarray)。

        管线需要 RGBA 输入 (nvvidconv 要求)。BGR→RGBA 转换后推送。
        """
        if self._appsrc is None:
            return

        h, w = frame_bgr.shape[:2]
        if (w, h) != (self.width, self.height):
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))

        # VIC 硬件需要 RGBA (已验证: BGR→nvvidconv 会失败)
        rgba = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGBA)
        data = rgba.tobytes()
        buf = self._make_buffer(data)
        self._appsrc.emit("push-buffer", buf)

    def _make_buffer(self, data: bytes):
        """从字节数据创建 Gst.Buffer。"""
        from gi.repository import Gst
        buf = Gst.Buffer.new_allocate(None, len(data), None)
        buf.fill(0, data)
        return buf

    def close(self):
        """发送 EOS，等待管道完成，释放资源。"""
        if self._pipeline is None:
            return

        from gi.repository import Gst

        print("[视频] 正在停止 GStreamer 管道...")
        # 发送 EOS
        if self._appsrc:
            self._appsrc.emit("end-of-stream")

        # 等待 EOS 完成 (最多 5 秒)
        bus = self._pipeline.get_bus()
        msg = bus.timed_pop_filtered(
            5 * Gst.SECOND,
            Gst.MessageType.EOS | Gst.MessageType.ERROR,
        )
        if msg and msg.type == Gst.MessageType.ERROR:
            err, debug = msg.parse_error()
            print(f"[视频] GStreamer 错误: {err} — {debug}")

        # 停止管道
        self._pipeline.set_state(Gst.State.NULL)
        self._pipeline = None
        self._appsrc = None
        print(f"[视频] 已保存 → {self.output_path}")


# ---------------------------------------------------------------------------
# 工厂函数 — 自动选择可用编码器
# ---------------------------------------------------------------------------


def _gstreamer_available() -> bool:
    """检测 GStreamer + NVENC 是否可用 (Jetson 平台)。"""
    try:
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        # 确认 nvv4l2h264enc 元素可用
        factory = Gst.ElementFactory.find("nvv4l2h264enc")
        return factory is not None
    except Exception:
        return False


def create_video_writer(output_path: str, fps: float = 30.0,
                        width: int = 1280, height: int = 720,
                        bitrate: int = 8_000_000):
    """
    工厂函数: 自动选择可用的视频编码器。

    优先级:
      1. GStreamer NVENC (Jetson 硬件编码)
      2. OpenCV VideoWriter (软件编码回退)

    Args:
        output_path: 输出 .mp4 文件路径
        fps:         目标帧率
        width:       视频宽度
        height:      视频高度
        bitrate:     编码码率 (bps, 仅 NVENC 使用)

    Returns:
        GstH264Writer 或 CvVideoWriter 实例, 或 None
    """
    if _gstreamer_available():
        try:
            return GstH264Writer(output_path, fps, width, height, bitrate)
        except Exception as e:
            print(f"[视频] GStreamer 初始化失败: {e}, 回退到 OpenCV")
    try:
        return CvVideoWriter(output_path, fps, width, height)
    except Exception as e:
        print(f"[视频] 视频写入器创建失败: {e}")
        return None
