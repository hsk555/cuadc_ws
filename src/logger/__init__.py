"""
日志包 —— 飞行会话录制系统。

提供:
  - SessionRecorder:  管理 4 份 CSV + 视频 + meta.json
  - GstH264Writer:    GStreamer NVENC 硬件视频编码器
  - CvVideoWriter:    OpenCV 软件视频编码器 (回退)
"""

from .session_recorder import SessionRecorder
from .video_writer import (
    GstH264Writer,
    CvVideoWriter,
    create_video_writer,
)

__all__ = [
    "SessionRecorder",
    "GstH264Writer",
    "CvVideoWriter",
    "create_video_writer",
]
