"""
共享相机模块 — V4L2 初始化 + 参数应用 + 线程池异步帧捕获
==========================================================
上电流程:
  1. open_camera() → 打开设备, 设置 MJPG + 分辨率 + 帧率
  2. 应用 V4L2 硬件参数 (曝光/白平衡/色温/伽马等, 从 camera_v4l2.json)
  3. capture_frame_async() → 在线程池中逐帧捕获 BGR

图像预处理 (可选):
  - 畸变校正: 棋盘格标定 → init_undistort_maps() → preprocess(frame)

用法:
    from vision.camera import open_camera, capture_frame_async, preprocess

    open_camera()                        # 程序启动时调用一次
    frame = await capture_frame_async()  # 每帧调用
    frame = preprocess(frame)            # 可选: 畸变校正

环境变量 (优先于 config.py):
    CAMERA_DEVICE    设备路径/索引 (默认 0)
    CAMERA_WIDTH     分辨率宽度 (默认 1280)
    CAMERA_HEIGHT    分辨率高度 (默认 720)

参考:
    CUADC/dataset_recorder/time_recorder.py           — MJPG 捕获模式
    CUADC/dataset_recorder/摄像头调参技术总结.md        — V4L2 参数体系
    CUADC/dataset_recorder/circle_detect_pipeline.py  — 畸变校正管线
"""

import asyncio
import concurrent.futures
import os
from typing import Optional, Tuple

import cv2
import numpy as np

import config

# ---------------------------------------------------------------------------
# 全局状态
# ---------------------------------------------------------------------------

_camera: Optional[cv2.VideoCapture] = None
_camera_params = None           # CameraParams 实例
_undistort_maps: Optional[Tuple[np.ndarray, np.ndarray]] = None
_capture_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None

# 当前分辨率 (open_camera 后确定)
_frame_width: int = 0
_frame_height: int = 0


# ---------------------------------------------------------------------------
# 相机初始化
# ---------------------------------------------------------------------------


def open_camera(device=None, width=None, height=None, fps=None) -> cv2.VideoCapture:
    """
    打开摄像头, 设置 MJPG 格式 + 分辨率 + 帧率, 应用 V4L2 参数。

    应在程序启动时调用一次。后续用 capture_frame_async() 逐帧获取。

    Args:
        device: 设备路径/索引, 默认 config.CAMERA_DEVICE
        width:  分辨率宽度, 默认 config.VIDEO_WIDTH
        height: 分辨率高度, 默认 config.VIDEO_HEIGHT
        fps:    帧率, 默认 config.VIDEO_FPS

    Returns:
        cv2.VideoCapture 实例
    """
    global _camera, _camera_params, _frame_width, _frame_height

    device = device if device is not None else int(
        os.environ.get("CAMERA_DEVICE", str(config.CAMERA_DEVICE))
    )
    width = width or int(os.environ.get("CAMERA_WIDTH", str(config.VIDEO_WIDTH)))
    height = height or int(os.environ.get("CAMERA_HEIGHT", str(config.VIDEO_HEIGHT)))
    fps_val = fps or config.VIDEO_FPS

    # 1. 打开设备
    try:
        device_id = int(device)
        _camera = cv2.VideoCapture(device_id, cv2.CAP_V4L2)
    except (ValueError, TypeError):
        _camera = cv2.VideoCapture(str(device), cv2.CAP_V4L2)

    if not _camera.isOpened():
        raise RuntimeError(f"无法打开摄像头: {device}")

    # 2. MJPG 格式 (必须 — YUYV 1080p 只有 5fps)
    _camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    # 3. 分辨率
    _camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    _camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # 4. 帧率
    _camera.set(cv2.CAP_PROP_FPS, fps_val)

    # 读取实际分辨率
    _frame_width = int(_camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    _frame_height = int(_camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = _camera.get(cv2.CAP_PROP_FPS)

    print(f"[CAM] 已打开: {device} → {_frame_width}×{_frame_height} MJPG "
          f"@ {actual_fps:.0f}fps")

    # 5. 应用 V4L2 硬件参数 (曝光/白平衡/色温/伽马等)
    if config.CAMERA_APPLY_V4L2_PARAMS:
        _apply_camera_params(str(device) if isinstance(device, str)
                             else f"/dev/video{device_id}")

    return _camera


def _apply_camera_params(device_path: str):
    """应用 V4L2 摄像头参数 (从 camera_v4l2.json 或默认)。"""
    global _camera_params

    from .camera_params import load_and_apply
    _camera_params = load_and_apply(config.CAMERA_CONFIG_PATH, device_path)

    # 如果 v4l2-ctl 不可用, 回退到 OpenCV cap.set()
    if _camera is not None and _camera_params is not None:
        # 检查是否有参数未能通过 v4l2-ctl 设置
        # (load_and_apply 内部已处理, 这里做 OpenCV 补充)
        pass


# ---------------------------------------------------------------------------
# 畸变校正
# ---------------------------------------------------------------------------


def init_undistort_maps(camera_matrix: np.ndarray = None,
                        dist_coeffs: np.ndarray = None):
    """
    预计算畸变校正的 remap 映射表 (只需调用一次)。

    使用 src/vision/circle_detector.py 中的 DEFAULT_CAMERA_MATRIX / DIST_COEFFS，
    或传入自定义标定结果。

    Args:
        camera_matrix: 3×3 内参矩阵
        dist_coeffs:   畸变系数 (k1,k2,p1,p2,k3)
    """
    global _undistort_maps

    if camera_matrix is None:
        from .circle_detector import DEFAULT_CAMERA_MATRIX
        camera_matrix = DEFAULT_CAMERA_MATRIX
    if dist_coeffs is None:
        from .circle_detector import DEFAULT_DIST_COEFFS
        dist_coeffs = DEFAULT_DIST_COEFFS

    _undistort_maps = cv2.initUndistortRectifyMap(
        camera_matrix, dist_coeffs, None,
        camera_matrix,
        (_frame_width, _frame_height),
        cv2.CV_16SC2,
    )
    print(f"[CAM] 畸变校正映射表已就绪: {_frame_width}×{_frame_height}")


def preprocess(frame: np.ndarray) -> np.ndarray:
    """
    图像预处理管线 — 在所有视觉算法前调用。

    当前管线:
      1. 畸变校正 (如已初始化 undistort maps)

    后续可扩展: 直方图均衡化、降噪等。

    Args:
        frame: BGR 原始帧

    Returns:
        处理后的 BGR 帧
    """
    if _undistort_maps is not None:
        frame = cv2.remap(
            frame, _undistort_maps[0], _undistort_maps[1],
            cv2.INTER_LINEAR,
        )
    return frame


# ---------------------------------------------------------------------------
# 异步帧捕获
# ---------------------------------------------------------------------------


def _get_capture_executor() -> concurrent.futures.ThreadPoolExecutor:
    """获取持久化的相机捕获线程池 (懒初始化)。"""
    global _capture_executor
    if _capture_executor is None:
        _capture_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="cam_capture"
        )
    return _capture_executor


async def capture_frame_async() -> np.ndarray:
    """在线程池中异步捕获一帧 BGR 图像 (复用持久线程池)。"""
    global _camera

    if _camera is None or not _camera.isOpened():
        open_camera()

    loop = asyncio.get_running_loop()
    ret, frame = await loop.run_in_executor(
        _get_capture_executor(), _camera.read)
    if not ret:
        raise RuntimeError("相机帧捕获失败")
    return frame


# ---------------------------------------------------------------------------
# 资源释放
# ---------------------------------------------------------------------------


def release_camera():
    """释放相机资源和捕获线程池。"""
    global _camera, _capture_executor
    if _camera is not None:
        _camera.release()
        _camera = None
    if _capture_executor is not None:
        _capture_executor.shutdown(wait=False)
        _capture_executor = None
    print("[CAM] 已释放")


# ---------------------------------------------------------------------------
# 属性
# ---------------------------------------------------------------------------


def get_frame_size() -> Tuple[int, int]:
    """获取当前帧分辨率 (width, height)。"""
    return _frame_width, _frame_height


def get_camera() -> Optional[cv2.VideoCapture]:
    """获取全局相机实例 (可能为 None, 需先调用 open_camera)。"""
    return _camera
