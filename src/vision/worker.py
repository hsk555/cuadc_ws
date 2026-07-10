#!/usr/bin/env python3
"""
VisionWorker — 异步视觉推理 Worker
====================================
独立于状态机主循环运行的后台视觉服务。

架构:
  主循环 (同步节奏)              Worker (异步并发)
  ┌──────────────────┐          ┌─────────────────────────┐
  │ capture() → frame │          │                          │
  │ write_video()     │          │  queue.get() → YOLO     │
  │ feed(frame) ──────┼──queue──→│  (in thread pool)       │
  │   (非阻塞 put)    │          │  → CircleDetect (可选)  │
  │                   │          │  → latest = {dets, ...} │
  │ state.execute()   │          │  → rec.tick_infer()     │
  │ 读 latest_dets ←──┼─shared───│                          │
  └──────────────────┘          └─────────────────────────┘

模式:
  - "off":         不推理, queue 不入队
  - "yolo":        仅 YOLO 检测
  - "yolo+opencv": YOLO + CircleDetector (仅 class=1 bucket)

用法:
  worker = VisionWorker()
  worker.start()

  # 主循环每 tick:
  frame = await worker.capture()
  recorder.write_video(frame)
  recorder.advance_frame()
  worker.feed(frame)

  # 状态消费:
  latest = worker.latest   # → {"dets": [...], "circles": [...], "frame_idx": N}

  worker.stop()
"""

import asyncio
import time
import logging
from typing import Optional, Dict, List
from dataclasses import dataclass, field

import numpy as np

import config

logger = logging.getLogger("VISION_WORKER")


@dataclass
class VisionResult:
    """Worker 输出的最新推理结果快照。"""

    dets: List[dict] = field(default_factory=list)
    circles: List[dict] = field(default_factory=list)
    frame_idx: int = -1            # 结果对应的帧号
    mono_ns: int = 0               # 结果对应的时间戳

    # 丢帧统计 (本轮, 每次 mode 切换时重置)
    drops: int = 0
    feeds: int = 0


class VisionWorker:
    """
    后台视觉推理 Worker。

    相机捕获在主循环中以 FSM 频率 (20Hz) 执行,
    YOLO + OpenCV 推理在后台 asyncio Task 中并发执行。
    主循环通过 feed() 非阻塞推送帧, 通过 latest 属性读取最新结果。
    """

    def __init__(
        self,
        yolo_conf: float = None,
        imgsz: int = 800,
    ):
        self._yolo_conf = yolo_conf or config.YOLO_CONFIDENCE_THRESHOLD
        self._imgsz = imgsz

        # 相机
        self._camera = None

        # 模型 — 惰性初始化
        self._yolo = None
        self._circle = None

        # 推理队列 (maxsize=1 → 新帧覆盖)
        self._queue: asyncio.Queue = asyncio.Queue(
            maxsize=config.VISION_QUEUE_SIZE)

        # Worker 状态
        self._task: Optional[asyncio.Task] = None
        self._running = False
        self._executor = None

        # 当前模式 (运行时由状态通过 interface.shared 切换)
        self.mode: str = config.VISION_DEFAULT_MODE  # "off" | "yolo" | "yolo+opencv"
        self.source: str = ""       # 当前推理来源 (状态名)

        # 高度 (用于 OpenCV 直径计算, 由主循环每 tick 更新)
        self._altitude_m: float = 0.0

        # 最新结果 (原子赋值, 无锁读)
        self._latest = VisionResult()

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def start(self):
        """
        打开相机、加载模型、启动后台推理 Task。

        应在程序启动时调用一次 (run_mission.py main() 中)。
        """
        # 相机
        from .camera import open_camera
        self._camera = open_camera()

        # YOLO
        from .yolo_detector import YOLODetector
        self._yolo = YOLODetector(
            model_path=None,   # 默认路径
            conf=self._yolo_conf,
            imgsz=self._imgsz,
        )

        # 线程池 (相机读取 + YOLO 推理 + OpenCV 处理)
        import concurrent.futures
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="vision"
        )

        # 后台 Task
        self._running = True
        loop = asyncio.get_running_loop()
        self._task = loop.create_task(self._run())

        print(f"[VisionWorker] 已启动, mode={self.mode}, "
              f"queue_size={config.VISION_QUEUE_SIZE}")

    async def stop(self):
        """停止 Worker, 释放资源。"""
        self._running = False

        # 取消后台 task
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        # 释放相机
        if self._camera:
            from .camera import release_camera
            release_camera()
            self._camera = None

        # 关闭线程池
        if self._executor:
            self._executor.shutdown(wait=False)
            self._executor = None

        self._yolo = None
        self._circle = None
        print("[VisionWorker] 已停止")

    # ------------------------------------------------------------------
    # 主循环调用 (同步节奏, 每 tick)
    # ------------------------------------------------------------------

    async def capture(self) -> np.ndarray:
        """
        在线程池中捕获一帧 BGR 图像。

        Returns:
            BGR 帧 (H×W×3 ndarray)
        """
        if self._camera is None:
            raise RuntimeError("VisionWorker 未启动 (相机未打开)")

        loop = asyncio.get_running_loop()
        ret, frame = await loop.run_in_executor(
            self._executor, self._camera.read)
        if not ret:
            raise RuntimeError("相机帧捕获失败")
        return frame

    def feed(self, frame: np.ndarray, frame_idx: int = -1,
             mono_ns: int = 0):
        """
        非阻塞推送一帧到推理队列。

        queue maxsize=1: 若 Worker 上一帧尚未处理完,
        新帧覆盖旧帧 (旧帧被丢弃), 记录丢帧。

        Args:
            frame:     BGR 图像
            frame_idx: 当前帧号 (用于结果对齐)
            mono_ns:   当前 monotonic_ns
        """
        if self.mode == "off":
            return

        self._latest.feeds += 1

        try:
            # make a copy so the caller can reuse the original buffer
            self._queue.put_nowait((frame_idx, mono_ns, frame.copy()))
        except asyncio.QueueFull:
            self._latest.drops += 1

    def set_altitude(self, alt_m: float):
        """更新当前高度 (circle detector 用)。"""
        self._altitude_m = alt_m

    # ------------------------------------------------------------------
    # 状态消费
    # ------------------------------------------------------------------

    @property
    def latest(self) -> VisionResult:
        """最新推理结果 (无锁读)。"""
        return self._latest

    def reset_drops(self):
        """重置丢帧统计 (mode 切换时调用)。"""
        self._latest.drops = 0
        self._latest.feeds = 0

    # ------------------------------------------------------------------
    # 后台推理循环
    # ------------------------------------------------------------------

    async def _run(self):
        """
        后台 Task: 从队列取帧 → YOLO 推理 → (可选) CircleDetect。
        运行在 asyncio event loop 中, 阻塞操作 put 到线程池。
        """
        loop = asyncio.get_running_loop()

        while self._running:
            try:
                # 阻塞等待下一帧 (queue 为空时挂起, 不占 CPU)
                frame_idx, mono_ns, frame = await self._queue.get()
            except asyncio.CancelledError:
                break

            try:
                # ═══ 1. YOLO 推理 (在线程池 — TensorRT ~5ms) ═══
                dets = await loop.run_in_executor(
                    self._executor, self._yolo.detect, frame)

                # ═══ 2. OpenCV 圆检测 (yolo+opencv 模式) ═══
                circles = []
                if self.mode == "yolo+opencv" and dets:
                    circles = await self._process_circles(
                        loop, frame, dets)

                # ═══ 3. 发布结果 ═══
                self._latest = VisionResult(
                    dets=dets,
                    circles=circles,
                    frame_idx=frame_idx,
                    mono_ns=mono_ns,
                    drops=self._latest.drops,   # 保留
                    feeds=self._latest.feeds,
                )

                # ═══ 4. 写入 infer.csv + opencv.csv ═══
                # 传入 frame_idx/mono_ns 确保与捕获帧精确对齐 (Worker 异步)
                rec = getattr(self, "_recorder", None)
                if rec is not None and self.source:
                    if dets:
                        enriched = self._enrich_dets(dets)
                        rec.tick_infer(enriched, source=self.source,
                                       frame_idx=frame_idx, mono_ns=mono_ns)
                    if circles:
                        rec.tick_opencv(circles, source=self.source,
                                        alt_rel_m=self._altitude_m,
                                        frame_idx=frame_idx, mono_ns=mono_ns)
                elif self.source:
                    # recorder 未注入 — 数据丢失
                    if not hasattr(self, "_warned_no_rec"):
                        print("[VisionWorker] ⚠ recorder 未注入, "
                              "infer/opencv 不会写入!")
                        self._warned_no_rec = True

            except Exception as e:
                print(f"[VisionWorker] 推理异常: {e}", flush=True)

    async def _process_circles(self, loop, frame, dets) -> List[dict]:
        """对 class=1 (bucket) 检测框执行圆检测 (在线程池)。"""
        if self._circle is None:
            from .circle_detector import CircleDetector
            self._circle = CircleDetector()

        circles = []
        for det in dets:
            if det["cls"] != 1:
                continue
            bbox = (det["x1"], det["y1"], det["x2"], det["y2"])

            # CircleDetect 在线程池
            circle_result = await loop.run_in_executor(
                self._executor,
                lambda b=bbox, f=frame: self._circle.detect(f, b),
            )

            diameter_m = -1.0
            edge_success = False
            if circle_result is not None:
                diameter_m = self._circle.compute_diameter(
                    circle_result.radius_px, self._altitude_m)
                edge_success = True

            circles.append({
                "det": det,
                "circle": circle_result,
                "diameter_m": round(diameter_m, 6),
                "edge_success": edge_success,
            })
        return circles

    def _enrich_dets(self, dets: List[dict]) -> List[dict]:
        """为 YOLO 检测结果补充 u_px/v_px/w_px/h_px 字段。"""
        enriched = []
        for d in dets:
            x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
            enriched.append({
                "cls": d["cls"],
                "conf": d["conf"],
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "u_px": (x1 + x2) // 2,
                "v_px": (y1 + y2) // 2,
                "w_px": x2 - x1,
                "h_px": y2 - y1,
            })
        return enriched

    def set_recorder(self, rec):
        """注入 SessionRecorder (避免循环导入)。由 run_mission.py 调用。"""
        self._recorder = rec

    def write_drops(self, rec) -> int:
        """
        将本轮丢帧统计写入 drops.csv, 返回写入的丢帧数。

        应在 mode 切换时调用 (状态 exit 时),
        或由主循环在 mode="off" 时定期检查。
        """
        if self._latest.drops == 0:
            return 0

        if rec is not None and self.source:
            rec.log_drops(
                source=self.source,
                drops=self._latest.drops,
                feeds=self._latest.feeds,
            )

        dropped = self._latest.drops
        self.reset_drops()
        return dropped
