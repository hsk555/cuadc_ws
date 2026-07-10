"""
投放状态 —— 视觉定点验证 + 舵机释放 + 去向判定。

对准已在 AlignPreciseState 中完成。
投放前运行 VisionPipeline 检测，验证桶口是否进入预设投放圆范围。
投放后根据 bottle_index 判定去向：
  - bottle_index==1 → PostDropNavState("return") → 回中断点 → SearchState 继续巡逻
  - bottle_index==2 → PostDropNavState("recon") → 飞到侦察区 → ReconState
"""

import asyncio
import math

from .base_state import BaseState, ExecutionResult
from .post_drop_nav import PostDropNavState
from .recon import ReconState
from .align_precise import _compute_preset_points
from config import YOLO_CONFIDENCE_THRESHOLD, CIRCLE_CONF_THRESHOLD
from vision.camera import capture_frame_async
from vision.pipeline import VisionPipeline


class DropState(BaseState):
    """视觉验证 + 舵机释放 → 去向判定。"""

    def __init__(self, bottle_index: int, timeout_s: float = 30):
        super().__init__("Drop", timeout_s)
        self.bottle_index = bottle_index
        self._nav_done = False       # PostDropNav 是否已完成
        self._dropped = False        # 是否已释放舵机
        self._drop_attempts = 0      # 投放尝试次数

        # 视觉流水线
        self._pipeline = None
        try:
            self._pipeline = VisionPipeline(
                model_path=None,
                yolo_conf=YOLO_CONFIDENCE_THRESHOLD,
                circle_conf_threshold=CIRCLE_CONF_THRESHOLD,
            )
        except Exception as e:
            print(f"[投放] VisionPipeline 初始化失败: {e}", flush=True)

    async def execute(self, interface):
        # ═══ 阶段1: 视觉验证 + 舵机释放 ═══
        if not self._dropped:
            # 每周期视觉检测
            ok = await self._check_drop_zone(interface)
            if ok:
                await interface.set_actuator(self.bottle_index, 1.0)
                await asyncio.sleep(0.5)
                await interface.set_actuator(self.bottle_index, -1.0)
                print(f"[投放] 瓶子 {self.bottle_index}: 已释放")
                if self.bottle_index == 1:
                    interface.shared["bottle_1_deployed"] = True
                self._dropped = True

                # 投放完成 → 推 PostDropNav
                self._nav_done = True
                if self.bottle_index == 2:
                    print("[投放] 两轮投放均完成 → 前往侦察区")
                    return ExecutionResult(interrupt=PostDropNavState(
                        destination="recon"))
                else:
                    print(f"[投放] 瓶子 {self.bottle_index} → 返回中断点继续搜索")
                    return ExecutionResult(interrupt=PostDropNavState(
                        destination="return"))
            else:
                self._drop_attempts += 1
                if self._drop_attempts % 10 == 0:
                    print(f"[投放] 等待桶口进入投放范围... "
                          f"(第{self._drop_attempts}次)", flush=True)
                return ExecutionResult()

        # ═══ 阶段2: 导航完成 — bottle2 → ReconState ═══
        if self.bottle_index == 2 and not self.is_completed:
            self.is_completed = True
            print("[投放] 到达侦察区 → 切入侦察状态")
            return ExecutionResult(interrupt=ReconState())

        # ═══ ReconState 完成或 bottle1 → 退出 ═══
        self.is_completed = True
        return ExecutionResult(done=True)

    # ------------------------------------------------------------------
    async def _check_drop_zone(self, interface) -> bool:
        """视觉验证桶口是否进入预设投放圆。返回 True 表示可投放。"""
        if self._pipeline is None:
            # 无视觉时直接放行 (SITL 模式)
            print("[投放] 无视觉管道, 直接投放", flush=True)
            return True

        try:
            alt = await interface.get_altitude()
            frame = await capture_frame_async()
            results = self._pipeline.process_frame(frame, alt_rel_m=alt)
        except Exception as e:
            print(f"[投放] 视觉检测异常: {e}", flush=True)
            return False

        # 计算当前高度预设投放点 + 范围圆半径
        b1, b2, zone_radius_px = _compute_preset_points(alt)
        # bottle1→B1, bottle2→B2
        use_b1 = (self.bottle_index == 1)
        preset_px, preset_py = b1 if use_b1 else b2

        best_dist = float('inf')
        for r in results:
            if not r["edge_success"]:
                continue
            circle = r["circle"]
            dp_x = circle.cx_px - preset_px
            dp_y = circle.cy_px - preset_py
            dist_px = math.hypot(dp_x, dp_y)
            if dist_px < best_dist:
                best_dist = dist_px

        if best_dist < zone_radius_px:
            preset_name = "B1" if use_b1 else "B2"
            print(f"[投放] 桶口进入投放范围 {preset_name} "
                  f"(像素距离 {best_dist:.0f}px < {zone_radius_px}px)", flush=True)
            return True

        return False
