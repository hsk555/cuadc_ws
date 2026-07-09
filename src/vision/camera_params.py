#!/usr/bin/env python3
"""
摄像头 V4L2 参数管理 — 从 JSON 配置加载并应用到 USB 摄像头硬件
==============================================================
上电后一次性设置 V4L2 寄存器 (曝光/白平衡/色温/伽马/锐度等),
摄像头 ISP 原生处理, 后续捕获的帧即为最佳画面。

用法:
  from vision.camera_params import load_and_apply, CameraParams

  # 方式 1: 便捷函数
  load_and_apply("/dev/video0", "config/camera_v4l2.json")

  # 方式 2: 查看参数
  cp = CameraParams.from_json("config/camera_v4l2.json")
  cp.apply("/dev/video0")

参考:
  CUADC/dataset_recorder/摄像头调参技术总结.md  — V4L2 参数体系
  CUADC/dataset_recorder/set_camera_params.sh   — Shell 实现 (本文件为 Python 等价)
"""

import json
import subprocess
import os
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# 参数描述
# ---------------------------------------------------------------------------


@dataclass
class ParamDef:
    """单个 V4L2 参数定义"""
    v4l2_name: str          # v4l2-ctl 使用的名称
    label: str = ""         # 中文标签
    value: Any = None       # 当前值
    default: Any = None     # 出厂默认值
    range: List = field(default_factory=list)  # [min, max]
    type: str = "int"       # int | bool | menu


@dataclass
class CameraParams:
    """摄像头 V4L2 参数集合"""
    device: str = "/dev/video0"
    saved_at: str = ""
    params: Dict[str, ParamDef] = field(default_factory=dict)

    # ── 序列化 ──────────────────────────────────────

    @classmethod
    def from_json(cls, path: str) -> "CameraParams":
        """从 camera_v4l2.json 加载参数"""
        with open(path, "r") as f:
            raw = json.load(f)

        cp = cls(
            device=raw.get("device", "/dev/video0"),
            saved_at=raw.get("saved_at", ""),
        )
        for key, data in raw.get("params", {}).items():
            cp.params[key] = ParamDef(
                v4l2_name=data["v4l2_name"],
                label=data.get("label", key),
                value=data.get("value"),
                default=data.get("default"),
                range=data.get("range", []),
                type=data.get("type", "int"),
            )
        return cp

    def to_json(self, path: str):
        """保存当前参数到 JSON 文件"""
        raw = {
            "saved_at": self.saved_at,
            "device": self.device,
            "params": {},
        }
        for key, p in self.params.items():
            raw["params"][key] = {
                "label": p.label,
                "v4l2_name": p.v4l2_name,
                "value": p.value,
                "default": p.default,
                "range": p.range,
                "type": p.type,
            }
        with open(path, "w") as f:
            json.dump(raw, f, indent=2, ensure_ascii=False)

    # ── 硬件应用 ────────────────────────────────────

    def apply(self, device: Optional[str] = None) -> Dict[str, str]:
        """
        将所有参数逐条写入摄像头 V4L2 寄存器。

        通过 subprocess 调用 v4l2-ctl, 保证与 Shell 脚本行为完全一致。

        Args:
            device: 摄像头设备路径, 默认使用 self.device

        Returns:
            {param_name: "ok" | "skipped (inactive)" | "error: ..."}
        """
        dev = device or self.device
        results = {}

        for key, p in self.params.items():
            name = p.v4l2_name
            if p.type == "bool":
                val = 1 if p.value else 0
            else:
                val = p.value

            try:
                proc = subprocess.run(
                    ["v4l2-ctl", "-d", dev, "-c", f"{name}={val}"],
                    capture_output=True, text=True, timeout=5,
                )
                stderr = proc.stderr.strip()
                stdout = proc.stdout.strip()

                if proc.returncode != 0:
                    # Permission denied → 从属参数被主开关锁定 (inactive)
                    if "permission denied" in stderr.lower():
                        results[key] = "skipped (inactive)"
                    else:
                        results[key] = f"error: {stderr or 'unknown'}"
                else:
                    results[key] = "ok"

            except FileNotFoundError:
                results[key] = "error: v4l2-ctl not found (install v4l-utils)"
            except subprocess.TimeoutExpired:
                results[key] = "error: timeout"
            except Exception as e:
                results[key] = f"error: {e}"

        # 统计
        ok = sum(1 for v in results.values() if v == "ok")
        skipped = sum(1 for v in results.values() if "skipped" in v)
        errors = sum(1 for v in results.values() if v.startswith("error"))
        print(f"[CAM] V4L2 参数: {ok} 已设置, {skipped} 跳过, {errors} 失败")
        return results

    def reset(self, device: Optional[str] = None):
        """恢复所有参数到出厂默认值。"""
        dev = device or self.device
        for key, p in self.params.items():
            if p.default is not None:
                name = p.v4l2_name
                default_val = 1 if (p.type == "bool" and p.default) else p.default
                subprocess.run(
                    ["v4l2-ctl", "-d", dev, "-c", f"{name}={default_val}"],
                    capture_output=True, timeout=5,
                )
        print(f"[CAM] V4L2 参数已重置为默认值")

    def read_current(self, device: Optional[str] = None) -> Dict[str, int]:
        """
        从硬件读取当前所有 V4L2 参数值 (实际生效值)。

        Returns:
            {v4l2_name: current_value}
        """
        dev = device or self.device
        try:
            proc = subprocess.run(
                ["v4l2-ctl", "-d", dev, "--list-ctrls"],
                capture_output=True, text=True, timeout=5,
            )
        except Exception as e:
            print(f"[CAM] 读取 V4L2 参数失败: {e}")
            return {}

        current = {}
        for line in proc.stdout.split("\n"):
            # 格式: "   brightness 0x00980900 (int)  : min=-64 max=64 step=1 default=0 value=-24"
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            name = parts[0]
            for part in parts:
                if part.startswith("value="):
                    try:
                        current[name] = int(part.split("=")[1])
                    except ValueError:
                        pass
                    break
        return current

    # ── OpenCV 兼容 ─────────────────────────────────

    def apply_via_opencv(self, cap) -> Dict[str, bool]:
        """
        通过 OpenCV cap.set() 尽可能多地应用参数。
        这是 v4l2-ctl 的备选方案，仅支持 OpenCV 暴露的有限属性。

        注意: 大部分 V4L2 参数 (gamma/sharpness/white_balance_temperature 等)
              无法通过 OpenCV 设置, 建议优先使用 apply()。
        """

        # OpenCV 属性映射表 (cv2.CAP_PROP_* → 参数名)
        cv2_map = {
            "brightness":            None,  # CAP_PROP_BRIGHTNESS
            "contrast":              None,  # CAP_PROP_CONTRAST
            "saturation":            None,  # CAP_PROP_SATURATION
            "hue":                   None,  # CAP_PROP_HUE
            "gain":                  None,  # CAP_PROP_GAIN
            "gamma":                None,  # CAP_PROP_GAMMA
            "sharpness":            None,  # CAP_PROP_SHARPNESS
            "backlight_compensation": None,
            "white_balance_temperature": None,
            "auto_exposure":        None,  # CAP_PROP_AUTO_EXPOSURE
            "exposure_time_absolute": None,  # CAP_PROP_EXPOSURE
            "focus_absolute":       None,  # CAP_PROP_FOCUS
            "focus_automatic_continuous": None,  # CAP_PROP_AUTOFOCUS
        }

        # 延迟导入, 避免无摄像头环境报错
        try:
            import cv2
            cv2_map["brightness"] = cv2.CAP_PROP_BRIGHTNESS
            cv2_map["contrast"] = cv2.CAP_PROP_CONTRAST
            cv2_map["saturation"] = cv2.CAP_PROP_SATURATION
            cv2_map["hue"] = cv2.CAP_PROP_HUE
            cv2_map["gain"] = cv2.CAP_PROP_GAIN
            cv2_map["gamma"] = cv2.CAP_PROP_GAMMA
            cv2_map["sharpness"] = cv2.CAP_PROP_SHARPNESS
            cv2_map["backlight_compensation"] = cv2.CAP_PROP_BACKLIGHT
            cv2_map["auto_exposure"] = cv2.CAP_PROP_AUTO_EXPOSURE
            cv2_map["exposure_time_absolute"] = cv2.CAP_PROP_EXPOSURE
            cv2_map["focus_absolute"] = cv2.CAP_PROP_FOCUS
            cv2_map["focus_automatic_continuous"] = cv2.CAP_PROP_AUTOFOCUS
        except ImportError:
            pass

        results = {}
        for key, p in self.params.items():
            prop_id = cv2_map.get(key) if cv2_map else None
            if prop_id is None:
                results[key] = False
                continue
            try:
                cap.set(prop_id, p.value)
                results[key] = True
            except Exception:
                results[key] = False

        ok = sum(1 for v in results.values() if v)
        print(f"[CAM] OpenCV 参数: {ok}/{len(results)} 已设置 "
              f"(推荐使用 v4l2-ctl 获得完整参数控制)")
        return results


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------


def load_and_apply(config_path: str = "config/camera_v4l2.json",
                   device: str = "/dev/video0") -> CameraParams:
    """
    从 JSON 加载摄像头参数并应用到硬件。

    这是上电后最常用的调用方式。
    返回 CameraParams 实例供后续查询。
    """
    if not os.path.exists(config_path):
        print(f"[CAM] ⚠ 摄像头配置文件不存在: {config_path}")
        print(f"[CAM]    摄像头将使用默认参数 (建议运行 camera_tuner_web.py 调参)")
        return CameraParams(device=device)

    cp = CameraParams.from_json(config_path)
    cp.device = device

    # 检查 v4l2-ctl 是否可用
    try:
        subprocess.run(["which", "v4l2-ctl"], capture_output=True, timeout=2)
        cp.apply(device)
    except Exception:
        print("[CAM] v4l2-ctl 不可用, 无法设置摄像头参数")

    return cp
