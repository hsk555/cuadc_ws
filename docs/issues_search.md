# SearchState 代码分析（[search.py](../src/states/search.py)）

> 最后更新：架构对齐（自建 Pipeline → 消费系统层 VisionWorker）完成后。

---

## 已修复的问题

| # | 问题 | 状态 |
|---|------|------|
| 0 | 绕过系统层 VisionWorker，自建并行 VisionPipeline（双重 YOLO + 阻塞 FSM） | ✅ 改为读 `shared["latest_circles"]` |
| 3 | `_BUCKET_HEIGHT_M = 0.30` 与 config 重复定义 | ✅ 统一引用 `config.BUCKET_HEIGHT_M` |
| — | `pixel_to_ned_offset` 缺少 `CAMERA_OFFSET_M` 修正 | ✅ Z_C 公式已修正 |
| — | `yolo_conf`/`circle_conf_threshold` 硬编码 | ✅ 统一引用 config |
| — | `_visual_check()` 死代码（~40 行） | ✅ 已删除 |
| — | `self.pipeline` 初始化 + `VisionPipeline` 导入 | ✅ 已删除 |
| — | `capture_frame_async` 导入 | ✅ 已删除（SearchState 不再自行捕获帧） |

---

## 剩余问题

### 问题 1：`__import__("time")` 动态导入 + 未使用的 `_debug_t0`

**位置：** [search.py:205](../src/states/search.py#L205)

```python
self._debug_t0 = __import__("time").monotonic()
```

- `time` 模块未在文件顶部导入，通过 CPython 内部 API `__import__()` 动态加载
- `_debug_t0` 设置后**从未被任何代码读取**——完全是死代码
- `time` 通常已被 `math` 间接加载，不触发实际 I/O，但代码意图不明

**建议：** 删除此行。如需计时调试，在顶部 `import time` 并使用 `time.monotonic()`。

---

### 问题 2：`best_diameter` 字典赋值但从未读取

**位置：** [search.py:239,256](../src/states/search.py#L239)

```python
best_diameter: dict[tuple, float] = {}  # (n,e) → diameter_m
...
best_diameter[key] = r["diameter_m"]     # 写入
# ← 没有任何代码读取 best_diameter
```

`best_diameter` 在 `_do_patrol()` 中被写入但从未被消费。原本可能用于在多个检测中按直径筛选（如优先 15cm），但当前逻辑只按距离排序取最近桶。死变量，增加维护困惑。

**建议：** 删除 `best_diameter` 声明和赋值。如果将来需要按直径决策，再加上。

---

### 问题 3：docstring 残留 `Visual_Check_R()` 引用 🔴

**位置：**
- [search.py:15](../src/states/search.py#L15) `到达后调 Visual_Check_R()`
- [search.py:43](../src/states/search.py#L43) `Visual_Check_R() 是占位函数`
- [search.py:51](../src/states/search.py#L51) `不跑 Visual_Check_R`

`_visual_check()` 方法已删除，investigate 阶段的验证逻辑内联在 `_do_investigate()` 中。但三处 docstring/注释仍引用已不存在的函数名，**会误导开发者**。

**建议：** 将 `Visual_Check_R()` 替换为对 `_do_investigate` 中内联验证逻辑的描述，如"到达后重新读取 shared 圆检测结果做直径匹配"。

---

### 问题 4：`CylinderTarget` 从未实例化，`drop_targets` 永远为 `[None, None]` 🔴

**位置：** [search.py:118](../src/states/search.py#L118)（定义）、[search.py:364-365](../src/states/search.py#L364)（初始化）

**数据流追踪：**

```
SearchState._do_investigate()  发现桶匹配 → ok=True:
  ├─ shared["drop_targets"] = [None, None]          ← 仅初始化，未填充实际数据
  └─ interrupt=AlignState(bottle_index=N)

AlignState.enter()            自行 YOLO 检测 → self._target (内部变量, 不写 shared)
  └─ chain → AlignPreciseState

AlignPreciseState.enter()     读 shared["drop_targets"]
  ├─ targets[idx] 是 None
  ├─ self.error = "共享缓存中没有瓶子 N 的检测结果"
  └─ self._target = None

AlignPreciseState.execute()   self._target is None → return ExecutionResult(done=True)
  └─ FSM 看到 done=True → pop → 静默跳过精细对准！
```

**根因：** `roll_task.py` 删除后，它是原先唯一负责创建 `CylinderTarget` 并填充 `drop_targets` 的代码。SearchState 和 AlignState 都没有替代这个职责。

**影响：** AlignPreciseState 在 `enter()` 中读到 `None` 后设置 `self.error`，但 `execute()` 返回 `done=True` 时**未将 error 传递到 ExecutionResult**（`self.error` 和 `result.error` 是不同字段），FSM 不触发 `_handle_state_error`，状态被静默弹出。精细对准环节实际被**跳过**。

**建议修复（二选一）：**

- **方案 A：SearchState 填充：** 在 `_do_investigate()` 的 `ok=True` 分支中，从 `latest_circles` 数据创建 `CylinderTarget` 对象填入 `drop_targets[0]` 或 `[1]`：

```python
# 在 ok=True 分支，interrupt 之前：
from .search import CylinderTarget  # 或直接使用
target = CylinderTarget(
    ned_offset=(off_n, off_e),
    diameter_m=fresh_dia,
    conf=r["det"]["conf"],
    circle_cx_px=int(circle.cx_px),
    circle_cy_px=int(circle.cy_px),
)
idx = 1 if is_second_bottle else 0
interface.shared["drop_targets"][idx] = target
```

- **方案 B：AlignState 填充：** 在 `AlignState.enter()` 完成自身检测后，创建 `CylinderTarget` 写入 `shared["drop_targets"]`。

---

### 问题 5：patrol → investigate 过渡双重 setpoint（极轻微）

**位置：** [search.py:272](../src/states/search.py#L272) → [search.py:297](../src/states/search.py#L297)

`_do_patrol()` 发现桶后发一次 setpoint（L272），下一周期 `_do_investigate()` 又发一次（L297）。同一个目标坐标，中间只隔 ~50ms。不造成功能问题，但第一个 setpoint 是多余的。

**建议：** 删除 L272 的 `self._fly_to_pos(interface, bucket)`，让 investigate 阶段自行发布。

---

## 当前文件评估

| 方面 | 评估 |
|------|------|
| 核心逻辑 | ✅ 矩形航线、检测、去重、两阶段（patrol/investigate）逻辑清晰 |
| 视觉架构 | ✅ 已对齐系统层 VisionWorker，读 `shared["latest_circles"]`，无双重推理 |
| 坐标系处理 | ✅ `field_to_ned` / `_drone_field_pos` 正逆旋转配对正确 |
| Z_C 计算 | ✅ `pixel_to_ned_offset` 已加入 `CAMERA_OFFSET_M` 修正 |
| 配置引用 | ✅ 桶高度、直径容差等均从 config 导入 |
| 哨兵值设计 | ✅ `_SENTINEL = (-1234, -1234)` 语义明确 |
| `drop_targets` | 🔴 **未填充实际数据**，导致 AlignPreciseState 静默跳过 |
| docstring | 🔴 三处 `Visual_Check_R()` 引用已过时 |
| 代码清洁度 | ⚠️ `_debug_t0` 死代码、`best_diameter` 死变量 |
