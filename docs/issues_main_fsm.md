# MissionFSM 属性未初始化问题（[main_fsm.py](../src/main_fsm.py)）

---

## 问题 1：`_prev_source` 未初始化

**位置：**
- 访问：[_sync_vision_mode_change() L251](../src/main_fsm.py#L251)
- 访问：[_flush_vision_on_exit() L276](../src/main_fsm.py#L276)
- 缺失：`__init__()` [L38-43](../src/main_fsm.py#L38)

**问题：** `__init__` 中未声明 `self._prev_source`：

```python
def __init__(self, interface: PX4Interface):
    self.interface = interface
    self._stack: list[BaseState] = []
    # 注册不健康回调
    interface._on_unhealthy = self._handle_unhealthy
    # ← 缺少: self._prev_source = ""
```

但两处代码直接访问它：

```python
# _sync_vision_mode_change() L251
if new_source and new_source != self._prev_source:
    ...
    if self._prev_source:              # L253
        ...
    self._prev_source = new_source     # L260

# _flush_vision_on_exit() L276
self._prev_source = ""
```

**触发条件：**
- 当第一个状态（TransitState）进入时，`run()` 在 L104 调用 `_sync_vision_mode_change(vision_worker)`
- TransitState 不设置 `vision_enabled`（`vision_source` 保持为空字符串 `""`）
- 此时 `new_source = ""` → `if new_source and ...` 为 `False`（空字符串 falsy），**不会**触发 AttributeError

当 `SearchState.enter()` 执行后：
- `vision_source = "Search"`（非空字符串）
- `_sync_vision_mode_change()` 被再次调用
- `new_source = "Search"` → `if "Search" and "Search" != self._prev_source:` → 此时 `self._prev_source` 不存在 → **`AttributeError`**

**影响：** **严重。** SearchState 进入时 100% 触发 `AttributeError`，导致 FSM 崩溃。但在两个条件下可能被"意外修复"：
1. 如果 `_flush_vision_on_exit()` 先被调用过（某些状态退出时会设置 `self._prev_source = ""`），属性就存在了。但 build_mission 当前栈底是 SearchState（第一个设置 vision 的状态），之前没有状态退出，所以**必然崩溃**。
2. 如果 `vision_worker is None`（SITL 模式），`_sync_vision_mode_change` 直接 return，不会触发。

**结论：在实机模式（vision_worker 非 None）下，第一个启用视觉的状态（SearchState）进入时会崩溃。**

**修复：** 在 `__init__` 中添加 `self._prev_source = ""`：

```python
def __init__(self, interface: PX4Interface):
    self.interface = interface
    self._stack: list[BaseState] = []
    self._prev_source = ""
    self._system_frame_idx = 0
    interface._on_unhealthy = self._handle_unhealthy
```

---

## 问题 2：`_system_frame_idx` 未初始化

**位置：**
- 写入：[_system_tick() L216](../src/main_fsm.py#L216)
- 读取：[_system_tick() L223, L235](../src/main_fsm.py#L235)
- 缺失：`__init__()` [L38-43](../src/main_fsm.py#L38)

**问题：** `_system_frame_idx` 在 `_system_tick()` 中被设置和使用，但从未在 `__init__` 中声明。

**触发路径分析：**

```python
# _system_tick() 执行顺序:
1. rec = interface.shared.get("recorder")         # L190
2. if vision_worker is None: return                # L203 — 无视觉时直接返回
3. vision_enabled = ...                            # L206
4. frame = await vision_worker.capture()           # L209
5. if rec:                                         # L212
       if health.is_armed: rec.write_video(frame)  # L213
       rec.advance_frame()                          # L215
       self._system_frame_idx = rec.frame_idx      # L216 ← 在这里设置
6. if vision_enabled:                              # L217
       ...
       lag = self._system_frame_idx - ...          # L235 ← 在这里读取
```

**何时安全（不会触发 AttributeError）：**
- `vision_enabled = False` 时：L235 不会执行
- `rec is not None` 且已 `advance_frame()`：L216 已设置，L235 安全

**何时不安全：**
- `rec` 为 `None` + `vision_enabled = True` + `latest.frame_idx >= 0`：
  - L216 不会执行（`if rec:` 为 False）
  - L235 会执行（`vision_enabled` 为 True）
  - `AttributeError: 'MissionFSM' object has no attribute '_system_frame_idx'`

**实际风险评估：** `rec`（SessionRecorder）在 `run_mission.py:71` 创建并通过 `interface.shared["recorder"]` 传入，在 FSM 启动前已就绪。正常情况下 `rec` 不会是 `None`。但若未来代码修改导致 rec 延迟创建或为 None，此 bug 会暴露。

**影响：** 中低。当前正常流程下不会触发，但属于潜在的定时炸弹。

**修复：** 同上，在 `__init__` 中添加 `self._system_frame_idx = 0`。

---

## 修复建议（汇总）

在 `MissionFSM.__init__()` 中添加两行：

```python
def __init__(self, interface: PX4Interface):
    self.interface = interface
    self._stack: list[BaseState] = []
    self._prev_source = ""           # ← 新增
    self._system_frame_idx = 0       # ← 新增
    interface._on_unhealthy = self._handle_unhealthy
```

- `_prev_source` 的缺失在**实机视觉模式**下是严重 bug（SearchState 进入时必然崩溃）
- `_system_frame_idx` 的缺失在当前正常流程中无害，但建议修复以防未来重构引入问题
