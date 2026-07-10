# PID 速度控制 vs P 位置控制 —— 对比分析

> 测试条件：SITL 仿真，前飞 5m（场地坐标系），FSM 频率 15Hz，FIELD_YAW_DEG=90°

## 一、架构对比

```
PID 速度控制                            P 位置控制
─────────────────────                  ─────────────────────
 误差(m)                                误差(m)
   ↓                                      ↓
 PID(kp,ki,kd)                           P 增益(kp)
   ↓                                      ↓
 速度指令(m/s)                           位置修正量(m)
   ↓                                      ↓
 update_velocity_setpoint()              + 当前位置
   ↓                                      ↓
 心跳 20Hz 持续发送                       update_setpoint()
   ↓                                      ↓
 PX4 Velocity Controller(200Hz+)         心跳 20Hz 持续发送
   ↓                                      ↓
 加速度 → 推力                           PX4 Position Controller(200Hz+)
                                            ↓
                                          PX4 Velocity Controller(200Hz+)
                                            ↓
                                          加速度 → 推力
```

**核心差异**：PID 版 Python 侧算速度，PX4 只管速度跟踪。P 版 Python 侧只发 setpoint，PX4 负责全部运动规划。

## 二、仿真结果对比

| 指标 | PID 速度控制 | P 位置控制 |
|------|-------------|-----------|
| 执行周期数 | 154 | 75 |
| 总耗时 | 10.2 s | **4.9 s** |
| FSM 频率 | 15.0 Hz | 15.0 Hz |
| 初始误差 | 4.98 m | 5.05 m |
| 最终误差 | 0.29 m | 0.32 m |
| 实际位移 | 4.69 m | 4.73 m |
| 稳态收敛 | 慢（末段积分残量推着走） | **快（指数收敛）** |
| 超调 | 无（积分上限受限） | 无（kp<1 保证） |
| 参数数量 | 5（kp,ki,kd,max_i,max_out） | **1（kp）** |

### PID 速度控制 —— 误差收敛曲线

```
dist
5m │███
   │   ████
   │       ████
   │           ██
   │             █
   │              █
   │               █
   │                █
   │                 ██
   │                   █
   │                    ██
   │                      █
0m └──────────────────────────→ t
   0s                      10.2s

特点：巡航阶段以 0.5m/s 匀速飞行（积分冻结），
      末段积分释放，缓慢推向目标。
```

### P 位置控制 —— 误差收敛曲线

```
dist
5m │██
   │  █
   │   █
   │    █
   │     █
   │      █
   │       █
   │        █
   │         █
   │          █
0m └────────────→ t
   0s        4.9s

特点：指数收敛 dist(n) ≈ 5 × 0.5ⁿ，
     每个周期把剩余误差减半。无需巡航/减速切换。
```

## 三、控制特点分析

### PID 速度控制

**优点：**
- 直接控制速度，适合对动态响应有精确要求的场景（如视觉伺服追踪移动目标）
- 可通过 I 项补偿稳态扰动（如恒定侧风），无需风速传感器
- D 项可抑制阵风导致的过冲
- 不依赖 PX4 位置控制器，理论上可移植到任意飞控

**缺点：**
- 参数多（5 个），调参复杂，参数间耦合
- 需要 anti-windup 机制防止积分饱和
- D 项直接差分放大噪声，需要低通滤波
- 大 dt 时 anti-windup 容易误判（需要 dt-cap）
- 末段收敛慢：I 项从饱和状态缓慢消退，推着飞机低速逼近
- 到达后可能震荡：I 项残量 + 低速控制指令精度不足
- 退出前必须 clear_velocity()，否则飞机持续漂移

### P 位置控制

**优点：**
- 只有一个参数 kp，调参简单直观
- 无积分 → 无饱和/超调/震荡
- 无微分 → 不放大噪声
- 收敛过程是指数的：dist(n+1) ≈ (1-kp)·dist(n)，kp=0.5 时每个周期误差减半
- PX4 负责减速/悬停，末段精度高
- FSM 慢速（0.25Hz）时仍稳定：PX4 在 setpoint 间自主飞行
- 退出无需特殊清理（位置 setpoint 天然保持）

**缺点：**
- 依赖 PX4 内置位置控制器（非通用）
- 无 I 项 → 不能补偿持续外扰（可通过外部偏置解决）
- kp 选择受限：kp≥1 可能导致超调（取决于 PX4 内部控制器响应）

## 四、API 参考

### PIDVelocityControlState

**文件**：`src/states/pid_velocity_control.py`

**构造参数**：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `target` | `PositionNedYaw` | — | 目标位置（场地坐标系） |
| `speed_limit` | `float` | 0.5 | 最大水平速度 (m/s)，同时作为 PID max_out |
| `kp` | `float` | 0.25 | 比例增益 |
| `ki` | `float` | 0.08 | 积分增益 |
| `kd` | `float` | 0.08 | 微分增益 |
| `max_i` | `float` | 0.22 | 积分项最大贡献 (m/s) |
| `arrive_threshold` | `float` | 0.5 | 到达判据距离 (m) |
| `arrive_cycles` | `int` | 10 | 连续到达周期数 |
| `timeout_s` | `float` | 60 | 超时 (s) |

**返回值**：标准 `BaseState` 生命周期 — `enter()` → `execute()` 每周期返回 `ExecutionResult` → `done=True` 时到达或超时 → `exit()`

**使用实例**：

```python
from mavsdk.offboard import PositionNedYaw
from states.pid_velocity_control import PIDVelocityControlState
from config import CRUISE_ALTITUDE_M

# 前飞 5m（场地坐标系）
state = PIDVelocityControlState(
    target=PositionNedYaw(5.0, 0.0, -CRUISE_ALTITUDE_M, 0.0),
    speed_limit=0.5,
    kp=0.25, ki=0.08, kd=0.08,
    max_i=0.22,
    arrive_threshold=0.5,
    timeout_s=60,
)

# 放入 FSM 任务栈
# 栈顶先执行: Hover → PID前飞 → Hover → Land
self._stack = [
    PrecisionLandState(timeout_s=30),
    HoverState(hover_time=3.0),
    state,
    HoverState(hover_time=3.0),
]
```

**内部依赖**：`src/pid.py` — 修复后的离散 PID 控制器（含 dt-cap、D 项低通滤波）

---

### PositionPControllerState

**文件**：`src/states/position_p_control.py`

**构造参数**：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `target_n_m` | `float` | 0.0 | 目标场地北坐标 (m) |
| `target_e_m` | `float` | 0.0 | 目标场地东坐标 (m) |
| `kp` | `float` | 0.5 | P 增益（无量纲，<1 阻尼收敛） |
| `use_pinhole` | `bool` | False | True=实机模式（像素误差+针孔模型） |
| `camera` | `PinholeCamera` | DEFAULT_CAMERA | 针孔相机参数（仅实机模式） |
| `arrive_threshold` | `float` | 0.5 | 到达判据距离 (m) |
| `arrive_cycles` | `int` | 10 | 连续到达周期数 |
| `timeout_s` | `float` | 60 | 超时 (s) |

**返回值**：标准 `BaseState` 生命周期

**使用实例（SITL 模式）**：

```python
from states.position_p_control import PositionPControllerState
from config import CRUISE_ALTITUDE_M

# 前飞 5m（场地坐标系）
state = PositionPControllerState(
    target_n_m=5.0,    # 场地北
    target_e_m=0.0,    # 场地东
    kp=0.5,
    use_pinhole=False,  # SITL: 直接米制误差
    arrive_threshold=0.5,
    timeout_s=60,
)

# 放入 FSM 任务栈
self._stack = [
    PrecisionLandState(timeout_s=30),
    HoverState(hover_time=3.0),
    state,
    HoverState(hover_time=3.0),
]
```

**使用实例（实机模式 — 针孔模型）**：

```python
from states.position_p_control import PositionPControllerState
from pinhole_model import PinholeCamera
from config import CRUISE_ALTITUDE_M

# 使用 Orin NX 下视相机标定参数
camera = PinholeCamera(
    fx=1059.15, fy=1058.86,
    cx=638.37, cy=355.42,
    object_height_m=0.30,  # 桶高 30cm
)

state = PositionPControllerState(
    target_n_m=0.0,    # 目标：图像中心（对准后误差为0）
    target_e_m=0.0,
    kp=0.5,
    use_pinhole=True,   # 实机: 像素误差 + 针孔模型
    camera=camera,
)

# 在外部视觉管道中更新像素误差：
# state.visual_dx_px = detected_cx - image_center_x
# state.visual_dy_px = detected_cy - image_center_y
# state.visual_valid = True
```

**内部依赖**：`src/pinhole_model.py` — 针孔模型 `px_to_m()` / `m_to_px()` 双向转换

---

## 五、选择建议

| 场景 | 推荐 | 原因 |
|------|------|------|
| 定点飞行（飞往固定坐标） | **P 位置控制** | 简单、收敛快、PX4 处理减速 |
| 视觉伺服对准（跟踪移动目标） | **PID 速度控制** | 直接控速，响应更灵活 |
| SITL 仿真测试 | **P 位置控制** | 一个参数，调参快 |
| 慢速 FSM（<5Hz） | **P 位置控制** | PX4 自主飞，不依赖 FSM 频率 |
| 大风环境（需稳态补偿） | **PID 速度控制** | I 项自动补偿恒定外扰 |
| 实机视觉对准 | **P 位置控制**（实机模式） | 针孔模型内置，像素误差自动转换 |

## 六、启动命令

```bash
# PID 速度控制测试
python run_mission.py --sim --pid-test

# P 位置控制测试
python run_mission.py --sim --pc-test

# 正常任务（不受影响）
python run_mission.py --sim
```
