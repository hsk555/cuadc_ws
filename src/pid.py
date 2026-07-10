"""
修复后的离散 PID 控制器。

与 docs/PID/ 中版本的关键区别：

1. max_i 限幅单位修正：
   - max_i 直接表示积分项对输出的最大贡献（输出单位，如 m/s）
   - 内部将 raw_integral clamp 到 [-max_i/ki, max_i/ki]，确保
     ki * integral ∈ [-max_i, max_i]
   - 旧版 clamp 的是原始积分值 sum(error*dt)，单位混淆导致
     实际积分贡献只有 max_i * ki（如 0.15×0.30=0.045，太小）

2. Anti-windup 使用 candidate integral (raw_i)：
   - 旧版 error_m * self._integral 用旧积分值，过零时可能漏判
   - 新版 error_m * raw_i 用候选值，判断更准确

3. D 项低通滤波：
   - 一阶 IIR 低通滤波器抑制测量噪声放大
   - cutoff_freq 参数控制滤波强度

4. 不重复计算 i 和 d：
   - 旧版在 out_raw 和最终 out 中各算一次，新版只算一次

用法:
    pid = PID(kp=0.6, ki=0.15, kd=0.2, max_i=0.8, max_out=2.0)
    pid.reset()
    output = pid.update(error_m, now_monotonic)
"""

import time
from dataclasses import dataclass, field


@dataclass
class PID:
    """离散 PID 控制器（单轴）。

    max_i 是积分项对输出的最大贡献（输出单位），不是原始积分限幅。
    例如 max_i=0.8 m/s → ki*integral 永远不会超过 ±0.8 m/s。
    """

    # ---- 增益 ----
    kp: float = 0.6
    ki: float = 0.15
    kd: float = 0.20

    # ---- 限幅 ----
    max_i: float = 0.80     # 积分项最大贡献（输出单位）
    max_out: float = 2.00   # 总输出上限（输出单位）

    # ---- D 项低通滤波 ----
    d_cutoff_hz: float = 5.0   # 微分低通截止频率 (Hz)，0 = 不过滤

    # ---- 内部状态 ----
    _integral: float = field(default=0.0, init=False)       # sum(error * dt)
    _prev_error: float = field(default=0.0, init=False)
    _prev_time: float = field(default=0.0, init=False)
    _prev_output: float = field(default=0.0, init=False)
    _filtered_deriv: float = field(default=0.0, init=False)  # 滤波后的导数

    # ---- 诊断用（每帧更新，外部只读） ----
    last_p: float = field(default=0.0, init=False)
    last_i: float = field(default=0.0, init=False)
    last_d: float = field(default=0.0, init=False)

    # ------------------------------------------------------------------
    def reset(self):
        """重置积分器和历史状态。"""
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_time = 0.0
        self._prev_output = 0.0
        self._filtered_deriv = 0.0

    # ------------------------------------------------------------------
    def update(self, error_m: float, now: float) -> float:
        """单轴 PID 步进。

        参数:
            error_m: 当前误差（期望值 - 实际值）
            now:     time.monotonic() 时间戳

        返回:
            控制输出（受 max_out 限制）
        """
        # ---- 首帧：纯 P ----
        if self._prev_time == 0.0:
            self._prev_time = now
            self._prev_error = error_m
            p = self.kp * error_m
            out = self._clamp(p, self.max_out)
            self._prev_output = out
            self.last_p = p
            self.last_i = 0.0
            self.last_d = 0.0
            return out

        dt = now - self._prev_time
        if dt <= 0.0:
            return self._prev_output

        self._prev_time = now

        # ---- P 项 ----
        p = self.kp * error_m

        # ---- D 项原始值（始终用真实 dt，保证精度） ----
        raw_d = (error_m - self._prev_error) / dt

        # ---- I 项（anti-windup：条件积分 + 贡献钳位） ----
        # ★ 关键修复：anti-windup 判断用 capped dt（最长 0.5s），
        #    防止 SITL 慢速时 dt=4s 导致 raw_i 暴涨 → 积分被误冻结。
        #    实际积分积累仍用真实 dt，保证积分总量正确。
        check_dt = min(dt, 0.5)
        raw_i = self._integral + error_m * dt          # 真实积分积累
        check_raw_i = self._integral + error_m * check_dt  # 用于饱和判断

        tentative_out = p + self.ki * check_raw_i + self.kd * raw_d

        # 条件积分：输出未饱和 OR 误差在把积分往零拉
        if abs(tentative_out) < self.max_out or error_m * raw_i < 0:
            self._integral = raw_i

        # 钳位积分贡献（而非原始积分值）
        integral_limit = self.max_i / self.ki if self.ki > 0 else float('inf')
        self._integral = self._clamp(self._integral, integral_limit)

        i = self.ki * self._integral

        # ---- D 项（低通滤波） ----
        self._prev_error = error_m
        if self.d_cutoff_hz > 0 and dt > 0:
            # 一阶 IIR 低通: alpha = dt / (dt + 1/(2πf_c))
            alpha = dt / (dt + 1.0 / (2.0 * 3.141592653589793 * self.d_cutoff_hz))
            alpha = min(alpha, 1.0)  # 防止 dt 过大时 alpha > 1
            self._filtered_deriv = (alpha * raw_d +
                                    (1.0 - alpha) * self._filtered_deriv)
            d = self.kd * self._filtered_deriv
        else:
            d = self.kd * raw_d

        # ---- 合成输出 ----
        out = p + i + d
        out = self._clamp(out, self.max_out)
        self._prev_output = out

        # 存储诊断值（外部只读）
        self.last_p = p
        self.last_i = i
        self.last_d = d

        return out

    # ------------------------------------------------------------------
    @staticmethod
    def _clamp(value: float, limit: float) -> float:
        return max(-limit, min(limit, value))
