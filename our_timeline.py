"""our_timeline.py — 服务器端的"模型时间线"：用 propoesd2nd.py 里 VideoStreamingEnvCombined 的同一套公式记账，
只是把仿真的下载完成时刻换成真实的下载完成时刻。策略的输入 [τ, B] 全部由这里算出（和训练时同一个定义），
播放器真实的播放位置只用来记录。接口仿照朋友的 testbed/model_timeline.py（server.py 不用改调用方式）。

编号约定：服务器和播放器用 1 起的块号 m（第 m 块覆盖视频 [(m−1)η, mη)，在 g_m = mη 生成）；
内部列表用 0 起的 i = m − 1，与 propoesd2nd.py 完全一致（generated_chunk_times[i] = (i+1)·t_i）。

与 propoesd2nd.py 一一对应的量（i 为 0 起编号）：
  u_i  = max(g_i, 上一块完成时刻（上一块被跳过则用它的 u）)，且 u_i ≥ u_{i−1} + 1e-9；本测试平台再与"请求真正到达的时刻"取大
  r_i  = 真实下载完成时刻（跳过则 r_i = u_i）
  p_i  = max(r_i, 上一播放块的播放结束时刻)；没有已播放块时 p_i = max(r_i, t_buffer)
  d_i  = max(0, r_i − 上一播放块结束时刻)（第一块：max(0, r_i − t_buffer)），跳过块 d_i = 0
  tau_i = p_i − i·η（播放开始时的真实直播延迟），跳过块沿用上一块的 tau
  状态 τ = p_n − Σ_{j<n, 已播放} η/v_j + max(0, u − (p_n + η/v_n))，n = u 时刻已开始播放的最近一块；没有则 τ = t_buffer
       （即"开播 4 秒 + 累计卡顿"，加速、减速、跳过都不改变它 —— 与训练代码相同）
  状态 B = calculate_remaining_play_time(u, i)
  奖励 = clip(W1·k²·(1−x) − W2·(上一播放块的 d) − W_tau·(tau_{i+1} − η·x)² − W3·x, −20, 20)，权重取 train_combined 的值

2026-10 新增（对应 propoesd2nd_tau.py）：
  tau_mode    'code' = 上面的原 τ（旧模型）；'true' = 决策时刻的真实直播延迟 u − 播放头位置（新模型）
  reward_mode 'original' = 上面的原奖励；'latency_aware' = clip(W1·k²/20·(1−x) − W2·d_i − W_tau·τ_true(u_{i+1})² − W3·x, ±20)
  播放头位置：正在播第 n 块 → n·η + (t − p_n)·v_n；第 n 块播完、下一块没开始 → 停在下一块开头，中间已决定跳过的块直接越过。
"""
from __future__ import annotations

import math

import numpy as np

BITRATE_MBPS = {1: 0.045, 2: 0.089, 3: 0.131, 4: 0.178, 5: 0.221, 6: 0.262, 7: 0.334, 8: 0.396, 9: 0.522, 10: 0.595,
                11: 0.791, 12: 1.032, 13: 1.244, 14: 1.546, 15: 2.133, 16: 2.484, 17: 3.078, 18: 3.526, 19: 3.840, 20: 4.219}
SPEEDS = (0.9, 1.0, 1.1)
TRAIN_WEIGHTS = dict(W1=1.0, W2=30.0, W3=100.0, W_tau=0.5)       # propoesd2nd.py train_combined() 里构造环境用的权重
INF = float('inf')


class OurTimeline:
    def __init__(self, *, eta: float = 2.0, t_buf: float = 4.0, num_chunks: int = 300, weights: dict | None = None,
                 tau_mode: str = 'code', reward_mode: str = 'original'):
        self.eta, self.t_buf, self.M = float(eta), float(t_buf), int(num_chunks)
        self.w = dict(TRAIN_WEIGHTS if weights is None else weights)
        assert tau_mode in ('code', 'true') and reward_mode in ('original', 'latency_aware'), (tau_mode, reward_mode)
        self.tau_mode, self.reward_mode = tau_mode, reward_mode
        self.reset()

    def reset(self):
        self.m = 1                     # 下一个要决策的块（1 起）
        self.u, self.r, self.p, self.d, self.taus = [], [], [], [], []
        self.k, self.v, self.x = [], [], []
        self.pending = None            # 已决策、还没下载完的块：dict(m, u, k, v, v_idx, x, state)
        self.records = []

    # ------------------------------------------------------------------ 时间
    def g(self, m: int) -> float:
        return m * self.eta

    def _prev_completion(self, i: int) -> float:
        if i == 0:
            return 0.0
        return self.r[i - 1]          # 跳过块的 r 就是它的 u（与 actual_completion_times 一致）

    def model_decision_time(self) -> float:
        """训练环境里的 u_i（不考虑请求到达时刻）。"""
        i = self.m - 1
        u = max(self.g(self.m), self._prev_completion(i))
        if self.u:
            u = max(u, self.u[-1] + 1e-9)
        return u

    def decision_time(self, now: float) -> float:
        """测试平台的决策时刻：u_i 与"请求真正到达的时刻"取大（播放器晚来，就晚一点决策、晚一点开始传）。"""
        return max(self.model_decision_time(), float(now))

    # ------------------------------------------------------------------ 状态（get_state_for_decision 的同一公式）
    def _last_played_before(self, i: int, t: float | None = None) -> int:
        for j in range(i - 1, -1, -1):
            if self.x[j] == 0 and self.p[j] != INF and (t is None or self.p[j] <= t):
                return j
        return -1

    def remaining_play_time(self, t: float, i: int) -> float:
        """calculate_remaining_play_time(t, i)：正在播的块的剩余时间 + 已收到、还没开始播的块（按各自速度折算）。"""
        cur, rem = -1, 0.0
        for j in range(i):
            if self.x[j] == 0 and self.p[j] != INF:
                end = self.p[j] + self.eta / self.v[j]
                if self.p[j] <= t < end:
                    rem, cur = max(0.0, end - t), j
                    break
        fut = 0.0
        for j in range(cur + 1, i):
            if self.x[j] == 0 and self.r[j] <= t and self.p[j] > t:
                fut += self.eta / self.v[j]
        return rem + fut

    def state_tau(self, u: float) -> float:
        if self.tau_mode == 'true':
            return self.true_latency(u, self.m - 1)
        i = self.m - 1
        n = self._last_played_before(i, u)
        if n == -1:
            return self.t_buf
        dur = sum(self.eta / self.v[j] for j in range(n) if self.x[j] == 0)
        end_n = self.p[n] + self.eta / self.v[n]
        return self.p[n] - dur + max(0.0, u - end_n)

    def state_raw(self, u: float) -> np.ndarray:
        tau = self.state_tau(u)
        B = self.remaining_play_time(u, self.m - 1)
        tau = tau if math.isfinite(tau) else 10.0
        B = B if math.isfinite(B) else 0.0
        return np.array([tau, B], dtype=np.float32)

    # ------------------------------------------------------------------ 播放位置（记录用：论文式 (4) 的真实延迟）
    def head_position(self, t: float, decided: int | None = None) -> float:
        """t 时刻按模型时间线算出的播放位置（视频内容秒数），与 propoesd2nd_tau.py 的 playback_head 相同。"""
        decided = len(self.p) if decided is None else decided
        j = self._last_played_before(decided, t)
        if j != -1:
            end = self.p[j] + self.eta / self.v[j]
            if t < end:
                return j * self.eta + (t - self.p[j]) * self.v[j]
            nxt = j + 1
        else:
            nxt = 0
        while nxt < decided and self.x[nxt] == 1:
            nxt += 1
        return nxt * self.eta

    def true_latency(self, t: float, decided: int | None = None) -> float:
        return float(t) - self.head_position(float(t), decided)

    def tau(self, t: float) -> float:
        """真实直播延迟 τ(t) = t − 播放位置(t)。"""
        return self.true_latency(t)

    def buffer_at(self, t: float) -> float:
        return self.remaining_play_time(float(t), len(self.p))

    # ------------------------------------------------------------------ 决策与结算
    def decide(self, u: float, k: int, v_idx: int, x: int, state=None):
        assert self.pending is None, '上一块还没结算'
        assert self.m <= self.M, '会话已结束'
        v = SPEEDS[int(v_idx)]
        self.pending = dict(m=self.m, u=float(u), k=int(k), v=float(v), v_idx=int(v_idx), x=int(x),
                            state=None if state is None else [float(s) for s in state])
        if x:
            return self.resolve(u)
        return self.pending

    def resolve(self, t: float):
        """结算 pending 块。播放块：t = 真实下载完成时刻；跳过块：t = u。"""
        pd = self.pending
        assert pd is not None, '没有待结算的块'
        i, u, k, v, x = pd['m'] - 1, pd['u'], pd['k'], pd['v'], pd['x']
        eta = self.eta
        r = u if x else max(float(t), u)
        prev_tau = self.t_buf if i == 0 else self.taus[i - 1]
        if x == 0:
            j = self._last_played_before(i)
            prev_end = (self.p[j] + eta / self.v[j]) if j != -1 else self.t_buf
            p_i, d_i = max(r, prev_end), max(0.0, r - prev_end)
            tau_i = p_i - i * eta
            tau_next = tau_i + d_i - (eta - eta / v)
        else:
            p_i, d_i, tau_i = INF, 0.0, prev_tau
            tau_next = prev_tau - eta
        # 奖励里的卡顿用"上一个播放块"的 d（与 step() 相同）
        jl = self._last_played_before(i)
        last_d = self.d[jl] if jl != -1 else 0.0
        w = self.w

        self.u.append(u); self.r.append(r); self.p.append(p_i); self.d.append(d_i); self.taus.append(tau_i)
        self.k.append(k); self.v.append(v); self.x.append(x)
        if self.reward_mode == 'latency_aware':
            u_next = max(self.g(pd['m'] + 1), r, u + 1e-9)          # 下一块的模型决策时刻
            tau_next = self.true_latency(u_next, i + 1)
            raw = (w['W1'] * k ** 2 / 20.0 if x == 0 else 0.0) - w['W2'] * d_i - w['W_tau'] * tau_next ** 2 - w['W3'] * x
        else:
            raw = (w['W1'] * k ** 2 if x == 0 else 0.0) - w['W2'] * last_d - w['W_tau'] * (tau_next - eta * x) ** 2 - w['W3'] * x
        reward = max(min(raw, 20.0), -20.0)
        size_bits = 0.0 if x else BITRATE_MBPS[k] * 1e6 * eta
        rec = dict(m=pd['m'], g=self.g(pd['m']), u=u, r=r, p=(None if p_i == INF else p_i), d=d_i, tau=tau_i, tau_next=tau_next,
                   k=(0 if x else k), v=(1.0 if x else v), x=x, download_s=(r - u), reward=reward, state=pd['state'])
        if 'nbytes' in pd:
            rec['bytes'] = pd['nbytes']
            rec['thr_mbps'] = (8 * pd['nbytes'] / (r - u) / 1e6) if (not x and r > u) else 0.0
        else:
            rec['thr_mbps'] = (size_bits / (r - u) / 1e6) if (not x and r > u) else 0.0
        self.records.append(rec)
        self.m += 1
        self.pending = None
        return rec

    # ------------------------------------------------------------------ 汇总
    def summary(self) -> dict:
        R = self.records
        if not R:
            return {}
        played = [r for r in R if not r['x']]
        n = len(R)
        taus = [r['tau'] for r in R if math.isfinite(r['tau'])]
        return dict(n_chunks=n,
                    avg_level=float(np.mean([r['k'] for r in played])) if played else 0.0,
                    avg_bitrate_mbps=float(np.mean([BITRATE_MBPS[r['k']] for r in played])) if played else 0.0,
                    avg_tau=float(np.mean(taus)) if taus else 0.0,                      # 与 env.get_average_tau_i 同口径
                    final_tau=float(taus[-1]) if taus else 0.0,
                    avg_state_tau=float(np.mean([r['state'][0] for r in R if r['state']])) if any(r['state'] for r in R) else 0.0,
                    stall_total=float(sum(r['d'] for r in R)),
                    stall_events=int(sum(1 for r in R if r['d'] > 1e-9)),
                    stall_rate=sum(1 for r in R if r['d'] > 1e-9) / n,
                    skip_pct=100.0 * sum(r['x'] for r in R) / n,
                    avg_speed=float(np.mean([r['v'] for r in played])) if played else 1.0,
                    avg_reward=float(np.mean([r['reward'] for r in R])),
                    avg_thr_mbps=float(np.mean([r['thr_mbps'] for r in played])) if played else 0.0)
