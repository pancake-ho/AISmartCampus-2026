"""our_policy.py — 测试平台的决策者。
  proposed : propoesd2nd.py 训练出的 PPO actor（ActorNetworkCombined: 2 → 128 → 256，三个输出头），numpy 推理。
             state = [τ, B]（原始秒数，不归一化，与训练相同）。动作选法：'sample'（与训练代码 select_action 一样按概率抽样，
             用会话种子固定随机数）或 'argmax'（每个头取概率最大）。
  b1       : 论文里的 B1 Buffer-Based ABR：只按缓冲选码率，速度固定 1.0，不跳过。论文没有给阈值，这里是本测试平台的实现选择
             （BBA 式：B ≤ reservoir 选最低档，B ≥ reservoir + cushion 选最高档，中间按码率线性插值取不超过它的最高档；
             默认 reservoir 1 s、cushion 7 s，可用 server.py --b1_reservoir / --b1_cushion 修改）。
  dashjs   : dash.js 自带 ABR（决策在播放器里，服务器只记录它请求了哪一档）。"""
from __future__ import annotations

import os

import numpy as np

from our_timeline import BITRATE_MBPS, SPEEDS

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_SNRS = (25, 30, 35, 40, 45)
ALGOS = ('proposed', 'b1', 'dashjs')


def _relu(x):
    return np.maximum(x, 0.0)


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class ActorPolicy:
    algo = 'proposed'

    def __init__(self, npz_path: str, mode: str = 'sample', seed: int = 0, model_snr: int | None = None):
        if mode not in ('sample', 'argmax'):
            raise ValueError("mode ∈ {'sample', 'argmax'}")
        W = np.load(npz_path)
        self.W = {k: W[k].astype(np.float64) for k in W.files if not k.startswith('__')}
        # 模型训练时用的状态 τ 定义和奖励（tools/convert_pth.py 写进 npz；没有就是旧模型：code / original）
        self.tau_state = str(W['__tau_state__']) if '__tau_state__' in W.files else 'code'
        self.reward_mode = str(W['__reward_mode__']) if '__reward_mode__' in W.files else 'original'
        self.mode, self.seed, self.model_snr, self.path = mode, int(seed), model_snr, npz_path
        self.rng = np.random.default_rng(self.seed)

    def probs(self, state):
        W = self.W
        h = _relu(W['base.0.weight'] @ np.asarray(state, np.float64) + W['base.0.bias'])
        h = _relu(W['base.2.weight'] @ h + W['base.2.bias'])
        out = []
        for head in ('quality_head', 'speed_head', 'skip_head'):
            z = _relu(W[f'{head}.0.weight'] @ h + W[f'{head}.0.bias'])
            out.append(_softmax(W[f'{head}.2.weight'] @ z + W[f'{head}.2.bias']))
        return out

    def act(self, state) -> dict:
        pq, pv, px = self.probs(state)
        if self.mode == 'argmax':
            q, v, x = int(pq.argmax()), int(pv.argmax()), int(px.argmax())
        else:                                     # 三个头各自独立抽样，与 Categorical(...).sample() 相同
            q, v, x = int(self.rng.choice(20, p=pq)), int(self.rng.choice(3, p=pv)), int(self.rng.choice(2, p=px))
        return dict(k=q + 1, v=SPEEDS[v], v_idx=v, x=x, probs=dict(quality=pq.round(4).tolist(), speed=pv.round(4).tolist(), skip=px.round(4).tolist()))

    @property
    def info(self) -> dict:
        return dict(algo=self.algo, ckpt=os.path.basename(self.path), model_snr=self.model_snr, mode=self.mode, seed=self.seed,
                    state='[tau, B]', tau_state=self.tau_state, reward_mode=self.reward_mode, speeds=list(SPEEDS))


class BufferBasedPolicy:
    algo = 'b1'
    RESERVOIR_S, CUSHION_S = 1.0, 7.0

    def __init__(self, reservoir_s=None, cushion_s=None):
        self.reservoir_s = self.RESERVOIR_S if reservoir_s is None else reservoir_s
        self.cushion_s = self.CUSHION_S if cushion_s is None else cushion_s

    def act(self, state) -> dict:
        B = float(state[1])
        lo, hi = BITRATE_MBPS[1], BITRATE_MBPS[20]
        if B <= self.reservoir_s:
            target = lo
        elif B >= self.reservoir_s + self.cushion_s:
            target = hi
        else:
            target = lo + (B - self.reservoir_s) / self.cushion_s * (hi - lo)
        k = max(k for k in range(1, 21) if BITRATE_MBPS[k] <= target + 1e-12)
        return dict(k=k, v=1.0, v_idx=1, x=0)

    @property
    def info(self) -> dict:
        return dict(algo=self.algo, ckpt=f'B1 buffer-based (reservoir {self.reservoir_s:g} s, cushion {self.cushion_s:g} s)', speeds=[1.0])


class DashjsPolicy:
    """dash.js 自带 ABR：服务器不决策，只记录播放器请求的档位（速度 1.0，不跳过）。"""
    algo = 'dashjs'

    def act(self, state) -> dict:
        return None

    @property
    def info(self) -> dict:
        return dict(algo=self.algo, ckpt='dash.js 4.7.4 default ABR (throughput + BOLA rules)', speeds=[1.0])


def load_policy(algo: str, model_snr: int, mode: str = 'sample', seed: int = 0,
                models_dir: str | os.PathLike | None = None, *, b1_reservoir=None, b1_cushion=None):
    algo = str(algo).lower()
    if algo == 'proposed':
        if int(model_snr) not in MODEL_SNRS:
            raise ValueError(f'model_snr ∈ {MODEL_SNRS}')
        p = os.path.join(models_dir or os.path.join(HERE, 'models_tautrue'), f'actor_snr{int(model_snr)}.npz')
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        return ActorPolicy(p, mode=mode, seed=seed, model_snr=int(model_snr))
    if algo == 'b1':
        return BufferBasedPolicy(b1_reservoir, b1_cushion)
    if algo == 'dashjs':
        return DashjsPolicy()
    raise ValueError(f'algo ∈ {ALGOS}')
