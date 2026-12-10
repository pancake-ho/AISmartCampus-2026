"""tests/verify_timeline.py — our_timeline.OurTimeline 与 propoesd2nd.py 的 VideoStreamingEnvCombined 逐块对照。
做法：让原环境用自己的信道和随机动作跑完整回合，记下每块的完成时刻；再把同样的动作和完成时刻喂给 OurTimeline，
逐块比较 状态 [τ, B]、u、p、d、tau、奖励。全部一致才算通过。不需要 torch（只取出原文件里的环境类）。
用法: python3 tests/verify_timeline.py [--env reference/propoesd2nd.py] [--episodes 30]"""
import argparse, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from our_timeline import OurTimeline, TRAIN_WEIGHTS

ap = argparse.ArgumentParser()
ap.add_argument('--env', default=os.path.join(ROOT, 'reference', 'propoesd2nd.py'))
ap.add_argument('--episodes', type=int, default=30)
ap.add_argument('--chunks', type=int, default=300)
ap.add_argument('--tau', default='code', choices=['code', 'true'], help='true 需要 --env 指向 propoesd2nd_tau.py')
ap.add_argument('--reward', default='original', choices=['original', 'latency_aware'])
a = ap.parse_args()
src = open(a.env, encoding='utf-8').read()
ns = {'np': np}
start = src.index('# =====') if (a.tau != 'code' or a.reward != 'original') else src.index('class DynamicChannelModel')
exec(src[start:src.index('# --- Constants ---')], ns)
extra = {} if (a.tau == 'code' and a.reward == 'original') else dict(tau_state=a.tau, reward_mode=a.reward)
Env = ns['VideoStreamingEnvCombined']

worst = dict(state=0.0, u=0.0, p=0.0, d=0.0, tau=0.0, reward=0.0)
n_steps = n_skip = 0
for ep in range(a.episodes):
    np.random.seed(1000 + ep); rng = np.random.default_rng(ep)
    snr = [25, 30, 35, 40, 45][ep % 5]
    env = Env(num_chunks=a.chunks, gamma_dB=snr, W1=TRAIN_WEIGHTS['W1'], W2=TRAIN_WEIGHTS['W2'], W3=TRAIN_WEIGHTS['W3'], W_tau=TRAIN_WEIGHTS['W_tau'], **extra)
    s_env = env.reset()
    tl = OurTimeline(eta=env.t_i, t_buf=env.t_buffer, num_chunks=a.chunks, tau_mode=a.tau, reward_mode=a.reward)
    skip_p = [0.0, 0.05, 0.2][ep % 3]
    for i in range(a.chunks):
        u = tl.decision_time(0.0)
        s_tl = tl.state_raw(u)
        worst['state'] = max(worst['state'], float(np.max(np.abs(s_tl - s_env))))
        k, v_idx, x = int(rng.integers(1, 21)), int(rng.integers(0, 3)), int(rng.random() < skip_p)
        s_env, reward, done, _ = env.step((k, v_idx, x))
        worst['u'] = max(worst['u'], abs(env.u_i[i] - u))
        tl.decide(u, k, v_idx, x, s_tl)
        if not x:
            tl.pending['nbytes'] = int(env.bitrate_map[k] * 1e6 * env.t_i / 8)
            tl.resolve(env.actual_completion_times[i])
        rec = tl.records[-1]
        n_steps += 1; n_skip += x
        if env.p_i[i] != float('inf'):
            worst['p'] = max(worst['p'], abs(env.p_i[i] - rec['p']))
        worst['d'] = max(worst['d'], abs(env.d_i[i] - rec['d']))
        if np.isfinite(env.tau_i[i]):
            worst['tau'] = max(worst['tau'], abs(env.tau_i[i] - rec['tau']))
        worst['reward'] = max(worst['reward'], abs(reward - rec['reward']))
        if done: break
print(f'[tau {a.tau}, reward {a.reward}] {a.episodes} episodes, {n_steps} chunks ({n_skip} skipped): max |difference| ' + ', '.join(f'{k} {v:.2e}' for k, v in worst.items()))
ok = worst['state'] < 1e-5 and all(worst[k] < 1e-9 for k in ('u', 'p', 'd', 'tau')) and worst['reward'] < 1e-6
print('PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
