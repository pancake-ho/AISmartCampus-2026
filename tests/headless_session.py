"""tests/headless_session.py — 不开浏览器，模仿 dash.js 的请求节奏跑一个真实时间的会话，并与"同一信道、同一策略"的离线仿真逐块比较。
客户端做的事：/api/decide → 请求决策档位的分片（服务器按信道速率慢慢发）→ 收完立即再 /api/decide … 直到会话结束。
离线仿真：同一个 channel.Channel（同 seed、同参数）+ 同一个 OurTimeline + 同一个策略，下载时间按信道速率对实际文件字节数积分。
建议用 --action_mode argmax 比较（抽样模式下两边的随机数消耗顺序可能不同）。
用法:  python3 tests/headless_session.py --launch --content content_short --chunks 30 --snr 35 --action_mode argmax
       python3 tests/headless_session.py --url http://127.0.0.1:8080 --snr 25 --algo b1        (服务器已在运行)"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from channel import Channel, ChannelParams          # noqa: E402
from our_policy import load_policy                  # noqa: E402
from our_timeline import OurTimeline                # noqa: E402
import server as S                                  # noqa: E402  (只用常量)


def http(url, body=None, timeout=120):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'} if body is not None else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def simulate(sizes, snr, seed, model_snr, mode, policy_seed, viewers, M, algo, models_dir=None):
    ch = Channel(S.DISTANCE_M, ChannelParams(bandwidth_hz=S.BANDWIDTH_HZ, transmit_snr_db=float(snr), shadow_hold_s=S.SHADOW_S, fading_hold_s=S.FADING_S), seed=seed, user_id=0)
    pol = load_policy(algo, model_snr, mode=mode, seed=policy_seed, models_dir=models_dir)
    tl = OurTimeline(eta=S.ETA, t_buf=S.T_BUF, num_chunks=M, tau_mode=getattr(pol, 'tau_state', 'true'), reward_mode=getattr(pol, 'reward_mode', 'latency_aware'))
    while tl.m <= M:
        u = tl.decision_time(0.0)
        s = tl.state_raw(u)
        a = pol.act(s)
        if a['x']:
            tl.decide(u, a['k'], a['v_idx'], 1, s)
            continue
        m = tl.m
        tl.decide(u, a['k'], a['v_idx'], 0, s)
        nbytes = int(sizes[str(a['k'])][m - 1])
        t, bits = max(u, tl.g(m)), 8.0 * nbytes
        while bits > 1e-9:
            rate = ch.rate(t) / viewers
            nxt = ch.next_change_time(t)
            if rate * (nxt - t) >= bits:
                t += bits / rate
                bits = 0.0
            else:
                bits -= rate * (nxt - t)
                t = nxt
        tl.pending['nbytes'] = nbytes
        tl.resolve(t)
    return tl


def run_session(base, args):
    r = json.loads(http(base + '/api/start', dict(algo=args.algo, snr=args.snr, model=args.model, action_mode=args.action_mode, viewers=args.viewers,
                                                 channel_seed=args.seed, policy_seed=args.policy_seed, n_runs=1)))
    if 'error' in r:
        sys.exit('start failed: ' + r['error'])
    sid, T0 = r['session'], r['T0']
    print(f"session {sid}  M={r['M']}  T0 in {T0 - time.time():.1f} s", flush=True)
    N, n_req = 0, 0
    while True:
        d = json.loads(http(base + '/api/decide', dict(tag='headless')))
        if d.get('done'):
            break
        k = d['k'] if d.get('k') else 11
        N += 1
        while True:
            try:
                http(f"{base}/live/chunk-{k - 1}-{N}.m4s", timeout=300); n_req += 1
                break
            except urllib.error.HTTPError as e:
                if e.code == 404 and b'finished' in e.read():
                    break
                raise
        st = json.loads(http(base + '/api/status'))
        if st.get('done'):
            break
    out = json.loads(http(base + f'/api/stop?session={sid}'))
    return out, n_req


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default=None); ap.add_argument('--launch', action='store_true')
    ap.add_argument('--content', default=os.path.join(ROOT, 'content')); ap.add_argument('--chunks', type=int, default=300)
    ap.add_argument('--algo', default='proposed'); ap.add_argument('--snr', type=int, default=35); ap.add_argument('--model', default='matched')
    ap.add_argument('--action_mode', default='argmax'); ap.add_argument('--viewers', type=int, default=1)
    ap.add_argument('--seed', type=int, default=10000); ap.add_argument('--policy_seed', type=int, default=0)
    ap.add_argument('--models', default=os.path.join(ROOT, 'models_tautrue'))
    a = ap.parse_args()
    proc = None
    if a.launch:
        s = socket.socket(); s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]; s.close()
        runs = os.path.join(ROOT, 'runs_headless')
        proc = subprocess.Popen([sys.executable, os.path.join(ROOT, 'server.py'), '--bind', '127.0.0.1', '--port', str(port), '--content', a.content, '--models', a.models,
                                 '--chunks', str(a.chunks), '--runs', runs], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(proc.stdout.readline().strip()); print(proc.stdout.readline().strip())
        a.url = f'http://127.0.0.1:{port}'
    try:
        out, n_req = run_session(a.url.rstrip('/'), a)
    finally:
        if proc:
            proc.terminate()
    M = out['M']
    sizes = json.load(open(os.path.join(a.content, 'sizes.json')))
    model_snr = out.get('model_snr') or a.snr
    sim = simulate(sizes, a.snr, a.seed, model_snr, a.action_mode, a.policy_seed, a.viewers, M, a.algo, a.models)
    tb, sm = out['model'], sim.summary()
    keys = ('n_chunks', 'avg_level', 'avg_bitrate_mbps', 'avg_tau', 'final_tau', 'stall_total', 'stall_events', 'skip_pct', 'avg_speed', 'avg_reward')
    print(f"{'':10s}" + ''.join(f'{k:>16s}' for k in keys))
    for name, row in (('testbed', tb), ('simulator', sm)):
        print(f'{name:10s}' + ''.join(f'{row.get(k, float("nan")):16.3f}' for k in keys))
    recs = out['records']
    same = sum(1 for x, y in zip(recs, sim.records) if (x['k'], x['v'], x['x']) == (y['k'], y['v'], y['x']))
    dr = [x['r'] - y['r'] for x, y in zip(recs, sim.records)]
    print(f"same (level, speed, skip) in {same}/{len(recs)} chunks;  completion time testbed − simulator: mean {sum(dr) / len(dr) * 1000:.0f} ms, max {max(map(abs, dr)) * 1000:.0f} ms")
    print(f"requests {n_req}, quality mismatch {out['quality_mismatch']}, no-decision requests {out['no_tentative']}, decide calls {out['decide_calls']}")
    for root in (os.path.join(ROOT, 'runs_headless'), os.path.join(ROOT, 'runs')):
        d = os.path.join(root, out['session'])
        if os.path.isdir(d):
            json.dump(dict(testbed=tb, simulator=sm, same_actions=same, n=len(recs)), open(os.path.join(d, 'headless_vs_sim.json'), 'w'), indent=1)
            print('saved', os.path.join(d, 'headless_vs_sim.json'))
            break


if __name__ == '__main__':
    main()
