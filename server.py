"""server.py — 我们的直播测试平台（照朋友的 testbed/server.py 改写，2026-10-23）。
策略 = propoesd2nd.py 训练出的 PPO actor（状态 [τ, B]，20 档码率、0.9/1.0/1.1 倍速、跳过）。

一个进程包办全部（Python 标准库 + numpy）：
  · GET  /                        控制页：选算法、信道 SNR、模型、动作选法、同时观看人数、次数 → 开始
  · GET  /player                  dash.js 4.7.4 播放页：每段写入缓冲后同步调用 /api/decide，再用 setQualityFor 设码率；按段设速度；记录事件
  · POST /api/start {algo, snr, model, action_mode, viewers, channel_seed, policy_seed, n_runs}
        algo ∈ {proposed, b1, dashjs}；snr = 25|30|35|40|45 | "all" | [列表]；model = "matched"（与信道 SNR 相同）| 25…45；
        action_mode ∈ {sample, argmax}；viewers ≥ 1（容量平均分给 N 个观看者）
  · GET  /live/live.mpd           动态 MPD（availabilityStartTime = T0，UTCTiming → /api/time）
  · GET  /live/chunk-<id>-<N>.m4s 把模型当前的第 m 块按信道速率 rate(t)/viewers 一点点发出去（N 只用于记录；跳过后内容编号超前，
                                   SourceBuffer 留下 η 秒空洞，dash.js 跳过空洞 = skip）
  · POST /api/decide              策略决策（播放：暂定，分片请求到达时确定；跳过：立即确定并进入下一块）
  · GET  /api/status, /api/batch, /api/stop, POST /api/log, GET /api/time   同朋友的版本
信道 = 训练代码 DynamicChannelModel 的参数：W 1 MHz、d 20 m、路径损耗指数 2、阴影 4 dB，阴影和衰落都每 2 s 重新抽一次
     （用朋友的 channel.Channel 类实现：distance 20, shadow_hold 2 s, fading_hold 2 s；平均容量与训练环境一致）。
模型时间线 = our_timeline.OurTimeline（propoesd2nd.py 的同一套公式，tests/verify_timeline.py 逐块对照通过）。
运行:  python3 server.py [--port 8080] [--bind 0.0.0.0] [--content content] [--models models] [--runs runs] [--chunks 300]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import socket
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'code'))
from channel import Channel, ChannelParams          # noqa: E402
from our_policy import ALGOS, MODEL_SNRS, load_policy   # noqa: E402
from our_timeline import OurTimeline                # noqa: E402

ETA, T_BUF, DISTANCE_M, BANDWIDTH_HZ, FADING_S, SHADOW_S = 2.0, 4.0, 20.0, 1e6, 2.0, 2.0    # 训练信道 (propoesd2nd.py DynamicChannelModel)
START_DELAY = 1.0          # T0 = 시작 요청 + 1 s
TICK = 0.01                # 페이싱 틱 [s]
M_SESSION = 300            # 一个会话 = 300 块（= 训练的一个回合）；--chunks 或内容分片数更少时取小者
CHAIN_DELAY = 3.0          # 배치의 다음 run: T0 = 직전 run 의 /api/stop + 3 s (플레이어가 새 세션을 감지해 reload 하는 시간; g_1 = T0 + 2 s 전에 첫 결정이 오도록)
N_RUNS_CHOICES = (1, 5, 10, 15, 20)
SNRS = MODEL_SNRS          # 25, 30, 35, 40, 45 dB


def iso_utc(t: float | None = None) -> str:
    return dt.datetime.fromtimestamp(time.time() if t is None else t, dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z'


class Session:
    def __init__(self, cfg, snr: int, channel_seed: int, policy_seed: int, algo: str = 'proposed', *, run_dir: str | None = None,
                 run_idx: int = 1, n_runs: int = 1, batch_id: str | None = None, start_delay: float = START_DELAY, run_label: str = '',
                 model_snr: int | None = None, action_mode: str = 'sample', viewers: int = 1):
        self.cfg = cfg
        self.algo = str(algo).lower()
        if self.algo not in ALGOS:
            raise ValueError(f"algo ∈ {ALGOS}")
        self.snr, self.channel_seed, self.policy_seed = int(snr), int(channel_seed), int(policy_seed)
        self.model_snr = int(model_snr) if model_snr else self.snr
        self.action_mode, self.viewers = str(action_mode), max(1, int(viewers))
        self.run_idx, self.n_runs, self.batch_id, self.run_label = int(run_idx), int(n_runs), batch_id, str(run_label)
        self.T0 = time.time() + float(start_delay)
        tag = f'_m{self.model_snr}' if (self.algo == 'proposed' and self.model_snr != self.snr) else ''
        self.id = (dt.datetime.now().strftime('%Y%m%d_%H%M%S') + f'_{self.algo}{tag}_snr{self.snr}' + (f'_v{self.viewers}' if self.viewers > 1 else '')
                   + f'_ch{self.channel_seed}_pol{self.policy_seed}')
        self.dir = os.path.join(run_dir or cfg.runs, self.id); os.makedirs(self.dir, exist_ok=True)
        self.channel = Channel(DISTANCE_M, ChannelParams(bandwidth_hz=BANDWIDTH_HZ, transmit_snr_db=float(self.snr), shadow_hold_s=SHADOW_S, fading_hold_s=FADING_S),
                               seed=self.channel_seed, user_id=0)
        self.policy = load_policy(self.algo, self.model_snr, mode=self.action_mode, seed=self.policy_seed, models_dir=cfg.policies)
        self.M = cfg.M
        # 模型训练时的 τ 定义（旧模型 code，propoesd2nd_tau.py 的新模型 true）；基线的 τ 只用于记录，取真实延迟
        self.tau_mode = getattr(self.policy, 'tau_state', 'true')
        self.reward_mode = getattr(self.policy, 'reward_mode', 'latency_aware')
        self.model = OurTimeline(eta=ETA, t_buf=T_BUF, num_chunks=self.M, tau_mode=self.tau_mode, reward_mode=self.reward_mode)
        self.link = threading.Lock()                 # 单一链路：媒体传输串行
        self.lock = threading.RLock()                # 模型状态
        self.cv = threading.Condition(self.lock)     # 等待 pending 块结算的 decide 用
        self.tentative = None                        # 暂定决策（播放）：dict(m, u, k, v, v_idx, x, state, t_wall)
        self.served = {}                             # dash.js 分片号 N → dict(m, id, k, v, u)
        self.last_N = 0
        self.decisions = []                          # 确定的决策（含跳过）
        self.mismatch = 0
        self.n_no_tentative = 0                      # 没有先决策就到达的分片请求
        self.n_decide_calls = 0
        self.ev = open(os.path.join(self.dir, 'client_events.jsonl'), 'a')
        self.srv = open(os.path.join(self.dir, 'server_events.jsonl'), 'a')
        self.started_wall = time.time()
        self.stopped = False
        self._summary = None
        self.log_srv(dict(type='session_start', T0=self.T0, T0_iso=iso_utc(self.T0), snr=self.snr, model_snr=self.model_snr, viewers=self.viewers,
                          action_mode=self.action_mode, channel_seed=self.channel_seed, algo=self.algo, M=self.M, tau_mode=self.tau_mode, reward_mode=self.reward_mode,
                          channel=dict(distance_m=DISTANCE_M, bandwidth_hz=BANDWIDTH_HZ, shadow_hold_s=SHADOW_S, fading_hold_s=FADING_S),
                          run_idx=self.run_idx, n_runs=self.n_runs, batch_id=self.batch_id, policy=self.policy.info))

    # ------------------------------------------------------------------ 시간
    def rel(self, t: float | None = None) -> float:
        return (time.time() if t is None else t) - self.T0

    def rate_bps(self, t_rel: float) -> float:
        return self.channel.rate(max(t_rel, 0.0)) / self.viewers      # N 个观看者平均分享容量

    def log_srv(self, d: dict):
        d = dict(t_rel=round(self.rel(), 4), **d)
        self.srv.write(json.dumps(d) + '\n'); self.srv.flush()

    # ------------------------------------------------------------------ 결정
    def decide(self, N: int | None, quality_idx: int | None) -> dict:
        """策略决策。跳过则立即确定并进入下一块，播放决策返回暂定结果（分片请求到达时确定）。dash.js 模式不在这里决策。"""
        with self.lock:
            if self.model.pending is not None:       # 客户端的"分片写入"可能比服务器结算先到 → 等正在传的块结算完
                t_w = time.time()
                while self.model.pending is not None and time.time() - t_w < 5.0:
                    self.cv.wait(0.05)
                self.log_srv(dict(type='decide_waited', m=self.model.m, wait_s=round(time.time() - t_w, 4), still_pending=self.model.pending is not None))
            if self.model.m > self.M:
                return dict(done=True, m=self.model.m, k=20, v=1.0, x=0, skipped=[])
            if self.algo == 'dashjs':
                return dict(done=False, m=self.model.m, k=None, v=1.0, x=0, skipped=[], passive=True)
            skipped = []
            while True:
                m = self.model.m
                now = self.rel()
                u = self.model.decision_time(now)    # u = max{g_m, r_prev, now}
                self.n_decide_calls += 1
                s = self.model.state_raw(u)
                a = self.policy.act(s)
                if a['x']:
                    rec = self.model.decide(u, a['k'], a['v_idx'], 1, s)
                    self.tentative = None
                    d = dict(type='skip', m=m, u=u, tau=rec['tau'], state=[float(v) for v in s], probs=a.get('probs'))
                    self.decisions.append(d); self.log_srv(d); skipped.append(m)
                    if self.model.m > self.M:
                        return dict(done=True, m=self.model.m, k=20, v=1.0, x=1, skipped=skipped)
                    continue
                self.tentative = dict(m=m, u=u, k=a['k'], v=a['v'], v_idx=a['v_idx'], x=0, state=[float(v) for v in s], probs=a.get('probs'), t_wall=time.time())
                return dict(done=False, m=m, k=a['k'], v=a['v'], x=0, skipped=skipped, N=N, media_start=(m - 1) * ETA, u=u,
                            tau_state=float(s[0]), B=float(s[1]))

    # ------------------------------------------------------------------ 미디어 세그먼트
    def media_for_request(self, rep_id: int, N: int):
        """dash.js 의 요청 (표현 id, 번호 N) → (서빙할 파일 경로, 모델 chunk m, 새 chunk 인지).  재요청(N 이미 서빙) 은 같은 콘텐츠를 다시 준다."""
        with self.lock:
            if N in self.served:
                sv = self.served[N]
                return self._path(rep_id, sv['m']), sv['m'], False
            if self.model.m > self.M:
                return None, None, False
            k_req = rep_id + 1
            now = self.rel()
            t = self.tentative
            if self.algo == 'dashjs':                 # dash.js 自己选码率：服务器只记录它请求的档位（速度 1.0，不跳过）
                u = self.model.decision_time(now)
                s = self.model.state_raw(u)
                t = dict(m=self.model.m, u=u, k=k_req, v=1.0, v_idx=1, x=0, state=[float(v) for v in s])
            elif t is None or t['m'] != self.model.m:
                u = self.model.decision_time(now)
                s = self.model.state_raw(u)
                a = self.policy.act(s)
                self.n_no_tentative += 1
                self.log_srv(dict(type='no_tentative', m=self.model.m, N=N, policy_k=a['k'], policy_x=a['x'], req_k=k_req))
                t = dict(m=self.model.m, u=u, k=(a['k'] if not a['x'] else k_req), v=(a['v'] if not a['x'] else 1.0),
                         v_idx=(a['v_idx'] if not a['x'] else 1), x=0, state=[float(v) for v in s])
            if t['k'] != k_req:                       # dash.js 가 결정과 다른 표현을 요청 → 요청한 표현으로 서빙·기록 (init 세그먼트 정합 때문)
                self.mismatch += 1
                self.log_srv(dict(type='quality_mismatch', m=t['m'], decided_k=t['k'], requested_k=k_req, N=N))
                t['k'] = k_req
            m = t['m']
            u = t['u']
            if self.model.pending is not None:            # 정상이라면 링크 lock 덕분에 올 수 없는 상태 — 방어적으로 해제하고 기록
                self.log_srv(dict(type='pending_stale', m=self.model.pending['m'], new_m=m)); self.model.pending = None
            self.model.decide(u, t['k'], t['v_idx'], 0, t['state'])
            self.tentative = None
            self.served[N] = dict(m=m, id=rep_id, k=t['k'], v=t['v'], u=u)
            self.last_N = max(self.last_N, N)
            d = dict(type='play', m=m, N=N, u=u, k=t['k'], v=t['v'], req_delay=round(now - u, 4), state=t['state'], probs=t.get('probs'))   # req_delay: 결정 u 뒤 실제 요청까지 (dash.js 가용 폴링 지연)
            self.decisions.append(d); self.log_srv(d)
            return self._path(rep_id, m), m, True

    def _path(self, rep_id: int, m: int) -> str:
        return os.path.join(self.cfg.content, 'live', f'chunk-{rep_id}-{m:05d}.m4s')

    def abort_media(self, m: int):
        """클라이언트가 전송 중 끊음(seek 등): pending 을 해제하고 같은 chunk 를 다시 결정할 수 있게 한다 (모델에는 기록하지 않음)."""
        with self.lock:
            p = self.model.pending
            if p is not None and p['m'] == m:
                self.model.pending = None
                for N, sv in list(self.served.items()):
                    if sv['m'] == m:
                        del self.served[N]
                self.log_srv(dict(type='pending_cleared', m=m))
            self.cv.notify_all()

    def resolve_media(self, m: int, t_rel: float, nbytes: int, t_start: float):
        with self.lock:
            p = self.model.pending
            if p is None or p['m'] != m:
                self.log_srv(dict(type='resolve_orphan', m=m)); self.cv.notify_all(); return
            self.model.pending['nbytes'] = int(nbytes)
            rec = self.model.resolve(t_rel)
            self.log_srv(dict(type='resolved', m=m, r=rec['r'], p=rec['p'], d=rec['d'], tau=rec['tau'], reward=rec['reward'], bytes=nbytes,
                              thr_mbps=rec['thr_mbps'], send_s=t_rel - t_start))
            self.cv.notify_all()

    # ------------------------------------------------------------------ 상태·요약
    def status(self) -> dict:
        with self.lock:
            mt = self.model
            now = self.rel()
            last = self.decisions[-1] if self.decisions else None
            return dict(session=self.id, algo=self.algo, snr=self.snr, model_snr=self.model_snr, viewers=self.viewers, action_mode=self.action_mode, tau_mode=self.tau_mode,
                        run_idx=self.run_idx, n_runs=self.n_runs, run_label=self.run_label, batch_id=self.batch_id, T0=self.T0, t_rel=now, m=mt.m, M=self.M,
                        bandwidths=[r['bandwidth'] for r in self.cfg.manifest['representations']],
                        tau_true=mt.tau(now), tau_state=(mt.state_tau(now) if mt.m <= self.M else None), B=mt.buffer_at(now),
                        rate_mbps=self.rate_bps(now) / 1e6, last=last, n_decisions=len(self.decisions), summary=mt.summary(), mismatch=self.mismatch,
                        no_tentative=self.n_no_tentative, decide_calls=self.n_decide_calls,
                        done=mt.m > self.M, stopped=self.stopped, policy=self.policy.info['ckpt'])

    def stop(self) -> tuple[dict, bool]:
        """요약 저장.  (summary, fresh) — 이미 멈춘 세션이면 저장해 둔 요약을 돌려주고 fresh=False (중복 /api/stop 이 배치를 두 번 진행시키지 않도록)."""
        with self.lock:
            if self.stopped:
                return self._summary, False
            summ = dict(session=self.id, algo=self.algo, snr=self.snr, model_snr=self.model_snr, viewers=self.viewers, action_mode=self.action_mode,
                        tau_mode=self.tau_mode, reward_mode=self.reward_mode,
                        channel_seed=self.channel_seed, policy_seed=self.policy_seed, run_idx=self.run_idx, n_runs=self.n_runs, M=self.M,
                        run_label=self.run_label, batch_id=self.batch_id, content=os.path.basename(self.cfg.content.rstrip('/')), policy=self.policy.info, T0=self.T0, T0_iso=iso_utc(self.T0),
                        channel=dict(distance_m=DISTANCE_M, bandwidth_hz=BANDWIDTH_HZ, shadow_hold_s=SHADOW_S, fading_hold_s=FADING_S),
                        player=None, complete=self.model.m > self.M,
                        model=self.model.summary(), n_decisions=len(self.decisions), quality_mismatch=self.mismatch, no_tentative=self.n_no_tentative,
                        decide_calls=self.n_decide_calls, records=self.model.records)
            self.ev.flush()
            summ['player'] = player_stats(self.dir)
            json.dump(summ, open(os.path.join(self.dir, 'summary.json'), 'w'), indent=1)
            self.ev.flush(); self.srv.flush()
            self.stopped = True
            self._summary = summ
            return summ, True


def player_stats(sess_dir: str) -> dict | None:
    """client_events.jsonl (플레이어 실측) 의 요약: stall 횟수·시간, dash.js live latency 평균, seek(gap jump) 횟수.  파일이 없으면 None."""
    f = os.path.join(sess_dir, 'client_events.jsonl')
    if not os.path.exists(f):
        return None
    ev = []
    for line in open(f):
        try:
            ev.append(json.loads(line))
        except ValueError:
            pass
    if not ev:                                   # 파일은 세션 시작 때 열리므로 비어 있을 수 있다 (headless) → 플레이어 실측 없음
        return None
    lat = [e['lat'] for e in ev if e.get('type') == 'sample' and isinstance(e.get('lat'), (int, float)) and e['lat'] == e['lat'] and e['lat'] > 0]
    own = [e['lat_own'] for e in ev if e.get('type') == 'sample' and isinstance(e.get('lat_own'), (int, float))]
    stalls = [e for e in ev if e.get('type') == 'stall_end']
    return dict(n_events=len(ev), stalls=len(stalls), stall_s=float(sum(e.get('dur', 0.0) for e in stalls)), lat_mean=(sum(lat) / len(lat)) if lat else None,
                lat_last=(lat[-1] if lat else None), lat_own_mean=(sum(own) / len(own)) if own else None,
                seeks=sum(1 for e in ev if e.get('type') == 'seeked'))


BATCH_KEYS = ('avg_level', 'avg_bitrate_mbps', 'avg_tau', 'final_tau', 'stall_total', 'stall_rate', 'skip_pct', 'avg_speed', 'avg_reward')


class Batch:
    """한 번의 Start = SNR 목록 × n_runs 개 세션.  SNR 순서대로, SNR 마다 채널 seed seed0, seed0+1, … (같은 seed 집합을 모든 SNR 에).  다음 세션은 /api/stop 처리 중에 서버가 만든다 (10-09; 10-16 다중 SNR)."""

    def __init__(self, cfg, algo: str, snrs, seed0: int, policy_seed: int, n_runs: int, model: str | int = 'matched', action_mode: str = 'sample', viewers: int = 1):
        snrs = [int(x) for x in (snrs if isinstance(snrs, (list, tuple)) else [snrs])]
        if not snrs or any(x not in SNRS for x in snrs) or len(set(snrs)) != len(snrs):
            raise ValueError(f"snr ∈ {SNRS} (중복 없이)")
        if int(n_runs) not in N_RUNS_CHOICES:
            raise ValueError(f"n_runs ∈ {N_RUNS_CHOICES}")
        self.cfg, self.algo, self.snrs, self.seed0, self.policy_seed, self.n_runs = cfg, str(algo).lower(), snrs, int(seed0), int(policy_seed), int(n_runs)
        if str(model) != 'matched' and int(model) not in MODEL_SNRS:
            raise ValueError(f"model ∈ matched | {MODEL_SNRS}")
        if action_mode not in ('sample', 'argmax'):
            raise ValueError("action_mode ∈ {sample, argmax}")
        self.model_choice, self.action_mode, self.viewers = ('matched' if str(model) == 'matched' else int(model)), action_mode, max(1, int(viewers))
        self.n_total = len(self.snrs) * self.n_runs
        self.id = dt.datetime.now().strftime('%Y%m%d_%H%M%S') + f"_{self.algo}_snr{'-'.join(map(str, self.snrs))}" + (f'_v{self.viewers}' if self.viewers > 1 else '') + f"_x{self.n_runs}"
        self.dir = os.path.join(cfg.runs, self.id) if self.n_total > 1 else cfg.runs      # 세션 1개면 종전처럼 runs/<session>/ (batch.json 없음)
        self.i_started = 0
        self.runs = []
        self.aborted = False
        self.current = None
        self.created = time.time()
        if self.n_total > 1:
            os.makedirs(self.dir, exist_ok=True)

    @property
    def snr(self):
        return self.snrs[0] if len(self.snrs) == 1 else None      # 단일 SNR 배치 호환용

    def plan(self, i: int):
        """0-based 전체 run 번호 → (snr, 채널 seed, SNR 안에서의 run 번호 1..n_runs)."""
        return self.snrs[i // self.n_runs], self.seed0 + (i % self.n_runs), (i % self.n_runs) + 1

    @property
    def done(self) -> bool:
        return self.aborted or len(self.runs) >= self.n_total

    def start_next(self, start_delay: float) -> Session:
        assert not self.done and self.i_started < self.n_total, (self.i_started, len(self.runs), self.aborted)
        snr, seed, j = self.plan(self.i_started)
        self.i_started += 1
        label = (f"{snr} dB run {j}/{self.n_runs} ({self.i_started}/{self.n_total})" if len(self.snrs) > 1 else f"run {j}/{self.n_runs}")
        s = Session(self.cfg, snr, seed, self.policy_seed, self.algo, run_dir=self.dir, run_idx=self.i_started, n_runs=self.n_total,
                    batch_id=self.id, start_delay=start_delay, run_label=label,
                    model_snr=(None if self.model_choice == 'matched' else self.model_choice), action_mode=self.action_mode, viewers=self.viewers)
        self.current = s
        self.write()
        return s

    def record(self, sess: Session, summ: dict):
        mo = summ['model'] or {}
        snr, seed, j = self.plan(sess.run_idx - 1)
        row = dict(run=sess.run_idx, snr=sess.snr, run_in_snr=j, channel_seed=sess.channel_seed, session=sess.id, dir=sess.dir, complete=bool(summ.get('complete')), n_chunks=int(mo.get('n_chunks', 0)))
        row.update({k: mo.get(k) for k in BATCH_KEYS})
        row['player'] = summ.get('player') or player_stats(sess.dir)
        self.runs.append(row)
        self.write()

    @staticmethod
    def _agg(rows):
        mean, std = dict(n=len(rows)), dict(n=len(rows))
        for k in BATCH_KEYS:
            v = [float(r[k]) for r in rows if r.get(k) is not None]
            mean[k] = (sum(v) / len(v)) if v else None
            std[k] = (sum((x - mean[k]) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0
        return mean, std

    def stats(self):
        rows = [r for r in self.runs if r['complete']]
        mean, std = self._agg(rows)
        per_snr = {}
        for snr in self.snrs:
            m_, s_ = self._agg([r for r in rows if r['snr'] == snr])
            per_snr[str(snr)] = dict(mean=m_, std=s_)
        return mean, std, per_snr

    def status(self) -> dict:
        mean, std, per_snr = self.stats()
        return dict(id=self.id, algo=self.algo, snr=self.snr, snrs=self.snrs, model=self.model_choice, action_mode=self.action_mode, viewers=self.viewers,
                    seed0=self.seed0, policy_seed=self.policy_seed, n_runs=self.n_runs, n_total=self.n_total,
                    n_started=self.i_started, n_done=len(self.runs), current=(self.current.id if self.current is not None else None),
                    current_snr=(self.current.snr if self.current is not None else None), current_label=(self.current.run_label if self.current is not None else None),
                    done=self.done, aborted=self.aborted, dir=(self.dir if self.n_total > 1 else None), content=os.path.basename(self.cfg.content.rstrip('/')),
                    runs=self.runs, mean=mean, std=std, per_snr=per_snr, created=self.created)

    def write(self):
        if self.n_total > 1:
            tmp = os.path.join(self.dir, 'batch.json.tmp')
            json.dump(self.status(), open(tmp, 'w'), indent=1)
            os.replace(tmp, os.path.join(self.dir, 'batch.json'))


class Cfg:
    def __init__(self, content, policies, runs, chunks=M_SESSION):
        self.content, self.policies, self.runs = content, policies, runs
        self.manifest = json.load(open(os.path.join(content, 'manifest.json')))
        self.sizes = json.load(open(os.path.join(content, 'sizes.json')))
        self.M = int(min(int(chunks), int(self.manifest['n_segments'])))
        os.makedirs(runs, exist_ok=True)


STATE = dict(session=None, cfg=None, batch=None, sessions={})     # sessions: id → Session (늦게 도착하는 /api/log 를 제 세션에 쓰기 위해 최근 것만 보관)
STATE_LOCK = threading.Lock()                                      # start / stop 의 세션 교체 직렬화


def _remember(s: Session):
    STATE['sessions'][s.id] = s
    while len(STATE['sessions']) > 25:
        del STATE['sessions'][next(iter(STATE['sessions']))]


def mpd_xml(cfg: Cfg, sess: Session) -> str:
    man = cfg.manifest
    reps = ''.join(f'      <Representation id="{r["id"]}" bandwidth="{r["bandwidth"]}" width="{r["width"]}" height="{r["height"]}" codecs="{r["codecs"]}" frameRate="{r["frameRate"]}"/>\n'
                   for r in man['representations'])
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" profiles="urn:mpeg:dash:profile:isoff-live:2011" type="dynamic" '
            f'availabilityStartTime="{iso_utc(sess.T0)}" publishTime="{iso_utc()}" minimumUpdatePeriod="PT10S" timeShiftBufferDepth="PT120S" '
            f'minBufferTime="PT{ETA:g}S" suggestedPresentationDelay="PT{T_BUF:g}S" maxSegmentDuration="PT{ETA:g}S">\n'
            f'  <UTCTiming schemeIdUri="urn:mpeg:dash:utc:http-xsdate:2014" value="/api/time"/>\n'
            f'  <Period id="0" start="PT0S">\n'
            f'    <AdaptationSet id="0" contentType="video" mimeType="video/mp4" segmentAlignment="true" startWithSAP="1" maxWidth="{max(r["width"] for r in man["representations"])}" maxHeight="{max(r["height"] for r in man["representations"])}" frameRate="{man["representations"][0]["frameRate"]}">\n'
            f'      <SegmentTemplate timescale="{man["timescale"]}" duration="{man["duration"]}" initialization="{man["init"]}" media="{man["media"]}" startNumber="{man["startNumber"]}"/>\n'
            f'{reps}'
            f'    </AdaptationSet>\n  </Period>\n</MPD>\n')


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):            # 조용히 (서버 이벤트는 세션 로그로)
        pass

    # ---- helpers
    def _send(self, code, body: bytes, ctype='application/json', extra=None):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Access-Control-Allow-Origin', '*')
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def _json(self, obj, code=HTTPStatus.OK):
        self._send(code, json.dumps(obj).encode())

    def _body(self):
        n = int(self.headers.get('Content-Length') or 0)
        return json.loads(self.rfile.read(n) or b'{}') if n else {}

    def _file(self, path, ctype):
        if not os.path.exists(path):
            return self._send(HTTPStatus.NOT_FOUND, b'not found', 'text/plain')
        self._send(HTTPStatus.OK, open(path, 'rb').read(), ctype)

    # ---- routes
    def do_HEAD(self):
        self.do_GET()

    def do_OPTIONS(self):
        self._send(HTTPStatus.OK, b'', 'text/plain', {'Access-Control-Allow-Methods': 'GET,POST,OPTIONS', 'Access-Control-Allow-Headers': 'Content-Type'})

    def do_GET(self):
        try:
            return self._do_GET()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:                              # 어떤 요청도 서버를 죽이지 않는다: 세션 로그에 traceback, 클라이언트에 500
            import traceback
            sess = STATE['session']
            if sess is not None:
                sess.log_srv(dict(type='server_error', path=self.path, error=repr(e), tb=traceback.format_exc()[-1500:]))
            try:
                self._send(HTTPStatus.INTERNAL_SERVER_ERROR, repr(e).encode(), 'text/plain')
            except Exception:
                self.close_connection = True

    def _do_GET(self):
        p = self.path.split('?')[0]
        cfg, sess = STATE['cfg'], STATE['session']
        if p == '/favicon.ico':
            return self._send(HTTPStatus.NO_CONTENT, b'', 'image/x-icon')
        if p in ('/', '/index.html'):
            return self._file(os.path.join(HERE, 'static', 'control.html'), 'text/html; charset=utf-8')
        if p == '/player':
            return self._file(os.path.join(HERE, 'static', 'player.html'), 'text/html; charset=utf-8')
        if p.startswith('/static/'):
            name = os.path.basename(p)
            ctype = 'application/javascript' if name.endswith('.js') else 'text/html; charset=utf-8' if name.endswith('.html') else 'text/plain'
            return self._file(os.path.join(HERE, 'static', name), ctype)
        if p == '/api/time':
            return self._send(HTTPStatus.OK, iso_utc().encode(), 'text/plain')
        if p == '/api/status':
            return self._json(sess.status() if sess else dict(session=None, batch=(STATE['batch'].status() if STATE['batch'] else None)))
        if p == '/api/batch':
            return self._json(STATE['batch'].status() if STATE['batch'] else dict(id=None))
        if p == '/api/stop':
            if sess is None:
                return self._json(dict(error='no session'))
            q = dict(kv.split('=', 1) for kv in (self.path.split('?', 1)[1] if '?' in self.path else '').split('&') if '=' in kv)
            abort = q.get('abort') == '1'
            sid = q.get('session')
            if sid and sid != sess.id:                   # 다른(이전) 세션을 가리키는 stop → 그 요약만 (현재 run 은 그대로)
                old = STATE['sessions'].get(sid)
                if old is None:
                    return self._json(dict(error=f'unknown session {sid}', session=sid, next=None, stale=True))
                summ_old, _ = old.stop()
                out = dict(summ_old); out.update(batch=(STATE['batch'].status() if STATE['batch'] else None), next=None, fresh=False, stale=True)
                return self._json(out)
            with STATE_LOCK:
                summ, fresh = sess.stop()
                batch = STATE['batch']
                nxt = None
                if batch is not None and batch.current is sess:
                    if fresh:
                        batch.record(sess, summ)
                    if abort and not batch.done:
                        batch.aborted = True; batch.write()
                    if fresh and not batch.done:
                        nxt = batch.start_next(CHAIN_DELAY)
                        STATE['session'] = nxt; _remember(nxt)
                out = dict(summ)
                out.update(batch=(batch.status() if batch else None), next=(nxt.id if nxt else None), next_T0=(nxt.T0 if nxt else None), fresh=fresh)
            return self._json(out)
        if p == '/api/manifest':
            return self._json(dict(manifest=cfg.manifest, policies=sorted(os.listdir(cfg.policies))))
        if p.startswith('/live/'):
            if sess is None:
                return self._send(HTTPStatus.SERVICE_UNAVAILABLE, b'no session', 'text/plain')
            name = p[len('/live/'):]
            if name == 'live.mpd':
                return self._send(HTTPStatus.OK, mpd_xml(cfg, sess).encode(), 'application/dash+xml')
            mi = re.fullmatch(r'init-(\d+)\.m4s', name)
            if mi:
                return self._file(os.path.join(cfg.content, 'live', name), 'video/mp4')
            mm = re.fullmatch(r'chunk-(\d+)-(\d+)\.m4s', name)
            if mm:
                return self._media(sess, int(mm.group(1)), int(mm.group(2)))
            return self._send(HTTPStatus.NOT_FOUND, b'not found', 'text/plain')
        return self._send(HTTPStatus.NOT_FOUND, b'not found', 'text/plain')

    def do_POST(self):
        p = self.path.split('?')[0]
        cfg, sess = STATE['cfg'], STATE['session']
        if p == '/api/start':
            b = self._body()
            algo = str(b.get('algo', 'proposed')).lower()
            raw = b.get('snr', 35)
            try:
                snrs = list(SNRS) if (isinstance(raw, str) and raw.strip().lower() == 'all') else ([int(x) for x in raw] if isinstance(raw, (list, tuple)) else [int(raw)])
                ch_seed = int(b.get('channel_seed', 10000)); pol_seed = int(b.get('policy_seed', 0)); n_runs = int(b.get('n_runs', 1))
                model = b.get('model', 'matched'); model = 'matched' if str(model) == 'matched' else int(model)
                action_mode = str(b.get('action_mode', 'sample')); viewers = int(b.get('viewers', 1))
            except (TypeError, ValueError):
                return self._json(dict(error='snr: 25|30|35|40|45 | "all" | [list];  model: matched | 25…45;  channel_seed, policy_seed, n_runs, viewers: integers'), HTTPStatus.BAD_REQUEST)
            if viewers < 1:
                return self._json(dict(error='viewers ≥ 1'), HTTPStatus.BAD_REQUEST)
            if algo not in ALGOS:
                return self._json(dict(error=f'algo ∈ {ALGOS}'), HTTPStatus.BAD_REQUEST)
            if not snrs or any(x not in SNRS for x in snrs) or len(set(snrs)) != len(snrs):
                return self._json(dict(error='snr ∈ {25,30,35,40,45} (or "all"), no duplicates'), HTTPStatus.BAD_REQUEST)
            if n_runs not in N_RUNS_CHOICES:
                return self._json(dict(error=f'n_runs ∈ {N_RUNS_CHOICES}'), HTTPStatus.BAD_REQUEST)
            with STATE_LOCK:
                if sess is not None and not sess.stopped:
                    sess.stop()
                old = STATE['batch']
                if old is not None and not old.done:
                    old.aborted = True; old.write()
                try:
                    batch = Batch(cfg, algo, snrs, ch_seed, pol_seed, n_runs, model=model, action_mode=action_mode, viewers=viewers)
                    s = batch.start_next(START_DELAY)
                except (FileNotFoundError, ValueError, AssertionError) as e:
                    return self._json(dict(error=f'{type(e).__name__}: {e}'), HTTPStatus.BAD_REQUEST)
                STATE['batch'] = batch
                STATE['session'] = s; _remember(s)
            return self._json(dict(session=s.id, algo=algo, T0=s.T0, T0_iso=iso_utc(s.T0), snr=s.snr, snrs=snrs, model_snr=s.model_snr, viewers=s.viewers, action_mode=s.action_mode,
                                   policy=s.policy.info, eta=ETA, t_buf=T_BUF, M=s.M, n_runs=n_runs, n_total=batch.n_total, run_idx=s.run_idx, run_label=s.run_label,
                                   content=os.path.basename(cfg.content.rstrip('/')), batch=batch.status()))
        if sess is None:
            return self._json(dict(error='no session'), HTTPStatus.SERVICE_UNAVAILABLE)
        if p == '/api/decide':
            b = self._body()
            return self._json(sess.decide(b.get('N'), b.get('quality')))
        if p == '/api/log':
            b = self._body()
            target = sess
            sid = b.get('session')
            if sid and sid != sess.id:                   # 배치 전환 직후 늦게 도착한 이전 run 의 이벤트 → 그 세션의 로그에
                target = STATE['sessions'].get(sid, sess)
            for e in b.get('events', []):
                target.ev.write(json.dumps(e) + '\n')
            target.ev.flush()
            return self._json(dict(ok=True, n=len(b.get('events', [])), session=target.id))
        return self._send(HTTPStatus.NOT_FOUND, b'not found', 'text/plain')

    def server_cfg_sizes(self):
        return STATE['cfg'].sizes

    # ---- 미디어 세그먼트: 모델 chunk 매핑 + 가용 대기 + 채널 페이싱
    def _media(self, sess: Session, rep_id: int, N: int):
        """미디어 세그먼트.  세션 링크 lock 안에서 (모델 chunk 매핑·결정 확정) → 가용 대기 → 페이싱 전송 → resolve 를 통째로 처리한다.
        dash.js 가 앞 세그먼트 전송 중에 다음 세그먼트를 요청해도 (10-05 실기에서 관측) 그 요청은 여기서 줄을 서고, 모델은 항상 순서대로 전진한다."""
        with sess.link:
            path, m, fresh = sess.media_for_request(rep_id, N)
            if path is None:
                return self._send(HTTPStatus.NOT_FOUND, b'session finished', 'text/plain')
            if not os.path.exists(path):
                sess.abort_media(m)
                return self._send(HTTPStatus.NOT_FOUND, b'no such segment', 'text/plain')
            data = open(path, 'rb').read()
            expected = self.server_cfg_sizes().get(str(rep_id + 1), [None] * (m))[m - 1] if m - 1 < len(self.server_cfg_sizes().get(str(rep_id + 1), [])) else None
            if expected is not None and len(data) != expected:   # 콘텐츠 파일이 잘렸거나 비었음 (예: 다운로드 불완전) → 조용히 보내지 말고 알린다
                sess.log_srv(dict(type='size_mismatch', m=m, rep_id=rep_id, file_bytes=len(data), expected=expected, path=path))
                sess.abort_media(m)
                return self._send(HTTPStatus.INTERNAL_SERVER_ERROR, f'segment file size {len(data)} != sizes.json {expected} ({os.path.basename(path)}) — content folder incomplete?'.encode(), 'text/plain')
            g = m * ETA
            while sess.rel() < g:                         # 가용 시각 전 요청 → 대기 (모델의 u = max{g, ·}); 링크는 어차피 놀고 있다
                time.sleep(min(0.05, g - sess.rel()))
            t_start = sess.rel()
            try:
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'video/mp4')
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Model-Chunk', str(m))
                self.end_headers()
                pos, credit, last = 0, 0.0, time.time()
                while pos < len(data):
                    now = time.time(); dt_ = now - last; last = now
                    credit += sess.rate_bps(now - sess.T0) * dt_ / 8.0
                    n = int(credit)
                    if n >= 1:
                        n = min(n, len(data) - pos)
                        self.wfile.write(data[pos:pos + n]); self.wfile.flush()
                        pos += n; credit -= n
                    else:
                        time.sleep(TICK)
            except (BrokenPipeError, ConnectionResetError, socket.timeout, OSError):
                sess.log_srv(dict(type='aborted', m=m, N=N, sent=pos, of=len(data)))
                self.close_connection = True
                if fresh:
                    sess.abort_media(m)
                return
            t_end = sess.rel()
            if fresh:
                sess.resolve_media(m, t_end, len(data), t_start)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--bind', default='0.0.0.0')
    ap.add_argument('--content', default=os.path.join(HERE, 'content'), help='make_content.py 生成的内容文件夹')
    ap.add_argument('--models', '--policies', dest='policies', default=os.path.join(HERE, 'models_tautrue'), help='actor_snr<S>.npz 所在文件夹')
    ap.add_argument('--runs', default=os.path.join(HERE, 'runs'))
    ap.add_argument('--chunks', type=int, default=M_SESSION, help='每个会话的块数（默认 300；测试时可设小一些）')
    ap.add_argument('--allow_bad_content', action='store_true', help='内容检查失败也启动')
    ap.add_argument('--b1_reservoir', type=float, default=1.0, help='B1 基线：缓冲 ≤ 此值选最低档 [s]')
    ap.add_argument('--b1_cushion', type=float, default=7.0, help='B1 基线：缓冲 ≥ reservoir + cushion 选最高档 [s]')
    a = ap.parse_args()
    from our_policy import BufferBasedPolicy
    BufferBasedPolicy.RESERVOIR_S, BufferBasedPolicy.CUSHION_S = float(a.b1_reservoir), float(a.b1_cushion)
    STATE['cfg'] = Cfg(a.content, a.policies, a.runs, a.chunks)
    live = os.path.join(a.content, 'live'); man = STATE['cfg'].manifest; sizes = STATE['cfg'].sizes
    n_files = len([f for f in os.listdir(live) if f.endswith('.m4s')]) if os.path.isdir(live) else 0
    bad = []
    for k in range(1, 21):                                   # 每档抽查首、中、尾 3 段；全量检查用 tests/check_content.py
        for n in sorted({1, man['n_segments'] // 2, man['n_segments']}):
            f = os.path.join(live, f'chunk-{k - 1}-{n:05d}.m4s')
            have = os.path.getsize(f) if os.path.exists(f) else -1
            if have != sizes[str(k)][n - 1]:
                bad.append((os.path.basename(f), have, sizes[str(k)][n - 1]))
    print(f'content check: {n_files} .m4s files (expected {man["n_segments"] * 20 + 20}); size check {"OK" if not bad else "FAILED: " + str(bad[:3])}', flush=True)
    if bad or n_files < man['n_segments'] * 20 + 20:
        print('  !! content folder incomplete — run: python3 tests/check_content.py ' + a.content, flush=True)
        if not a.allow_bad_content:
            print('  not starting (use --allow_bad_content to force).', flush=True)
            sys.exit(2)
    missing = [s for s in SNRS if not os.path.exists(os.path.join(a.policies, f'actor_snr{s}.npz'))]
    if missing:
        print(f'  note: no model for SNR {missing} in {a.policies} (proposed sessions with these models will fail)', flush=True)
    httpd = ThreadingHTTPServer((a.bind, a.port), Handler)
    httpd.daemon_threads = True
    ip = '?'
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('10.255.255.255', 1)); ip = s.getsockname()[0]; s.close()
    except Exception:
        pass
    print(f'testbed server: http://{ip}:{a.port}/   (also http://127.0.0.1:{a.port}/ on this machine)  algorithms {ALGOS}, SNR {SNRS} dB, {STATE["cfg"].M} chunks/session, content={a.content}', flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
