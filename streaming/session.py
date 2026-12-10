"""세션별 정책 결정과 청크 전송 완료를 타임라인에 반영한다."""
from __future__ import annotations

import datetime as dt
import json
import threading
import time
from pathlib import Path

from channel import Channel, ChannelParams
from our_policy import ALGOS, load_policy
from our_timeline import OurTimeline

from .config import BANDWIDTH_HZ, DISTANCE_M, ETA, FADING_S, SHADOW_S, START_DELAY, T_BUF, ExperimentConfig
from .metrics import player_stats
from .run_files import iso_utc, run_directory, write_json


class Session:
    def __init__(self, cfg: ExperimentConfig, snr: int, channel_seed: int, policy_seed: int, algo: str = 'proposed', *, run_dir: Path | None = None,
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
        name = (dt.datetime.now().strftime('%Y%m%d_%H%M%S') + f'_{self.algo}{tag}_snr{self.snr}' + (f'_v{self.viewers}' if self.viewers > 1 else '')
                   + f'_ch{self.channel_seed}_pol{self.policy_seed}')
        self.channel = Channel(DISTANCE_M, ChannelParams(bandwidth_hz=BANDWIDTH_HZ, transmit_snr_db=float(self.snr), shadow_hold_s=SHADOW_S, fading_hold_s=FADING_S),
                               seed=self.channel_seed, user_id=0)
        self.policy = load_policy(
            self.algo, self.model_snr, mode=self.action_mode, seed=self.policy_seed, models_dir=cfg.policies,
            b1_reservoir=cfg.b1_reservoir, b1_cushion=cfg.b1_cushion,
        )
        self.dir = run_directory(run_dir or cfg.runs, name)
        self.id = self.dir.name
        self.M = cfg.M
        # 체크포인트의 학습 환경과 동일한 지연 정의와 보상식을 사용한다.
        self.tau_mode = getattr(self.policy, 'tau_state', 'true')
        self.reward_mode = getattr(self.policy, 'reward_mode', 'latency_aware')
        self.model = OurTimeline(eta=ETA, t_buf=T_BUF, num_chunks=self.M, tau_mode=self.tau_mode, reward_mode=self.reward_mode)
        self.link = threading.Lock()                 # 링크 단위 전송 직렬화
        self.lock = threading.RLock()                # 세션 상태 및 로그
        self.cv = threading.Condition(self.lock)     # 전송 중인 청크의 완료 대기
        self.tentative = None                        # 전송 요청 전 임시 재생 결정
        self.served = {}                             # 플레이어 요청 번호 N과 모델 청크의 대응
        self.last_N = 0
        self.decisions = []                          # 확정된 재생 및 스킵 결정
        self.mismatch = 0
        self.n_no_tentative = 0                      # 정책 결정 전에 도착한 청크 요청
        self.n_decide_calls = 0
        (self.dir / 'client_events.jsonl').touch()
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
        return self.channel.rate(max(t_rel, 0.0)) / self.viewers      # 시청자 수에 따라 채널 용량을 균등 분할

    def log_srv(self, d: dict):
        d = dict(t_rel=round(self.rel(), 4), **d)
        with self.lock, (self.dir / 'server_events.jsonl').open('a') as stream:
            stream.write(json.dumps(d) + '\n')

    def log_client(self, events):
        with self.lock, (self.dir / 'client_events.jsonl').open('a') as stream:
            for event in events:
                stream.write(json.dumps(event) + '\n')

    # ------------------------------------------------------------------ 결정
    def decide(self, N: int | None) -> dict:
        """스킵은 즉시 적용하고, 재생 결정은 미디어 요청이 도착할 때 확정한다."""
        with self.lock:
            if self.model.pending is not None:       # 브라우저 요청이 서버의 전송 완료 처리보다 먼저 도착할 수 있다.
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
                    self.decisions.append(d)
                    self.log_srv(d)
                    skipped.append(m)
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
            if self.algo == 'dashjs':                 # dash.js가 선택한 화질을 그대로 기록한다.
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
                self.log_srv(dict(type='pending_stale', m=self.model.pending['m'], new_m=m))
                self.model.pending = None
            self.model.decide(u, t['k'], t['v_idx'], 0, t['state'])
            self.tentative = None
            self.served[N] = dict(m=m, id=rep_id, k=t['k'], v=t['v'], u=u)
            self.last_N = max(self.last_N, N)
            d = dict(type='play', m=m, N=N, u=u, k=t['k'], v=t['v'], req_delay=round(now - u, 4), state=t['state'], probs=t.get('probs'))   # req_delay: 결정 u 뒤 실제 요청까지 (dash.js 가용 폴링 지연)
            self.decisions.append(d)
            self.log_srv(d)
            return self._path(rep_id, m), m, True

    def _path(self, rep_id: int, m: int) -> Path:
        return self.cfg.content / 'live' / f'chunk-{rep_id}-{m:05d}.m4s'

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
                self.log_srv(dict(type='resolve_orphan', m=m))
                self.cv.notify_all()
                return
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
                        run_label=self.run_label, batch_id=self.batch_id, content=self.cfg.content.name, policy=self.policy.info, T0=self.T0, T0_iso=iso_utc(self.T0),
                        channel=dict(distance_m=DISTANCE_M, bandwidth_hz=BANDWIDTH_HZ, shadow_hold_s=SHADOW_S, fading_hold_s=FADING_S),
                        player=None, complete=self.model.m > self.M,
                        model=self.model.summary(), n_decisions=len(self.decisions), quality_mismatch=self.mismatch, no_tentative=self.n_no_tentative,
                        decide_calls=self.n_decide_calls, records=list(self.model.records))
            summ['player'] = player_stats(self.dir)
            write_json(self.dir / 'summary.json', summ)
            self.stopped = True
            self._summary = summ
            return summ, True
