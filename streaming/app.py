"""실험 실행, 중지, 배치 전환 및 로그 라우팅."""

import threading

from our_policy import ALGOS

from .batch import Batch
from .config import CHAIN_DELAY, ETA, N_RUNS_CHOICES, SNRS, START_DELAY, T_BUF
from .run_files import iso_utc


class StreamingApp:
    def __init__(self, config):
        self.config = config
        self.session = None
        self.batch = None
        self._recent_sessions = {}
        self._lock = threading.Lock()

    def _activate(self, session):
        self.session = session
        self._recent_sessions[session.id] = session
        if len(self._recent_sessions) > 25:
            del self._recent_sessions[next(iter(self._recent_sessions))]

    def status(self):
        with self._lock:
            if self.session:
                return self.session.status()
            return dict(session=None, batch=self._batch_status())

    def _batch_status(self):
        return self.batch.status() if self.batch else None

    def batch_status(self):
        with self._lock:
            return self._batch_status() or dict(id=None)

    def start(self, body):
        algo = str(body.get('algo', 'proposed')).lower()
        raw_snr = body.get('snr', 35)
        if isinstance(raw_snr, str) and raw_snr.strip().lower() == 'all':
            raw_snr = SNRS
        elif not isinstance(raw_snr, (list, tuple)):
            raw_snr = [raw_snr]
        try:
            snrs = [int(value) for value in raw_snr]
            channel_seed = int(body.get('channel_seed', 10000))
            policy_seed = int(body.get('policy_seed', 0))
            n_runs = int(body.get('n_runs', 1))
            model = body.get('model', 'matched')
            model = 'matched' if str(model) == 'matched' else int(model)
            viewers = int(body.get('viewers', 1))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                'snr: 25|30|35|40|45 | "all" | [list]; model: matched | 25…45; '
                'channel_seed, policy_seed, n_runs, viewers: integers'
            ) from exc

        if viewers < 1:
            raise ValueError('viewers ≥ 1')
        if algo not in ALGOS:
            raise ValueError(f'algo ∈ {ALGOS}')
        if not snrs or any(snr not in SNRS for snr in snrs) or len(set(snrs)) != len(snrs):
            raise ValueError('snr ∈ {25,30,35,40,45} (or "all"), no duplicates')
        if n_runs not in N_RUNS_CHOICES:
            raise ValueError(f'n_runs ∈ {N_RUNS_CHOICES}')

        with self._lock:
            batch = Batch(
                self.config, algo, snrs, channel_seed, policy_seed, n_runs,
                model=model, action_mode=str(body.get('action_mode', 'sample')), viewers=viewers,
            )
            session = batch.start_next(START_DELAY)
            if self.session is not None:
                self.session.stop()
            if self.batch is not None and not self.batch.done:
                self.batch.aborted = True
                self.batch.write()
            self.batch = batch
            self._activate(session)
            return dict(
                session=session.id, algo=algo, T0=session.T0, T0_iso=iso_utc(session.T0),
                snr=session.snr, snrs=snrs, model_snr=session.model_snr, viewers=session.viewers,
                action_mode=session.action_mode, policy=session.policy.info, eta=ETA, t_buf=T_BUF,
                M=session.M, n_runs=n_runs, n_total=batch.n_total, run_idx=session.run_idx,
                run_label=session.run_label, content=self.config.content.name, batch=batch.status(),
            )

    def stop(self, session_id, abort):
        with self._lock:
            session = self.session
            if session is None:
                return dict(error='no session')
            if session_id and session_id != session.id:
                old = self._recent_sessions.get(session_id)
                if old is None:
                    return dict(error=f'unknown session {session_id}', session=session_id, next=None, stale=True)
                summary, _ = old.stop()
                return dict(summary, batch=self._batch_status(), next=None, fresh=False, stale=True)

            summary, fresh = session.stop()
            batch = self.batch
            next_session = None
            if batch is not None and batch.current is session:
                mark_aborted = abort and not batch.done
                if mark_aborted:
                    batch.aborted = True
                if fresh:
                    batch.record(session, summary)
                elif mark_aborted:
                    batch.write()
                if fresh and not batch.done:
                    next_session = batch.start_next(CHAIN_DELAY)
                    self._activate(next_session)
            return dict(
                summary, batch=self._batch_status(), fresh=fresh,
                next=next_session.id if next_session else None,
                next_T0=next_session.T0 if next_session else None,
            )

    def log_client(self, session_id, events):
        with self._lock:
            target = self._recent_sessions.get(session_id, self.session)
        if target is None:
            return None
        target.log_client(events)
        return dict(ok=True, n=len(events), session=target.id)
