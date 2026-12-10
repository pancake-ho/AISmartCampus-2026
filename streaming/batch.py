"""채널 조건과 시드별 반복 실행 및 배치 결과 저장."""
from __future__ import annotations

import datetime as dt
import time

from our_policy import MODEL_SNRS

from .config import N_RUNS_CHOICES, SNRS
from .metrics import BATCH_KEYS, aggregate_runs, player_stats
from .run_files import run_directory, write_json
from .session import Session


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
        name = dt.datetime.now().strftime('%Y%m%d_%H%M%S') + f"_{self.algo}_snr{'-'.join(map(str, self.snrs))}" + (f'_v{self.viewers}' if self.viewers > 1 else '') + f"_x{self.n_runs}"
        self.dir = run_directory(cfg.runs, name) if self.n_total > 1 else cfg.runs
        self.id = self.dir.name if self.n_total > 1 else name
        self.i_started = 0
        self.runs = []
        self.aborted = False
        self.current = None
        self.created = time.time()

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
        run_idx = self.i_started + 1
        label = f'run {j}/{self.n_runs}'
        if len(self.snrs) > 1:
            label = f'{snr} dB {label} ({run_idx}/{self.n_total})'
        s = Session(self.cfg, snr, seed, self.policy_seed, self.algo, run_dir=self.dir, run_idx=run_idx, n_runs=self.n_total,
                    batch_id=self.id, start_delay=start_delay, run_label=label,
                    model_snr=(None if self.model_choice == 'matched' else self.model_choice), action_mode=self.action_mode, viewers=self.viewers)
        self.i_started = run_idx
        self.current = s
        self.write()
        return s

    def record(self, sess: Session, summ: dict):
        mo = summ['model'] or {}
        _, _, j = self.plan(sess.run_idx - 1)
        row = dict(run=sess.run_idx, snr=sess.snr, run_in_snr=j, channel_seed=sess.channel_seed, session=sess.id, dir=str(sess.dir), complete=bool(summ.get('complete')), n_chunks=int(mo.get('n_chunks', 0)))
        row.update({k: mo.get(k) for k in BATCH_KEYS})
        row['player'] = summ.get('player') or player_stats(sess.dir)
        self.runs.append(row)
        self.write()

    def stats(self):
        rows = [r for r in self.runs if r['complete']]
        mean, std = aggregate_runs(rows)
        per_snr = {}
        for snr in self.snrs:
            m_, s_ = aggregate_runs([r for r in rows if r['snr'] == snr])
            per_snr[str(snr)] = dict(mean=m_, std=s_)
        return mean, std, per_snr

    def status(self) -> dict:
        mean, std, per_snr = self.stats()
        return dict(id=self.id, algo=self.algo, snr=self.snr, snrs=self.snrs, model=self.model_choice, action_mode=self.action_mode, viewers=self.viewers,
                    seed0=self.seed0, policy_seed=self.policy_seed, n_runs=self.n_runs, n_total=self.n_total,
                    n_started=self.i_started, n_done=len(self.runs), current=(self.current.id if self.current is not None else None),
                    current_snr=(self.current.snr if self.current is not None else None), current_label=(self.current.run_label if self.current is not None else None),
                    done=self.done, aborted=self.aborted, dir=(str(self.dir) if self.n_total > 1 else None), content=self.cfg.content.name,
                    runs=list(self.runs), mean=mean, std=std, per_snr=per_snr, created=self.created)

    def write(self):
        if self.n_total > 1:
            write_json(self.dir / 'batch.json', self.status())
