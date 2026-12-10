"""플레이어 이벤트와 완료된 실험의 지표 집계."""

import json
from pathlib import Path

BATCH_KEYS = (
    'avg_level', 'avg_bitrate_mbps', 'avg_tau', 'final_tau', 'stall_total',
    'stall_rate', 'skip_pct', 'avg_speed', 'avg_reward',
)


def player_stats(sess_dir) -> dict | None:
    """JSONL에서 라이브 지연, 재생 중단, 탐색 횟수를 집계한다."""
    path = Path(sess_dir) / 'client_events.jsonl'
    if not path.is_file():
        return None

    events = []
    with path.open() as stream:
        for line in stream:
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    if not events:
        return None

    samples = [e for e in events if e.get('type') == 'sample']
    latency = [
        e['lat'] for e in samples
        if isinstance(e.get('lat'), (int, float)) and e['lat'] > 0
    ]
    own_latency = [
        e['lat_own'] for e in samples if isinstance(e.get('lat_own'), (int, float))
    ]
    stalls = [e for e in events if e.get('type') == 'stall_end']
    return dict(
        n_events=len(events),
        stalls=len(stalls),
        stall_s=float(sum(e.get('dur', 0.0) for e in stalls)),
        lat_mean=sum(latency) / len(latency) if latency else None,
        lat_last=latency[-1] if latency else None,
        lat_own_mean=sum(own_latency) / len(own_latency) if own_latency else None,
        seeks=sum(1 for e in events if e.get('type') == 'seeked'),
    )


def aggregate_runs(rows):
    mean, std = dict(n=len(rows)), dict(n=len(rows))
    for key in BATCH_KEYS:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        mean[key] = sum(values) / len(values) if values else None
        std[key] = (
            (sum((value - mean[key]) ** 2 for value in values) / (len(values) - 1)) ** 0.5
            if len(values) > 1 else 0.0
        )
    return mean, std
