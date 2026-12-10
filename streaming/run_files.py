"""실행 시각 표기와 결과 디렉터리 관리."""

import datetime as dt
import json
import time
from itertools import count
from pathlib import Path


def iso_utc(t: float | None = None) -> str:
    timestamp = time.time() if t is None else t
    utc = dt.datetime.fromtimestamp(timestamp, dt.timezone.utc)
    return utc.isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def run_directory(parent, name: str) -> Path:
    """같은 초에 동일 조건을 재실행해도 결과를 별도 디렉터리에 저장한다."""
    for attempt in count(1):
        directory = Path(parent) / (name if attempt == 1 else f'{name}_{attempt}')
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            continue


def write_json(path: Path, value: dict):
    staging = path.with_suffix('.json.tmp')
    with staging.open('w') as stream:
        json.dump(value, stream, indent=1)
    staging.replace(path)
