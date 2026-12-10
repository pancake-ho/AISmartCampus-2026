"""실험 설정과 준비된 DASH 콘텐츠의 메타데이터."""

import json
from pathlib import Path

from our_policy import MODEL_SNRS, BufferBasedPolicy

ROOT = Path(__file__).resolve().parents[1]
ETA = 2.0
T_BUF = 4.0
DISTANCE_M = 20.0
BANDWIDTH_HZ = 1e6
FADING_S = 2.0
SHADOW_S = 2.0
START_DELAY = 1.0
CHAIN_DELAY = 3.0
TICK = 0.01
M_SESSION = 300
N_RUNS_CHOICES = (1, 5, 10, 15, 20)
SNRS = MODEL_SNRS


class ExperimentConfig:
    def __init__(self, content, policies, runs, chunks=M_SESSION, *,
                 b1_reservoir=BufferBasedPolicy.RESERVOIR_S, b1_cushion=BufferBasedPolicy.CUSHION_S):
        self.content = Path(content)
        self.policies = Path(policies)
        self.runs = Path(runs)
        self.b1_reservoir = b1_reservoir
        self.b1_cushion = b1_cushion
        with (self.content / 'manifest.json').open() as stream:
            self.manifest = json.load(stream)
        with (self.content / 'sizes.json').open() as stream:
            self.sizes = json.load(stream)
        self.M = min(int(chunks), int(self.manifest['n_segments']))
        self.runs.mkdir(parents=True, exist_ok=True)

    def check_content_sample(self):
        """시작 전에 세그먼트 개수와 각 화질의 처음·중간·마지막 크기를 확인한다."""
        live = self.content / 'live'
        n_segments = int(self.manifest['n_segments'])
        n_files = sum(1 for _ in live.glob('*.m4s'))
        expected = n_segments * 20 + 20
        bad = []
        for k in range(1, 21):
            for n in sorted({1, max(1, n_segments // 2), n_segments}):
                segment = live / f'chunk-{k - 1}-{n:05d}.m4s'
                size = segment.stat().st_size if segment.is_file() else -1
                expected_size = self.sizes[str(k)][n - 1]
                if size != expected_size:
                    bad.append((segment.name, size, expected_size))
        return n_files, expected, bad
