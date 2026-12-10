"""라이브 스트리밍 테스트베드의 명령줄 실행."""

import argparse
import socket
from functools import partial
from http.server import ThreadingHTTPServer

from our_policy import ALGOS, BufferBasedPolicy

from .app import StreamingApp
from .config import M_SESSION, ROOT, SNRS, ExperimentConfig
from .http_api import Handler


def main():
    parser = argparse.ArgumentParser(description='라이브 스트리밍 테스트베드')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--bind', default='0.0.0.0')
    parser.add_argument('--content', default=ROOT / 'content', help='준비된 DASH 콘텐츠 디렉터리')
    parser.add_argument('--models', '--policies', dest='policies', default=ROOT / 'models_tautrue',
                        help='actor_snr<S>.npz 체크포인트 디렉터리')
    parser.add_argument('--runs', default=ROOT / 'runs', help='실험 로그 및 요약 저장 디렉터리')
    parser.add_argument('--chunks', type=int, default=M_SESSION, help='세션당 최대 청크 수')
    parser.add_argument('--allow_bad_content', action='store_true', help='콘텐츠 검사에 실패해도 시작')
    parser.add_argument('--b1_reservoir', type=float, default=BufferBasedPolicy.RESERVOIR_S,
                        help='B1이 최저 화질을 선택하는 버퍼 상한 (초)')
    parser.add_argument('--b1_cushion', type=float, default=BufferBasedPolicy.CUSHION_S,
                        help='B1이 최저 화질에서 최고 화질까지 올리는 버퍼 구간 (초)')
    args = parser.parse_args()

    config = ExperimentConfig(
        args.content, args.policies, args.runs, args.chunks,
        b1_reservoir=args.b1_reservoir, b1_cushion=args.b1_cushion,
    )
    n_files, expected, bad = config.check_content_sample()
    sample = 'OK' if not bad else f'FAILED: {bad[:3]}'
    print(f'content check: {n_files} .m4s files (expected {expected}); size check {sample}', flush=True)
    if bad or n_files < expected:
        print(f'  !! content folder incomplete — run: python3 tests/check_content.py {config.content}', flush=True)
        if not args.allow_bad_content:
            print('  not starting (use --allow_bad_content to force).', flush=True)
            raise SystemExit(2)

    missing = [snr for snr in SNRS if not (config.policies / f'actor_snr{snr}.npz').exists()]
    if missing:
        print(f'  note: no model for SNR {missing} in {config.policies} (proposed sessions with these models will fail)', flush=True)

    handler = partial(Handler, app=StreamingApp(config))
    with ThreadingHTTPServer((args.bind, args.port), handler) as server:
        ip = '?'
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect(('10.255.255.255', 1))
                ip = probe.getsockname()[0]
        except OSError:
            pass
        port = server.server_port
        print(
            f'testbed server: http://{ip}:{port}/ (local: http://127.0.0.1:{port}/) '
            f'algorithms {ALGOS}, SNR {SNRS} dB, {config.M} chunks/session, content={config.content}',
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
