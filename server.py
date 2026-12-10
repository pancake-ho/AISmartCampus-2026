"""라이브 스트리밍 테스트베드 실행 진입점.

기존 ICC_Livestreaming/testbed를 참고했다. 원본 설명과 출처는 docs/에 남겨 두었다.
"""

from streaming.cli import main
from streaming.config import BANDWIDTH_HZ, DISTANCE_M, ETA, FADING_S, SHADOW_S, T_BUF

__all__ = ('main', 'BANDWIDTH_HZ', 'DISTANCE_M', 'ETA', 'FADING_S', 'SHADOW_S', 'T_BUF')


if __name__ == '__main__':
    main()
