"""channel.py — 단일 사용자 무선 downlink (LiveStreamingv2 의 Channel 과 같은 물리 모델; Single-User 가이드 4.1).

    R(t) = W · log2( 1 + γ · |h(t)|² )                           [bps]   full-bandwidth service rate R[ℓ]  (4.2: 전송 중 α = 1)
    |h(t)|² = shadow(t) · fading(t) / d^β
        shadow : log-normal, 10^(N(μ_dB, σ_dB)/10),  shadow_hold_s 동안 유지
        fading : Rayleigh 전력 |CN(0,1)|²,              fading_hold_s 동안 유지
        γ      = 10^(SNR_dB/10)  (송신 reference SNR, d = 1 m)

두 과정 모두 길이가 고정된 블록 안에서 상수이고 블록 경계에서 재샘플된다. 채널이 바뀌는 시각(= 가이드 4.1 의
coherence boundary)은 두 블록 경계의 합집합이며 next_change_time() 이 준다. 기본값(shadow 2.0 s, fading 0.1 s)에서는
합집합이 0.1 s 의 배수이므로 coherence interval I_ℓ = [ℓ T_c, (ℓ+1) T_c), T_c = 0.1 s 이고 그 안에서 R[ℓ] 은 상수다.
coherence interval 은 반열린 구간이다 (4.5): 경계 시각 t = ℓ T_c 에서 rate(t) 는 새 interval 의 값이다.

채널은 wall-clock time 의 함수다: 전송 중뿐 아니라 idle/skip 중에도 시간을 따라 진행하며, skip 횟수나 조회 순서가
달라져도 같은 시각의 채널 실현은 같다 (블록 index 로 난수를 결정).

재현성: 블록 k 의 값은 (seed, user_id, process, k) 로 결정되므로 어느 시각을 어떤 순서로 조회해도 같다.
이벤트 구동 시뮬처럼 조회 시각이 불규칙해도 시드만 같으면 채널 실현이 동일하다.

기본값은 기존 확정 config (shadow 2.0 s 블록, fading 0.1 s) 와 같다. 두 값 모두 바꿀 수 있다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChannelParams:
    bandwidth_hz: float = 1e6       # W
    transmit_snr_db: float = 45.0   # γ (dB), d = 1 m reference
    path_loss_exp: float = 2.0      # β
    shadow_std_db: float = 4.0      # σ_dB
    shadow_mean_db: float = 0.0     # μ_dB
    shadow_hold_s: float = 2.0      # shadowing 블록 길이 (초)
    fading_hold_s: float = 0.1      # fast fading 블록 길이 (초)

    def __post_init__(self):
        if self.shadow_hold_s <= 0 or self.fading_hold_s <= 0:
            raise ValueError("shadow_hold_s, fading_hold_s 는 양수여야 한다 (이벤트 구동에서 'iid per query' 는 정의되지 않음)")


_SHADOW, _FADING = 0, 1
_SNAP_S = 1e-9      # 블록 경계 스냅 허용오차 [s] — 절대 시간, 두 과정 공통 (= SimConfig.eps_t). 경계 직전 1 ns 이내의 시각은 새 블록으로 본다


class Channel:
    """단일 사용자의 채널. rate(t), gain2(t), next_change_time(t), coherence_index(t), coherence_phase(t) 를 임의 시각에 대해 제공한다.
    user_id 는 난수 스트림 태그 (기본 0 — LiveStreamingv2 의 사용자 0 과 같은 실현)."""

    def __init__(self, distance_m: float, params: ChannelParams = ChannelParams(), *,
                 seed: int = 0, user_id: int = 0):
        if distance_m <= 0:
            raise ValueError("distance_m 은 양수여야 한다")
        self.d = float(distance_m)
        self.p = params
        self.seed = int(seed)
        self.user_id = int(user_id)
        self.gamma = 10.0 ** (params.transmit_snr_db / 10.0)
        self.path_loss = self.d ** params.path_loss_exp
        self._cache: dict[tuple[int, int], float] = {}   # (process, block) → 선형값

    # ------------------------------------------------------------------ 블록 샘플 (결정론)
    def _block_index(self, t: float, hold: float) -> int:
        """t 가 속한 블록 index.  스냅은 '절대 시간' 기준이어야 shadow(2 s)·fading(0.1 s) 두 과정이 같은 순간에 새 블록으로 넘어간다
        (블록 단위 허용오차면 경계 직전 ns 창에서 shadow 만 새 블록인 혼합 rate 가 생긴다)."""
        return int(math.floor((t + _SNAP_S) / hold))

    def _sample(self, process: int, k: int) -> float:
        key = (process, k)
        v = self._cache.get(key)
        if v is None:
            rng = np.random.default_rng([self.seed, self.user_id, process, k])
            if process == _SHADOW:
                v = 10.0 ** (rng.normal(self.p.shadow_mean_db, self.p.shadow_std_db) / 10.0)
            else:
                re, im = rng.normal(0.0, 1.0 / math.sqrt(2.0), 2)
                v = re * re + im * im                       # Rayleigh 전력
            self._cache[key] = float(v)
            if len(self._cache) > 4096:                     # 오래된 블록은 버림 (재조회 시 같은 값으로 재생성됨)
                self._cache.pop(next(iter(self._cache)))
        return v

    # ------------------------------------------------------------------ 조회
    def shadowing(self, t: float) -> float:
        return self._sample(_SHADOW, self._block_index(t, self.p.shadow_hold_s))

    def fading(self, t: float) -> float:
        return self._sample(_FADING, self._block_index(t, self.p.fading_hold_s))

    def gain2(self, t: float) -> float:
        """|h(t)|² (선형)."""
        return self.shadowing(t) * self.fading(t) / self.path_loss

    def rate(self, t: float) -> float:
        """R(t) = W log2(1 + γ |h|²)  [bps]  — t 가 속한 coherence interval 의 full-bandwidth rate R[ℓ(t)]."""
        return self.p.bandwidth_hz * math.log2(1.0 + self.gamma * self.gain2(t))

    def next_change_time(self, t: float) -> float:
        """t 이후 채널이 처음 바뀌는 시각 (shadow 또는 fading 블록 경계 중 이른 것).
        t 가 경계(또는 경계 직전 1e-9 블록 이내 → 경계로 스냅)면 그 다음 경계를 돌려준다."""
        nxt = []
        for hold in (self.p.shadow_hold_s, self.p.fading_hold_s):
            k = self._block_index(t, hold)
            nxt.append((k + 1) * hold)
        return min(nxt)

    def last_change_time(self, t: float) -> float:
        """t 가 속한 coherence interval 의 시작 시각 (shadow·fading 블록 시작 중 늦은 것)."""
        return max(self._block_index(t, hold) * hold for hold in (self.p.shadow_hold_s, self.p.fading_hold_s))

    def coherence_index(self, t: float) -> int:
        """ℓ(t): 가장 짧은 유지 시간(T_c) 기준 coherence interval index (event 로그용, 11.4)."""
        return self._block_index(t, min(self.p.shadow_hold_s, self.p.fading_hold_s))

    def coherence_phase(self, t: float) -> float:
        """φ(t) ∈ [0, 1): 현재 coherence interval 안에서의 시간 위치 (9.2).  0 = 방금 바뀜, 1 에 가까울수록 곧 바뀜."""
        a, b = self.last_change_time(t), self.next_change_time(t)
        if b <= a:                                   # 방어: 길이 0 interval (경계로 스냅된 시각) → 새 interval 의 시작
            return 0.0
        return min(max((t - a) / (b - a), 0.0), 1.0 - 1e-6)      # 상한은 float32 로 옮겨도 1.0 이 되지 않는 값

    # ------------------------------------------------------------------ 통계 (feasibility 점검용)
    _mean_rate_cache: dict = {}

    def mean_rate(self, n_samples: int = 20000, seed: int = 12345) -> float:
        """R̄(d) = E[ W log2(1 + γ shadow·fading / d^β) ]  — 몬테카를로, 전용 RNG (채널 실현과 독립)."""
        key = (round(self.d, 6), self.gamma, self.p.path_loss_exp, self.p.shadow_std_db,
               self.p.shadow_mean_db, self.p.bandwidth_hz)
        c = Channel._mean_rate_cache
        if key not in c:
            rng = np.random.default_rng(seed)
            shadow = 10.0 ** (rng.normal(self.p.shadow_mean_db, self.p.shadow_std_db, n_samples) / 10.0)
            ff = rng.normal(0, 1 / math.sqrt(2), n_samples) ** 2 + rng.normal(0, 1 / math.sqrt(2), n_samples) ** 2
            g2 = shadow * ff / self.path_loss
            c[key] = float(np.mean(self.p.bandwidth_hz * np.log2(1.0 + self.gamma * g2)))
        return c[key]


# ---------------------------------------------------------------------- 자기 검증
if __name__ == "__main__":
    P = ChannelParams()                      # shadow 2.0 s, fading 0.1 s
    ch = Channel(30.0, P, seed=7, user_id=0)

    # 1) 블록 내 상수, 경계에서 변화
    assert ch.rate(0.31) == ch.rate(0.39) and ch.rate(0.39) != ch.rate(0.41)          # fading 0.1 s
    assert ch.shadowing(0.5) == ch.shadowing(1.99) and ch.shadowing(1.99) != ch.shadowing(2.01)  # shadow 2 s

    # 2) 조회 순서와 무관 (이벤트 구동 재현성)
    a = [ch.rate(t) for t in (5.03, 1.2, 9.9, 1.2, 0.0)]
    ch2 = Channel(30.0, P, seed=7, user_id=0)
    b = [ch2.rate(t) for t in (0.0, 1.2, 9.9, 5.03, 1.2)]
    assert a[1] == b[1] == a[3] == b[4] and a[0] == b[3] and a[2] == b[2] and a[4] == b[0]

    # 3) 사용자·시드별 독립
    assert Channel(30.0, P, seed=7, user_id=1).rate(1.2) != ch.rate(1.2)
    assert Channel(30.0, P, seed=8, user_id=0).rate(1.2) != ch.rate(1.2)

    # 4) 다음 채널 변화 시각
    assert abs(ch.next_change_time(0.37) - 0.4) < 1e-9
    assert abs(ch.next_change_time(1.99) - 2.0) < 1e-9 and abs(ch.next_change_time(2.0) - 2.1) < 1e-9
    assert abs(ch.next_change_time(1.9999999999) - 2.1) < 1e-9      # 경계 직전은 경계로 스냅 (tie 허용오차)
    for off in (1.9e-9, 1e-9, 5e-10, 2e-10, 5e-11, 0.0):            # 경계 직전 ns 창: 두 과정이 같은 순간에 넘어간다 (혼합 rate·길이 0 interval 없음)
        for B in (2.0, 4.0, 600.0):
            tt = B - off
            snapped = off <= 1e-9
            assert (ch.rate(tt) == ch.rate(B)) == snapped or ch.rate(B - 0.05) == ch.rate(B), (B, off)
            assert ch.last_change_time(tt) < ch.next_change_time(tt) and 0.0 <= ch.coherence_phase(tt) < 1.0
            assert np.float32(ch.coherence_phase(tt)) < 1.0
            if snapped:
                assert abs(ch.last_change_time(tt) - B) < 1e-12 and ch.coherence_phase(tt) == 0.0

    # 5) 유지 시간 변경 가능 (예: fading 2 s, shadow 0.1 s 로 뒤집기)
    Q = ChannelParams(shadow_hold_s=0.1, fading_hold_s=2.0)
    chq = Channel(30.0, Q, seed=7)
    assert chq.fading(0.3) == chq.fading(1.9) and chq.shadowing(0.3) != chq.shadowing(0.41)

    # 5b) coherence interval: 반열린 구간, index·phase (9.2, 4.5)
    assert ch.coherence_index(0.0) == 0 and ch.coherence_index(0.0999) == 0 and ch.coherence_index(0.1) == 1
    assert ch.coherence_index(0.7) == 7                                          # 0.7/0.1 = 6.999… 의 부동소수 스냅
    assert abs(ch.last_change_time(0.37) - 0.3) < 1e-12 and abs(ch.coherence_phase(0.37) - 0.7) < 1e-9
    assert ch.coherence_phase(0.3) < 1e-9 and 0.0 <= ch.coherence_phase(0.7) < 1e-6  # 경계 시각은 새 interval 의 시작
    assert ch.rate(0.3) == ch.rate(0.35) and ch.rate(0.3) != ch.rate(0.29)           # 경계 시각의 rate = 새 interval 값
    for t in np.random.default_rng(0).uniform(0, 50, 2000):
        assert 0.0 <= ch.coherence_phase(float(t)) < 1.0 and ch.last_change_time(float(t)) <= t + 1e-9 < ch.next_change_time(float(t)) + 1e-9
    chq_a, chq_b = chq.last_change_time(0.37), chq.next_change_time(0.37)             # 유지 시간을 뒤집어도 합집합 경계 기준
    assert abs(chq_a - 0.3) < 1e-12 and abs(chq_b - 0.4) < 1e-12

    # 6) 시간 평균이 몬테카를로 R̄(d) 와 근사 (30 m: 실효 SNR ≈ 15.5 dB)
    ts = np.arange(0.0, 6000.0, 0.1)
    emp = float(np.mean([ch.rate(t) for t in ts]))
    print(f"R̄(30 m) MC = {ch.mean_rate()/1e6:.3f} Mbps, 시간평균 = {emp/1e6:.3f} Mbps")
    assert abs(emp - ch.mean_rate()) / ch.mean_rate() < 0.05
    for d in (15, 25, 30, 35, 40):
        print(f"  d={d:2d} m  R̄ = {Channel(d, P).mean_rate()/1e6:.3f} Mbps")
    print("channel.py: self-check OK")
