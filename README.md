# SmartAICampus 2026 | 강화학습 기반 저지연 라이브 스트리밍

**WINLiveSync 2인 팀 · 장려상 · 2026년 10월 26일 발표**

무선 채널 품질이 변하는 캠퍼스 실시간 영상 수업을 가정해, **영상 품질을 유지하면서 라이브 지연과 재생 중단을 함께 줄이는 정책**을 브라우저 기반 테스트베드에서 검증했습니다.

**전성호 기여** · 테스트베드의 주요 기능 대부분을 직접 구현했습니다. 라이브·전송·재생 타임라인 모델, PPO 추론 연동, DASH 청크 전송 제어, 브라우저의 화질·배속·스킵 적용, 반복 실험 및 로그 집계를 담당했습니다. 함께한 팀원이 제공한 dash.js 관련 자료와 참고 코드를 활용했습니다. [출처 및 변경 이력](docs/provenance.md)

## 해결하려던 문제

가변 무선 채널에서 높은 비트레이트를 유지하면 청크 전송이 길어져 버퍼가 바닥날 수 있습니다. 재생 중단을 막기 위해 버퍼를 크게 유지하면 시청 위치가 실시간 송출보다 뒤처집니다. 비트레이트 조절은 다음 청크의 전송 부담을 바꿀 수 있지만, 이미 누적된 지연을 줄이려면 재생 위치를 앞으로 당기는 동작이 필요합니다. 배속을 올리면 버퍼가 빨리 줄고, 청크를 건너뛰면 영상 일부를 놓치므로 두 동작에도 비용이 있습니다.

또한 기존 실험 환경의 지연 상태값은 배속 조절이나 스킵으로 재생 위치가 앞으로 이동해도 그 효과를 반영하지 못했습니다. 브라우저에서도 정책이 청크를 건너뛴 뒤 dash.js가 버퍼의 빈 구간에서 점프를 지연해, 모델에서 기대한 지연 감소가 재생에 그대로 나타나지 않는 경우를 확인했습니다. [기존 검증 기록](docs/original_validation.md)

## 구현

![라이브·전송·재생 타임라인](assets/three-timelines.png)

1. **지연과 버퍼를 따로 계산**했습니다. 라이브에서 생성된 시점, 전송이 끝난 시점, 재생되는 위치를 타임라인으로 관리합니다. PPO 상태는 모델의 최신 송출 위치와 재생 위치 차이인 라이브 지연 `τ`, 남은 재생 시간 `B`입니다. 보상에는 화질, 중단, 지연, 스킵을 반영하고 화질 보상 스케일을 조정해 보상 상한 포화를 완화했습니다.
2. **2초 청크마다 세 동작을 공동 결정**합니다. PPO 정책의 세 출력은 비트레이트 20단계, 재생 속도 0.9·1.0·1.1배, 스킵 여부입니다. 비트레이트는 다음 전송 부담을 조절하고, 배속은 누적 지연을 서서히 줄이며, 스킵은 지연을 빠르게 회복하는 데 사용됩니다. 실행 시 SNR 25–45 dB용 체크포인트 5개를 NumPy로 추론합니다. [PPO 구조](assets/ppo-architecture.png)
3. **시뮬레이션의 결정을 브라우저 재생과 연결**했습니다. 서버는 사전 인코딩한 DASH 청크를 생성 시점에 맞춰 공개하고, 같은 시드로 재현 가능한 무선 채널 속도에 맞춰 전송합니다. 플레이어는 화질과 배속을 적용하고, 스킵으로 생긴 빈 구간에 도달하면 다음 버퍼 구간으로 즉시 이동합니다. B1(버퍼 기반 비트레이트 선택)과 dash.js 기본 ABR을 비교 대상으로 두고 서버 타임라인과 브라우저 측정값을 각각 기록합니다.

## 대회 발표 결과

발표자료 12쪽의 수치입니다. 원본 반복 실행 로그가 제공되지 않아 반복 간 편차는 확인할 수 없습니다. [발표 슬라이드](assets/competition-results.png) · [결과 CSV](results/competition_results.csv)

| SNR (dB) | 정책 | 평균 비트레이트 (Mbps) ↑ | 라이브 지연 (초) ↓ | 누적 재생 중단 (초) ↓ | 재생 중단 비율 (%) ↓ |
| ---: | --- | ---: | ---: | ---: | ---: |
| 30 | 제안 방식 | 0.560 | 5.98 | 4.2 | 1.7 |
| 30 | B1 | 1.502 | 15.18 | 21.4 | 10.0 |
| 30 | dash.js ABR | 0.686 | 7.86 | 6.7 | 3.0 |
| 35 | 제안 방식 | 0.990 | 5.18 | 2.4 | 2.0 |
| 35 | B1 | 1.445 | 6.07 | 4.2 | 3.3 |
| 35 | dash.js ABR | 1.304 | 6.54 | 2.9 | 0.7 |
| 40 | 제안 방식 | 3.607 | 6.63 | 1.3 | 1.3 |
| 40 | B1 | 0.828 | 4.59 | 1.0 | 1.0 |
| 40 | dash.js ABR | 2.438 | 7.16 | 4.2 | 2.0 |

30·35 dB에서 제안 방식의 평균 비트레이트, 라이브 지연, 누적 중단 시간은 모두 두 비교 정책보다 낮았습니다. 35 dB 중단 비율은 dash.js ABR이 가장 낮았습니다. 40 dB에서 제안 방식의 비트레이트가 가장 높았으며, 라이브 지연과 누적 중단 시간은 B1이 가장 낮았습니다.

## 코드 구조

| 경로 | 역할 |
| --- | --- |
| [`server.py`](server.py), [`streaming/cli.py`](streaming/cli.py), [`streaming/config.py`](streaming/config.py) | 실행 진입점, 설정, 콘텐츠 확인 |
| [`streaming/http_api.py`](streaming/http_api.py), [`streaming/app.py`](streaming/app.py) | HTTP 요청 처리 및 세션 시작·중지·전환 |
| [`streaming/session.py`](streaming/session.py), [`streaming/media.py`](streaming/media.py) | 정책 결정과 청크 상태 관리, DASH 매니페스트 및 속도 제어 전송 |
| [`streaming/batch.py`](streaming/batch.py), [`streaming/metrics.py`](streaming/metrics.py), [`streaming/run_files.py`](streaming/run_files.py) | 반복 실행, 지표 집계, 결과 파일 저장 |
| [`our_timeline.py`](our_timeline.py), [`our_policy.py`](our_policy.py), [`channel.py`](channel.py) | 타임라인 계산, PPO 및 비교 정책, 무선 채널 모델 |
| [`static/`](static/), [`models_tautrue/`](models_tautrue/), [`reference/`](reference/) | 제어·재생 화면, 추론용 가중치, 학습 환경 참고 코드 |

## 실행 및 검증

Python 3.10 이상에서 아래 명령으로 기존·개선 타임라인을 각각 비교하고 PPO 체크포인트를 확인합니다. 원본 검증에서 각 타임라인은 9,000개 청크를 대조했고 체크포인트 5개의 출력 검사를 통과했습니다. [검증 로그](results/offline_verification.txt)

```bash
python -m pip install -r requirements.txt
python tests/verify_timeline.py
python tests/verify_timeline.py --env reference/propoesd2nd_tau.py --tau true --reward latency_aware
python tests/check_models.py
```

브라우저 시연에는 `manifest.json`, `sizes.json`, `live/`를 포함하는 호환 DASH 콘텐츠가 필요합니다. 원본 영상, 인코딩된 청크, 콘텐츠 생성 스크립트는 제공된 코드 묶음에 포함되어 있지 않습니다. [콘텐츠 구성](content/README.md)

```bash
python tools/fetch_dashjs.py
python tests/check_content.py content_real
python server.py --bind 127.0.0.1 --content content_real --port 8080 --chunks 30
```

[제어 화면](http://127.0.0.1:8080/)에서 정책, 채널 SNR, 모델, 시드, 반복 횟수를 선택해 실행합니다. 기본 출력 경로는 `runs/`이며, 세션별 `summary.json`, `server_events.jsonl`, `client_events.jsonl`과 반복 실행의 `batch.json`이 저장됩니다.

호환 콘텐츠로 브라우저 없이 청크 요청과 정책 결정 흐름을 확인할 수도 있습니다.

```bash
python tests/headless_session.py --launch --content content_real --chunks 30 --snr 35 --model matched
```
