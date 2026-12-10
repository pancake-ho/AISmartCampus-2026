# SmartAICampus 2026 — 강화학습 기반 적응형 라이브 스트리밍

**장려상 수상 · WINLiveSync 팀 · 2026년 10월 26일 발표**

[English README](README.md) · [발표 성능 결과 CSV](results/competition_results.csv) · [자료 출처 및 변경 이력](docs/provenance.md)

## 프로젝트 소개

캠퍼스 실시간 영상 수업에서 네트워크 품질 변화로 발생하는 영상 끊김과 라이브 지연을 완화하기 위해, PPO 기반으로 비트레이트·재생 속도·청크 스킵을 공동 제어하는 웹 기반 라이브 스트리밍 테스트베드를 구현한 팀 프로젝트이다. SmartAICampus 2026에서 WINLiveSync 팀으로 발표하고 장려상을 수상했다(팀원 확인). 실제 강의 서비스에 배포한 시스템이 아니라, 사전 인코딩한 영상과 모사 무선 채널을 사용하여 웹 플레이어에서 제어 정책을 검증하는 실험 환경이다.

## 핵심 기술

![라이브·전송·재생 타임라인](assets/three-timelines.png)

- **Timeline-aware state:** 라이브 지연과 남은 재생 버퍼를 상태로 사용한다. 개선된 환경은 실제 재생 위치를 기준으로 지연을 계산한다.
- **Joint control:** 20개 화질, 0.9/1.0/1.1배속, 청크 스킵 여부를 세 개의 categorical action head로 결정한다.
- **PPO:** 화질과 재생 중단, 지연 및 스킵 사이의 상충 관계를 보상에 반영한다. 개선된 보상은 기존 보상의 clipping 포화 문제를 완화한다.
- **실시간 시연:** Python HTTP 서버가 2초 단위 DASH 청크의 생성 시점과 전송 속도를 제어하며, dash.js 플레이어가 화질·배속·스킵을 적용하고 이벤트를 기록한다.
- **비교 검증:** B1 버퍼 기반 정책 및 dash.js 기본 ABR과 비교하며, SNR 25~45 dB의 모델 5개를 NumPy로 추론한다.

![PPO 시스템 구조](assets/ppo-architecture.png)

## 발표 결과

아래는 발표자료 12쪽의 원본 결과이며 이번 정리 과정에서 재측정한 수치가 아니다. 전체 표는 [영문 README](README.md#competition-results) 및 [CSV](results/competition_results.csv)에서 확인할 수 있다.

![대회 발표 성능 비교](assets/competition-results.png)

30·35 dB에서 제안 방식은 비교 정책보다 평균 비트레이트가 낮지만 라이브 지연과 누적 재생 중단 시간이 모두 작았다. 40 dB에서는 가장 높은 평균 비트레이트(3.607 Mbps)를 기록하고 dash ABR 대비 라이브 지연(7.16→6.63초)과 누적 재생 중단(4.2→1.3초)을 낮췄다. 단, B1은 40 dB에서 지연 및 중단 시간이 더 낮고, 35 dB에서는 dash ABR의 중단 비율이 더 낮았다. 모든 지표에서 우수하다는 의미는 아니며 원본 반복 실행 로그는 제공되지 않았다.

## 실행 및 검증

```bash
python -m pip install -r requirements.txt
python tests/verify_timeline.py
python tests/verify_timeline.py --env reference/propoesd2nd_tau.py --tau true --reward latency_aware
python tests/check_models.py
```

이번 오프라인 검증에서 기존·개선 타임라인 각각 9,000개 청크 대조 테스트와 5개 PPO 모델 로딩 및 출력 검사를 통과했다. [검증 로그](results/offline_verification.txt)를 참조한다.

브라우저 시연은 원본 `content_real/`(manifest.json, sizes.json, live/)을 복원한 후 아래 명령으로 진행한다.

```bash
python tools/fetch_dashjs.py
python tests/check_content.py content_real
python server.py --bind 127.0.0.1 --content content_real --port 8080 --chunks 30
```

Chrome에서 `http://127.0.0.1:8080/` 접속 후 알고리즘 및 채널 설정을 선택한다. 코드는 제공되었으나 원본 영상·인코딩된 청크·콘텐츠 생성 스크립트·결과 요약 스크립트·과거 실행 로그가 없는 상태라 이번에는 브라우저 재생 및 재학습을 수행하지 않았다.

## 프로젝트 범위 및 공개 안내

팀 단위 수행 프로젝트이며, 기존 테스트베드에 대한 코드 내 출처와 원본 문서를 유지했다. 논문 게재 실적이나 확인되지 않은 개인 기여를 주장하지 않는다. 팀 코드, 모델 가중치 및 발표 이미지 공개 권한을 확인한 후 공개 저장소로 전환한다. 세부 디렉터리 설명, 실행 옵션 및 한계는 [영문 README](README.md)와 [출처 문서](docs/provenance.md)를 참조한다.
