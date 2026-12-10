# SmartAICampus 2026 — AI-Driven Adaptive Live Streaming

**장려상 (Encouragement Award) · Team WINLiveSync · 2026.10.26 presentation**

[한국어 README](README_KR.md) · [Validation and provenance](docs/provenance.md) · [Competition results (CSV)](results/competition_results.csv)

A browser-based live streaming testbed for campus lectures under time-varying wireless network conditions. A PPO policy jointly adapts video bitrate, playback speed and chunk skipping to balance visual quality, playback continuity and live latency. The project was presented by team WINLiveSync at SmartAICampus 2026 and received an encouragement award (장려상, team-reported).

## System overview

Conventional bitrate-only adaptation does not directly recover accumulated latency. Buffering reduces interruption risk but may move playback farther from the live edge; catch-up and skipping recover latency at the cost of speed changes or missed content. This testbed coordinates all three controls at chunk boundaries.

```mermaid
flowchart LR
    A[Prepared DASH media] --> B[Python live server]
    C[Seeded wireless channel] --> B
    B -->|Paced segment delivery| D[dash.js web player]
    D -->|Decision request and telemetry| B
    B --> E[Timeline state: latency and buffer]
    E --> F[PPO actor / B1 / dash.js ABR]
    F --> B
    B --> G[Session logs and metrics]
```

The server exposes a dynamic MPD, releases segments on a live timeline and paces delivery using an emulated wireless channel. The browser applies the selected quality, speed and skip actions and reports playback events. This is a controlled, prerecorded-media testbed rather than a deployed campus lecture service or a live-camera encoder.

### Timeline-aware PPO policy

<p align="center"><img src="assets/three-timelines.png" width="760" alt="Live, transmission and playback timelines from the competition presentation"></p>

- **State:** `[tau, B]`, live latency and available playback buffer (seconds). The revised environment computes actual timeline-relative latency, not accumulated stall alone.
- **Action:** 20 bitrate levels, playback speeds 0.9/1.0/1.1×, and binary chunk skipping. Three categorical output heads share the actor backbone.
- **Reward:** quality benefit with penalties for playback stalls, latency and skips; the revised reward reduces saturation and accounts for actual latency.
- **Inference:** NumPy actor with seeded sampling or argmax, using the supplied SNR-specific checkpoints (25–45 dB).

<p align="center"><img src="assets/ppo-architecture.png" width="680" alt="PPO actor-critic architecture from the competition presentation"></p>

### Implementation highlights

- Two-second DASH media segments across 20 quality levels; dynamic availability and paced HTTP delivery.
- Seeded channel realizations with path loss, log-normal shadowing and Rayleigh fading; 1 MHz bandwidth, 20 m distance and 2 s channel update intervals in the server configuration.
- B1 buffer-based bitrate selection and built-in dash.js ABR as comparison policies. B1 thresholds are testbed choices, not a claim of an exact published baseline reproduction.
- Matched or mismatched SNR checkpoints, capacity sharing by viewer count (emulated), repeated runs and structured JSON/JSONL telemetry.
- Playback-gap handling for chunk skipping, with server-side timeline accounting and browser-side playback control.

## Competition results

The table reproduces the supplied competition presentation (slide 12); raw run logs were not included. These are historical reported measurements, not new benchmark runs.

| SNR (dB) | Method | Avg. bitrate (Mbps) ↑ | Live latency (s) ↓ | Cumulative stall (s) ↓ | Stall (%) ↓ |
|---:|---|---:|---:|---:|---:|
| 30 | Proposed | 0.560 | 5.98 | 4.2 | 1.7 |
| 30 | B1 | 1.502 | 15.18 | 21.4 | 10.0 |
| 30 | dash ABR | 0.686 | 7.86 | 6.7 | 3.0 |
| 35 | Proposed | 0.990 | 5.18 | 2.4 | 2.0 |
| 35 | B1 | 1.445 | 6.07 | 4.2 | 3.3 |
| 35 | dash ABR | 1.304 | 6.54 | 2.9 | 0.7 |
| 40 | Proposed | 3.607 | 6.63 | 1.3 | 1.3 |
| 40 | B1 | 0.828 | 4.59 | 1.0 | 1.0 |
| 40 | dash ABR | 2.438 | 7.16 | 4.2 | 2.0 |

At 30–35 dB the proposed policy trades bitrate for lower latency and cumulative stall than both baselines. At 40 dB it achieves the highest bitrate and improves latency/stall over dash ABR, while B1 retains lower latency and stall. At 35 dB dash ABR has a lower reported stall percentage. The table does not establish superiority across all metrics or equal run durations; no statistical uncertainty was supplied.

## Repository layout

```text
SmartAICampus-2026/
├── server.py                 # HTTP live server, pacing, session control and logs
├── our_policy.py             # NumPy PPO actor and baseline policies
├── our_timeline.py           # Timeline state, actions and reward accounting
├── channel.py                # Reproducible wireless channel model
├── static/                   # Control page and dash.js player integration
├── models_tautrue/           # Five supplied actor checkpoints (.npz)
├── reference/                # Original and revised PPO training environments
├── tests/                    # Timeline, model, content and headless checks
├── tools/                    # Checkpoint conversion and dash.js setup
├── content/                  # Local media placement instructions
├── results/                  # Competition result CSV and offline test record
├── assets/                   # Presentation figures
├── docs/                     # Provenance and original documentation
├── .github/workflows/        # Offline verification workflow
├── requirements.txt          # Runtime / offline tests
└── requirements-training.txt # Optional PyTorch training dependencies
```

## Quick start

Python 3.10+ recommended. Offline verification requires only NumPy; the browser demonstration additionally requires prepared media and dash.js 4.7.4.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tests/verify_timeline.py
python tests/verify_timeline.py --env reference/propoesd2nd_tau.py --tau true --reward latency_aware
python tests/check_models.py
```

### Browser demonstration (media required)

The code-only archive does **not** contain `make_content.py`, `summarize_run.py`, the source MP4, prepared DASH content or historical run logs. Restore your original `content_real/` folder with `manifest.json`, `sizes.json` and `live/` (20 representations), or point `--content` at another compatible folder. See [media instructions](content/README.md).

```bash
python tools/fetch_dashjs.py
python tests/check_content.py content_real
python server.py --bind 127.0.0.1 --port 8080 --content content_real --chunks 30
```

Open `http://127.0.0.1:8080/` in Chrome. Choose **Proposed / B1 / dash.js ABR**, SNR, actor checkpoint, action selection, viewer count, seeds and repeat count. Keep the player visible during playback. Session artifacts are saved under `runs/` (`summary.json`, `server_events.jsonl`, `client_events.jsonl`). The default actor directory is `models_tautrue/`.

Optional headless HTTP check with compatible media:

```bash
python tests/headless_session.py --launch --content content_real --chunks 30 --snr 35 --model matched
```

This local server is for controlled testing, not a hardened internet-facing deployment.

## Verification

Offline checks rerun during portfolio packaging:

| Check | Result |
|---|---|
| Original timeline / reward | PASS — 30 episodes, 9,000 chunks, 749 skips; max reward difference 1.42e-14 |
| Actual-latency timeline / revised reward | PASS — 30 episodes, 9,000 chunks, 749 skips; all compared values equal |
| Actor checkpoint smoke tests | PASS — all 5 SNR checkpoints, finite normalized action probabilities and valid action ranges |

See [offline test log](results/offline_verification.txt) and [original validation notes](docs/original_validation.md) for historical browser experiments. The offline checks verify consistency and model loadability, not new playback QoE. Full browser playback and training were not rerun because prepared media and historical run logs were absent.

## Credits and scope

Team WINLiveSync, SmartAICampus 2026. The source documents acknowledge an adapted `ICC_Livestreaming/testbed`; original comments and documentation are retained. The award is a team achievement; no individual ownership of every module or conference acceptance is claimed. The project has no supplied repository-wide license. Confirm release permission for team code, adapted components, model weights and presentation figures before public distribution; see [provenance](docs/provenance.md).
