# SmartAICampus 2026 — AI-Driven Adaptive Live Streaming

**장려상 (Encouragement Award) · Team WINLiveSync · 2026.10.26 presentation**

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

- **State:** live latency and available playback buffer (seconds).
- **Action:** 20 bitrate levels, playback speeds 0.9/1.0/1.1×, and binary chunk skipping. Three categorical output heads share the actor backbone.
- **Reward:** quality benefit with penalties for playback stalls, latency and skips.
- **Inference:** NumPy actor with seeded sampling or argmax, using SNR-specific checkpoints (25–45 dB).

## Competition results

The table reproduces the supplied competition presentation (slide 12). Raw run logs were not included. These are historical reported measurements, not new benchmark runs.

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

At 30–35 dB the proposed policy trades bitrate for lower latency and cumulative stall than both baselines. At 40 dB it achieves the highest bitrate and improves latency/stall over dash ABR, while B1 retains lower latency and stall. At 35 dB dash ABR has a lower reported stall percentage.

## Repository status

Initial project overview. Source code, model checkpoints, full bilingual documentation and presentation figures are prepared separately and have not yet been uploaded.

## Credits and scope

Team WINLiveSync, SmartAICampus 2026. The award is a team achievement. No individual ownership of every module or conference acceptance is claimed.
