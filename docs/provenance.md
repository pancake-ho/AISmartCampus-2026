# Provenance and release notes

- Team: WINLiveSync; SmartAICampus 2026, encouragement award (장려상), as reported by a team member. Presentation dated 2026-10-26.
- Figures: extracted from slides 8 (three timelines), 10 (PPO architecture), and 12 (competition results) of the team presentation. The CSV transcribes slide 12, not a new experiment. Raw competition run logs were not supplied.
- This is a team project, not a claim of individual authorship of all components. The supplied code refers to adaptation of an existing `ICC_Livestreaming/testbed`; retain original acknowledgments in source and archived README.
- `reference/` retains the two supplied training scripts for offline verification. No paper acceptance or publication is claimed.
- Changes for this portfolio package: README (EN/KR), presentation assets, result CSV, requirements, gitignore, offline model checks and proposed CI, local dash.js downloader, and default model directory aligned with supplied checkpoints. Core streaming and policy algorithms remain unchanged.
- The original code-only ZIP included a minified dash.js 4.7.4 bundle whose referenced companion LICENSE file was missing. It is not redistributed here; use the local download helper or an official distribution with its applicable notices. See https://github.com/Dash-Industry-Forum/dash.js .
- No project-wide open-source license was supplied. Before making this repository public, verify permission to publish team code, training scripts, actor weights, figures and adapted third-party code; choose a license only with the relevant rights holders.
- Missing from supplied ZIP: `make_content.py`, `summarize_run.py`, source MP4, prepared content and competition run logs. Existing browser behavior is described in the original validation document but has not been rerun during this packaging pass.
