# Provenance and release notes

- Team: WINLiveSync (two members); SmartAICampus 2026, encouragement award (장려상), as confirmed by a team member. Presentation dated 2026-10-26.
- Figures: extracted from slides 8 (three timelines), 10 (PPO architecture), and 12 (competition results) of the team presentation. The CSV transcribes slide 12, not a new experiment. Raw competition run logs were not supplied.
- Seong Ho Jeon implemented most of the testbed functionality, including timeline tracking, PPO inference integration, paced DASH delivery, browser playback control, and experiment logging. The other team member provided dash.js references and sample code. The source acknowledges the existing `ICC_Livestreaming/testbed`; the original README and validation notes are archived here.
- `reference/` retains the two supplied training scripts for offline verification. No paper acceptance or publication is claimed.
- The initial portfolio release added presentation assets, the competition CSV, offline checks, and dash.js setup. The subsequent refactor reorganized the HTTP server, session and media handling, batch execution, and result aggregation, and moved the browser scripts out of the HTML pages.
- The original code-only ZIP included a minified dash.js 4.7.4 bundle whose referenced companion LICENSE file was missing. It is not redistributed here; use the local download helper or an official distribution with its applicable notices. See https://github.com/Dash-Industry-Forum/dash.js .
- The supplied archive did not include a repository-wide open-source license.
- Missing from supplied ZIP: `make_content.py`, `summarize_run.py`, source MP4, prepared content and competition run logs. Existing browser behavior is described in the original validation document but has not been rerun during this packaging pass.
