# NBA betting models: working notes

This repo holds two pre-game model projects plus shared code. Work on one area at a time and ignore the rest.
Each area has its own `CLAUDE.md` (loaded when you work in that folder).

| Area | Folders | Reports | Notes |
|---|---|---|---|
| Team model (moneyline, spread, total) | `team/`, `models/saved/`, `dashboard/`, `experiments/e*.py` | `reports/experiments/`, `reports/audit_fixes/` | `team/CLAUDE.md` |
| Props model (player props) | `props/`, `dashboard_props/` | `reports/props/` | `props/CLAUDE.md` |
| Shared | `core/` (ingestion, injuries, odds cleaning), `scripts/`, `tests/` | | used by both |

`reports/` is large. Do not read it wholesale: start from the README links (`reports/experiments/FINAL_REPORT.md`, `reports/audit_fixes/REPORT.md`) or the specific report you are asked about.
If you meet `live_*` code or reports that are not described here, they belong to a different project; leave them alone unless asked.

## Environment
- Python: the `.venv` in the main checkout (3.12, pandas, lightgbm, flaml, pytest). A worktree has no `.venv` of its own, so call the main checkout's interpreter by its full path. The `python` on PATH may lack the dependencies.
- Tests: `<venv python> -m pytest tests -q`; add `-m "not db"` to skip tests that need `data/nba_stats.db`.
- `streamlit` and `plotly` are in the venv: the dashboard tests run the real page under streamlit's `AppTest` (`tests/team/test_dashboard_record.py`). `seaborn` and `statsmodels` are not installed.
- `data/` is gitignored (databases, odds snapshots, props stores up to several GB). Every worktree reaches it through a `data` link or copy. Never delete a worktree's `data` folder recursively: unlink it first.

## Working rules
- The main checkout must stay on `main`. Scheduled jobs (daily inference, odds and props snapshots, props signals/settle/publish, weekly retrain) run scripts from it, and one of them publishes the props dashboard from its working tree. Do branch work in a separate git worktree; never run a `--publish` mode from a worktree.
- Scheduled-task triggers must be local times with no UTC offset in the start boundary (`2026-11-12T09:15:00`, with no `-05:00` or `Z` at the end): a fixed offset moves the job by an hour when the clocks change.
- Stage explicit file paths with `git add <file>`, never `git add <dir>` or `-A`: the working tree has many untracked model artifacts and reports that belong to the owner.
- Write commit messages with `git commit -F - <<'EOF' ... EOF`; backticks inside `-m "..."` are executed by the shell.
- Never print API keys. They live in the gitignored `.env` (`core/env.py` loads it). The Odds API spends paid credits: state the upper-bound cost and ask before any call that is not free.
- The deployed model set is `model_registry.DEPLOYED_SUFFIX`. Do not retrain, replace or re-select it, regenerate its predictions, or change the suffix without the owner's approval.
- Isolated research training, historical reconstruction and cross-validation need no approval when every model, prediction and table goes to a new folder outside `models/saved`, `predictions` and `data` (new folders under `data/processed/experiments/` or `data/props_experiments/` are fine). A worktree alone isolates nothing, because its `data` folder can be a link to production. For props, pass `--registry-root <new folder>`. For the team model, use `experiments/lib.py`. Scripts that write to production folders need the owner's yes, for example `generate_season_predictions.py`, `retrain_candidate.py`, `run_injury_ablation.py`, `run_backtest.py`, `train_props_live.py`, `props_repredict.py`, and `train_props_models.py` or `props_phase5_predict.py` without `--registry-root`.
- Experiments that decide something follow the same process: write the keep rule down before running, report the result whatever it is, and keep one folder per experiment under `reports/experiments/<name>/`.
- After editing a Python file through a script, run `ast.parse` on it. The Write tool strips trailing whitespace, so use the Edit tool for changes that depend on exact whitespace.

## Structural ownership on this branch
- Pure props board logic is `core/props_board_logic.py`; `dashboard_props/logic.py` is its compatibility shim. Keep the pure module in the publisher allowlist.
- Canonical props defaults are `config/props_live.json` and `config/props_frozen_rule.json`, with legacy report-path fallback. Historical report copies and frozen hashes remain intact.
- Model-only verification helpers and expected fixture identities are owned by this repository under `scripts/verification/` and `reports/milestone1/`.
