# Atlas collaboration

Codex and Claude Code share one working tree. Check `git status -sb` and `git log -3 --oneline` before editing. Read `AGENTS.md` if present. Read [project state](docs/PROJECT_STATE.md), [architecture](docs/ARCHITECTURE.md), [operator handover](docs/HANDOVER.md) and [roadmap](docs/ROADMAP.md). Use the existing `docs/COORDINATION.md` to claim files. For an exported source copy without the board, create a new local board with Status and Requests sections.

## Start and finish a task

1. Post your name, start time, paths, dependencies and acceptance criteria. Read the current status before resuming any training or evaluation job. Check for live jobs and completed reports first.
2. Keep each change within your agreed paths. Coordinate patch boundaries for shared files. Re-read the current contents immediately before editing. Preserve uncommitted work, defaults, checkpoints and user data.
3. Reproduce a regression in a disposable test before fixing it. Use the CPU environment in `output/venvs/cloud` for cloud tests, `.venv` for personal Atlas and the isolated training environments for optional model work. Never install the training stack into the cloud environment.
4. Re-run focused and integrated checks using the handover. Include both organisations and a separate user within one organisation when changing tenant access. Verify a clean build context for packaging changes. Use the independent benchmark only for reporting. Once failures guide development, record that exposure.
5. Post test commands, results, outstanding limitations and any active process in Status. Update durable docs. Hand integrated Git operations to the designated lead. Only commit verified, scoped work when authorised. Never reset, clean, force-push or include customer state.

## Operating boundaries

Keep the private app, demo and cloud service separate. Use synthetic, offline data by default. No provider requests, paid provisioning, hardware purchases, uploads, public deployments, bank integration or payment collection without explicit authorisation. Do not send credentials, customer documents, logs or model snapshots to another service for review. Share design decisions and aggregate measurements through the repository.

Before promoting a model, verify its dataset and runtime fingerprints. Compare cited evidence, unsupported answers, errors, cost and latency with the current configuration on the same inputs. Preserve the previous working runtime and document a rollback. Smaller loss alone does not establish a better assistant.
