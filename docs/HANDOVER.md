# Operate a private pilot

Use fictional documents and two independent organisations for the first exercise. Keep the listener on the local machine. Before handling customer data, read the release gates in [Project state](PROJECT_STATE.md) and assign owners for identity, backups, incident response and spending.

## Start on Windows

This workstation has a separate Python 3.14 environment for the CPU cloud service under `output/venvs/cloud`. The original `.venv` also supports the private chatbot and optional model packages. Keep their dependencies separate when preparing a deployment.

For a fresh checkout, create the cloud environment once in PowerShell 7. Dependency installation requires package registry access.

```powershell
py -3.14 -m venv output/venvs/cloud
$python = ".\output\venvs\cloud\Scripts\python.exe"
& $python -m pip install --only-binary=:all: -r requirements.txt
& $python -m pip check
```

**First run on the prepared laptop.** Substitute the operator’s email and run `.\start-atlas-cloud.ps1 -OwnerEmail owner@example.org`. The console prompts twice with input hidden and then starts the local service. Use a unique generated password of 12–128 characters. On subsequent starts use `.\start-atlas-cloud.ps1`. Stop with Ctrl+C.

The launcher supports `-CheckOnly` to verify an existing owner, the local database and the availability of the port. Use `-Database` to choose another local file or `-Port` to change the port. The launcher refuses to replace an existing owner. It prefers the cloud environment and warns if it has to use the original project environment.

For direct Python operation, use the following commands instead. Skip owner creation on subsequent starts.

```powershell
$python = ".\output\venvs\cloud\Scripts\python.exe"
& $python cloud.py migrate
& $python cloud.py owner --email owner@example.org
& $python cloud.py serve
```

Open [the cloud dashboard](http://127.0.0.1:8787/) from the same host. Check `/health` for a responsive process and `/ready` for database access. Stop with Ctrl+C. The service also supports first-owner setup through a loopback browser on an empty database. Complete console setup before listening on a shared machine to prevent another local user claiming ownership.

Personal Atlas still starts with `.\.venv\Scripts\python.exe serve.py` on port 8765. Its configuration and training assets remain independent. Never point `ATLAS_CLOUD_DB` at a personal database.

## First organisation

1. Sign in as the platform owner. Add a fictional organisation, a globally unique administrator email and a temporary password. Select Starter to test the proposed limits. Repeat with a second name and email.
2. Sign out. Sign in as the first administrator. Change the temporary password under account security and sign back in. The change invalidates all existing browser sessions for that account.
3. Add a member and agree who may change shared files. Use separate browser profiles for simultaneous users. Tabs in the same profile share a session cookie.
4. Select the local extractive provider for the initial exercise. Retain the default evidence limit. Upload a UTF-8 file named `opening.txt` into `General` containing “The city archive opens at 9 am on weekdays.”
5. Ask “When does the city archive open?” Inspect the answer and its source. Ask an unrelated question, then open the chat again to check persistence. Test a follow-up without switching knowledge bases.
6. Create a second knowledge base by naming it during upload. Create a research, summary or comparison agent bound to that knowledge base. A comparison needs evidence from two files. Use a new chat when changing the knowledge base or agent.
7. Sign in as the second organisation’s administrator. Confirm the first file, chat and agent are absent. Upload a file of the same name with different hours and repeat the question. Inspect the two usage ledgers separately.
8. As the platform owner, suspend the second organisation and verify its session stops working. Reactivate it and require a new login. Use only disposable accounts to test deletion and backup restoration.

## Developer API

Use an organisation administrator to create a service credential. Copy the one-time value into an approved local secret manager. Keep it out of terminal history, screenshots and customer support messages. Use a masked prompt for a local test.

```powershell
$token = Read-Host "Service key" -MaskInput
try {
    $headers = @{ Authorization = "Bearer $token" }
    $question = @{
        kb = "General"
        question = "When does the city archive open?"
        provider = "extractive"
    } | ConvertTo-Json
    Invoke-RestMethod -Uri "http://127.0.0.1:8787/v1/ask" `
        -Method Post -Headers $headers -ContentType "application/json" -Body $question
} finally {
    Remove-Variable token, headers -ErrorAction SilentlyContinue
}
```

Rotate the key and confirm the previous value no longer works. Revoke the replacement after the exercise. A password change does not revoke an independent service key. Browser clients use same-origin cookies and the session’s `X-CSRF-Token`. A signed-in human can inspect `/v1/openapi.json`. See the [HTTP contract](../docs/CLOUD_API.md) for routes and role requirements.

## Check local model options

The prepared CPU environment supports extraction. On this workstation, a separate environment at `output/venvs/verification` also supports the installed BGE reranker and local Qwen. A fresh machine needs the optional packages from `requirements-bge.txt` and `requirements-local-llm.txt`, plus verified local model assets. The portable source archive intentionally omits those large files.

With the ordinary CPU service stopped, use a separate PowerShell process to try the trained reranker. This changes the model directory for that process only. Keep the same database path and select BGE local reranking in a test chat. Close that terminal and restart normally to return to the original directory. Do not change the organisation’s default during the comparison.

```powershell
$env:ATLAS_CROSS_ENCODER_DIR = "output/models/bge-reranker-atlas"
.\output\venvs\verification\Scripts\python.exe cloud.py serve
```

The optional selector can quote a sentence that mentions the topic but answers a different question. Confirm the cited text before acting on a response. Use [the latest evaluation](PROJECT_STATE.md#cloud-quality) to compare profiles. In the case of a missing model, restore its approved version or explicitly choose extraction.

## Files and secrets

- Accept UTF-8 TXT, Markdown and unencrypted text PDFs of up to 40 pages. Each file is limited to 2 MiB and 240,000 extracted characters. A knowledge base can contain up to 1.5 million characters.
- Use `ATLAS_CLOUD_CLAMD_PORT` for a supervised local ClamAV daemon and `ATLAS_CLOUD_REQUIRE_SCAN=1` to reject uploads without it. Verify availability inside the same network namespace. The default development service can accept a file without antivirus.
- Keep cloud settings in the service environment. The cloud launcher does not read the private chatbot’s `.env`. Do not enable remote provider variables or traces without reviewing recipients, terms and data handling.
- Keep the database, snapshots, exported JSON and model directories outside the source bundle. The application stores text in readable form. Use an encrypted volume with tightly restricted accounts.
- Rate limits apply within one service process. Review denials and suspension history using request IDs. Do not collect passwords, provider headers, service keys or raw prompts in operational logs.

## Compute drill

1. Register a simulated node with a model and a small slot limit. Schedule enough reservations to see one queue. Check that the dashboard labels simulated utilisation, uptime and power.
2. Drain a busy node. Confirm active reservations can finish, new work waits or goes elsewhere, and resuming the node makes it eligible again.
3. For local hardware, preview the reporter with `python deploy/cloud/heartbeat.py --help` and follow the [worker guide](../docs/COMPUTE.md). Leave desired models empty for monitoring only. Store the one-time worker credential outside the repository.
4. Stop a disposable reporter and refresh after the 90-second lease. Check stale-node exclusion. Rotate the test credential before reconnecting. Do not create cloud capacity or deploy weights during this drill.
5. Before rented or private hardware, verify a private network, outbound allowlist, workload isolation, measured capacity, failure recovery and metering on an approved test node. Simulated capacity cannot validate a hardware purchase.

## Billing drill

Review the plan and monthly limits for each organisation. On disposable data, compare the usage change after one successful question, a refused but successfully served answer and a rejected request. A completed refusal consumes a request. Requests rejected before inference do not.

Check source bytes after adding and removing a file. Record only verified operator costs against the matching request. Review coverage before using a cost average. The [billing guide](../docs/ECONOMICS.md) details request IDs, cost reconciliation, credit idempotency, contract changes and the formulas behind the forecast.

Compare five infrastructure options under conservative, baseline and optimistic utilisation. Enter quoted hardware prices and measured power only when available. Save assumptions separately from observed monthly results. Keep payment collection disabled. An eventual bank-transfer integration needs approved merchant configuration, authenticated reporting, duplicate detection, reconciliation and supervised testing.

## Verify the release

Run the cloud suite and synthetic evaluation using the cloud environment. The benchmark creates a temporary database and writes aggregate output under `output/cloud/`. Repeat the [optional generation timing test](../docs/GENERATION_BENCHMARK.md) in the model environment only.

```powershell
& $python -X utf8 -m unittest discover -s tests/cloud -q
& $python -X utf8 -m atlas_cloud.benchmark
& $python -X utf8 -m atlas_cloud.benchmark --holdout
& $python -X utf8 -m atlas_cloud.benchmark --confirmation
& $python deploy/cloud/stage.py
& $python deploy/cloud/stage.py --check
& $python -I -B deploy/cloud/smoke.py
```

For the complete repository suite, use an environment with `requirements-test.txt`. Use `.\.venv\Scripts\python.exe -m unittest discover -s tests -q` and `node --test tests/web/*.test.js`. The cloud browser test additionally needs `playwright-core`, `ATLAS_TEST_CHROMIUM` and a test Python. See `.github/workflows/cloud.yml` for the environment. A skipped browser test gives no evidence about UI behaviour.

Run the [deployment checklist](../deploy/cloud/README.md) for Windows, Linux, WSL and Docker Compose. The build stages an allowlist into `output/cloud-context/`. A manual CI run verifies tests, build context, container checks and dependency advisories. No workflow publishes the application. Require separate review before authorising a remote run.

## Backup and rollback

1. Choose an encrypted destination and record the release revision and schema version. Run `cloud.py backup` with a fresh destination filename. Store the returned SHA-256 digest in a trusted separate inventory.
2. Restore into an unused path with `cloud.py --db <fresh-file> restore <backup-file>`. Use synthetic data first. Check integrity, tenant counts, access boundaries, evidence, usage, subscriptions and health on a private port.
3. Treat older sessions, API keys and node credentials in restored snapshots as sensitive. Invalidate restored sessions and rotate or revoke credentials before granting access. Reconcile any account erasures and ledger changes that happened after the snapshot.
4. To roll back, stop traffic, preserve the failed database and select the previous verified build and its compatible database. A code rollback alone may leave incompatible data. Resume only after a fresh smoke and isolation check. Follow the [recovery runbook](../docs/RECOVERY.md).

## Continue with Codex and Claude

Read `AGENTS.md`, `CLAUDE.md` and the current coordination board before editing. Check the branch, status, running jobs and last verified artifacts. In a clean source export, create a fresh local coordination board if absent. Claim paths and a measurable test before starting. Avoid duplicate training, model replacements and mixed commits.

The next commercial decision is whether users value the supported answers enough to return. Collect a consented evaluation set from each intended document type, independent review of missing or unsupported evidence, usage and cost coverage. Keep private documents out of shared model fitting and public benchmarks.
