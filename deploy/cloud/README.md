# Run Atlas AI Cloud privately

Run commands from the repository root. Use one application process and a local, encrypted volume for the SQLite pilot. The personal chatbot and the cloud service have different databases, credentials and ports. Keep them separate. This deployment has no payment processor, public listener on the host, automatic model download or provisioner.

| Path | Address | State |
| --- | --- | --- |
| Native Windows, Linux or WSL | [127.0.0.1:8787](http://127.0.0.1:8787/) | `output/cloud/cloud.db` unless `ATLAS_CLOUD_DB` or `--db` selects another path |
| Docker Compose | [127.0.0.1:8080](http://127.0.0.1:8080/) | `cloud-data` volume mounted at `/state` |
| Example Linux service | [127.0.0.1:8787](http://127.0.0.1:8787/) | `/var/lib/atlas-cloud/cloud.db` |

Keep development services on a trusted host. Set up the first owner through the console before listening. The password prompts use hidden input. Replace the example email with the owner’s address. Use a fresh, unique password from a password manager. Skip owner creation on a database that already has one.

## Windows

Use PowerShell 7. Keep the existing Python environment when the private chatbot is already installed. For a fresh checkout, create it with `py -3.14 -m venv .venv`. Package installation on a fresh machine needs network access.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe cloud.py migrate
.\.venv\Scripts\python.exe cloud.py owner --email owner@example.org
.\.venv\Scripts\python.exe cloud.py serve
```

Use a second terminal for `Invoke-RestMethod http://127.0.0.1:8787/ready`. Stop a foreground server with Ctrl+C.

## Linux or WSL

Use Python 3.14. Create the Linux virtual environment inside the Linux filesystem and use a Linux path for the database. Under WSL, keep a separate checkout from the Windows environment. Keep the host firewall closed to inbound traffic.

```bash
umask 077
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python cloud.py migrate
.venv/bin/python cloud.py owner --email owner@example.org
.venv/bin/python cloud.py serve
```

For a dedicated Linux host, [atlas-cloud.service](atlas-cloud.service) is a systemd example. After creating a dedicated non-login `atlas` account, install the staged application under `/opt/atlas/app` with read-only access for that account. Install the Python 3.14 environment at `/opt/atlas/.venv`. Prepare `/var/lib/atlas-cloud` with mode 0700 and ownership `atlas:atlas`. As that account run `/opt/atlas/.venv/bin/python /opt/atlas/app/cloud.py --db /var/lib/atlas-cloud/cloud.db owner --email owner@example.org` once. Review the unit with `systemd-analyze verify` on the target host before enabling it. The service keeps the GPU runtime in a separate process. Check the host’s firewall rules independently.

## Stage a private build

Use the active project Python in the following commands, for example `.\.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on Linux.

```bash
python deploy/cloud/stage.py
python deploy/cloud/stage.py --check
```

[stage.py](stage.py) validates an explicit list of source modules, browser assets, shipped ranking data and the small bundled text detector. It writes `output/cloud-context/`, an allowlist for Docker and a file digest manifest. Real databases, uploads, chats, synced files, private credentials, local model exports, evaluation fixtures, logs and the Git directory are excluded. The script stops if the staging folder contains unexpected files. Inspect those files and preserve them outside that folder before retrying. Never use the repository root as the image build context.

For an isolated check, install `requirements-test.txt` into a development environment and run `python -I -B deploy/cloud/smoke.py`. This test imports application code only from the staged directory. It exercises readiness, account setup, a cited answer from a synthetic upload and an authenticated heartbeat. It checks that customers and workers cannot read the owner’s node inventory. The test creates an ephemeral database.

## Compose

Use a maintained Docker Engine 28 or newer and the Compose v2 plugin. Older engines have a documented [localhost port publication caveat](https://docs.docker.com/engine/network/port-publishing/). Review the [Compose configuration](compose.yaml) and confirm port 8080 is free. Stage the files first. The build obtains an official Python base image and dependencies. The application image stays local.

```bash
docker compose --env-file deploy/cloud/defaults.env -f deploy/cloud/compose.yaml config --quiet
docker compose --env-file deploy/cloud/defaults.env -f deploy/cloud/compose.yaml build
docker compose --env-file deploy/cloud/defaults.env -f deploy/cloud/compose.yaml run --rm --no-deps atlas python cloud.py owner --email owner@example.org
docker compose --env-file deploy/cloud/defaults.env -f deploy/cloud/compose.yaml up -d --no-build --wait
docker compose --env-file deploy/cloud/defaults.env -f deploy/cloud/compose.yaml ps
```

The owner command uses the same named volume as the server. Browser bootstrap is restricted to loopback, so initialise the owner from the container console. The service uses UID 10001, a read-only application filesystem, a temporary scratch area, one ASGI process, dropped Linux capabilities and a private persistent state volume. Only the loopback host port is published. Check `/health` for liveness and `/ready` for a database read. Verify the host firewall and Docker networking before bringing in customer data.

The default CPU image uses local search and extraction. The product’s external provider approval flags remain unset. Restrict outbound network access independently at the host or network layer. The pilot's optional malware scanner requires an independently managed ClamAV service reachable on the same loopback network. When `ATLAS_CLOUD_REQUIRE_SCAN=1` and no scanner is configured, uploads are refused. The sample stack does not bundle a scanner.

Use `exec -T atlas python cloud.py backup /state/release-001.db` after the Compose prefix above for an online snapshot. Copy both the snapshot and its `.sha256` file to separately protected storage. Stop with `docker compose --env-file deploy/cloud/defaults.env -f deploy/cloud/compose.yaml stop`. Retain the state volume. Follow the [recovery guide](../../docs/RECOVERY.md) to check the digest and restore to a new offline path. Before an upgrade, retain the old image and snapshot. Rehearse rollback with an isolated volume and the earlier image. Verify readiness, test with a synthetic account and reconcile writes made since the snapshot before switching traffic.

## Existing GPU hosts

No host rental or provisioning is part of these steps. To assess a local NVIDIA, rented or privately owned GPU, start with the [simulator and worker contract](../../docs/COMPUTE.md). Before connecting real hardware, have a human approve the provider, model license, data boundary, retention and spending limits.

To preview the current machine’s measured disk capacity, run `python deploy/cloud/heartbeat.py`. The [loopback reporting guide](../../docs/COMPUTE.md#measure-this-host-without-accepting-reservations) explains how to register this host for read-only monitoring with a dedicated credential.

For an already approved vLLM-compatible runtime, keep its listener private. Use a supervised private connection that exposes the runtime only at `127.0.0.1:18000` on the application host. [gpu.env.example](gpu.env.example) is a disabled template for the native service. Supply the identifier of an installed model and explicitly approve the provider only after verifying that endpoint with synthetic data. For the systemd service, keep those settings in a restricted `/etc/atlas-cloud/runtime.env`. A Docker container has its own loopback namespace, so a host-only tunnel is not reachable there without a separate reviewed network arrangement.

Registering a node only creates inventory, model allocation and reservation records. Receiving a heartbeat does not authorize tenant data transfer. For a private cluster, validate each node independently, rotate its credential and rehearse drain and recovery before automating placement. Keep SQLite local to this single-host pilot. Before running replicas, migrate to managed transactional storage and prove cross-tenant isolation and restore under concurrent load.

## Release checks

The [manual workflow](../../.github/workflows/cloud.yml) uses read-only repository access and [full commit pins for Actions](https://docs.github.com/en/actions/reference/security/secure-use). It runs Python tests, browser tests with synthetic data, the staged CPU check, Compose build, container health checks, backup and restore. It audits the resolved application and test environments separately using [pip-audit](https://github.com/pypa/pip-audit). This requires network access to package and advisory registries. No job publishes an image or deploys a server.

The Dockerfile pins the Python image tag and the application requirements pin direct versions. For production reproducibility, record the verified image digest and reviewed transitive lock with wheel hashes before promotion. Freeze the approved revision, store the deployment approvals independently and recheck the security advisories. A successful offline smoke test alone cannot validate Docker networking, installed GPU drivers, systemd settings, cloud pricing or production readiness.
