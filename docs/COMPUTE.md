# Atlas AI Cloud compute guide

The pilot runs document retrieval and answer verification locally on CPU. It needs no GPU, network endpoint or paid account. Two independent paths let operators test capacity planning and inference.

- **Capacity management** tracks worker-reported hardware and allocates time-limited reservations. Its inputs contain model identifiers and resource requirements. There is no tenant prompt, document, executable or payment payload.
- **Inference** routes private, tenant-scoped evidence through the selected provider. The [application](../atlas_cloud/inference.py) verifies model quotations against the available passages and can fall back to local extraction. Node registration does not deploy a runtime or make that node an inference destination.

## Exercise the simulator

1. Sign in as the platform owner. In the compute dashboard register a simulated node serving `demo-model` with one request slot and 24 GB VRAM.
2. Submit a 60-second simulation with priority 5. Submit two more at priorities 1 and 9. Refresh. The first runs and the other two queue.
3. Drain the node. After the first job finishes, refresh. No new work starts during drain.
4. Resume and refresh. The priority 9 job should start before priority 1. Cancel a reservation to release its slot.
5. Register a second simulated node with 4 GB VRAM. A request for 8 GB can only use the larger node. Revoke a node to permanently disable it.

The simulator advances when an inventory, heartbeat or control operation reconciles the queue. Refresh to observe elapsed time. Generated GPU, CPU, memory, power and latency values illustrate load. They never enter the real node totals, customer ledger, invoices or ROI history.

## Operator API

Sign in as the platform owner. Include the session cookie and `X-CSRF-Token` on mutations as described in the [API contract](CLOUD_API.md). The following paths start at `/v1/owner/nodes`.

| Method and suffix | Input | Effect |
| --- | --- | --- |
| GET | None | Read node state, separate actual and simulated aggregates, 128 latest reservations and configured provider flags. |
| POST | `name`, `kind`, `models` and optional `slots`, `gpu_count`, `gpu_model`, `vram_total_gb` | Register existing hardware as `local`, `rented` or `private`, or create a `simulated` fixture. Returns `node` and a one-time `token` for a real worker. |
| POST `/{id}/deploy` | `models` and optional `slots` | Change desired allocation on an idle node. Only models both desired and reported ready can receive reservations. An empty list removes the allocation. |
| POST `/{id}/drain` or `/{id}/resume` | Empty | Block new assignments or restore eligibility. Existing work can finish when the worker stays healthy. |
| POST `/{id}/rotate` | Empty | Invalidate the last credential and return a replacement for a real worker. Store it in the operator secret manager. |
| POST `/{id}/revoke` | Empty | Invalidate credentials permanently, remove capacity and requeue outstanding reservations. |
| POST `/simulate` or `/reservations` | `model`, optional `priority`, `duration_seconds` and `vram_gb` | Schedule only in the synthetic pool or only in the real pool, respectively. |
| POST `/jobs/{job_id}/cancel` | Empty | Cancel a queued or running reservation and release its slot. |

Use stable non-sensitive model identifiers such as `team/model:small`. The pilot caps inventory at 64 registration records including revoked records, each with up to 64 slots and 16 model names. The admission limit is 128 waiting requests per pool. Jobs displaced by an outage may temporarily take the queue above that threshold. A waiting request ages out after one day.

## Connect a worker

Use a local process or a previously approved private tunnel. Never transmit the credential in a URL. The server stores a digest of a random node token. A token only authorizes the corresponding node’s worker routes. If it is lost, rotate it.

### Measure this host without accepting reservations

1. Run `python deploy/cloud/heartbeat.py` on the host. This preview prints a local JSON object marked `simulated: false` and opens no network connection. Disk capacity and free space refer to the filesystem containing the current directory. When the environment already has `psutil`, it also reports a short CPU sample, host memory and uptime. GPU and power measurements require a separate instrumented worker.
2. Start a trusted local Atlas instance. Register a new `local` node and store its one-time token in the operator secret manager. Use `models: []` for a monitor. Copy the node ID from its owner dashboard details.
3. From the repository root, replace `NODE_ID` in `python deploy/cloud/heartbeat.py --node-id NODE_ID --watch`. For the Compose host add `--port 8080`. Enter the token at the hidden prompt. Omit `--watch` to send just one sample. The reporter uses only `127.0.0.1` and ignores the response body.
4. Refresh the owner dashboard. The node should show a real report and no available inference slots. The monitor has no running or queued inference of its own. It never advertises a ready model, downloads software or executes jobs. Stop with Ctrl+C and refresh after 90 seconds to confirm stale-node exclusion.

### Implement an instrumented worker

Send an authenticated `POST /v1/nodes/{node_id}/heartbeat` about every 30 seconds. Set `Authorization` to `Bearer ` followed by the node token, and `Content-Type` to `application/json`. The example below shows the supported fields using invented measurements.

```json
{
  "models": ["team/model:small"], "healthy": true,
  "gpu_utilization_pct": 43.5, "vram_used_gb": 9.2,
  "cpu_pct": 28, "ram_pct": 36.5, "ram_total_gb": 64,
  "temp_c": 56, "power_w": 147, "latency_ms": 18,
  "disk_total_gb": 1000, "disk_free_gb": 675,
  "active_requests": 1, "queue_length": 2, "uptime_seconds": 4800
}
```

The worker supplies measurements. Atlas trusts the authenticated reporter and does not independently attest hardware. Report aggregate memory across the GPUs, average GPU utilisation, maximum temperature, total power and measured network latency. Omit unavailable sensor fields. A missing GPU reading appears as unknown. Explicit VRAM reservations require a current memory reading. The scheduler treats worker-reported activity and Atlas reservations as separate commitments, so report other workloads in the activity and memory counters for capacity calculations.

The reply contains `desired_models`, `status` and `reservations`. A site operator should validate model provenance, licensing, memory fit and an offline health check before adding a model to the worker’s next ready list. Atlas sends no shell or installation instructions. For a finished reservation the holding worker sends `POST /v1/nodes/{node_id}/jobs/{job_id}/complete` with its bearer credential and an empty body. A real lease reaching its time limit without confirmation becomes expired. A synthetic lease completes using the simulation clock.

### Scheduling and recovery

- Priority is 0–9, with 9 first and 5 the default. Equal priorities run in submission order. An unplaceable request does not block other models. A running job is never preempted just for a higher priority.
- A lease lasts 1–3,600 seconds, default 60. The scheduler filters by pool, health, model readiness, free slots and available VRAM. It prefers the smallest ratio of active, reserved and waiting work to configured slots. Lower reported latency breaks ties.
- A worker reporting `healthy: false` or missing a heartbeat for 90 seconds stops receiving work. Outstanding leases are returned to the queue at the next reconciliation. Renew health reports before resuming service. A former holder cannot complete a lease reassigned to another node.
- For planned maintenance, drain, keep reporting until all active work finishes, stop the worker, update its allocation, restart heartbeats and resume. SQLite transactions persist reservations across restarts.
- The scheduler is a single-host capacity planner. Before automating real remote jobs, add worker-side leases with per-attempt fencing, idempotent result delivery, protected artifact transfer, workload identity, signed deployment manifests and tenant-specific dispatch authorization. No real model execution, network transfer or GPU-hour charge follows from a reservation.

## Configure a model endpoint

For each provider, use the indicated prefix followed by `_MODEL`, `_URL`, `_TOKEN` and `_APPROVED`. A nonempty model identifier and explicit approval value `yes` are required. Supply secrets at runtime through the operator’s secret store. Do not commit them or expose them to browsers. Endpoint settings are server-wide. Leave providers disabled when organisations have different data-processing approvals.

| Provider ID | Prefix | Expected endpoint and protocol |
| --- | --- | --- |
| `ollama` | `ATLAS_CLOUD_OLLAMA` | `http://127.0.0.1:11434/api/chat`, non-streaming message object |
| `vllm` | `ATLAS_CLOUD_VLLM` | `http://127.0.0.1:8000/v1/chat/completions`, chat completions on an existing CPU or NVIDIA server |
| `huggingface` | `ATLAS_CLOUD_HUGGINGFACE` | `http://127.0.0.1:8080/v1/chat/completions`, local compatible runtime serving an approved Hugging Face model |
| `external` | `ATLAS_CLOUD_EXTERNAL` | Explicit HTTPS hostname, port 443, `/v1/chat/completions`, token and `ATLAS_CLOUD_ALLOW_EGRESS=yes` required |

An operator can override a local port while retaining the path and numeric loopback destination. For example, on a workstation already running an approved model, use the following in a new PowerShell process. Replace the model identifier with one already present in that runtime.

```powershell
$env:ATLAS_CLOUD_OLLAMA_MODEL = "team/model:small"
$env:ATLAS_CLOUD_OLLAMA_APPROVED = "yes"
.\.venv\Scripts\python.exe cloud.py serve
```

No endpoint is probed on startup. “Configured” means its settings were accepted. The [provider adapter](../atlas_cloud/providers.py) uses a 20-second default deadline, up to four concurrent calls, a 128 KiB response cap, no redirects and no automatic tool execution. The adapter returns backend-reported token counts where available. The application separately labels estimates. The adapters use direct connections without inherited HTTP proxy settings.

Keep `external` disabled until both an operator and the data owner have approved that particular destination and its data handling, retention, testing and costs. Use independent firewall controls to restrict outbound destinations and protect DNS. The standard [Compose deployment](../deploy/cloud/README.md) passes no provider credentials.

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/cloud -p "test_compute*.py" -v
```

Tests use an in-memory SQLite database, a deterministic clock and mocked network transports. They cover owner authorization, credential filtering, rotation, revocation, stale workers, drain and recovery, admission limits, scheduling, unknown measurements, loopback reporting, model readiness, isolation between the two pools and provider responses. Physical GPU speed and availability still require measurements on the intended hardware.
