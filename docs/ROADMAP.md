# Atlas AI Cloud roadmap

Start from private Atlas at revision `07b23cd`. The cloud application runs separately. Keep the original database and model directories intact.

| Phase | Depends on | Acceptance criteria | Release gate |
| --- | --- | --- | --- |
| 1. Stabilise | Existing workstation | Inventory environments and model artifacts, repeat the offline suite and document reference scores. | Fail on a broken interpreter, missing restore path or regression in the private app. |
| 2. Customer pilot | 1 | Create two organisations. Prove documents, history, keys, agents, members and usage remain isolated through API tests. Meter completed requests exactly once. | Review access controls and retention with pilot customers. No payment processing. |
| 3. Compute | 2 | Run local CPU inference without paid services. Verify authenticated heartbeats, scheduling limits and stale-node exclusion with a simulator. | Validate an actual worker and its networking before external workloads. |
| 4. Economics | 2, 3 | Reconcile subscription, ledger and infrastructure figures. Reproduce zero-demand and break-even scenarios with unit tests. | Test willingness to pay for each proposed VND tier. Forecasts do not count as receipts. |
| 5. Operations | 1–4 | Verify migrations, isolation, backup restoration, rollback, health, load and security checks on an isolated copy. | Require independent review, dependency checks, TLS and a successful supervised restore before customer data. |
| 6. Owned hardware | 3–5 | Exercise drain and recovery on simulated capacity, then compare measured rental and owned cost per successful answer. | Obtain separate approval before renting, buying, deploying publicly or processing payments. |

## Commercial milestones

Begin with a private Vietnamese document Q&A pilot. Measure accepted answers with citations, time to first successful answer, repeat usage, unsupported claims and support cost per customer. Compare each plan against measured usage and interview customers before pricing a contract. Prefer rented capacity until sustained demand and the downside cash-flow scenario justify hardware. Revisit orchestration and clustering when a single host demonstrably misses the latency or availability target.
