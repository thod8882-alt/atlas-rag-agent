# Atlas AI Cloud billing and capacity planning

This installation records usage locally. It cannot accept money, reconcile bank statements, issue a tax invoice or activate a merchant account. All plan prices are VND hypotheses for a private pilot in Vietnam. Dashboard amounts represent configured terms and metered activity. A subscription does not establish that a customer has paid.

## Customer plans

| Proposed plan | Monthly VND | Successful requests per UTC month | Stored documents |
| --- | ---: | ---: | ---: |
| Starter | 299,000 | 1,000 | 100 MiB |
| Professional | 999,000 | 10,000 | 1 GiB |
| Business | 2,999,000 | 100,000 | 5 GiB |
| Enterprise | Negotiated | 500,000 | 10 GiB |

Each organisation receives a snapshot of its own terms. The platform owner can adjust limits, monthly rates and unit prices independently. Use `PUT /v1/owner/subscriptions/{org_id}`. Changing a plan resets limits and rates to that plan’s defaults unless the request supplies replacements. Updating the same plan preserves omitted fields. A new Enterprise plan can be created unpriced. Set an explicit monthly contract amount when updating it. A custom rate of zero is valid.

Example of a hypothetical contract for testing the calculator only

```json
{
  "plan": "enterprise",
  "status": "active",
  "monthly_vnd": 4000000,
  "request_limit": 50000,
  "storage_limit_bytes": 5368709120,
  "request_vnd": 5,
  "input_million_vnd": 8000,
  "output_million_vnd": 16000,
  "gpu_hour_vnd": 20000,
  "storage_gib_vnd": 9000
}
```

Subscription states are `active`, `suspended` and `cancelled`. The organisation has a separate access switch. Both have to be active for new inference and uploads. Deleting files releases storage. Changes apply immediately. There is no recurring invoice generation, proration or scheduled plan transition. The monthly quota does not reset when a plan changes.

## Usage and grants

A signed-in customer calls `GET /v1/billing` or `GET /v1/billing/ledger?limit=50&offset=0`. The server derives scope from the authenticated organisation. Ledger entries are newest first. The maximum page size is 200. The owner sees aggregate totals at `GET /v1/owner/finance`.

- The application supplies usage counters. A unique pair of organisation and request ID prevents double posting. Reusing an ID with different measurements raises a conflict.
- The quota preflight protects capacity. The final check, event insertion and corresponding data change belong in one write transaction. Call `record` in the same transaction as the stored answer or file change. The ledger has no update or delete endpoint. Deleting an organisation cascades through its records. Backups retain older snapshots until the operator expires them.
- Successful inference consumes one quota unit. Failed requests can record actual expenditure and latency but add no fee. Upload and deletion events do not consume request quota. Current storage equals the sum of all byte changes, across months.
- Usage charges default to zero. An optional contract charges per successful inference, million **measured** input and output tokens, measured GPU-hour and GiB uploaded. Storage billing in this version is per GiB accepted, with a separate standing capacity limit. Deletion does not refund earlier ingestion. The application must supply worker timing before GPU billing is possible. Simulated nodes and wall-clock CPU latency are never substitutes for GPU measurements.
- Counts marked `estimated_tokens` are for diagnostics. They add no token fee. An absent provider cost remains unknown. For a flat-rate contract all optional rates are zero. Use only the dimensions intended by the contract because nonzero rates add together.

For each successful event, the raw fee in VND is

```text
requests × request_vnd
+ (measured_input × input_million_vnd + measured_output × output_million_vnd) / 1,000,000
+ measured_gpu_ms × gpu_hour_vnd / 3,600,000
+ max(0, uploaded_byte_change) × storage_gib_vnd / 1,073,741,824
```

The ledger stores a snapshot of the terms and the remaining fractional VND using one integer denominator. Each event posts the whole dong accrued since the last posting. Sub-dong fractions carry within the UTC calendar month and expire at the next month boundary. This avoids rounding an entire stream of small fees down to zero.

The owner can grant test compute credits with `POST /v1/owner/credits/{org_id}` and a body such as `{"amount_vnd":20000,"reference":"pilot-grant-0042"}`. The reference is a non-sensitive internal identifier. The same amount and reference on the same organisation have no further effect. A different amount on the same reference returns a conflict. Credits apply to future metered usage up to the available balance. Unused credits remain across months. They never offset monthly subscriptions. `usage_vnd` is gross usage, `credits_used_vnd` is the amount applied this month and `due_usage_vnd` is their difference.

For a later Vietnamese bank-transfer or payment adapter, stage immutable provider events separately. Verify merchant, signature, event ID, currency, amount and invoice mapping before a human reviews a match. Reject duplicate events across tenants and hold mismatches for investigation. A settlement process would need durable receipts, reconciliation, refunds, tested merchant credentials and explicit approval. Do not connect unverified webhooks to the manual credit route. No such payment adapter runs here.

## Reconcile actual inference costs

Only the platform owner can read or add provider costs. Use an authenticated browser session. Supply its `X-CSRF-Token` for writes. The API never retrieves invoices or contacts a merchant. A cost is an expense associated with a recorded inference attempt. Entering one has no effect on fees, usage quotas, subscriptions or credits.

1. Read `GET /v1/owner/costs/{org_id}?missing_only=true&limit=50&offset=0`. This lists outstanding successful and failed attempts across all months, newest first. Responses omit document content, questions and answers. A page can contain at most 200 rows. Request the first page again after a batch, since reconciled items leave this filtered list.
2. Match the organisation and request ID to a verified metering line or provider expense. If several calls contributed to one request, reconcile their total once. Keep the original supporting records outside Atlas. Leave uncertain costs blank. Never infer expenditure from latency, simulated reservations, token estimates or customer prices.
3. Use `PUT /v1/owner/costs/{org_id}/{request_id}` with a JSON object containing `cost_vnd` and `reference`. Enter a whole number from 0 through 1,000,000,000,000 VND. Zero requires a confirmed zero cost. Use a unique internal allocation ID, 8–64 ASCII characters beginning with a letter or digit and continuing with letters, digits, periods, colons or hyphens. Never include credentials, customer data or raw invoices.
4. Read the list again without `missing_only` to check the stored cost, source, reference and reconciliation time. A `meter` cost was present on the original ledger entry. An `operator` cost was added separately. A missing cost has a null amount and source. Check `GET /v1/owner/finance` for current-month totals.

An identical retry returns the original record. Changing the amount or reference, reusing one allocation ID for another request or overriding a metered amount returns HTTP 409. Unknown requests, uploads and deletes return HTTP 404. Confirm the amount and allocation before submitting. The pilot has no correction or reversal endpoint.

Atlas stores the operator ID and posting time in `inference_costs`, keyed by organisation and request ID. The original usage ledger remains unchanged. A late posting belongs to the month in which the inference ran. The owner request list includes earlier months. Erasing the organisation removes both sets of records. Initialisation adds this table to existing version 1 databases without rewriting their usage history.

## Owner indicators

`mrr_vnd` sums the monthly values of active, priced organisations. The response counts active unpriced contracts separately. An inactive organisation contributes zero to recurring revenue. Historical usage for existing organisations stays visible.

The owner sees `costed_requests`, `uncosted_requests` and `cost_coverage_pct` for each organisation and the platform. Coverage is the percentage of recorded attempts with a metered or operator-confirmed cost, rounded to two decimals. Only complete coverage displays 100%. An empty month has null coverage. `known_cost_vnd` is the sum of all recorded costs. Until there is at least one attempt and full coverage, `cost_vnd`, the two unit costs and the margin remain unavailable.

The current indicator divides measured inference spend by attempts for cost per request and by successes for cost per success. Estimated contribution margin is `100 × (R − C) / R`, where `R` is active monthly pricing plus month-to-date net usage and `C` is known month-to-date inference spend. It is unavailable for absent requests, incomplete costs, unpriced active contracts or zero revenue. The indicator is a run-rate illustration. All-in profitability requires the operating assumptions below.

## Compare compute options

`GET /v1/owner/scenarios` gives example assumptions. `POST /v1/owner/scenarios` accepts overrides and produces 15 hypothetical rows. Inputs and outputs never create ledger charges. Prices default to zero. Replace them with your own measurements and quotes. The example utilisation and equipment inputs serve only to demonstrate the arithmetic.

One equivalent GPU-hour means a fixed amount of work on a specified reference GPU. To compare an API, measure the same workload, then divide API spend by equivalent hours. For rentals use the rate per active hour. Include reservations, idle commitments and other fixed costs separately when comparing a non-elastic rental. The planner assumes one month at a constant rate, repeated for its annual figures.

| Input | Meaning |
| --- | --- |
| `gpus`, `monthly_hours`, `utilisation_pct` | Count, available hours per GPU, share doing useful work. The three scenarios multiply utilisation by 0.7, 1 and 1.3, capped at 100%. |
| `revenue_per_gpu_hour_vnd` | Revenue attributed to one equivalent busy GPU-hour. |
| `api_per_hour_vnd`, `rental_per_hour_vnd` | Rate per equivalent API hour or rented busy GPU-hour. Both modes omit equipment ownership costs. |
| `hardware_vnd`, `life_months`, `maintenance_pct` | Total capital across all owned GPUs, straight-line life and annual maintenance reserve as a percentage of capital. |
| `watts_per_gpu`, `idle_watts_per_gpu`, `electricity_per_kwh_vnd`, `pue` | Active watts, idle watts, power price and facility energy multiplier. The cooling line includes all non-IT PUE overhead. |
| `colocation_monthly_vnd` | Monthly colocation fee excluding electricity already counted. |
| `facility_capex_vnd`, `facility_monthly_vnd` | Additional capital and fixed monthly cost of the independent data centre. |
| `overhead_monthly_vnd`, `cac_vnd`, `new_customers` | Common operating costs, cost to acquire one customer and monthly new customers. |

For the three owned modes, capacity `H = gpus × monthly_hours` and busy hours `B = H × utilisation_fraction`. Monthly IT energy in kWh equals `(idle_watts × H + (active_watts − idle_watts) × B) / 1,000`. Electricity cost is IT energy times the kWh rate. Additional facility energy costs `electricity × (PUE − 1)`. Annual maintenance reserves are divided by 12.

| Output | Calculation |
| --- | --- |
| Revenue | Busy hours times unit revenue |
| Direct cost | Cloud cost + electricity + cooling + depreciation + maintenance reserve + facility fee |
| Unit cost and revenue | Each monthly amount divided by busy hours |
| Gross margin percentage | 100 × (revenue − direct cost) / revenue |
| Operating profit | Revenue − direct cost − overhead − CAC × new customers |
| Break-even utilisation percentage | 100 × fixed monthly costs including idle energy / (capacity hours × contribution per active hour). Contribution excludes variable power and cloud costs. A value over 100 means the target is outside capacity. |
| Annualised ROI percentage | 1,200 × monthly operating profit / capital |
| Payback months | Capital / positive monthly cash contribution, where cash contribution equals operating profit plus depreciation |
| Cumulative cash flow | Month zero is negative capital. Add one monthly cash contribution for each of the next twelve months. |

Undefined ratios return `null`. VND totals are rounded after calculation. There is no financing, tax, resale, demand growth or discount rate in this model. Compare real measured throughput, support requirements, uptime and capital constraints before considering an investment.

## Reproduce locally

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/cloud -p "test_economics*.py" -v
```

See [the ledger](../atlas_cloud/economics.py), [the planner](../atlas_cloud/finance.py) and [the worked scenarios and isolation tests](../tests/cloud/test_economics.py).
