# Atlas AI Cloud

**Paused on 24 December 2026.** Development is focused on the personal Atlas agent. The cloud code and tests remain in place, and the steps below still apply. Run commands from the repository root.

The local multi-tenant pilot is a separate service. It reuses the document pipeline and keeps the original private library and settings separate. Use Python 3.14, one server process and an encrypted local volume. See [operator setup](HANDOVER.md) for a fresh installation.

On the prepared Windows workstation, run `.\start-atlas-cloud.ps1 -OwnerEmail owner@example.org` in PowerShell 7 using your own email. The password prompt is hidden. On later starts run `.\start-atlas-cloud.ps1`. To use Python directly, substitute the operator address below and create the first owner only once.

```powershell
$python = ".\output\venvs\cloud\Scripts\python.exe"
& $python cloud.py owner --email owner@example.org
& $python cloud.py serve
```

Open [the private dashboard](http://127.0.0.1:8787/) and create a test organisation. Sign in as its administrator to upload a synthetic file, ask a question, create an agent or review usage. Billing is a simulation of contract terms and recorded activity. No payment provider is active. Review [security and release limitations](PROJECT_STATE.md) before any customer use.

- [Architecture and component map](ARCHITECTURE.md) · [Developer API](CLOUD_API.md) · [Computing infrastructure](COMPUTE.md)
- [Unit economics](ECONOMICS.md) · [Roadmap](ROADMAP.md) · [Recovery](RECOVERY.md) · [Deployment](../deploy/cloud/README.md)
- [Private model training and validation](TRAINING_RESULTS.md) · [Generation benchmark](GENERATION_BENCHMARK.md)

The optional operator guide compiles with `python docs/build_guide.py --cloud` using `markdown-it-py`. The personal guide uses the same command without `--cloud`.
