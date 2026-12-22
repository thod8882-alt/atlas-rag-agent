# Atlas AI Cloud preview

These screens show the local pilot at [ad881e7](https://github.com/thod8882-alt/atlas-rag-agent/commit/ad881e70903d417cf60efde83f5f3a7e49b21b40) with disposable sample data. The organisation names, contracts and nodes are fictional. The application calculated the subscription totals and produced the cited answer locally. No payment or remote inference service was connected.

The owner-only hosted preview uses the same frontend with a fixed snapshot of the sample data. Choose **Owner** to explore the infrastructure and subscriptions or **Customer** to open the saved chat. The hosted preview disables writes, new questions and changes to the cost assumptions. Run the full application locally to test those features.

[Owner dashboard](#owner-dashboard) · [Customer chat](#customer-chat) · [Knowledge bases](#knowledge-bases) · [Compute](#compute) · [Run locally](#run-locally)

## Owner dashboard

Review the example organisations, expected subscription amounts and metered requests. A missing cost means the operator has yet to record an expense. The dashboard keeps those gaps visible.

![Atlas owner dashboard with sample subscriptions and usage](preview/overview.png)

## Customer chat

The preview asks a question about library hours. Local retrieval selects a passage from the studio handbook and includes the source alongside the answer.

![Atlas customer chat with a saved, cited answer](preview/chat.png)

## Knowledge bases

The customer workspace lists its own uploaded documents. Administrators can configure the default model and choose which knowledge base an agent uses.

![Atlas customer knowledge bases with sample files](preview/documents.png)

## Compute

Simulated workers illustrate capacity, model assignments and scheduling. These values do not measure any physical GPU.

![Atlas compute screen with simulated workers](preview/nodes.png)

## Run locally

Use the [Windows setup guide](HANDOVER.md#start-on-windows) to prepare a local CPU environment. For Linux, WSL and containers, see the [deployment guide](../deploy/cloud/README.md).

In PowerShell 7, replace the example address and create the owner once.

```powershell
.\start-atlas-cloud.ps1 -OwnerEmail owner@example.org
```

Subsequent runs use `.\start-atlas-cloud.ps1`. Open `http://127.0.0.1:8787/` on that computer. The installed application starts with your own database and requires sign-in. The screenshots use a separate, read-only demonstration harness. That harness and its temporary access credentials are excluded from the repository.
