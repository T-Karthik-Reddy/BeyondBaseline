# Low-Latency Payment Fraud Detection Stack

You are architecting a real-time **Payment Fraud Detection Service** sitting directly on the synchronous card authorization path.

## Workload & Infrastructure Assumptions

- **Daily payment volume:** `17,280,000` transactions/day (`86,400` seconds/day), with a `4×` flash-sale peak burst factor.
- **Stateful velocity store:** Rolling `1h / 24h / 7d` spend and attempt counters for `80,000,000` active cards/accounts, consuming `256 bytes` per account in RAM (including key/index overhead).
- **Checkout p99 latency SLA:** `50 ms` hard cap:
  - API gateway + schema validation: `5 ms`
  - Online velocity store read: `12 ms`
  - Post-score rules engine + ledger audit write: `8 ms`
  - Network jitter margin: `5 ms`
  - **Question:** What is the remaining latency budget for **ML model scoring**?
- **Review queue & precision economics:**
  - The decision threshold sends `0.05%` (`0.0005`) of daily transactions to the manual review queue.
  - Each fraud analyst reviews `160` alerts per day.
  - `75%` of flagged alerts are legitimate transactions (false positives, i.e., `25%` precision), and each false positive costs `$4.00` in lost margin and customer support overhead. Compute the **daily** expected false-positive cost.

Complete all six capacity fields and choose the architecture that handles severe weekend concept drift without violating the `50 ms` p99 cap.
