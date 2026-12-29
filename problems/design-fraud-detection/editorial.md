# Editorial: Payment Fraud Capacity & Drift Control

- **Peak Burst TPS:** `(17,280,000 / 86,400) × 4 = 200 × 4 = 800 TPS`.
- **Velocity Store RAM:** `80,000,000 × 256 bytes = 20.48 GB` (`19.07 GiB`).
- **ML Model Latency Budget:** `50 - (5 + 12 + 8 + 5) = 20 ms`.
- **Daily Manual Alerts:** `17,280,000 × 0.0005 = 8,640 alerts/day`.
- **Required Analyst Capacity:** `8,640 / 160 = 54 analysts`.
- **Daily Expected FP Cost:** `8,640 × 0.75 × $4.00 = $25,920 / day`.

> **Key engineering insight:** In payment fraud, **false positives have direct dollar cost** (`$25.9K/day` here), and synchronous latency is strictly bounded (`20 ms` for the ML scorer). Separating a fast, calibrated inline GBDT from an asynchronous shadow deep/graph model lets teams recalibrate thresholds per segment during weekend drift without blowing the `50 ms` checkout SLA.
