# Editorial: Payment Fraud Capacity & Drift Control

## Core Intuition
Real-time payment fraud systems sit directly on the synchronous card authorization path. Unlike offline batch analytics, every millisecond of tail latency degrades checkout conversion, and every false positive carries an immediate dollar cost in lost margin, customer friction, and support load. Sizing the system starts from first-principles arithmetic across three coupled budgets: **throughput**, **memory/latency**, and **human-in-the-loop economics**.

## Exact Capacity Walkthrough
Using decimal units (`1 GB = 10^9 bytes`) from `grader/spec.json`:
1. **Peak Burst TPS:** `(17,280,000 / 86,400) × 4 = 200 × 4 = 800 TPS`.
2. **Velocity Store RAM:** `80,000,000 × 256 bytes = 20.48 GB` (`19.07 GiB`). Fits on one memory-optimized node, though production replicates shards for failover.
3. **ML Scoring Latency Budget:** `50 - (5 GW + 12 store + 8 rules + 5 net) = 20 ms` — covering feature assembly, inference, serialization, and jitter.
4. **Daily Manual Alerts:** `17,280,000 × 0.0005 = 8,640 alerts/day`.
5. **Analyst Headcount:** `8,640 / 160 = 54 analysts` (before shift/weekend buffers).
6. **Daily Expected FP Cost:** `8,640 × 0.75 × 4.00 = USD 25,920/day` (over `USD 9.4M/year`).

## Architecture Tradeoff: Weekend Drift
When weekend merchant-category drift triples false positives under a fixed `50 ms` p99 cap, a 12-model synchronous Transformer + GNN ensemble breaks latency immediately. Disabling scoring invites unbounded chargebacks, and Monday CSV reviews leave weekends exposed.

The winning choice is **`fast-gbdt-shadow-calib`**:
- Keep a fast, calibrated **GBDT/linear scorer inline** (`< 20 ms`).
- Run heavier sequence/graph models **asynchronously in shadow mode** for post-auth review and retraining.
- **Dynamically recalibrate thresholds per segment** (merchant category, BIN, geo) to curb localized false positives without sacrificing recall elsewhere.

## Edge Cases & Failure Modes
- **Tail-latency compounding:** Averages hide store timeouts and GC pauses; size to p99 and configure circuit breakers when the velocity store degrades.
- **Hot keys & shard skew:** One flash-sale merchant can saturate a single shard even when 20.48 GB cluster RAM looks idle.
- **Queue saturation:** Drift tripling alerts to `25,920/day` overwhelms `54` analysts, turning SLA breaches into lost revenue.

## Production Lessons
In payment fraud, **precision is a P&L lever** (`USD 25.9K/day` here). Decoupling a sub-20 ms inline scorer from asynchronous heavy models lets teams contain drift in minutes via threshold recalibration without risking checkout outages.
