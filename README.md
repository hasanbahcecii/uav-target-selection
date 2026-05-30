# TEKNOFEST Combat UAV — Target Selector Model

Multi-architecture deep learning pipeline for autonomous target selection. The UAV selects the optimal target among 3–15 rival UAVs for a **4-second lock-on** engagement.

Ideal target: **closest, directly ahead, same heading, slow to escape.**

> **Note:** Source code is not public due to TEKNOFEST competition confidentiality.

---

## Architecture Comparison

Four architectures benchmarked on the v3 dataset (15,000 scenarios, 9 behaviour types, T=6, margin≥0.10).

| Model | Val Acc | Parameters | Decision |
|---|---|---|---|
| TCN (baseline) | 82.2% | 10,700 | Reference |
| TCN + Global Context | 88.1% | 19,969 | — |
| GNN + GRU | 88.7% | 20,690 | — |
| **Full Transformer** | **91.5%** | **137,857** | **✅ Production** |

**Selection rationale:** Full Transformer outperformed GNN+GRU by 2.8 pp. Ground station GPU inference <1ms — less than 1% of the 1 Hz telemetry budget.

---

## All Experiments — Chronological

| Model | Dataset | T | Margin | Val Acc | Train Acc | Gap |
|---|---|---|---|---|---|---|
| TCN | v2 | 4 | 0.05 | 82.2% | 83.3% | 1.1% |
| TCN + Global Context | v2 | 4 | 0.05 | 84.9% | 87.9% | 3.0% |
| GNN (large) | v2 | 4 | 0.05 | 85.3% | 89.6% | 4.3% |
| Transformer | v2 | 4 | 0.05 | 86.1% | 89.7% | 3.6% |
| GNN + GRU | v3 | 6 | 0.10 | 88.7% | 93.0% | 4.3% |
| TCN + Global Context | v3 | 6 | 0.10 | 88.1% | 90.4% | 2.7% |
| **Full Transformer** | **v3** | **6** | **0.10** | **91.5%** | **96.0%** | **4.5%** |

Dataset upgrade impact (v2→v3) on Transformer: 86.1% → 91.5% (+5.4 pp). Primary drivers: cleaner labels (margin≥0.10 filter) and longer temporal context (T=6).

---

## Dataset History

| Property | v1 | v2 | v3 (final) |
|---|---|---|---|
| Scenarios | 3,000 | 10,000 | 15,000 |
| Behaviour Types | 3 | 6 | 9 |
| Window Size | T=4 | T=4 | T=6 |
| Margin Filter | ≥0.05 | ≥0.05 | ≥0.10 |
| Ambiguous Rate | 10.7% | 9.7% | ~5% |
| Samples After Filter | 259,785 | 876,131 | 1,185,107 |

### v3 Behaviour Types

| Type | Share | Motion | Why Added |
|---|---|---|---|
| Pursuer | 15% | Approaches ego | Core scenario |
| Evader | 15% | Flees from ego | Core scenario |
| Random | 20% | Random walk | Noise |
| Flanker | 10% | Side approach | Added in v2 |
| Zigzag | 10% | Zigzag motion | Added in v2 |
| Formation | 10% | Group flight | Added in v2 |
| Spiral | 10% | Expanding spiral | Hard temporal pattern |
| Orbit | 5% | Fixed-radius orbit | Always close — hard lock |
| Kamikaze | 5% | Approaches t<60, sudden turn t≥60 | Behaviour transition |

---

## Full Transformer Architecture

```
Input: (B, N, T=6, F=8)   B=batch, N=variable rival count

N-wise Normalisation        → preserves inter-UAV comparison signal
Input Projection            → F=8 → d_model=64
Learned Positional Encoding → (B*N, 6, 64)
Temporal Attention ×2       → 6-timestep history per UAV
Temporal Pooling            → mean over time → (B*N, 64)
Spatial Attention ×2        → UAVs attend to each other → (B, N, 64)
Score Head                  → (B, N) → argmax → target selection
```

| Metric | Value |
|---|---|
| Val Accuracy | 91.5% |
| Train Accuracy | 96.0% |
| Train/Val Gap | 4.5% |
| Parameters | 137,857 |
| d_model / n_heads | 64 / 4 |
| Temporal + Spatial Layers | 2 + 2 |
| Theoretical ceiling | ~95% (ambiguous ~5%) |
| Inference (RTX 3050, GPU) | <1ms |

---

## Feature Vector (F=8)

| Index | Feature | Description | Source |
|---|---|---|---|
| 0 | dx | East-West distance delta (m) | geometry.py |
| 1 | dy | North-South distance delta (m) | geometry.py |
| 2 | distance | Euclidean distance (m) | geometry.py |
| 3 | bearing | Rival's positional angle (rad) | geometry.py |
| 4 | heading_diff | Rival heading alignment (rad) | geometry.py |
| 5 | rel_speed | Speed difference (m/s) | geometry.py |
| 6 | bearing_diff | Ego turn required to face rival (rad) | geometry.py |
| 7 | escape_speed | Escape rate — dist[t]-dist[t-1] (m/s) | temporal_buffer.py |

---

## Target Scoring Function

Used **only for training label generation** — the model learns to replicate this behaviour, not memorise the formula.

```python
score = -2.0 * clip(distance / 800, 0, 1)      # prefer closer
       -1.0 * bearing_diff / 180                # prefer target ahead
       -0.8 * heading_diff / 180                # prefer same heading
       -0.2 * clip(escape_speed / 30, 0, 1)     # prefer slow escape
       -0.2 * clip(rival_velocity / 30, 0, 1)   # prefer slow target
```

---

## Deployment

Runs on ground station GPU. Telemetry arrives at 1 Hz — model consumes <1% of the 1000ms budget.

| Component | Value |
|---|---|
| Inference (RTX 3050, GPU) | <1ms |
| RF Link Latency | ~10–30ms |
| Total Decision Latency | ~15–35ms |
| Share of Telemetry Budget | ~2–4% |

---

## Known Limitations

- All training data is synthetic — real flight fine-tuning recommended
- Altitude (3D) not used — 2D kinematic features only
- Per-behaviour accuracy breakdown not yet completed
- Theoretical ceiling ~95% due to ~5% ambiguous samples

---

## Next Steps

| Priority | Task |
|---|---|
| High | SITL integration test |
| High | Per-behaviour eval (kamikaze / orbit / spiral) |
| Medium | Transformer ONNX export |
| Low | Fine-tuning on real flight data |
