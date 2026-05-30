## 2026-05-29 - Baseline non-determinism finding (Phase 4)

During Phase 4 of the batch push-through refactor, attempted bit-for-bit
regression against a Phase 0 baseline. Failed. Investigation showed the
current CPN-KAN engine produces 1-ULP-level drift between runs at
identical config and seed.

Sources identified:
1. Concurrent backprop edges write to P_W in scheduler-determined order.
   Floating-point addition non-associativity causes 1-ULP drift per cycle,
   accumulating over training.
2. Go map iteration order is deliberately randomised. P2_SmartPlace,
   S3_SharedFeaturePlace shutdown-drain paths iterate maps.
3. T1 wall-clock flush timer (5ms) is OS-scheduler-dependent.

Implications:
- Refactor regression testing switched to statistical equivalence
  (10x noise-floor tolerance).
- Sources 1 and 2 are eliminated by Phases 5 and 10 respectively.
- Source 3 is now config-driven via batch_flush_ms.
- The post-refactor engine should become substantially more deterministic
  than the current one, which improves reproducibility for research workflows.
