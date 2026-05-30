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

## 2026-05-30 — Potential memory leak in P_H_Vault during training

Session C.0 audit (Step 6) revealed that all three backprop request types
(ErrorRequest against P_Loss, GradientRequest against P_Grad, TokenRequest
against P_H_Vault) use PeekOnly=true. P_H_Vault's read-count tracking is
only decremented on non-peek reads. No non-peek consumer of P_H_Vault was
identified in the audited code paths.

Hypothesis: vault entries accumulate one per (TraceID × hidden node × layer)
during training and are only released when the actor shuts down.

Not blocking the current migration — Session C will replace the vault with
a BroadcastPlace, where this leak cannot occur (every subscriber reads
exactly once and channel closure handles cleanup). Worth verifying after
migration whether memory usage drops.

No action taken in Session C.0.
