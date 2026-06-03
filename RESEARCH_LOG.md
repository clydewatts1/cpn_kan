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

## 2026-05-30 — Activation-after-summation in FanInAggregator deferred

Session C.1 design considered adding pointwise activation functions
(ReLU, sigmoid, tanh, GELU, etc.) inside the FanInAggregator's Finalise
step. The current AggregationStrategy interface (Identity / Combine /
Finalise) is shape-compatible — Finalise can apply any pointwise
function. SumStrategy returns Finalise=identity, preserving current
P_H behaviour.

The activation work is deferred because it requires three coordinated
changes beyond just adding a new strategy:

  1. The AggregationStrategy interface gains a FinaliseDerivative method:
       FinaliseDerivative(partial T, numInputs int) T
     This returns d(Finalise(p, n))/dp for the activation. Backprop
     edges chain this derivative into the gradient flow. For all
     current linear strategies (SumStrategy and any future
     sum/product/max), FinaliseDerivative returns 1.

  2. P_H_Vault's payload extends to store the pre-activation sum
     (currently only stores the input vector). Backprop needs both:
     the input vector to re-evaluate spline basis, AND the
     pre-activation sum to evaluate FinaliseDerivative at.

  3. Backprop edges multiply their incoming gradient by
     FinaliseDerivative(pre_activation_sum, numInputs) before
     propagating it back to the spline edges.

When this future session lands, it can extend the interface without
breaking SumStrategy — SumStrategy gets a one-line FinaliseDerivative
method returning 1, and all existing behaviour is preserved.

Concrete strategies that become available with this future work:
  - SumWithReLU
  - SumWithSigmoid
  - SumWithTanh
  - SumWithGELU
  - SumWithSoftplus
  - SumWithLeakyReLU

Out of scope until then. No action required for Session C.

## 2026-06-03 — Refactor Complete: Full Batch Push-Through Architecture

All planned refactor sessions (C.2a through Session 15) are complete.
The codebase now uses a uniform concurrency model throughout:
- All places are Place[T] or BroadcastPlace[T]
- All transitions are stateless goroutines
- No peek/consume protocol, no shared mutable state
- Bit-reproducible training (loss_std = 0.000 across repeated runs)
- EdgeBehaviour interface in place for CrystalKAN extensions

Final baseline: pred_tol=4.716e-05, loss_tol=1.000e-09 (see baseline/TOLERANCE.txt)
