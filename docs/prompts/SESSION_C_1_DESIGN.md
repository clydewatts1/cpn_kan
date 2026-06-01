# Session C.1 — P_H and P_H_Vault Migration Design

**Status:** Design proposal. No code changes in this session. Review and approve before Session C.2 begins implementation.
**Inputs:** Session C.0 audit findings (Steps 1–9). Read those alongside this document.
**Outputs of this session:** Your approval (or revision requests). The approved version becomes the contract for Session C.2.

---

## 1. Goal Statement

Replace the actor-based `P_H_HiddenPlace` and `P_H_VaultPlace` implementations with `BroadcastPlace[ForwardPayload]` instances, plus a new aggregator transition that feeds P_H's broadcast. After this migration:

- Layer 1+ forward edges consume hidden activations from a typed stream, not via `TokenRequest`
- Layer 1+ backprop edges consume basis vectors from a typed stream, not via `TokenRequest`
- The map-iteration source of non-determinism is fully eliminated from the deeper-layer path
- The P_H_Vault memory leak (RESEARCH_LOG 2026-05-30) is eliminated as a side effect
- The codebase moves one step closer to deleting `TokenRequest` entirely

The migration **does not** batch the edge math, delete `TokenRequest`, or migrate P_Grad/P_Loss. Those are subsequent sessions.

---

## 2. Out of Scope — Explicit DO NOT TOUCH List

The Phase 5+6 divergence was caused by the agent "tidying up" adjacent code that looked similar. To prevent recurrence, this list is absolute for Session C:

| Item | Why out of scope |
|---|---|
| `P_Grad_GradientPlace` actor | Same protocol family but different position in the network. Migration planned for future session. |
| `P_Loss_LossPlace` actor | Same protocol family but different position. Migration planned for future session. |
| `TokenRequest` struct in `core_structures.go` | Still in active use by P_Grad and P_Loss. Delete only after all three migrations complete. |
| `core_structures_test.go` | Tests `TokenRequest` semantics in isolation. Stays until `TokenRequest` is deleted. |
| `WeightReadRequest` field union | Listed in AGENTS.md 5.4 as legacy; removal is separate planned work. |
| The four edge transition files' **internal math** | Only the input-source wiring changes. Spline/LUT/backprop math unchanged. |
| `pGradIngress`, `pGradRequests` slices in `main.go` | These belong to P_Grad. Untouched. |
| `P_Grad_GradientPlace` actor launch line in the construction loop | The line `go P_Grad_GradientPlace(...)` stays. |
| Any layer-0 / S3 / S10 wiring | Already migrated in prior phases. |

If the agent finds itself editing any of these during Session C.2, it must stop and surface the conflict.

---

## 3. Architectural Shape

### 3.1 Replacing P_H

Current model (one P_H per hidden node, per hidden layer):

```
Forward edges (layer l-1, all feature edges)
   │
   │  per-feature Envelope tokens (numInputs sources)
   ▼
   pHIngress[l-1][node]  (channel)
       │
       ▼
   ╔═══════════════════════════════╗
   ║  P_H_HiddenPlace actor        ║
   ║  - aggregates numInputs       ║
   ║  - builds hidden activation   ║
   ║  - vaults with readCount      ║
   ╚═══════════════════════════════╝
       │
       │  TokenRequest peek/consume
       ▼
   pHRequests[l-1][node]  (channel)
       ▲
       │
Forward edges (layer l, numConsumers consumers)
```

Proposed model:

```
Forward edges (layer l-1, all feature edges)
   │
   │  per-feature Envelope tokens (numInputs sources)
   ▼
   p_h_in[l-1][node]  (*Place[ForwardPayload])
       │
       ▼
   ╔═══════════════════════════════╗
   ║  FanInAggregator transition   ║
   ║  - per-BatchID accumulator    ║
   ║  - emits Token[ForwardPayload]║
   ║    when numInputs reached     ║
   ╚═══════════════════════════════╝
       │
       │  Token[ForwardPayload]
       ▼
   p_h[l-1][node]  (*BroadcastPlace[ForwardPayload], numSubs = layers[l+1])
       │
       │  stream (Token[ForwardPayload])
       ▼ (per subscriber)
Forward edges (layer l, numConsumers consumers via Subscriber(j))
```

Key changes:

- The actor is replaced by **two CPN-idiomatic components**: a transition (aggregator) and a place (broadcast).
- The transition is a pure data transformation. The place is a pure FIFO with fan-out.
- No maps. No read-count tracking. No `TokenRequest` queue. No nil-reply shutdown protocol.
- Shutdown propagates naturally via channel close — the BroadcastPlace closes all subscriber channels when its input closes, and edges terminate via `for tok := range subChan`.

### 3.2 Replacing P_H_Vault

Current model:

```
Forward edge (one producer per hidden node, layer l-1)
   │
   │  Envelope (basis token: original input vector)
   ▼
   pHVaultIngress[l-1][node]  (channel)
       │
       ▼
   ╔═══════════════════════════════╗
   ║  P_H_VaultPlace actor         ║
   ║  - store directly             ║
   ║  - vault with readCount       ║
   ║  - serve via PeekOnly         ║
   ╚═══════════════════════════════╝
       │
       │  TokenRequest peek
       ▼
   pHVaultRequests[l-1][node]  (channel)
       ▲
       │
Backprop edges (layer l, numConsumers consumers, all peek)
```

Proposed model:

```
Forward edge (one producer per hidden node, layer l-1)
   │
   │  Token[ForwardPayload] (basis token)
   ▼
   p_h_vault[l-1][node]  (*BroadcastPlace[ForwardPayload], numSubs = layers[l+1])
       │
       │  stream (Token[ForwardPayload])
       ▼ (per subscriber)
Backprop edges (layer l, numConsumers consumers via Subscriber(j))
```

P_H_Vault is a **straight 1:1 replacement** — no aggregator needed, no intermediate place. The forward edge writes directly into the `BroadcastPlace`'s input via `Put(ctx, tok)`.

### 3.3 Why This Works Despite `PeekOnly`

Session C.0 Step 6 found backprop edges use `PeekOnly: true` against P_H_Vault. The reasoning is that multiple distinct backprop edges from the same source hidden node all need to read the same basis token without prematurely deleting it.

In the BroadcastPlace model, **every subscriber gets its own copy of every token**. The peek-vs-consume distinction is irrelevant — each subscriber reads its allocated stream exactly once and gets exactly the same data. The "multiple readers of one token" pattern is the *literal definition* of BroadcastPlace.

This means `PeekOnly` can be removed from the new code path entirely. It stays in the struct definition for P_Loss/P_Grad consumers until those are also migrated.

---

## 4. The FanInAggregator Transition

P_H_HiddenPlace's aggregation behaviour needs to be preserved exactly. Here's the proposed transition.

### 4.1 Behaviour Specification

- Accepts `Token[ForwardPayload]` inputs from a `*Place[ForwardPayload]` (the new `p_h_in[l-1][node]`)
- Each input token represents one feature's contribution to one hidden node, for one BatchID
- The transition maintains a per-BatchID accumulator: a map from BatchID to a partial sum and the count of contributions received
- When `numInputs` contributions have been received for a BatchID, the transition emits one `Token[ForwardPayload]` carrying the summed activation, and removes the BatchID from its accumulator
- Output goes to `p_h[l-1][node]` (the BroadcastPlace)

### 4.2 Why a Transition, Not a New Place Primitive

Two design choices were considered:

**Option A** (chosen): A standalone transition that maps `Token[ForwardPayload] (one of N)` → `Token[ForwardPayload] (one aggregated)`.

**Option B** (rejected): A new `AggregatingBroadcastPlace[T]` primitive combining aggregation and broadcast.

Option A is preferred because:

- It matches CPN ideology: places hold state, transitions transform. Aggregation is a transformation.
- It separates concerns: aggregation logic in one file, broadcast logic in `engine_types.go`.
- It composes with existing primitives — no new place type to design, test, or document.
- It mirrors how the original P_H_HiddenPlace actor was actually two things in one (aggregator + vault) — splitting them is the cleaner long-term design.

### 4.3 Proposed Signature

```go
// FanInAggregator consumes Token[ForwardPayload] inputs and emits one
// aggregated Token[ForwardPayload] per BatchID once numInputs contributions
// have been received for that BatchID.
//
// Aggregation rule: the output's Payload.X is a single-feature vector
// (one column) whose value is the elementwise sum of all inputs' first
// feature column. Payload.Y is taken from the first arrival; subsequent
// arrivals must carry an identical Y (verified in debug builds).
//
// The transition is per hidden node — one FanInAggregator goroutine per
// P_H location. The output FeatureIndices is set to []int{hiddenIndex}.
//
// Shutdown: when the input place closes, the transition drains any
// completed BatchIDs (none should be in-flight at shutdown if the network
// drained cleanly), then closes the output place and returns.
func RunFanInAggregator(
    ctx context.Context,
    in *Place[ForwardPayload],
    out *BroadcastPlace[ForwardPayload],
    numInputs int,
    hiddenIndex int,
    wg *sync.WaitGroup,
)
```

Note: no return value. Errors are logged via `slog` and propagate as context cancellation. This matches the pattern used by T2 in the current codebase.

### 4.4 Internal Behaviour (Pseudocode)

```go
type accumulator struct {
    sum      float64
    received int
    y        []float64
    traceIDs []uint64
}

state := map[uint64]*accumulator{}  // keyed by BatchID

for {
    tok, ok, err := in.Take(ctx)
    if err != nil || !ok {
        out.Close()
        return
    }

    acc, exists := state[tok.BatchID]
    if !exists {
        acc = &accumulator{
            y:        slices.Clone(tok.Payload.Y),
            traceIDs: slices.Clone(tok.TraceIDs),
        }
        state[tok.BatchID] = acc
    }

    // Sum the single-feature contribution (Payload.X is [B][1] per feature edge)
    for s := range tok.TraceIDs {
        acc.sum += tok.Payload.X[s][0]
    }
    acc.received++

    if acc.received == numInputs {
        outTok := Token[ForwardPayload]{
            BatchID:  tok.BatchID,
            TraceIDs: acc.traceIDs,
            Payload: ForwardPayload{
                X:              [][]float64{{acc.sum}},  // see Section 4.5
                Y:              acc.y,
                FeatureIndices: []int{hiddenIndex},
            },
        }
        if err := out.Put(ctx, outTok); err != nil {
            return
        }
        delete(state, tok.BatchID)
    }
}
```

### 4.5 Subtlety: B>1 Batch Aggregation

The pseudocode above sums a single feature's contributions for **one sample at a time**. For B=1 this is exactly what the current P_H does. For B>1 (when the rest of the network catches up to true batch math in later sessions), the sum should be elementwise across the batch — each sample's contribution summed independently.

**For Session C scope:** B=1 only. The pseudocode handles this correctly. When later sessions enable B>1 throughout the network, the aggregator will need an update to sum elementwise. This is documented but not implemented now.

Add an assertion in the transition: `if len(tok.TraceIDs) != 1 { return error }`. This makes the B=1 assumption explicit and surfaces a clear error if a future change accidentally passes a B>1 token through here before the aggregator is updated.

---

## 5. Migration Plan — Sub-Sessions

Session C.2 is broken into three sub-sessions (commits), each individually verifiable.

### 5.1 Session C.2a — Migrate P_H_Vault First

**Why first:** Simpler. No aggregator. Pure 1:1 swap. Lower risk. Builds confidence and shakes out any wiring surprises before tackling the aggregator.

**Steps:**

1. Add `p_h_vault[l-1][node]` BroadcastPlace allocation in the construction loop. Allocate them alongside the existing `pHVaultIngress` and `pHVaultRequests` channels — don't delete the old ones yet.
2. Forward edges' `vaultIngress chan<- Envelope` parameter is replaced with a `*BroadcastPlace[ForwardPayload]` parameter. The edge writes via `Put(ctx, ...)` instead of sending on a channel.
3. Backprop edges' `basisRequests chan<- TokenRequest` parameter is augmented with a `basisSubscriber <-chan Token[ForwardPayload]` parameter. When `basisSubscriber != nil`, that path is used; when it's nil, the old `basisRequests` path is used.
4. In `main.go`, wire deeper-layer backprop edges to use `basisSubscriber = p_h_vault[l-1][i].Subscriber(j)` instead of `basisReq = pHVaultRequests[l-1][i]`.
5. Stop launching `P_H_VaultPlace` actor goroutines.
6. The `pHVaultIngress` and `pHVaultRequests` slices remain allocated but unused. Mark with a comment `// PHASE C.3: DELETE` for the eventual cleanup.

**Verification:** build, vet, test, regression. The regression should pass with drift within tolerance.

**Re-baseline:** No. Drift expected to stay within tolerance because we've only changed shutdown semantics and removed map-iteration ordering, not the math.

### 5.2 Session C.2b — Add the FanInAggregator Transition (No Wiring Yet)

**Why second:** Adds the new component as a standalone unit with its own tests. Build stays green. No behaviour change yet.

**Steps:**

1. Create `FanInAggregator.go` containing `RunFanInAggregator` per Section 4.
2. Create `FanInAggregator_test.go` with three unit tests:
   - Single-contribution case (numInputs=1) → input passes through unchanged
   - Multi-contribution case (numInputs=3) → three contributions for the same BatchID sum correctly
   - Multi-BatchID interleaving → contributions from BatchID 1 and BatchID 2 do not contaminate each other
3. Run tests. Build green. Regression unchanged (the new transition isn't wired into the network).

**Verification:** build, vet, test (the new tests must pass), regression.

**Re-baseline:** No. Pure addition, no behaviour change.

### 5.3 Session C.2c — Migrate P_H

**Steps:**

1. Add `p_h_in[l-1][node]` Place and `p_h[l-1][node]` BroadcastPlace allocation. Existing `pHIngress`/`pHRequests` stay temporarily.
2. Launch the new FanInAggregator goroutine per hidden node, reading from `p_h_in` and writing to `p_h`.
3. Forward edges that previously wrote to `pHIngress[l][j]` (line ~936) now write to `p_h_in[l][j]`. The token type changes from `Envelope` to `Token[ForwardPayload]`.
4. Deeper-layer forward edges' `srcRequests chan<- TokenRequest` parameter is augmented with a `srcStream <-chan Token[ForwardPayload]` parameter — same pattern as the backprop edge change in C.2a. The existing `srcStream` parameter on the forward edge (currently only fed by S3 for layer 0) is now fed by `p_h[l-1][i].Subscriber(j)` for layer 1+.
5. Stop launching `P_H_HiddenPlace` actor goroutines.
6. Mark `pHIngress` and `pHRequests` slices with `// PHASE C.3: DELETE`.

**Verification:** build, vet, test, regression.

**Re-baseline:** **Yes — this is a planned re-baseline.** The aggregation order in `FanInAggregator` is deterministic (single-goroutine FIFO consumption) whereas the actor's aggregation order depended on Go's channel scheduler. Floating-point non-associativity means the per-prediction values will shift slightly. Drift will likely sit at the 10⁻⁶ to 10⁻⁵ range — comfortably within the current `pred_tol` of 4.229e-03 — but to keep the regression budget honest for later sessions, we capture a fresh 5-run baseline immediately after C.2c.

Process for the re-baseline (per `CPN_KAN_REGRESSION_PROTOCOL_REVISED.md` Section 5):

```powershell
mv baseline/runs baseline/runs_pre_phaseC
mkdir baseline/runs
for ($i=1; $i -le 5; $i++) {
  go run . --config f1_additive_2_1.yaml --seed 42 --batch-size 1
  Copy-Item ./results/f1_additive_2_1_train_predictions.csv ./baseline/runs/predictions_$i.csv
  Copy-Item ./results/f1_additive_2_1_mse_history.csv ./baseline/runs/loss_$i.csv
}
python ./baseline/compute_tolerance.py
git add baseline/
git commit -m "Phase C.2c: re-baseline after P_H migration"
```

### 5.4 Session C.3 — Cleanup

A separate session after C.2 lands. Deletes:

- `pHIngress`, `pHRequests`, `pHVaultIngress`, `pHVaultRequests` slices from `main.go`
- The TokenRequest fallback branches in the four edge transitions (the `if srcStream != nil { ... } else { ... }` becomes just the stream branch)
- The `srcRequests` / `basisRequests` parameters from the edge transition signatures
- `P_H_HiddenPlace.go` and `P_H_VaultPlace.go` reduced to deletion-marker stubs per AGENTS.md Section 12

After C.3, the codebase has:

- No more dual-mode edges (single-mode stream input only)
- No more P_H or P_H_Vault actors
- `TokenRequest` still defined in `core_structures.go` (still used by P_Grad / P_Loss — not in scope)

---

## 6. New Tests Required

Per Session C.0 Step 8 finding, P_H and P_H_Vault currently have zero direct test coverage. The migration adds the following tests as part of the same change set (per the decision logged at the end of Session C.0):

### 6.1 Aggregator Tests (added in C.2b)

- `TestFanInAggregator_SingleInput` — numInputs=1, one BatchID, output equals input
- `TestFanInAggregator_ThreeInputsSummedCorrectly` — numInputs=3, three contributions for BatchID 1, output sum equals 0.1+0.2+0.3
- `TestFanInAggregator_TwoBatchesInterleaved` — contributions for BatchID 1 and BatchID 2 arrive interleaved, both batches are emitted correctly without contamination
- `TestFanInAggregator_ContextCancellationStopsAggregator` — cancel ctx, verify aggregator returns and closes output

### 6.2 BroadcastPlace Integration Tests (added in C.2a)

Already covered by existing `engine_types_test.go` (Phase 5a). No new tests needed for the BroadcastPlace itself.

### 6.3 Migration Smoke Test (added in C.2c)

- `TestPHMigration_TwoLayerNetworkProducesIdenticalShape` — a tiny network ([2,2,1]), run a single training cycle, verify the output token's structure (BatchID, TraceIDs, FeatureIndices, X dimensions) matches what the old P_H would have produced. Does NOT verify exact numerical values — that's the regression's job.

---

## 7. Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Aggregator gets a B>1 token accidentally | Low | High | Explicit assertion `len(tok.TraceIDs) == 1` with clear error |
| Forward edge fails to terminate when BroadcastPlace closes | Low | Medium | Edge already uses `for tok := range subChan` for layer-0 stream; reuse same pattern |
| Multi-subscriber backprop edges get out-of-order tokens | Very low | High | BroadcastPlace guarantees FIFO per subscriber; tests verify |
| Re-baseline mid-refactor masks cumulative drift | Medium | Low | Only re-baseline once per session that legitimately changes math order; commit old baselines as `runs_pre_phaseC` for audit |
| Agent migrates P_Grad "while in there" | Medium | High | Section 2 DO NOT TOUCH list is absolute; agent must surface conflict per AGENTS.md 4.1 |
| Educational comments survive in migrated files | Medium | Low | Section 8 AGENTS.md says strip-in-region when editing; called out in C.2 brief |

---

## 8. Approval Checklist

Before Session C.2 starts, you need to confirm:

- [ ] Section 1 goal is the right goal (not too ambitious, not too cautious)
- [ ] Section 2 DO NOT TOUCH list is complete — anything you'd add?
- [ ] Section 3 architectural shape matches your mental model
- [ ] Section 4 FanInAggregator design — particularly the choice of transition-not-place
- [ ] Section 5 sub-session ordering (vault first, aggregator second, P_H last) — agree?
- [ ] Section 5.3 re-baseline plan is the right discipline (vs running on the same baseline through the whole migration)
- [ ] Section 6 test additions are sufficient
- [ ] Section 7 risk register doesn't miss anything obvious

If any of these need revision, push back. The whole point of C.1 is to disagree before code is written, not after.

---

## 9. What You'll Get When You Approve

When you say "C.1 approved" (with whatever revisions), I will produce three artefacts:

1. **`SESSION_C_2A_VAULT.md`** — The detailed step-by-step brief for migrating P_H_Vault, in the same single-action format as Session B
2. **`SESSION_C_2B_AGGREGATOR.md`** — The brief for adding the FanInAggregator transition
3. **`SESSION_C_2C_PH.md`** — The brief for migrating P_H, including the re-baseline procedure

Each will land in a separate session with the agent, with single-action steps, explicit verification commands, and stop-points.

Session C.3 (cleanup) gets its own brief after C.2c lands successfully.

---

End of Session C.1 design. Awaiting your review.
