# Session F — Batch Edge Math (B>1 Performance)

**Status:** Self-contained. Work through this document alone using GitHub Copilot.
**Prerequisite commits:** Sessions C.2c complete and re-baselined. Sessions D, E, C.3 are recommended but not strictly required — F can be done on a branch from C.2c if preferred.
**Estimated effort:** 4–6 hours
**Risk:** High — changes the mathematical core of both forward and backward passes. Re-baseline required.
**Interaction with Claude:** Minimal for mechanical steps. Return to Claude if regression drift exceeds 100× tolerance or if the weight update math is uncertain.

---

## 0. What This Session Does and Why

### The Problem

In the current implementation, `batch_size: 20` in the YAML does not mean the network processes 20 samples in parallel. It means T1 loads 20 samples per CSV read, but each sample is stamped with its own TraceID and flows through the network as a **separate scalar token**. The forward edge processes one `x` value per loop iteration, reads weights once, evaluates one spline, writes one result. The backprop edge updates weights once per sample.

This means:
- 20 samples per batch × ~6 edges × 2 channel ops per edge = 240 channel round-trips per batch
- CPU stays at 30% because the goroutines spend most of their time blocked on channels, not computing
- Adding more samples to a batch does nothing for throughput

### The Fix

Session F changes forward and backprop edges to process **B samples per token** in a single loop iteration:

- One `Token[ForwardPayload]` carries `B` input values: `Payload.X` is `[B][features]`
- One weight read from P_W serves B evaluations: read once, evaluate B times
- One weight write to P_W commits the accumulated B-sample gradient: accumulate, then write once
- Channel ops scale as O(tokens) not O(samples) — at B=20 this is a 20× reduction in channel traffic

### What Changes

| Component | Before | After |
|---|---|---|
| `ForwardEdgeTransition.Run` | Processes 1 sample per iteration | Processes B samples per iteration, 1 weight read |
| `LutForwardEdgeTransition.Run` | Same | Same |
| `BackpropEdgeTransition.Run` | Updates weights once per sample | Accumulates B gradients, updates weights once |
| `LutBackpropEdgeTransition.Run` | Same | Same |
| `FanInAggregator` | B=1 assertion removed | Handles B>1 tokens natively |
| `GradFanInAggregator` | B=1 assertion removed | Same |
| `T5_SumTransition` | Processes 1 sample per token | Processes B samples per token |

### What Does NOT Change

- The CPN topology — places, transitions, wiring are identical
- The mathematical correctness — same gradient rule, same spline evaluation
- The weight storage format — `SplineWeights` and `LutWeights` are unchanged
- The YAML config format — `batch_size` already exists and controls B

---

## 1. DO NOT TOUCH List

| Item | Reason |
|---|---|
| `P_W_SplineWeightPlace.go` | Weight read/write protocol is unchanged |
| `P4_AggregationPlace.go` | Aggregation logic handles batches already via `Phi []float64` |
| `engine_types.go` | `Token[T]`, `Place[T]`, `BroadcastPlace[T]` already support batch tokens |
| `spline_math.go` — `EvaluateSpline`, `basisFunction` | Scalar functions; called B times in a loop |
| `lut_math.go` — `GetLutIndex` | Same |
| YAML configs | `batch_size` already exists; no config changes needed |

---

## 2. Pre-Flight Checks

```powershell
git log -3 --oneline
git status --short
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go test ./...
Write-Output "TEST=$LASTEXITCODE"
```

Expected: Clean working tree. Build and tests pass.

**Confirm the B=1 assertion in FanInAggregator:**

```powershell
Select-String -Path fan_in_aggregator.go -Pattern "B>1|len\(tok\.TraceIDs\)" | Select-Object LineNumber, Line
```

Expected: The assertion is present. Session F removes it.

**Check current batch_size in regression config:**

```powershell
Select-String -Path f1_additive_2_1.yaml -Pattern "batch_size" | Select-Object Line
```

Note the value. After Session F, the network will actually process this many samples per token.

---

## 3. Step 1 — Update ForwardEdgeTransition for B>1

**Context:** The current inner loop reads one sample from `srcStream`, evaluates one spline, writes one output. After this step it reads one token (carrying B samples), evaluates B splines with one weight read, writes B outputs.

**Pre-flight read:**

```powershell
Get-Content ForwardEdgeTransition.go | Select-Object -Skip 55 -First 60
```

**What to do:**

The `Run` method's inner loop currently does:

```go
streamTok, ok := <-srcStream
// ...
x := streamTok.Payload.X[0][0]
traceID := streamTok.TraceIDs[0]
phi, _ := w.behaviour.Evaluate(x, pwReads)
// write one output token
```

Replace with batch processing. Read one weight snapshot, evaluate all B samples, write B-sample output token:

```go
streamTok, ok := <-srcStream
if !ok {
    return
}

B := len(streamTok.TraceIDs)
if B == 0 {
    continue
}

// One weight read serves the entire batch.
pwReads <- WeightReadRequest{ReplyTo: pwInbox}
sw := <-pwInbox

// Evaluate B samples with the same weight snapshot.
phiVals := make([]float64, B)
xVals := make([]float64, B)
for b := 0; b < B; b++ {
    xVals[b] = streamTok.Payload.X[b][0]
    phiVals[b] = EvaluateSpline(xVals[b], sw.Weights, sw.Grid, sw.Order)
}

// Write vault copy (B pre-activation values) for backprop.
if vaultBroadcast != nil {
    vaultX := make([][]float64, B)
    for b := 0; b < B; b++ {
        vaultX[b] = []float64{xVals[b]}
    }
    _ = vaultBroadcast.Put(context.Background(), Token[ForwardPayload]{
        BatchID:  streamTok.BatchID,
        TraceIDs: streamTok.TraceIDs,
        Payload: ForwardPayload{
            X:              vaultX,
            Y:              streamTok.Payload.Y,
            FeatureIndices: []int{t.fromIndex},
        },
    })
}

// Write B activated outputs as one token.
if dstPlace != nil {
    dstX := make([][]float64, B)
    for b := 0; b < B; b++ {
        dstX[b] = []float64{phiVals[b]}
    }
    _ = dstPlace.Put(context.Background(), Token[ForwardPayload]{
        BatchID:  streamTok.BatchID,
        TraceIDs: streamTok.TraceIDs,
        Payload: ForwardPayload{
            X:              dstX,
            Y:              streamTok.Payload.Y,
            FeatureIndices: []int{t.fromIndex},
        },
    })
}
```

Note: `t.fromIndex` selects the feature index from the payload. For B>1, each `streamTok.Payload.X[b]` is still a full feature vector — index `[b][0]` gives the scalar x for this edge (since `fromIndex` indicates which feature this edge processes, and `X[b]` is `[features]`).

If `fromIndex > 0` (the edge reads x1 not x0), the line should be:
```go
xVals[b] = streamTok.Payload.X[b][t.fromIndex]
```

**Apply the same changes to `LutForwardEdgeTransition.go`**, using integer arithmetic across B samples:

```go
// One weight read serves the entire batch.
pwReads <- WeightReadRequest{ReplyToLut: pwInbox}
lw := <-pwInbox
multiplier := float64(int(1 << lw.ScaleShift))

phiVals := make([]float64, B)
xVals := make([]float64, B)
for b := 0; b < B; b++ {
    xVals[b] = streamTok.Payload.X[b][t.fromIndex]
    xInt := int32(xVals[b] * multiplier)
    idx := GetLutIndex(xInt, lw.MinX, lw.MaxX, lw.NumBins)
    phiVals[b] = float64(lw.LUT[idx]) / multiplier
}
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

Expected: `BUILD=0` if the rest of the code still passes compatible tokens. If it fails because downstream consumers don't handle B>1 yet, that's expected — note the error and proceed to Step 2.

---

## 4. Step 2 — Update FanInAggregator for B>1

**Context:** `FanInAggregator` currently has a hard assertion `if len(tok.TraceIDs) != 1`. Remove it and replace with proper batch accumulation.

**Pre-flight read:**

```powershell
Get-Content fan_in_aggregator.go | Select-Object -Skip 44 -First 50
```

**What to do:**

Find the B=1 assertion and the accumulation logic:

```go
if len(tok.TraceIDs) != 1 {
    slog.Error("FanInAggregator received B>1 token, not yet supported", ...)
    out.Close()
    return
}
// ...
acc.sum += tok.Payload.Grads[0]
acc.received++
```

Replace with batch-aware accumulation. A batch token carries B samples, each with its own contribution to the fan-in sum. The accumulator must track B partial sums:

```go
B := len(tok.TraceIDs)
if B == 0 {
    continue
}

k := tok.BatchID
acc, exists := state[k]
if !exists {
    acc = &fanInAccumulator[T]{
        partial:  make([]T, B),
        traceIDs: slices.Clone(tok.TraceIDs),
        y:        tok.Payload.Y,
    }
    // Initialise each partial sum with Identity.
    for b := 0; b < B; b++ {
        acc.partial[b] = strategy.Identity()
    }
    state[k] = acc
}

// Accumulate contribution for each sample in the batch.
for b := 0; b < B; b++ {
    contrib := T(tok.Payload.X[b][0])
    acc.partial[b] = strategy.Combine(acc.partial[b], contrib)
}
acc.received++
```

This requires updating `fanInAccumulator[T]` to hold `partial []T` (a slice of B partial sums) instead of a single `partial T`. The struct changes from:

```go
type fanInAccumulator[T any] struct {
    partial  T
    received int
    traceIDs []uint64
    y        []float64
}
```

To:

```go
type fanInAccumulator[T any] struct {
    partial  []T       // [B] partial sums, one per sample in the batch
    received int
    traceIDs []uint64
    y        []float64
}
```

Update the emission block to produce a B-sample output token:

```go
if acc.received == numInputs {
    outX := make([][]float64, B)
    for b := 0; b < B; b++ {
        final := strategy.Finalise(acc.partial[b], numInputs)
        outX[b] = []float64{float64(final)}
    }
    outTok := Token[ForwardPayload]{
        BatchID:  tok.BatchID,
        TraceIDs: acc.traceIDs,
        Payload: ForwardPayload{
            X:              outX,
            Y:              acc.y,
            FeatureIndices: []int{hiddenIndex},
        },
    }
    if err := out.Put(ctx, outTok); err != nil {
        slog.Info("FanInAggregator shutting down on output put",
            "hiddenIndex", hiddenIndex, "reason", err)
        return
    }
    delete(state, tok.BatchID)
    emitted++
    if totalExpected > 0 && emitted >= totalExpected {
        slog.Info("FanInAggregator completed all expected tokens",
            "hiddenIndex", hiddenIndex, "emitted", emitted)
        out.Close()
        return
    }
}
```

**Update the existing tests** — `TestFanInAggregator_BatchSizeGreaterThanOneRejected` tested the old B=1 assertion. It must be rewritten to test that B=2 tokens are handled correctly:

```go
func TestFanInAggregator_BatchSizeTwoHandled(t *testing.T) {
    ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
    defer cancel()

    in := NewPlace[ForwardPayload]("test_in", 4)
    out := NewBroadcastPlace[ForwardPayload]("test_out", 4, 1)
    go out.Run(ctx)

    var wg sync.WaitGroup
    wg.Add(1)
    go RunFanInAggregator(ctx, in, out, 2, 0, 0, SumStrategy[float64]{}, &wg)

    // Two contributions for a B=2 batch.
    _ = in.Put(ctx, Token[ForwardPayload]{
        BatchID:  1,
        TraceIDs: []uint64{1, 2},
        Payload: ForwardPayload{
            X: [][]float64{{0.3}, {0.7}},
            Y: []float64{1.0, 1.0},
        },
    })
    _ = in.Put(ctx, Token[ForwardPayload]{
        BatchID:  1,
        TraceIDs: []uint64{1, 2},
        Payload: ForwardPayload{
            X: [][]float64{{0.4}, {0.6}},
            Y: []float64{1.0, 1.0},
        },
    })

    got := <-out.Subscriber(0)
    tol := 1e-9
    if d := got.Payload.X[0][0] - 0.7; d > tol || d < -tol {
        t.Errorf("sample 0 sum = %v, want 0.7", got.Payload.X[0][0])
    }
    if d := got.Payload.X[1][0] - 1.3; d > tol || d < -tol {
        t.Errorf("sample 1 sum = %v, want 1.3", got.Payload.X[1][0])
    }

    in.Close()
    wg.Wait()
}
```

**Verify:**

```powershell
go test -run "TestFanInAggregator" ./...
Write-Output "TEST=$LASTEXITCODE"
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

---

## 5. Step 3 — Update GradFanInAggregator for B>1

**Same pattern as Step 2.** The `gradAcc` struct changes from a single `sum float64` to `sums []float64`:

```go
type gradAcc struct {
    sums     []float64  // [B] partial gradient sums
    received int
    traceIDs []uint64
}
```

Accumulation loop:

```go
B := len(tok.TraceIDs)
// ...
for b := 0; b < B; b++ {
    acc.sums[b] += tok.Payload.Grads[b]
}
acc.received++
```

Emission:

```go
if acc.received == numInputs {
    outTok := Token[GradientPayload]{
        BatchID:  tok.BatchID,
        TraceIDs: acc.traceIDs,
        Payload: GradientPayload{
            HiddenIndex: tok.Payload.HiddenIndex,
            Grads:       acc.sums,
        },
    }
    // ... put, delete, counter
}
```

Remove the B=1 assertion from `RunGradFanInAggregator`. Update `TestGradFanInAggregator_SingleInput` to use a B=1 token (it already does — verify it still passes).

**Verify:**

```powershell
go test -run "TestGradFanInAggregator" ./...
Write-Output "TEST=$LASTEXITCODE"
```

---

## 6. Step 4 — Update BackpropEdgeTransition for B>1

**Context:** This is the most mathematically sensitive step. The weight update rule must accumulate B gradient contributions before writing new weights — one P_W write per batch, not per sample.

**The current per-sample update rule is:**

```
new_weight[k] = old_weight[k] + 2 * lr * err * B_k(x)
```

**The correct batch update rule is:**

```
gradient_k = sum over b in B of: 2 * lr * err[b] * B_k(x[b])
new_weight[k] = old_weight[k] + gradient_k
```

This is equivalent to averaging the per-sample gradients and applying one update. It is mathematically identical to B sequential single-sample updates only if the learning rate is scaled accordingly (lr_batch = lr_single / B). For the purpose of this session, **do not rescale the learning rate** — keep the same `lr` and accumulate. This matches the existing behaviour where B sequential updates each use `lr`.

**What to do — `BackpropEdgeTransition.Run`:**

The current loop reads one error/gradient signal per TraceID. With B>1, one token carries B error values:

```go
// Read B error values from the loss/grad stream.
var errVals []float64
if pLossStream != nil {
    tok, ok := <-pLossStream
    if !ok {
        return
    }
    errVals = tok.Payload.Errors // [B]
} else {
    tok, ok := <-pGradStream
    if !ok {
        return
    }
    errVals = tok.Payload.Grads // [B]
}

B := len(errVals)

// Read B basis values.
basisTok, ok := <-basisStream
if !ok {
    return
}

// One weight read for the entire batch.
pwReads <- WeightReadRequest{ReplyTo: pwInbox}
sw := <-pwInbox

numBasis := b.gridSize + b.order
gradAccum := make([]float64, numBasis)   // accumulated gradient across B samples
weightedBasisSums := make([]float64, B)  // per-sample, for upstream gradient

for sample := 0; sample < B; sample++ {
    x := basisTok.Payload.X[sample][b.inputIndex]
    err := errVals[sample]
    for i := 0; i < numBasis; i++ {
        bv := basisFunction(i, b.order, x, sw.Grid)
        weightedBasisSums[sample] += sw.Weights[i] * bv
        gradAccum[i] += 2 * b.learningRate * err * bv
    }
}

// One weight write for the entire batch.
newWeights := make([]float64, numBasis)
for i := 0; i < numBasis; i++ {
    newWeights[i] = sw.Weights[i] + gradAccum[i]
}
pwUpdates <- WeightUpdateRequest{NewWeights: newWeights, ReplyTo: ackInbox}
<-ackInbox

// Emit upstream gradient if this is a layer-2 edge.
if gradPlace != nil {
    _ = gradPlace.Put(context.Background(), Token[GradientPayload]{
        BatchID:  basisTok.BatchID,
        TraceIDs: basisTok.TraceIDs,
        Payload: GradientPayload{
            HiddenIndex: b.srcNodeIndex,
            Grads:       weightedBasisSums,  // [B] upstream gradients
        },
    })
}
```

**Apply the same pattern to `LutBackpropEdgeTransition.Run`.** The LUT update applies the Gaussian neighbourhood rule for each sample in the batch:

```go
for sample := 0; sample < B; sample++ {
    x := basisTok.Payload.X[sample][b.inputIndex]
    err := errVals[sample]
    // Apply per-sample LUT neighbourhood update.
    // (same integer arithmetic as before, just called B times)
    ApplyLutUpdate(lw, x, err)
}
// One write after all B updates.
pwUpdates <- WeightUpdateRequest{NewLutWeights: lw, ReplyTo: ackInbox}
<-ackInbox
```

**Note:** The LUT update modifies `lw` in place (the struct received from P_W). This is safe because P_W sends a copy on each read request — you own the copy you received.

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go vet ./...
Write-Output "VET=$LASTEXITCODE"
```

---

## 7. Step 5 — Update T5_SumTransition for B>1

**Context:** T5 currently processes one sample per `AggregatedToken`. After Session F, each `AggregatedToken` carries B output values.

**Check the current AggregatedToken structure:**

```powershell
Select-String -Path core_structures.go -Pattern "AggregatedToken" -Context 0,8 | Select-Object Line
```

**What to do:**

T5 currently:
```go
prediction := 0.0
for _, phi := range token.Phi {
    prediction += phi
}
trueY := token.Y[0]
errorVal := trueY - prediction
pLossIngress <- ErrorToken{TraceID: token.TraceID, Error: errorVal, ...}
```

Replace with batch processing:

```go
B := len(token.TraceIDs)
errors := make([]float64, B)
for sample := 0; sample < B; sample++ {
    prediction := 0.0
    for _, phiVec := range token.Phi {
        prediction += phiVec[sample] // phiVec is [B] activations for one edge
    }
    errors[sample] = token.Y[sample] - prediction
}

// Write B error values as one token.
_ = pLoss.Put(context.Background(), Token[ErrorPayload]{
    BatchID:  token.BatchID,
    TraceIDs: token.TraceIDs,
    Payload: ErrorPayload{
        Errors: errors,
    },
})
```

**Note:** This requires `AggregatedToken.Phi` to carry B values per edge, not just one. Check the current layout:

```powershell
Select-String -Path core_structures.go -Pattern "Phi\s" -Context 0,5 | Select-Object Line
```

If `Phi []float64` (one value per edge), it needs to become `Phi [][]float64` (B values per edge). If it already is `[][]float64` — no change needed.

If a change is needed to `AggregatedToken`, also update `P4_AggregationPlace` to produce the B-sample layout.

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

---

## 8. Step 6 — Smoke Test

```powershell
go run . --config f1_additive_2_1.yaml 2>&1 | Select-String -Pattern "deadlock|fatal|panic" -CaseSensitive:$false | Select-Object -First 5
Write-Output "RUN=$LASTEXITCODE"
Get-ChildItem ./results/f1_additive_2_1_*.csv | Select-Object Name, Length, LastWriteTime
```

**Expected:**
- `RUN=0` — no deadlock or panic
- Fresh CSVs produced

**If it deadlocks:** Run the last-80-lines command and paste the goroutine trace. The most likely cause is a batch size mismatch between the token a producer writes and what a consumer expects. Look for places where B is computed from `len(tok.TraceIDs)` but the token was produced with only 1 TraceID.

---

## 9. Step 7 — Regression Check

```powershell
go run . --config f1_additive_2_1.yaml
python ./baseline/check_regression.py ./results/f1_additive_2_1_train_predictions.csv ./results/f1_additive_2_1_test_predictions.csv ./results/f1_additive_2_1_mse_history.csv
Write-Output "REGRESSION=$LASTEXITCODE"
```

**Understanding the expected result:**

Session F changes when weight updates happen (once per batch instead of once per sample) but not what the gradient rule computes. If implemented correctly, the training trajectory changes slightly because the accumulation order differs, but the final converged MSE should be comparable to the baseline.

**Expected:** REGRESSION=1 with drift in a reasonable range. Re-baseline is required.

**If drift exceeds 100× tolerance:** The batch gradient accumulation has a bug. The most common mistakes:

1. **Forgetting to divide by B:** The accumulated gradient is B times larger than expected. Fix: divide `gradAccum[i]` by B before adding to weights, OR divide `b.learningRate` by B when computing contributions. These are mathematically equivalent.

2. **Using the same weight snapshot for all B samples but not accumulating:** If you call `pwReads` B times instead of once, you get B separate snapshots and write B separate updates — that's not batch processing.

3. **Off-by-one in TraceIDs vs Payload.X alignment:** If `len(tok.TraceIDs) = B` but `len(tok.Payload.X) = 1`, the inner loop will panic or produce wrong results.

---

## 10. Step 8 — Performance Verification

After the smoke test and regression check, verify that batch processing actually improved throughput:

```powershell
$start = Get-Date
go run . --config f1_additive_2_1.yaml
$elapsed = (Get-Date) - $start
Write-Output "Elapsed: $($elapsed.TotalSeconds)s"
```

Compare against your pre-F baseline of ~88 seconds per run. Expected improvement at `batch_size: 20`: 30–60% reduction in wall time (from ~88s to ~35–60s). The improvement is less than the theoretical 20× because:

- Channel overhead is reduced but not eliminated
- Spline evaluation (the actual computation) is now a larger fraction of runtime
- Go's goroutine scheduler still introduces some overhead

If no improvement is observed, the B>1 path is not being exercised. Verify that the forward edge is actually receiving B-sample tokens from the source place. Add a temporary log:

```go
slog.Info("ForwardEdge processing batch", "label", t.label, "B", B)
```

If B=1 is logged, the source place (S3 fanout or P_H broadcast) is still emitting one-sample tokens. That's a T1/T2/T3 issue — those transitions may need updating to produce B-sample tokens.

---

## 11. Step 9 — Full Verification and Re-Baseline

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go vet ./...
Write-Output "VET=$LASTEXITCODE"
go test ./...
Write-Output "TEST=$LASTEXITCODE"
golangci-lint run
Write-Output "LINT=$LASTEXITCODE"
```

**Re-baseline (5 runs):**

```powershell
Move-Item baseline/runs baseline/runs_pre_phaseF -Force
New-Item -ItemType Directory -Path baseline/runs
for ($i = 1; $i -le 5; $i++) {
    go run . --config f1_additive_2_1.yaml
    Copy-Item ./results/f1_additive_2_1_train_predictions.csv ./baseline/runs/train_predictions_$i.csv
    Copy-Item ./results/f1_additive_2_1_test_predictions.csv ./baseline/runs/test_predictions_$i.csv
    Copy-Item ./results/f1_additive_2_1_mse_history.csv ./baseline/runs/mse_history_$i.csv
}
python ./baseline/compute_tolerance.py
Get-Content baseline/TOLERANCE.txt
```

**Calibration check:**

```powershell
go run . --config f1_additive_2_1.yaml
python ./baseline/check_regression.py ./results/f1_additive_2_1_train_predictions.csv ./results/f1_additive_2_1_test_predictions.csv ./results/f1_additive_2_1_mse_history.csv
Write-Output "REGRESSION=$LASTEXITCODE"
```

Expected: `REGRESSION=0`.

---

## 12. Step 10 — Commit

```powershell
git add -A
git commit -m "Phase F: batch edge math — B>1 forward and backprop processing"
git log -1 --oneline
```

**Re-baseline commit:**

```powershell
git add baseline/
git commit -m "Phase F: re-baseline after batch edge math"
git log -1 --oneline
git status --short
```

---

## 13. Session F Definition of Done

- [ ] `ForwardEdgeTransition.Run` processes B samples per token with one P_W read
- [ ] `LutForwardEdgeTransition.Run` same
- [ ] `FanInAggregator` B=1 assertion removed — handles arbitrary B
- [ ] `GradFanInAggregator` B=1 assertion removed — handles arbitrary B
- [ ] `BackpropEdgeTransition.Run` accumulates B gradients with one P_W read and one P_W write
- [ ] `LutBackpropEdgeTransition.Run` same
- [ ] `T5_SumTransition` computes B predictions and errors per token
- [ ] All existing tests pass
- [ ] New `TestFanInAggregator_BatchSizeTwoHandled` test passes
- [ ] Smoke test passes — no deadlock at `batch_size: 20`
- [ ] Wall time per run measurably lower than pre-F baseline
- [ ] Re-baseline committed and calibration check passes
- [ ] Two commits: migration and re-baseline

---

## 14. Important Note on T1, T2, T3 Compatibility

Session F assumes T1, T2, and T3 already produce B-sample tokens. Verify this before running the smoke test:

```powershell
Select-String -Path T1_LoadCSVTransition.go -Pattern "TraceIDs|BatchID|batch_size" | Select-Object LineNumber, Line
```

If T1 still stamps one TraceID per token and T3 still fans out one sample at a time, the forward edges will receive B=1 tokens regardless of what Session F did. In that case, the ingestion pipeline (T1 → T2 → T3 → S3) needs updating to produce B-sample tokens before Session F's edge changes take effect.

If T1/T2/T3 need updating, this is a prerequisite sub-task for Session F. The changes are:

- T1: load B rows, emit one `Token[ForwardPayload]` with `TraceIDs: [id_1, ..., id_B]` and `Payload.X: [B][features]`
- T2: pass through B-sample tokens unchanged (or remove T2 entirely if it's now just a passthrough)
- T3: fan out B-sample tokens to per-feature broadcast places, keeping B samples together

This sub-task may add 1–2 hours to Session F. Assess how T1/T2/T3 currently work before estimating total effort.

---

*End of Session F brief. Return to Claude if the regression drift exceeds 100× tolerance or if the weight update accumulation math is uncertain.*
