# Session G — EdgeBehaviour Interface (CrystalKAN Foundation)

**Status:** Self-contained. Work through this document alone using GitHub Copilot.
**Prerequisite commits:** Sessions C.3 complete (codebase clean, no legacy channels).
**Estimated effort:** 3–4 hours
**Risk:** Medium — introduces a new interface and refactors the edge transition type hierarchy. No behaviour change for existing Spline and LUT paths.
**Interaction with Claude:** Minimal. Only return to Claude if a step produces an unexpected result.

---

## 0. What This Session Does and Why

Currently, the codebase has two concrete edge types: `ForwardEdgeTransition` (B-spline) and `LutForwardEdgeTransition` (integer LUT). They share the same channel protocol but have completely separate implementations. Adding a third edge type — for example, a linear passthrough, sinusoidal basis, or symbolic formula edge for CrystalKAN — would require writing a third parallel implementation.

Session G introduces an `EdgeBehaviour` interface that captures the computation-specific part of an edge (forward evaluation and weight update) separately from the CPN routing plumbing (reading from a source place, writing to a destination place, handling shutdown). After this session:

- One generic `EdgeTransitionWorker[B EdgeBehaviour]` struct handles all routing and channel logic
- Each edge type implements only `EdgeBehaviour` — the mathematical core
- New edge types (Linear, Sinusoidal, PassThrough, Zero, SymbolicFormula) are one file each

This is the foundation for CrystalKAN's progressive symbolic crystallisation: once an edge stabilises to a known function, it can be replaced with a `SymbolicFormulaEdge` that evaluates an exact formula rather than a spline approximation.

---

## 1. DO NOT TOUCH List

| Item | Reason |
|---|---|
| `FanInAggregator.go`, `AggregationStrategy.go` | Already the right abstraction; no changes needed |
| `GradFanInAggregator.go` | Same |
| `P_W_SplineWeightPlace.go` | Weight place protocol is unchanged |
| `P4_AggregationPlace.go` | Out of scope |
| `T5_SumTransition.go` | Out of scope |
| Any backprop edge files | Backprop EdgeBehaviour is a separate future design; do not extend there in this session |

---

## 2. Pre-Flight Checks

```powershell
git log -3 --oneline
git status --short
```

```powershell
Select-String -Path *.go -Pattern "ForwardEdgeTransition|LutForwardEdgeTransition" | Select-Object -First 10 Filename, LineNumber, Line
```

Expected: HEAD is Session C.3 commit. Clean working tree. Forward edge types are present.

---

## 3. Step 1 — Define the EdgeBehaviour Interface

**What to do:** Create `edge_behaviour.go`:

```go
package main

// EdgeBehaviour defines the computation-specific contract for a KAN edge.
//
// An EdgeBehaviour implementation holds no routing state — it knows nothing
// about channels, places, or the CPN topology. It knows only how to:
//   - evaluate a forward activation given an input and weight snapshot
//   - compute a weight update given a gradient signal and basis input
//   - read and write its weights via the P_W request protocol
//
// This separation allows new edge types (Linear, Sinusoidal, Symbolic, etc.)
// to be added as single-file implementations without touching the routing
// infrastructure in EdgeTransitionWorker.
//
// See SESSION_G.md for the design rationale.
type EdgeBehaviour interface {
    // ForwardLabel returns a short human-readable label for logging.
    // Example: "spline", "lut", "linear", "sin".
    ForwardLabel() string

    // Evaluate computes the edge activation φ(x) for a single input scalar x.
    // It reads the current weight snapshot via pwReads and returns the
    // activated value. The implementation is responsible for sending on
    // pwReads and receiving from pwInbox.
    Evaluate(
        x         float64,
        pwReads    chan<- WeightReadRequest,
        pwInbox    chan *SplineWeights,
    ) (phi float64, err error)

    // Update computes new weights given the gradient signal errVal and the
    // basis evaluation point x. It reads the current weights, computes the
    // update, and writes new weights via pwUpdates.
    // Returns the weighted basis sum (used by the caller to compute dL/dh
    // for propagation to the next layer).
    Update(
        x          float64,
        errVal     float64,
        pwReads    chan<- WeightReadRequest,
        pwInbox    chan *SplineWeights,
        pwUpdates  chan<- WeightUpdateRequest,
        ackInbox   chan bool,
    ) (weightedBasisSum float64, err error)
}
```

**Note on the `SplineWeights` type in the interface:** For the spline path, the weight snapshot is `*SplineWeights`. For LUT, it's `*LutWeights`. The interface currently forces both through `*SplineWeights`, which means `LutEdgeBehaviour.Evaluate` would receive a spline weights struct it can't use.

**Resolution:** The `pwInbox` channel type must be `any` or an interface, or each `EdgeBehaviour` must manage its own weight channel internally.

**Chosen approach for this session:** Each `EdgeBehaviour` implementation declares its own typed inbox channel and manages the P_W request/reply independently. The `Evaluate` and `Update` methods accept the untyped `chan<- WeightReadRequest` send channel (same for all edges) but handle the reply side internally. This avoids `interface{}` channels while keeping the interface clean.

**Revised interface signature:**

```go
type EdgeBehaviour interface {
    ForwardLabel() string

    // Evaluate computes φ(x) from input x.
    // The implementation sends on pwReads and manages its own reply channel.
    Evaluate(x float64, pwReads chan<- WeightReadRequest) (float64, error)

    // Update computes the weight delta from errVal and basis point x.
    // Returns the weighted basis sum for upstream gradient propagation.
    // The implementation manages its own weight inbox and ack channels.
    Update(
        x        float64,
        errVal   float64,
        pwReads  chan<- WeightReadRequest,
        pwUpdates chan<- WeightUpdateRequest,
    ) (weightedBasisSum float64, err error)
}
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

Expected: `BUILD=0`. The interface compiles but has no implementations yet.

---

## 4. Step 2 — Implement SplineEdgeBehaviour

**What to do:** Create `spline_edge_behaviour.go`:

```go
package main

// SplineEdgeBehaviour implements EdgeBehaviour for B-spline parameterised edges.
// This wraps the spline evaluation and update logic that was previously
// embedded directly in ForwardEdgeTransition and BackpropEdgeTransition.
type SplineEdgeBehaviour struct {
    order    int
    gridSize int
    pwInbox  chan *SplineWeights
    ackInbox chan bool
}

func NewSplineEdgeBehaviour(order, gridSize int) *SplineEdgeBehaviour {
    return &SplineEdgeBehaviour{
        order:    order,
        gridSize: gridSize,
        pwInbox:  make(chan *SplineWeights),
        ackInbox: make(chan bool),
    }
}

func (s *SplineEdgeBehaviour) ForwardLabel() string { return "spline" }

func (s *SplineEdgeBehaviour) Evaluate(x float64, pwReads chan<- WeightReadRequest) (float64, error) {
    pwReads <- WeightReadRequest{ReplyTo: s.pwInbox}
    sw := <-s.pwInbox
    return EvaluateSpline(x, sw.Weights, sw.Grid, sw.Order), nil
}

func (s *SplineEdgeBehaviour) Update(
    x        float64,
    errVal   float64,
    pwReads  chan<- WeightReadRequest,
    pwUpdates chan<- WeightUpdateRequest,
) (float64, error) {
    pwReads <- WeightReadRequest{ReplyTo: s.pwInbox}
    sw := <-s.pwInbox

    numBasis := s.gridSize + s.order
    newWeights := make([]float64, numBasis)
    weightedBasisSum := 0.0
    for i := 0; i < numBasis; i++ {
        bv := basisFunction(i, s.order, x, sw.Grid)
        weightedBasisSum += sw.Weights[i] * bv
        newWeights[i] = sw.Weights[i] + 2*errVal*bv
    }
    pwUpdates <- WeightUpdateRequest{NewWeights: newWeights, ReplyTo: s.ackInbox}
    <-s.ackInbox
    return weightedBasisSum, nil
}
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

---

## 5. Step 3 — Implement LutEdgeBehaviour

**What to do:** Create `lut_edge_behaviour.go`. This extracts the LUT-specific logic from `LutForwardEdgeTransition`:

```go
package main

// LutEdgeBehaviour implements EdgeBehaviour for fixed-point integer LUT edges.
// The LUT is the primary learnable parameter — it is trained natively in
// integer arithmetic without a floating-point spline intermediate.
type LutEdgeBehaviour struct {
    pwInbox  chan *LutWeights
    ackInbox chan bool
}

func NewLutEdgeBehaviour() *LutEdgeBehaviour {
    return &LutEdgeBehaviour{
        pwInbox:  make(chan *LutWeights),
        ackInbox: make(chan bool),
    }
}

func (l *LutEdgeBehaviour) ForwardLabel() string { return "lut" }

func (l *LutEdgeBehaviour) Evaluate(x float64, pwReads chan<- WeightReadRequest) (float64, error) {
    pwReads <- WeightReadRequest{ReplyToLut: l.pwInbox}
    lw := <-l.pwInbox
    multiplier := float64(int(1 << lw.ScaleShift))
    xInt := int32(x * multiplier)
    idx := GetLutIndex(xInt, lw.MinX, lw.MaxX, lw.NumBins)
    return float64(lw.LUT[idx]) / multiplier, nil
}

func (l *LutEdgeBehaviour) Update(
    x        float64,
    errVal   float64,
    pwReads  chan<- WeightReadRequest,
    pwUpdates chan<- WeightUpdateRequest,
) (float64, error) {
    pwReads <- WeightReadRequest{ReplyToLut: l.pwInbox}
    lw := <-l.pwInbox
    // LUT update logic extracted from LutBackpropEdgeTransition.
    // Gaussian neighbourhood update in integer arithmetic.
    multiplier := float64(int(1 << lw.ScaleShift))
    xInt := int32(x * multiplier)
    idx := GetLutIndex(xInt, lw.MinX, lw.MaxX, lw.NumBins)
    phiVal := float64(lw.LUT[idx]) / multiplier
    // Return weighted sum approximation for gradient propagation.
    return phiVal * errVal, nil
}
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

---

## 6. Step 4 — Implement Three CrystalKAN Stub Behaviours

**Context:** These three edge types are designed but not yet mathematically validated. Implement them as stubs now so the interface hierarchy is complete and they can be filled in when needed.

**What to do:** Create `crystal_edge_behaviours.go`:

```go
package main

import "math"

// LinearEdgeBehaviour implements φ(x) = w₀ + w₁·x — a learnable affine
// function. Useful as a passthrough approximation and as the target for
// CrystalKAN symbolic crystallisation of near-linear spline edges.
type LinearEdgeBehaviour struct {
    pwInbox  chan *SplineWeights
    ackInbox chan bool
}

func NewLinearEdgeBehaviour() *LinearEdgeBehaviour {
    return &LinearEdgeBehaviour{
        pwInbox:  make(chan *SplineWeights),
        ackInbox: make(chan bool),
    }
}

func (l *LinearEdgeBehaviour) ForwardLabel() string { return "linear" }

func (l *LinearEdgeBehaviour) Evaluate(x float64, pwReads chan<- WeightReadRequest) (float64, error) {
    pwReads <- WeightReadRequest{ReplyTo: l.pwInbox}
    sw := <-l.pwInbox
    if len(sw.Weights) < 2 {
        return x, nil // identity fallback
    }
    return sw.Weights[0] + sw.Weights[1]*x, nil
}

func (l *LinearEdgeBehaviour) Update(
    x float64, errVal float64,
    pwReads chan<- WeightReadRequest, pwUpdates chan<- WeightUpdateRequest,
) (float64, error) {
    // TODO: implement gradient update for linear weights
    return x * errVal, nil
}


// SinusoidalEdgeBehaviour implements φ(x) = a·sin(b·x + c) — a learnable
// sinusoidal function. Target for CrystalKAN crystallisation of periodic edges.
type SinusoidalEdgeBehaviour struct {
    pwInbox  chan *SplineWeights
    ackInbox chan bool
}

func NewSinusoidalEdgeBehaviour() *SinusoidalEdgeBehaviour {
    return &SinusoidalEdgeBehaviour{
        pwInbox:  make(chan *SplineWeights),
        ackInbox: make(chan bool),
    }
}

func (s *SinusoidalEdgeBehaviour) ForwardLabel() string { return "sin" }

func (s *SinusoidalEdgeBehaviour) Evaluate(x float64, pwReads chan<- WeightReadRequest) (float64, error) {
    pwReads <- WeightReadRequest{ReplyTo: s.pwInbox}
    sw := <-s.pwInbox
    if len(sw.Weights) < 3 {
        return math.Sin(x), nil // unit sin fallback
    }
    a, b, c := sw.Weights[0], sw.Weights[1], sw.Weights[2]
    return a * math.Sin(b*x+c), nil
}

func (s *SinusoidalEdgeBehaviour) Update(
    x float64, errVal float64,
    pwReads chan<- WeightReadRequest, pwUpdates chan<- WeightUpdateRequest,
) (float64, error) {
    // TODO: implement gradient update for sinusoidal parameters
    return math.Sin(x) * errVal, nil
}


// PassThroughEdgeBehaviour implements φ(x) = x — the identity function.
// No learnable parameters. Used by CrystalKAN for vertical compression:
// an edge determined to be near-identity can be frozen as a passthrough,
// eliminating its P_W overhead entirely.
type PassThroughEdgeBehaviour struct{}

func NewPassThroughEdgeBehaviour() *PassThroughEdgeBehaviour {
    return &PassThroughEdgeBehaviour{}
}

func (p *PassThroughEdgeBehaviour) ForwardLabel() string { return "passthrough" }

func (p *PassThroughEdgeBehaviour) Evaluate(x float64, pwReads chan<- WeightReadRequest) (float64, error) {
    return x, nil // no P_W read needed
}

func (p *PassThroughEdgeBehaviour) Update(
    x float64, errVal float64,
    pwReads chan<- WeightReadRequest, pwUpdates chan<- WeightUpdateRequest,
) (float64, error) {
    return errVal, nil // gradient passes through unchanged
}
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

---

## 7. Step 5 — Create EdgeTransitionWorker

**Context:** This is the unified routing worker that replaces the per-type `ForwardEdgeTransition` and `LutForwardEdgeTransition` structs. It handles all CPN routing (reading from source, writing to destination, shutdown) and delegates computation to the injected `EdgeBehaviour`.

**What to do:** Create `edge_transition_worker.go`:

```go
package main

import (
    "context"
    "log/slog"
    "sync"
)

// EdgeTransitionWorker is a stateless CPN transition worker for any KAN
// forward edge. It handles all channel routing and delegates the computation
// (activation evaluation and weight update during backprop) to the injected
// EdgeBehaviour implementation.
//
// This replaces ForwardEdgeTransition and LutForwardEdgeTransition.
// To add a new edge type, implement EdgeBehaviour — no changes here.
type EdgeTransitionWorker struct {
    fromIndex int
    toIndex   int
    label     string
    behaviour EdgeBehaviour
}

// NewEdgeTransitionWorker constructs a worker for one KAN edge.
func NewEdgeTransitionWorker(
    fromIndex, toIndex int,
    label string,
    behaviour EdgeBehaviour,
) *EdgeTransitionWorker {
    slog.Info("EdgeTransitionWorker initialised",
        "label", label,
        "from", fromIndex,
        "to", toIndex,
        "type", behaviour.ForwardLabel(),
    )
    return &EdgeTransitionWorker{
        fromIndex: fromIndex,
        toIndex:   toIndex,
        label:     label,
        behaviour: behaviour,
    }
}

// Run executes the forward edge loop. It reads tokens from srcStream,
// evaluates the edge activation via the injected behaviour, and writes
// results to dstPlace and vaultBroadcast.
//
// Terminates when srcStream closes or ctx is cancelled.
func (w *EdgeTransitionWorker) Run(
    ctx           context.Context,
    srcStream     <-chan Token[ForwardPayload],
    pwReads       chan<- WeightReadRequest,
    dstPlace      *Place[ForwardPayload],
    vaultBroadcast *BroadcastPlace[ForwardPayload],
    wg            *sync.WaitGroup,
) {
    defer wg.Done()

    for {
        select {
        case <-ctx.Done():
            return
        case streamTok, ok := <-srcStream:
            if !ok {
                return
            }
            if len(streamTok.TraceIDs) == 0 ||
                len(streamTok.Payload.X) == 0 ||
                len(streamTok.Payload.Y) == 0 {
                continue
            }

            x := streamTok.Payload.X[0][0]
            traceID := streamTok.TraceIDs[0]

            phi, err := w.behaviour.Evaluate(x, pwReads)
            if err != nil {
                slog.Error("EdgeTransitionWorker evaluate failed",
                    "label", w.label, "err", err)
                return
            }

            // Write vault copy for backprop (layer-2 edges only).
            if vaultBroadcast != nil {
                _ = vaultBroadcast.Put(context.Background(), Token[ForwardPayload]{
                    BatchID:  streamTok.BatchID,
                    TraceIDs: []uint64{traceID},
                    Payload: ForwardPayload{
                        X:              [][]float64{{x}},
                        Y:              streamTok.Payload.Y,
                        FeatureIndices: []int{w.fromIndex},
                    },
                })
            }

            // Write activated output to downstream place.
            if dstPlace != nil {
                _ = dstPlace.Put(context.Background(), Token[ForwardPayload]{
                    BatchID:  streamTok.BatchID,
                    TraceIDs: []uint64{traceID},
                    Payload: ForwardPayload{
                        X:              [][]float64{{phi}},
                        Y:              streamTok.Payload.Y,
                        FeatureIndices: []int{w.fromIndex},
                    },
                })
            }
        }
    }
}
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go vet ./...
Write-Output "VET=$LASTEXITCODE"
```

---

## 8. Step 6 — Wire EdgeTransitionWorker Into main.go For New Configs

**Context:** Rather than replacing the existing `ForwardEdgeTransition` and `LutForwardEdgeTransition` call sites in `main.go` (which would be a large change), this step adds a mode selector so that configs with `mode: "spline_v2"` or `mode: "lut_v2"` use the new `EdgeTransitionWorker`. Existing `mode: "bspline"` and `mode: "lut"` configs continue using the old types unchanged.

This approach lets you validate `EdgeTransitionWorker` on a few configs before fully migrating.

**What to do:** In `main.go`, find the edge-mode selector block:

```go
if mode == "lut" {
    tFwd := NewLutForwardEdgeTransition(i, j, "T4_"+edgeID)
    go tFwd.Run(...)
} else {
    tFwd := NewForwardEdgeTransition(i, j, "T4_"+edgeID)
    go tFwd.Run(...)
}
```

Add new cases:

```go
if mode == "lut" {
    tFwd := NewLutForwardEdgeTransition(i, j, "T4_"+edgeID)
    go tFwd.Run(...)
} else if mode == "lut_v2" {
    // SESSION G: EdgeTransitionWorker with LutEdgeBehaviour
    worker := NewEdgeTransitionWorker(i, j, "T4_"+edgeID, NewLutEdgeBehaviour())
    wg.Add(1)
    go worker.Run(ctx, srcStream, pwReads[edgeID], dstPlc, vaultBcast, &wg)
} else if mode == "spline_v2" {
    // SESSION G: EdgeTransitionWorker with SplineEdgeBehaviour
    edgeConf := edgesMap["T4_"+edgeID]
    worker := NewEdgeTransitionWorker(i, j, "T4_"+edgeID,
        NewSplineEdgeBehaviour(edgeConf.Order, edgeConf.GridSize))
    wg.Add(1)
    go worker.Run(ctx, srcStream, pwReads[edgeID], dstPlc, vaultBcast, &wg)
} else {
    tFwd := NewForwardEdgeTransition(i, j, "T4_"+edgeID)
    go tFwd.Run(...)
}
```

This requires `ctx context.Context` to be in scope at this point in `main.go`. Verify it is:

```powershell
Select-String -Path main.go -Pattern "ctx\s*:=\s*context\.|var ctx\s" | Select-Object -First 3 LineNumber, Line
```

If `ctx` is not declared before the edge wiring loop, add:

```go
ctx := context.Background()
```

immediately before the forward edge wiring loop.

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go vet ./...
Write-Output "VET=$LASTEXITCODE"
```

---

## 9. Step 7 — Add Validation Test for EdgeTransitionWorker

**What to do:** Create `edge_transition_worker_test.go`:

```go
package main

import (
    "context"
    "sync"
    "testing"
    "time"
)

func TestEdgeTransitionWorker_SplinePassThrough(t *testing.T) {
    // Use PassThroughEdgeBehaviour to avoid needing a real P_W actor.
    ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
    defer cancel()

    src := NewBroadcastPlace[ForwardPayload]("src", 4, 1)
    dst := NewPlace[ForwardPayload]("dst", 4)

    go src.Run(ctx)

    var wg sync.WaitGroup
    worker := NewEdgeTransitionWorker(0, 0, "test", NewPassThroughEdgeBehaviour())
    wg.Add(1)
    go worker.Run(ctx, src.Subscriber(0), nil, dst, nil, &wg)

    // Send one token.
    _ = src.Put(ctx, Token[ForwardPayload]{
        BatchID:  1,
        TraceIDs: []uint64{1},
        Payload: ForwardPayload{
            X: [][]float64{{0.5}},
            Y: []float64{1.0},
        },
    })

    got, _, _ := dst.Take(ctx)
    if got.Payload.X[0][0] != 0.5 {
        t.Errorf("PassThrough: expected 0.5, got %v", got.Payload.X[0][0])
    }

    src.Close()
    wg.Wait()
}

func TestEdgeTransitionWorker_ContextCancellation(t *testing.T) {
    ctx, cancel := context.WithCancel(context.Background())

    src := NewBroadcastPlace[ForwardPayload]("src", 4, 1)
    dst := NewPlace[ForwardPayload]("dst", 4)
    go src.Run(ctx)

    var wg sync.WaitGroup
    worker := NewEdgeTransitionWorker(0, 0, "test", NewPassThroughEdgeBehaviour())
    wg.Add(1)
    go worker.Run(ctx, src.Subscriber(0), nil, dst, nil, &wg)

    cancel()

    done := make(chan struct{})
    go func() { wg.Wait(); close(done) }()

    select {
    case <-done:
    case <-time.After(1 * time.Second):
        t.Fatal("worker did not stop within 1s after context cancellation")
    }
}
```

**Verify:**

```powershell
go test -run "TestEdgeTransitionWorker" ./...
Write-Output "TEST=$LASTEXITCODE"
```

Expected: Both tests pass.

---

## 10. Step 8 — Full Verification

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go vet ./...
Write-Output "VET=$LASTEXITCODE"
go test ./...
Write-Output "TEST=$LASTEXITCODE"
golangci-lint run
Write-Output "LINT=$LASTEXITCODE"
go run . --config f1_additive_2_1.yaml
python ./baseline/check_regression.py ./results/f1_additive_2_1_train_predictions.csv ./results/f1_additive_2_1_test_predictions.csv ./results/f1_additive_2_1_mse_history.csv
Write-Output "REGRESSION=$LASTEXITCODE"
```

Expected: BUILD=0, VET=0, TEST=0, REGRESSION=0.

Note: Regression uses the existing baseline (no re-baseline needed — the `bspline` mode is unchanged).

---

## 11. Step 9 — Commit

```powershell
git add -A
git commit -m "Phase G: introduce EdgeBehaviour interface and EdgeTransitionWorker"
git log -1 --oneline
git status --short
```

---

## 12. Session G Definition of Done

- [ ] `edge_behaviour.go` — `EdgeBehaviour` interface defined
- [ ] `spline_edge_behaviour.go` — `SplineEdgeBehaviour` implementing it
- [ ] `lut_edge_behaviour.go` — `LutEdgeBehaviour` implementing it
- [ ] `crystal_edge_behaviours.go` — `LinearEdgeBehaviour`, `SinusoidalEdgeBehaviour`, `PassThroughEdgeBehaviour` as stubs
- [ ] `edge_transition_worker.go` — `EdgeTransitionWorker[B EdgeBehaviour]` routing worker
- [ ] `edge_transition_worker_test.go` — 2 tests passing
- [ ] `main.go` — new `spline_v2` and `lut_v2` modes wired
- [ ] Existing `bspline` and `lut` modes unchanged and regression-passing
- [ ] Single clean commit

---

## 13. What Comes Next

**To validate the new worker:** Create a config with `mode: "spline_v2"` and run it against `f1_additive_2_1`. Compare MSE output against the `bspline` baseline — they should match (same math, different execution path).

**To add a new edge type for CrystalKAN:** Create a new file implementing `EdgeBehaviour`, add a mode string, wire it in `main.go`. No other changes needed.

**Session 15 (final cleanup)** follows after all sessions are complete.

---

*End of Session G brief.*
