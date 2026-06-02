# Session D — Migrate P_Grad to BroadcastPlace

**Status:** Self-contained. Work through this document alone using GitHub Copilot.  
**Prerequisite commits:** `fa28675` (C.2b), `45de7e4` (C.2c migration), `2cdc9c1` (C.2c re-baseline)  
**Estimated effort:** 3–4 hours  
**Interaction with Claude:** Minimal. Only return to Claude if a step produces an unexpected result not covered by this document.

---

## 0. How To Use This Document

Read Section 1 (context) and Section 2 (DO NOT TOUCH) before starting. Then work through Sections 3–9 one step at a time. Each step has:

- **What to do** — exact edit instructions
- **Verify** — exact PowerShell commands to run
- **Expected output** — what a passing result looks like
- **If it fails** — what to do

Do not advance to the next step until the current step's verification passes.

---

## 1. Context — What P_Grad Does and Why It Needs Migration

`P_Grad_GradientPlace` is a stateful actor goroutine that sits on the backward pass between layer-2 and layer-1 backprop edges. It does two things:

1. **Fan-in accumulation:** Receives `GradientToken` contributions from all layer-2 backprop edges feeding a given hidden node. Waits until `numInputs` contributions arrive for a given TraceID, then sums them into one complete gradient $\partial L / \partial h_j$.

2. **Fan-out serving:** Serves the completed gradient to `numConsumers` layer-1 backprop workers via a `GradientRequest` peek/consume protocol (same two-phase protocol as the old P_H and P_H_Vault).

**Why migrate:** P_Grad uses three `map[gradKey]` structures (`pendingGrads`, `readyGrads`, `pendingRequests`) that suffer from the same non-determinism issues as the old P_H actor. After C.2c, P_Grad is the last remaining source of map-iteration-based non-determinism in the backward pass.

**Migration shape (same as P_H migration in C.2c):**

```
BEFORE:
  GradientToken (from layer-2 backprop edges)
      │
      ▼
  P_Grad actor (fan-in + vault + peek/consume)
      │ GradientRequest
      ▼
  Layer-1 backprop edges

AFTER:
  GradientToken (from layer-2 backprop edges)
      │
      ▼
  p_grad_in[l-1]  (*Place[GradientPayload])
      │
      ▼
  GradFanInAggregator transition (sums numInputs contributions)
      │  Token[GradientPayload]
      ▼
  p_grad[l-1]  (*BroadcastPlace[GradientPayload], numSubs = numConsumers)
      │  stream per subscriber
      ▼
  Layer-1 backprop edges (read via Subscriber(j))
```

---

## 2. DO NOT TOUCH List

Do not modify these files or components in this session:

| Item | Reason |
|---|---|
| `P_Loss_LossPlace.go` | Session E scope |
| `core_structures.go` — `ErrorRequest`, `TokenRequest` | Still used by P_Loss |
| `core_structures_test.go` | Tests live protocol; delete in Session E |
| `WeightReadRequest` field union | Separate planned cleanup |
| Any forward edge files | Not in scope |
| `FanInAggregator.go`, `AggregationStrategy.go`, `SumStrategy.go` | Use as reference only |
| `engine_types.go` | May read; do not modify unless a new primitive is genuinely needed |

If you find yourself editing any of the above, stop and re-read this section.

---

## 3. Step 0 — Pre-Flight Checks

**What to do:** Verify the repo is at the correct starting state.

**Verify:**

```powershell
git log -3 --oneline
```

```powershell
git status --short
```

```powershell
Select-String -Path main.go -Pattern "P_Grad_GradientPlace" | Select-Object LineNumber, Line
```

```powershell
Select-String -Path main.go -Pattern "pGradIngress|pGradRequests" | Select-Object -First 6 LineNumber, Line
```

**Expected:**

- `git log` shows `2cdc9c1` as HEAD (C.2c re-baseline)
- `git status` is empty (clean working tree)
- `P_Grad_GradientPlace` appears as an active `go P_Grad_GradientPlace(...)` launch line in `main.go`
- `pGradIngress` and `pGradRequests` are allocated as channels

**If status is not clean:** Do not proceed. Commit or stash any in-progress work first.

---

## 4. Step 1 — Add GradientPayload Token Type

**Context:** `GradientToken` is the current scalar struct used by P_Grad. We need a `GradientPayload` that can travel inside `Token[GradientPayload]`. Check whether `GradientPayload` already exists in `payloads.go`.

**What to do:**

```powershell
Select-String -Path payloads.go -Pattern "GradientPayload" | Select-Object LineNumber, Line
```

If `GradientPayload` already exists — skip to Step 2.

If it does not exist — open `payloads.go` and add this struct after the existing payload types:

```go
// GradientPayload flows from layer-2 backprop aggregation to layer-1 backprop edges.
// HiddenIndex identifies which hidden node this gradient slice belongs to.
// Grads carries one upstream gradient value per sample in the batch.
type GradientPayload struct {
    HiddenIndex int
    Grads       []float64 // [batchSize] — len==1 in current scalar mode
}
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

**Expected:** `BUILD=0`. The new type compiles cleanly because nothing uses it yet.

---

## 5. Step 2 — Create GradFanInAggregator

**Context:** P_Grad does fan-in (sum `numInputs` gradient contributions) then fan-out (serve `numConsumers` layer-1 workers). The fan-in part maps to a new aggregator transition. The fan-out part maps to `BroadcastPlace[GradientPayload]`.

The gradient aggregator is simpler than `FanInAggregator` because:
- It always sums (no pluggable strategy needed — gradient accumulation is always summation)
- The key is `(BatchID, HiddenIndex)` not just `BatchID`, because multiple hidden nodes share the same P_Grad

**What to do:** Create a new file `grad_fan_in_aggregator.go` at the repo root with this content:

```go
package main

import (
	"context"
	"log/slog"
	"slices"
	"sync"
)

// gradAccKey identifies one gradient accumulation bucket by BatchID and hidden node.
type gradAccKey struct {
	batchID     uint64
	hiddenIndex int
}

// gradAcc holds the partial gradient sum for one (BatchID, hiddenIndex) pair.
type gradAcc struct {
	sum      float64
	received int
	traceIDs []uint64
}

// RunGradFanInAggregator accumulates numInputs GradientToken contributions
// for each (BatchID, hiddenIndex) pair, sums them, and emits one
// Token[GradientPayload] per completed BatchID.
//
// This replaces the fan-in accumulation behaviour of P_Grad_GradientPlace.
// The fan-out (serving numConsumers layer-1 workers) is handled downstream
// by BroadcastPlace[GradientPayload].
//
// Shutdown: when the input place closes, the aggregator closes the output
// BroadcastPlace and returns. In-flight partial accumulators are abandoned
// (correct: an incomplete BatchID at shutdown means the network is draining).
func RunGradFanInAggregator(
	ctx context.Context,
	in *Place[GradientPayload],
	out *BroadcastPlace[GradientPayload],
	numInputs int,
	hiddenIndex int,
	totalExpected int,
	wg *sync.WaitGroup,
) {
	defer wg.Done()

	state := make(map[gradAccKey]*gradAcc)
	emitted := 0

	slog.Info("GradFanInAggregator started",
		"hiddenIndex", hiddenIndex, "numInputs", numInputs)

	for {
		tok, ok, err := in.Take(ctx)
		if err != nil {
			slog.Info("GradFanInAggregator shutting down on context",
				"hiddenIndex", hiddenIndex, "reason", err)
			out.Close()
			return
		}
		if !ok {
			slog.Info("GradFanInAggregator shutting down on input close",
				"hiddenIndex", hiddenIndex)
			out.Close()
			return
		}

		// B=1 assertion — same constraint as FanInAggregator.
		// Update when the network supports B>1 throughout.
		if len(tok.TraceIDs) != 1 {
			slog.Error("GradFanInAggregator received B>1 token, not yet supported",
				"hiddenIndex", hiddenIndex,
				"batchID", tok.BatchID,
				"size", len(tok.TraceIDs))
			out.Close()
			return
		}

		if len(tok.Payload.Grads) == 0 {
			slog.Warn("GradFanInAggregator received token with empty Grads, skipping",
				"hiddenIndex", hiddenIndex, "batchID", tok.BatchID)
			continue
		}

		k := gradAccKey{batchID: tok.BatchID, hiddenIndex: tok.Payload.HiddenIndex}
		acc, exists := state[k]
		if !exists {
			acc = &gradAcc{
				traceIDs: slices.Clone(tok.TraceIDs),
			}
			state[k] = acc
		}

		acc.sum += tok.Payload.Grads[0]
		acc.received++

		if acc.received == numInputs {
			outTok := Token[GradientPayload]{
				BatchID:  tok.BatchID,
				TraceIDs: acc.traceIDs,
				Payload: GradientPayload{
					HiddenIndex: tok.Payload.HiddenIndex,
					Grads:       []float64{acc.sum},
				},
			}
			if err := out.Put(ctx, outTok); err != nil {
				slog.Info("GradFanInAggregator shutting down on output put",
					"hiddenIndex", hiddenIndex, "reason", err)
				return
			}
			delete(state, k)
			emitted++
			if totalExpected > 0 && emitted >= totalExpected {
				slog.Info("GradFanInAggregator completed all expected tokens",
					"hiddenIndex", hiddenIndex, "emitted", emitted)
				out.Close()
				return
			}
		}
	}
}
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

```powershell
go vet ./...
Write-Output "VET=$LASTEXITCODE"
```

**Expected:** Both `0`. The new file compiles but is not yet wired into the network.

---

## 6. Step 3 — Add Unit Tests for GradFanInAggregator

**What to do:** Create `grad_fan_in_aggregator_test.go`:

```go
package main

import (
	"context"
	"sync"
	"testing"
	"time"
)

func makeGradToken(batchID, traceID uint64, hiddenIndex int, grad float64) Token[GradientPayload] {
	return Token[GradientPayload]{
		BatchID:  batchID,
		TraceIDs: []uint64{traceID},
		Payload: GradientPayload{
			HiddenIndex: hiddenIndex,
			Grads:       []float64{grad},
		},
	}
}

func TestGradFanInAggregator_SingleInput(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	in := NewPlace[GradientPayload]("test_in", 4)
	out := NewBroadcastPlace[GradientPayload]("test_out", 4, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunGradFanInAggregator(ctx, in, out, 1, 0, 0, &wg)

	_ = in.Put(ctx, makeGradToken(1, 1, 0, 0.5))

	got := <-out.Subscriber(0)
	if got.BatchID != 1 {
		t.Errorf("BatchID = %d, want 1", got.BatchID)
	}
	if got.Payload.Grads[0] != 0.5 {
		t.Errorf("Grads[0] = %v, want 0.5", got.Payload.Grads[0])
	}

	in.Close()
	wg.Wait()
}

func TestGradFanInAggregator_TwoInputsSummed(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	in := NewPlace[GradientPayload]("test_in", 4)
	out := NewBroadcastPlace[GradientPayload]("test_out", 4, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunGradFanInAggregator(ctx, in, out, 2, 0, 0, &wg)

	_ = in.Put(ctx, makeGradToken(1, 1, 0, 0.3))
	_ = in.Put(ctx, makeGradToken(1, 1, 0, 0.7))

	got := <-out.Subscriber(0)
	tol := 1e-9
	diff := got.Payload.Grads[0] - 1.0
	if diff > tol || diff < -tol {
		t.Errorf("sum = %v, want 1.0", got.Payload.Grads[0])
	}

	in.Close()
	wg.Wait()
}

func TestGradFanInAggregator_MultipleBatchIDs(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	in := NewPlace[GradientPayload]("test_in", 8)
	out := NewBroadcastPlace[GradientPayload]("test_out", 8, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunGradFanInAggregator(ctx, in, out, 2, 0, 0, &wg)

	_ = in.Put(ctx, makeGradToken(1, 1, 0, 0.1))
	_ = in.Put(ctx, makeGradToken(2, 2, 0, 0.4))
	_ = in.Put(ctx, makeGradToken(1, 1, 0, 0.9)) // completes BatchID 1
	_ = in.Put(ctx, makeGradToken(2, 2, 0, 0.6)) // completes BatchID 2

	got1 := <-out.Subscriber(0)
	got2 := <-out.Subscriber(0)

	tol := 1e-9
	if d := got1.Payload.Grads[0] - 1.0; d > tol || d < -tol {
		t.Errorf("BatchID 1 sum = %v, want 1.0", got1.Payload.Grads[0])
	}
	if d := got2.Payload.Grads[0] - 1.0; d > tol || d < -tol {
		t.Errorf("BatchID 2 sum = %v, want 1.0", got2.Payload.Grads[0])
	}

	in.Close()
	wg.Wait()
}

func TestGradFanInAggregator_ContextCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())

	in := NewPlace[GradientPayload]("test_in", 4)
	out := NewBroadcastPlace[GradientPayload]("test_out", 4, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunGradFanInAggregator(ctx, in, out, 2, 0, 0, &wg)

	cancel()

	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()

	select {
	case <-done:
	case <-time.After(1 * time.Second):
		t.Fatal("aggregator did not stop within 1s after context cancellation")
	}
}
```

**Verify:**

```powershell
go test -run "TestGradFanInAggregator" ./...
Write-Output "TEST=$LASTEXITCODE"
```

**Expected:** All 4 tests pass, `TEST=0`.

**If tests fail:** Do not proceed to Step 4. Fix the test failures first. The most likely issue is the `gradAccKey` matching — verify the `HiddenIndex` field in the key matches the payload's `HiddenIndex`.

---

## 7. Step 4 — Augment BackpropEdgeTransition Signatures

**Context:** Layer-1 backprop edges currently read gradients from P_Grad via `pGradRequests chan<- GradientRequest`. After migration they will read from a `BroadcastPlace[GradientPayload]` subscriber channel.

The backprop edge already has a dual-mode pattern from C.2a (it accepts both `basisStream` and `basisRequests`). We apply the same pattern to the gradient input.

**Pre-flight read — confirm current signature:**

```powershell
Get-Content BackpropEdgeTransition.go | Select-Object -Skip 72 -First 20
```

**What to do — `BackpropEdgeTransition.go`:**

Find the `Run` method signature. It currently has `pGradRequests chan<- GradientRequest`. Add a new parameter `pGradStream <-chan Token[GradientPayload]` immediately before `pGradRequests`:

```go
func (b *BackpropEdgeTransition) Run(
    pLossRequests chan<- ErrorRequest,
    pGradStream   <-chan Token[GradientPayload],   // NEW — add this line
    pGradRequests chan<- GradientRequest,
    basisStream   <-chan Token[ForwardPayload],
    basisRequests chan<- TokenRequest,
    pwReads       chan<- WeightReadRequest,
    pwUpdates     chan<- WeightUpdateRequest,
    gradIngress   chan<- GradientToken,
    totalExpected int,
    wg            *sync.WaitGroup,
)
```

Inside the loop body, find the `pGradRequests` send block:

```go
} else {
    pGradRequests <- GradientRequest{
        TraceID:     expectedID,
        HiddenIndex: b.dstNodeIndex,
        PeekOnly:    true,
        ReplyTo:     gradInbox,
    }
    gradToken := <-gradInbox
    if gradToken == nil {
        return
    }
    errVal = gradToken.UpstreamGrad
}
```

Replace with the Option A dual-mode pattern (same pattern applied in C.2a for `vaultIngress`/`vaultBroadcast`):

```go
} else if pGradStream != nil {
    // SESSION D: read gradient from new BroadcastPlace subscriber stream.
    // PHASE E: DELETE the pGradRequests else-branch when P_Loss is also migrated.
    tok, ok := <-pGradStream
    if !ok {
        return
    }
    if len(tok.TraceIDs) == 0 || len(tok.Payload.Grads) == 0 {
        continue
    }
    errVal = tok.Payload.Grads[0]
} else {
    pGradRequests <- GradientRequest{
        TraceID:     expectedID,
        HiddenIndex: b.dstNodeIndex,
        PeekOnly:    true,
        ReplyTo:     gradInbox,
    }
    gradToken := <-gradInbox
    if gradToken == nil {
        return
    }
    errVal = gradToken.UpstreamGrad
}
```

Apply the **identical changes** to `LutBackpropEdgeTransition.go`.

**Verify after both files are edited:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

**Expected:** Build **fails** — call sites in `main.go` don't yet pass the new parameter. Paste the error to confirm it's only `main.go` call sites. If errors appear in other files, stop and investigate.

---

## 8. Step 5 — Add p_grad_in and p_grad Allocations in main.go

**Context:** Same pattern as C.2c Step 2 for P_H. We allocate the new places alongside the existing (now-unused) channels.

**Pre-flight read — find the P_Grad construction block:**

```powershell
Select-String -Path main.go -Pattern "pGradIngress|pGradRequests|P_Grad_GradientPlace" | Select-Object LineNumber, Line
```

**What to do:**

Find the block in `main.go` that allocates `pGradIngress` and `pGradRequests` and launches `P_Grad_GradientPlace`. It looks like:

```go
pGradIngress[l-1] = make(chan GradientToken, 20)
pGradRequests[l-1] = make(chan GradientRequest, 20)
// ...
go P_Grad_GradientPlace(pGradIngress[l-1], pGradRequests[l-1], layers[l+1], layers[l-1])
```

**Changes — apply inside the same hidden-layer construction loop:**

1. After the `pGradRequests` slice declaration (before the loop), add:
```go
// PHASE E: DELETE — pGradIngress and pGradRequests replaced by p_grad_in/p_grad below.
pGradIn := make([]*Place[GradientPayload], len(layers)-2)
pGrad := make([]*BroadcastPlace[GradientPayload], len(layers)-2)
```

2. Inside the outer `for l` loop, after the existing `pGradRequests[l-1]` allocation, add:
```go
numGradConsumers := layers[l-1] // one layer-1 backprop edge per input feature
pGradIn[l-1] = NewPlace[GradientPayload](
    fmt.Sprintf("p_grad_in[%d]", l-1),
    20,
)
pGrad[l-1] = NewBroadcastPlace[GradientPayload](
    fmt.Sprintf("p_grad[%d]", l-1),
    20,
    numGradConsumers,
)
go pGrad[l-1].Run(context.Background())

wg.Add(1)
go RunGradFanInAggregator(
    context.Background(),
    pGradIn[l-1],
    pGrad[l-1],
    layers[l+1],   // numInputs: one layer-2 backprop edge per output node
    l-1,           // hiddenIndex: layer slot
    totalRows,
    &wg,
)
```

3. Comment out the existing `go P_Grad_GradientPlace(...)` line:
```go
// SESSION D: P_Grad_GradientPlace actor is no longer launched.
// Layer-1 backprop edges now read gradients from pGrad[l-1] BroadcastPlace subscribers.
// go P_Grad_GradientPlace(pGradIngress[l-1], pGradRequests[l-1], layers[l+1], layers[l-1])
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

**Expected:** Build still fails — backprop call sites in `main.go` don't yet pass `pGradStream`. That is correct. The new goroutines compile; nothing feeds them yet.

---

## 9. Step 6 — Update Backprop Edge Call Sites in main.go

**Context:** Find every call to `BackpropEdgeTransition.Run` and `LutBackpropEdgeTransition.Run` in `main.go` and add the `pGradStream` argument.

**Pre-flight read:**

```powershell
Select-String -Path main.go -Pattern "tBack\.Run\|tBackLut\.Run" | Select-Object LineNumber, Line
```

**What to do:**

For each backprop edge call site, declare `pGradStream` and pass it. The logic:
- If `l == 0` (layer-1 backprop edge, which reads from P_Grad) → `pGradStream = pGrad[l].Subscriber(gradSubCounter[l]); gradSubCounter[l]++`
- If `l > 0` (deeper layer, if it exists) → `pGradStream = nil` (use old path)

Before the backprop wiring loop, add a subscriber counter (same pattern as `phSubCounters` from C.2c):

```go
gradSubCounters := make([]int, len(layers)-2)
```

Inside the loop, before the `tBack.Run(...)` call, add:

```go
var pGradStream <-chan Token[GradientPayload]
if pGradReq != nil { // pGradReq is non-nil when l == 0 (layer-1 backprop)
    // SESSION D: route gradient read to new BroadcastPlace subscriber.
    // PHASE E: DELETE pGradRequests wiring after P_Loss migration.
    hiddenSlot := 0 // for [2,N,1] there is one hidden layer slot
    pGradStream = pGrad[hiddenSlot].Subscriber(gradSubCounters[hiddenSlot])
    gradSubCounters[hiddenSlot]++
}
```

Then add `pGradStream` as the second argument to both `tBack.Run(...)` and `tBackLut.Run(...)`:

```go
go tBack.Run(
    pLossReq,
    pGradStream,    // NEW
    pGradReq,
    basisStream,
    basisReq,
    pwReads[edgeID],
    pwUpdates[edgeID],
    gradIng,
    totalRows,
    &wg,
)
```

**Important:** The `hiddenSlot` logic above assumes `[2,N,1]` topology (one hidden layer). If your configs use deeper networks, the indexing needs to match `pGrad[l-1]` where `l` is the layer the backprop edge is in. Verify the indexing matches `pGradIn`/`pGrad` allocation in Step 5.

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go vet ./...
Write-Output "VET=$LASTEXITCODE"
```

**Expected:** Both `0`. The dual-mode pattern compiles; the old `pGradRequests` path remains as a fallback (it will be nil when `pGradStream` is set, so it's dead code for now).

---

## 10. Step 7 — Apply Option A: Exclusive Routing

**Context:** The same dual-write deadlock issue that hit C.2c will appear here if `pGradIngress` is still being written to while `P_Grad_GradientPlace` is not running. The layer-2 backprop edges write `GradientToken` into `pGradIngress`. Nobody reads it. It fills and blocks.

**Pre-flight read — find where layer-2 backprop edges write to pGradIngress:**

```powershell
Select-String -Path main.go -Pattern "gradIng|pGradIngress" | Select-Object LineNumber, Line
```

```powershell
Select-String -Path BackpropEdgeTransition.go -Pattern "gradIngress <-" | Select-Object LineNumber, Line
```

**What to do:**

In `BackpropEdgeTransition.go`, find the `gradIngress` write block near the end of the loop:

```go
if gradIngress != nil {
    gradIngress <- GradientToken{
        TraceID:      expectedID,
        HiddenIndex:  b.srcNodeIndex,
        UpstreamGrad: weightedBasisSum * errVal,
    }
}
```

This needs a new parallel path writing into `p_grad_in` instead. Add a new parameter `gradPlace *Place[GradientPayload]` to the `Run` signature, immediately before `gradIngress`:

```go
func (b *BackpropEdgeTransition) Run(
    pLossRequests chan<- ErrorRequest,
    pGradStream   <-chan Token[GradientPayload],
    pGradRequests chan<- GradientRequest,
    basisStream   <-chan Token[ForwardPayload],
    basisRequests chan<- TokenRequest,
    pwReads       chan<- WeightReadRequest,
    pwUpdates     chan<- WeightUpdateRequest,
    gradPlace     *Place[GradientPayload],      // NEW
    gradIngress   chan<- GradientToken,
    totalExpected int,
    wg            *sync.WaitGroup,
)
```

Apply Option A inside the loop (exclusive routing — use new path if available, legacy only if not):

```go
// SESSION D: Route gradient write to new p_grad_in Place when available;
// fall through to legacy gradIngress only when no new path exists.
// PHASE E: DELETE the else branch when legacy channels are removed.
if gradPlace != nil {
    _ = gradPlace.Put(context.Background(), Token[GradientPayload]{
        BatchID:  tok.BatchID,
        TraceIDs: []uint64{expectedID},
        Payload: GradientPayload{
            HiddenIndex: b.srcNodeIndex,
            Grads:       []float64{weightedBasisSum * errVal},
        },
    })
} else if gradIngress != nil {
    gradIngress <- GradientToken{
        TraceID:      expectedID,
        HiddenIndex:  b.srcNodeIndex,
        UpstreamGrad: weightedBasisSum * errVal,
    }
}
```

Apply the **identical change** to `LutBackpropEdgeTransition.go`.

Then update the call sites in `main.go` — pass `pGradIn[hiddenSlot]` as `gradPlace` for layer-2 backprop edges (the ones that emit gradients toward layer-1), and `nil` for layer-1 backprop edges (which don't emit gradients):

```go
var gradPlc *Place[GradientPayload]
if gradIng != nil { // gradIng is non-nil for layer-2 edges that emit upstream gradients
    gradPlc = pGradIn[0] // for [2,N,1] topology there is one hidden layer slot
}
go tBack.Run(
    pLossReq,
    pGradStream,
    pGradReq,
    basisStream,
    basisReq,
    pwReads[edgeID],
    pwUpdates[edgeID],
    gradPlc,        // NEW
    gradIng,
    totalRows,
    &wg,
)
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go vet ./...
Write-Output "VET=$LASTEXITCODE"
```

**Expected:** Both `0`.

---

## 11. Step 8 — Smoke Test

**What to do:**

```powershell
go run . --config f1_additive_2_1.yaml 2>&1 | Select-String -Pattern "GradFanInAggregator|P_Grad|deadlock|fatal" -CaseSensitive:$false | Select-Object -First 10
Write-Output "RUN=$LASTEXITCODE"
```

**Expected:**
- `GradFanInAggregator started` appears in the output
- `[P_Grad: Gradient Place] Booted` does **not** appear
- `deadlock` and `fatal` do **not** appear
- `RUN=0`

**If it deadlocks:** Run:
```powershell
go run . --config f1_additive_2_1.yaml 2>&1 | Select-Object -Last 60
```
Paste the last 60 lines. The goroutine trace will identify which channel is full. The most likely cause is that a layer-2 backprop edge is still writing to `pGradIngress` (the old channel) which nobody reads. Check that `gradPlc` is being passed correctly to all layer-2 call sites in `main.go`.

---

## 12. Step 9 — Full Verification

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

```powershell
go vet ./...
Write-Output "VET=$LASTEXITCODE"
```

```powershell
go test ./...
Write-Output "TEST=$LASTEXITCODE"
```

```powershell
golangci-lint run
Write-Output "LINT=$LASTEXITCODE"
```

```powershell
python ./baseline/check_regression.py ./results/f1_additive_2_1_train_predictions.csv ./results/f1_additive_2_1_test_predictions.csv ./results/f1_additive_2_1_mse_history.csv
Write-Output "REGRESSION=$LASTEXITCODE"
```

**Expected:**
- BUILD=0, VET=0, TEST=0
- LINT=1 acceptable — pre-existing debt only. Zero new warnings on `BackpropEdgeTransition.go`, `LutBackpropEdgeTransition.go`, `main.go`, `grad_fan_in_aggregator.go`, `grad_fan_in_aggregator_test.go`
- REGRESSION=0 or REGRESSION=1 with drift under 100× tolerance

**If regression fails with drift under 100×:** This is expected (same as C.2c). The gradient accumulation order has changed. Proceed to Step 10 (re-baseline). Do not investigate.

**If regression fails with drift over 100×:** Something is mathematically wrong. Do not re-baseline. Check that `gradSubCounters` indexing is correct and that layer-2 edges are writing to `pGradIn[0]` not `pGradIn[1]` or vice versa.

---

## 13. Step 10 — Commit and Re-Baseline

**Commit the migration:**

```powershell
git status --short
```

Confirm only these files are modified (plus the two new files):
- `BackpropEdgeTransition.go`
- `LutBackpropEdgeTransition.go`
- `main.go`
- `grad_fan_in_aggregator.go` (new)
- `grad_fan_in_aggregator_test.go` (new)
- `payloads.go` (if GradientPayload was added)

```powershell
git add BackpropEdgeTransition.go LutBackpropEdgeTransition.go main.go grad_fan_in_aggregator.go grad_fan_in_aggregator_test.go payloads.go
git commit -m "Phase D: migrate P_Grad to GradFanInAggregator + BroadcastPlace"
git log -1 --oneline
```

**Re-baseline (5 runs):**

```powershell
Move-Item baseline/runs baseline/runs_pre_phaseD -Force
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

Expected: `REGRESSION=0`. If not, the tolerance is miscalibrated — run `compute_tolerance.py` again.

**Re-baseline commit:**

```powershell
git add baseline/
git commit -m "Phase D: re-baseline after P_Grad migration"
git log -1 --oneline
git status --short
```

Expected: clean working tree.

---

## 14. Step 11 — Stub P_Grad_GradientPlace.go

```powershell
Set-Content -Path P_Grad_GradientPlace.go -Value @'
package main

// P_Grad_GradientPlace — REMOVED in Phase D of the batch push-through refactor.
//
// This file previously contained an actor goroutine implementing fan-in
// accumulation of upstream gradients (numInputs contributions summed per TraceID)
// and fan-out serving via GradientRequest peek/consume protocol.
//
// Both responsibilities are now handled by:
//   - RunGradFanInAggregator (fan-in accumulation) in grad_fan_in_aggregator.go
//   - BroadcastPlace[GradientPayload] (fan-out) wired in main.go
//
// SCHEDULED FOR DELETION: Phase 15 (final cleanup phase).
'@
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

**Expected:** `BUILD=0`.

**Commit the stub:**

```powershell
git add P_Grad_GradientPlace.go
git commit -m "Phase D: stub P_Grad_GradientPlace.go; scheduled for deletion Phase 15"
git log -1 --oneline
```

---

## 15. Session D Definition of Done

All of the following must be true before Session D is complete:

- [ ] `GradientPayload` struct exists in `payloads.go`
- [ ] `grad_fan_in_aggregator.go` exists with `RunGradFanInAggregator`
- [ ] `grad_fan_in_aggregator_test.go` exists with 4 tests (all passing)
- [ ] `BackpropEdgeTransition.Run` accepts `pGradStream <-chan Token[GradientPayload]` and `gradPlace *Place[GradientPayload]`
- [ ] `LutBackpropEdgeTransition.Run` accepts the same new parameters
- [ ] `main.go` allocates `pGradIn` and `pGrad` BroadcastPlaces and launches `RunGradFanInAggregator`
- [ ] `go P_Grad_GradientPlace(...)` is commented out in `main.go`
- [ ] Layer-2 backprop edges write to `pGradIn` via Option A (exclusive routing)
- [ ] Layer-1 backprop edges read from `pGrad[...].Subscriber(...)` via `pGradStream`
- [ ] `pGradIngress` and `pGradRequests` remain allocated but unused, marked `// PHASE E: DELETE`
- [ ] `P_Grad_GradientPlace.go` is a deletion-marker stub
- [ ] `go build`, `go vet`, `go test` all pass
- [ ] Re-baseline committed and calibration check passes
- [ ] Three commits: migration, re-baseline, stub

---

## 16. What Comes Next — Session E

Session E migrates `P_Loss_LossPlace` and deletes `TokenRequest` from the codebase. After E, all remaining TokenRequest-based protocols are gone and the codebase has a single uniform concurrency model throughout.

Session E will follow the same pattern as Session D. When you're ready, ask Claude to generate `SESSION_E.md`.

---

*End of Session D brief. All steps are self-contained. Return to Claude only if a step produces an error not addressed by the "If it fails" guidance above.*
