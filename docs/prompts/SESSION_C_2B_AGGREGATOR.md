# Session C.2b — Add FanInAggregator Transition and SumStrategy

**Files created:** `aggregation_strategy.go`, `sum_strategy.go`, `fan_in_aggregator.go`, `aggregation_strategy_test.go`, `fan_in_aggregator_test.go`
**Files modified:** `RESEARCH_LOG.md`
**Files NOT touched:** Anything else.
**Estimated effort:** 2–3 hours
**Risk:** Low. Pure addition, no wiring change, no behaviour change in the running network.

---

## Context

Read `SESSION_C_1_DESIGN.md` Sections 4 and 5.2, and 6 before starting. The summary:

- This session adds three new source files and two new test files
- No existing code is modified except `RESEARCH_LOG.md` (an append)
- No wiring change — the new transition is not yet plugged into the network
- The build, tests, and regression must all stay green throughout
- Session C.2c (next) wires the new transition into the network and migrates P_H

---

## Hard Rules

- **Do not modify** any existing `.go` file outside of the new files listed above
- **Do not wire** the new transition into `main.go`
- **Do not touch** P_H, P_H_Vault, P_Grad, P_Loss, or any edge transitions
- If you find existing code that would need modification to make the new code work, **stop** — that's a Session C.2c task

---

## Step 1 — Pre-Flight Read

Confirm the foundation we're building on:

```powershell
# Confirm Token, Place, BroadcastPlace are defined as expected
Select-String -Path engine_types.go -Pattern "type Token\[|type Place\[|type BroadcastPlace\[|func NewBroadcastPlace" | Select-Object LineNumber, Line
Write-Output "---"
# Confirm ForwardPayload structure
Select-String -Path payloads.go -Pattern "type ForwardPayload" -Context 0,8 | Out-String
Write-Output "---"
# Confirm slog, context, sync are already in use in the package
Select-String -Path *.go -Pattern '"log/slog"|"context"|"sync"' | Select-Object -First 6 Filename, LineNumber, Line
```

Paste output. Wait for confirmation before Step 2.

---

## Step 2 — Create `aggregation_strategy.go`

Create a new file at the repo root named exactly `aggregation_strategy.go`. Contents:

```go
package main

// Numeric constrains aggregation to floating-point types.
// Currently used with float64 throughout the codebase; float32 is
// declared here so future quantisation work can use the same interface.
type Numeric interface {
	~float32 | ~float64
}

// AggregationStrategy defines how per-feature contributions are combined
// into a single hidden-node activation in the FanInAggregator transition.
//
// Implementations are stateless or carry only configuration data
// (constants, hyperparameters). All per-BatchID accumulation state is
// held by the transition, not the strategy — a single strategy value
// can be safely shared across many transition goroutines.
//
// See SESSION_C_1_DESIGN.md Section 4.3 for the design rationale and
// Section 4.9 for documented future work (FinaliseDerivative).
type AggregationStrategy[T Numeric] interface {
	// Identity returns the seed value for an empty accumulator.
	// Examples: 0 for sum, 1 for product, -Inf for max.
	Identity() T

	// Combine merges the running partial with one new contribution.
	// Called numInputs times per BatchID: first call combines Identity()
	// with the first contribution, subsequent calls combine the running
	// partial with each next contribution.
	Combine(partial, contribution T) T

	// Finalise is called once when all numInputs contributions have
	// arrived for a BatchID. For sum/product/max this is the identity
	// function. For mean, it divides by numInputs. For activated
	// aggregators (future work — see RESEARCH_LOG.md), this is where
	// the activation is applied.
	Finalise(partial T, numInputs int) T
}
```

Verify:

```powershell
go build ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
```

Expected: `EXIT_CODE=0`. The new file should compile cleanly even though nothing uses it yet.

Wait for confirmation before Step 3.

---

## Step 3 — Create `sum_strategy.go`

Create a new file at the repo root named exactly `sum_strategy.go`. Contents:

```go
package main

// SumStrategy implements traditional KAN fan-in: arithmetic sum of all
// incoming feature contributions, no post-aggregation activation.
// This preserves the behaviour of the original P_H_HiddenPlace actor.
//
// Zero-sized struct — passing it costs nothing.
type SumStrategy[T Numeric] struct{}

func (SumStrategy[T]) Identity() T              { return 0 }
func (SumStrategy[T]) Combine(p, c T) T         { return p + c }
func (SumStrategy[T]) Finalise(p T, _ int) T    { return p }
```

Verify:

```powershell
go build ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
```

Expected: `EXIT_CODE=0`.

Wait for confirmation before Step 4.

---

## Step 4 — Create `fan_in_aggregator.go`

Create a new file at the repo root named exactly `fan_in_aggregator.go`. Contents:

```go
package main

import (
	"context"
	"log/slog"
	"slices"
	"sync"
)

// fanInAccumulator holds the partial aggregate for one BatchID while
// the transition waits for all numInputs contributions to arrive.
type fanInAccumulator[T Numeric] struct {
	partial  T
	received int
	y        []float64
	traceIDs []uint64
}

// RunFanInAggregator consumes Token[ForwardPayload] inputs and emits one
// aggregated Token[ForwardPayload] per BatchID once numInputs contributions
// have been received for that BatchID.
//
// The aggregation rule is parameterised by the strategy type S, which
// monomorphises at compile time — zero interface-dispatch overhead in
// the inner loop.
//
// One goroutine per hidden node — call this once per P_H location.
//
// Shutdown: when the input place closes, the transition closes the
// output BroadcastPlace and returns. Any in-flight partial accumulators
// are abandoned (this is correct: an incomplete BatchID at shutdown
// means the network is draining and downstream readers are also closing).
//
// See SESSION_C_1_DESIGN.md Sections 4.5–4.7 for the design rationale.
func RunFanInAggregator[T Numeric, S AggregationStrategy[T]](
	ctx context.Context,
	in *Place[ForwardPayload],
	out *BroadcastPlace[ForwardPayload],
	numInputs int,
	hiddenIndex int,
	strategy S,
	wg *sync.WaitGroup,
) {
	defer wg.Done()

	state := make(map[uint64]*fanInAccumulator[T])

	slog.Info("FanInAggregator started",
		"hiddenIndex", hiddenIndex, "numInputs", numInputs)

	for {
		tok, ok, err := in.Take(ctx)
		if err != nil {
			slog.Info("FanInAggregator shutting down on context",
				"hiddenIndex", hiddenIndex, "reason", err)
			out.Close()
			return
		}
		if !ok {
			slog.Info("FanInAggregator shutting down on input close",
				"hiddenIndex", hiddenIndex)
			out.Close()
			return
		}

		// B=1 assumption — explicit. See SESSION_C_1_DESIGN.md §4.7.
		// When the network later supports B>1 throughout, this transition
		// will be updated to combine contributions elementwise across
		// the batch dimension.
		if len(tok.TraceIDs) != 1 {
			slog.Error("FanInAggregator received B>1 token, not yet supported",
				"hiddenIndex", hiddenIndex,
				"batchID", tok.BatchID,
				"size", len(tok.TraceIDs))
			out.Close()
			return
		}

		acc, exists := state[tok.BatchID]
		if !exists {
			acc = &fanInAccumulator[T]{
				partial:  strategy.Identity(),
				y:        slices.Clone(tok.Payload.Y),
				traceIDs: slices.Clone(tok.TraceIDs),
			}
			state[tok.BatchID] = acc
		}

		// Single-sample, single-feature contribution.
		// tok.Payload.X is [B][1] for a feature-edge output; with B=1 we
		// take tok.Payload.X[0][0].
		if len(tok.Payload.X) == 0 || len(tok.Payload.X[0]) == 0 {
			slog.Warn("FanInAggregator received token with empty X, skipping",
				"hiddenIndex", hiddenIndex, "batchID", tok.BatchID)
			continue
		}
		contribution := T(tok.Payload.X[0][0])
		acc.partial = strategy.Combine(acc.partial, contribution)
		acc.received++

		if acc.received == numInputs {
			final := strategy.Finalise(acc.partial, numInputs)
			outTok := Token[ForwardPayload]{
				BatchID:  tok.BatchID,
				TraceIDs: acc.traceIDs,
				Payload: ForwardPayload{
					X:              [][]float64{{float64(final)}},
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
		}
	}
}
```

Verify:

```powershell
go build ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
go vet ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
```

Expected: both `EXIT_CODE=0`.

Wait for confirmation before Step 5.

---

## Step 5 — Create `aggregation_strategy_test.go`

Create the test file with `SumStrategy` unit tests. Contents:

```go
package main

import "testing"

func TestSumStrategy_Identity(t *testing.T) {
	s := SumStrategy[float64]{}
	if got := s.Identity(); got != 0.0 {
		t.Errorf("Identity() = %v, want 0.0", got)
	}
}

func TestSumStrategy_Combine(t *testing.T) {
	s := SumStrategy[float64]{}
	cases := []struct {
		partial, contribution, want float64
	}{
		{0.0, 0.0, 0.0},
		{0.0, 1.5, 1.5},
		{1.0, 2.0, 3.0},
		{-1.5, 0.5, -1.0},
	}
	for _, c := range cases {
		if got := s.Combine(c.partial, c.contribution); got != c.want {
			t.Errorf("Combine(%v, %v) = %v, want %v",
				c.partial, c.contribution, got, c.want)
		}
	}
}

func TestSumStrategy_FinaliseIsIdentity(t *testing.T) {
	s := SumStrategy[float64]{}
	cases := []struct {
		partial   float64
		numInputs int
	}{
		{0.0, 1},
		{5.0, 3},
		{-2.5, 7},
	}
	for _, c := range cases {
		if got := s.Finalise(c.partial, c.numInputs); got != c.partial {
			t.Errorf("Finalise(%v, %v) = %v, want %v (identity)",
				c.partial, c.numInputs, got, c.partial)
		}
	}
}

func TestSumStrategy_Float32(t *testing.T) {
	// Verify the generic interface works with float32.
	s := SumStrategy[float32]{}
	if got := s.Identity(); got != 0.0 {
		t.Errorf("float32 Identity() = %v, want 0.0", got)
	}
	if got := s.Combine(1.5, 2.5); got != 4.0 {
		t.Errorf("float32 Combine(1.5, 2.5) = %v, want 4.0", got)
	}
}
```

Verify:

```powershell
$out = go test -run "TestSumStrategy" ./... 2>&1
$exit = $LASTEXITCODE
$out | Select-Object -Last 15
Write-Output "EXIT_CODE=$exit"
```

Expected: all four tests pass, `EXIT_CODE=0`.

Wait for confirmation before Step 6.

---

## Step 6 — Create `fan_in_aggregator_test.go`

Create the test file for the transition. Contents:

```go
package main

import (
	"context"
	"sync"
	"testing"
	"time"
)

// helper: build a single-feature contribution token.
func makeContribution(batchID, traceID uint64, featureIdx int, x float64) Token[ForwardPayload] {
	return Token[ForwardPayload]{
		BatchID:  batchID,
		TraceIDs: []uint64{traceID},
		Payload: ForwardPayload{
			X:              [][]float64{{x}},
			Y:              []float64{0.5},
			FeatureIndices: []int{featureIdx},
		},
	}
}

func TestFanInAggregator_SingleInput(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	in := NewPlace[ForwardPayload]("test_in", 4)
	out := NewBroadcastPlace[ForwardPayload]("test_out", 4, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunFanInAggregator(ctx, in, out, 1, 0, SumStrategy[float64]{}, &wg)

	if err := in.Put(ctx, makeContribution(1, 1, 0, 3.14)); err != nil {
		t.Fatalf("put failed: %v", err)
	}

	got := <-out.Subscriber(0)
	if got.BatchID != 1 {
		t.Errorf("BatchID = %d, want 1", got.BatchID)
	}
	if len(got.Payload.X) != 1 || len(got.Payload.X[0]) != 1 || got.Payload.X[0][0] != 3.14 {
		t.Errorf("X = %v, want [[3.14]]", got.Payload.X)
	}
	if len(got.Payload.FeatureIndices) != 1 || got.Payload.FeatureIndices[0] != 0 {
		t.Errorf("FeatureIndices = %v, want [0]", got.Payload.FeatureIndices)
	}

	in.Close()
	wg.Wait()
}

func TestFanInAggregator_ThreeInputsSummedCorrectly(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	in := NewPlace[ForwardPayload]("test_in", 4)
	out := NewBroadcastPlace[ForwardPayload]("test_out", 4, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunFanInAggregator(ctx, in, out, 3, 0, SumStrategy[float64]{}, &wg)

	// Three contributions for BatchID 1: 0.1 + 0.2 + 0.3 = 0.6 (modulo fp error)
	in.Put(ctx, makeContribution(1, 1, 0, 0.1))
	in.Put(ctx, makeContribution(1, 1, 1, 0.2))
	in.Put(ctx, makeContribution(1, 1, 2, 0.3))

	got := <-out.Subscriber(0)
	if got.BatchID != 1 {
		t.Errorf("BatchID = %d, want 1", got.BatchID)
	}
	want := 0.6
	tol := 1e-9
	if diff := got.Payload.X[0][0] - want; diff > tol || diff < -tol {
		t.Errorf("sum = %v, want %v (tol %v)", got.Payload.X[0][0], want, tol)
	}

	in.Close()
	wg.Wait()
}

func TestFanInAggregator_TwoBatchesInterleaved(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	in := NewPlace[ForwardPayload]("test_in", 8)
	out := NewBroadcastPlace[ForwardPayload]("test_out", 8, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunFanInAggregator(ctx, in, out, 2, 0, SumStrategy[float64]{}, &wg)

	// Interleave contributions for BatchID 1 (sum=3.0) and BatchID 2 (sum=7.0)
	in.Put(ctx, makeContribution(1, 1, 0, 1.0))
	in.Put(ctx, makeContribution(2, 2, 0, 3.0))
	in.Put(ctx, makeContribution(1, 1, 1, 2.0)) // completes BatchID 1
	in.Put(ctx, makeContribution(2, 2, 1, 4.0)) // completes BatchID 2

	// Read both outputs (order should match completion order)
	got1 := <-out.Subscriber(0)
	got2 := <-out.Subscriber(0)

	if got1.BatchID != 1 || got1.Payload.X[0][0] != 3.0 {
		t.Errorf("first emit: BatchID=%d X=%v, want 1 [[3.0]]", got1.BatchID, got1.Payload.X)
	}
	if got2.BatchID != 2 || got2.Payload.X[0][0] != 7.0 {
		t.Errorf("second emit: BatchID=%d X=%v, want 2 [[7.0]]", got2.BatchID, got2.Payload.X)
	}

	in.Close()
	wg.Wait()
}

func TestFanInAggregator_BatchSizeGreaterThanOneRejected(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	in := NewPlace[ForwardPayload]("test_in", 4)
	out := NewBroadcastPlace[ForwardPayload]("test_out", 4, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunFanInAggregator(ctx, in, out, 1, 0, SumStrategy[float64]{}, &wg)

	// Send a B=2 token — should be rejected and trigger shutdown.
	bad := Token[ForwardPayload]{
		BatchID:  1,
		TraceIDs: []uint64{1, 2},
		Payload: ForwardPayload{
			X:              [][]float64{{1.0}, {2.0}},
			Y:              []float64{0.5, 0.6},
			FeatureIndices: []int{0},
		},
	}
	in.Put(ctx, bad)

	// Subscriber channel should close because the aggregator called out.Close().
	_, stillOpen := <-out.Subscriber(0)
	if stillOpen {
		t.Errorf("subscriber channel still open; aggregator should have shut down")
	}

	in.Close()
	wg.Wait()
}

func TestFanInAggregator_ContextCancellationStopsAggregator(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())

	in := NewPlace[ForwardPayload]("test_in", 4)
	out := NewBroadcastPlace[ForwardPayload]("test_out", 4, 1)
	go out.Run(ctx)

	var wg sync.WaitGroup
	wg.Add(1)
	go RunFanInAggregator(ctx, in, out, 3, 0, SumStrategy[float64]{}, &wg)

	cancel()

	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()

	select {
	case <-done:
		// success
	case <-time.After(1 * time.Second):
		t.Fatal("aggregator did not stop within 1s after context cancellation")
	}
}
```

Verify:

```powershell
$out = go test -run "TestFanInAggregator" ./... 2>&1
$exit = $LASTEXITCODE
$out | Select-Object -Last 20
Write-Output "EXIT_CODE=$exit"
```

Expected: all five tests pass, `EXIT_CODE=0`.

Wait for confirmation before Step 7.

---

## Step 7 — Append to RESEARCH_LOG.md

Open `RESEARCH_LOG.md` and append the following entry at the bottom. Use today's actual date in the heading:

```
## 2026-MM-DD — Activation-after-summation in FanInAggregator deferred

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
```

Replace `MM-DD` with the actual date (e.g. `05-30` for May 30, 2026).

Verify the file now ends with this entry:

```powershell
Get-Content RESEARCH_LOG.md | Select-Object -Last 30
```

Wait for confirmation before Step 8.

---

## Step 8 — Full Verification

```powershell
go build ./...
Write-Output "BUILD_EXIT=$LASTEXITCODE"

go vet ./...
Write-Output "VET_EXIT=$LASTEXITCODE"

$testOut = go test ./... 2>&1
$testExit = $LASTEXITCODE
$testOut | Select-Object -Last 15
Write-Output "TEST_EXIT=$testExit"

golangci-lint run
Write-Output "LINT_EXIT=$LASTEXITCODE"

python ./baseline/check_regression.py ./results/f1_additive_2_1_train_predictions.csv ./results/f1_additive_2_1_test_predictions.csv ./results/f1_additive_2_1_mse_history.csv
Write-Output "REGRESSION_EXIT=$LASTEXITCODE"
```

**Expected:**
- All exits 0
- Regression should be **unchanged** from C.2a — the new transition isn't wired into the network. Any drift here would indicate accidental side effects.

Paste all output.

Wait for confirmation before Step 9.

---

## Step 9 — Commit

```powershell
git status
Write-Output "---"
git diff --stat
Write-Output "---"
git add aggregation_strategy.go sum_strategy.go fan_in_aggregator.go aggregation_strategy_test.go fan_in_aggregator_test.go RESEARCH_LOG.md
git commit -m "Phase C.2b: add FanInAggregator transition and SumStrategy with tests"
git rev-parse HEAD
```

Expected:
- `git status` shows exactly six files (five new, one modified)
- `git diff --stat` shows the line counts
- Commit succeeds
- Hash returned

If `git status` shows any other dirty file, **stop and report**.

Paste all output.

---

## Definition of Done — Session C.2b

- [ ] `aggregation_strategy.go` created with `Numeric` and `AggregationStrategy[T]`
- [ ] `sum_strategy.go` created with `SumStrategy[T]`
- [ ] `fan_in_aggregator.go` created with `RunFanInAggregator[T, S]`
- [ ] `aggregation_strategy_test.go` created with 4 tests (all passing)
- [ ] `fan_in_aggregator_test.go` created with 5 tests (all passing)
- [ ] `RESEARCH_LOG.md` appended with the deferred-activation entry
- [ ] No existing `.go` file modified
- [ ] `main.go` untouched (wiring is Session C.2c)
- [ ] All verification commands pass
- [ ] Regression unchanged from C.2a baseline
- [ ] Commit landed cleanly with the six expected files

---

## What Comes Next

**Session C.2c** — wires the new aggregator into the network, migrates P_H, and re-baselines.

Stop here and wait for review.
