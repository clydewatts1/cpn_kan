# Session C.2c — Migrate P_H to FanInAggregator + BroadcastPlace, Re-Baseline

**Files modified:** `main.go`, `ForwardEdgeTransition.go`, `LutForwardEdgeTransition.go`, `baseline/runs/*` (replaced), `baseline/TOLERANCE.txt` (regenerated)
**Files NOT touched:** `P_H_HiddenPlace.go`, `P_H_VaultPlace.go`, `core_structures.go`, `core_structures_test.go`, `P_Grad_GradientPlace.go`, `P_Loss_LossPlace.go`, backprop edges (already migrated in C.2a)
**Estimated effort:** 4–6 hours
**Risk:** High — this changes the order of floating-point operations in hidden-layer aggregation. Drift is expected and the re-baseline is part of the session.

---

## Context

Read `SESSION_C_1_DESIGN.md` Sections 1, 2, 3.1, 4, and 5.3 before starting. The summary:

- P_H_Vault has been migrated to BroadcastPlace (Session C.2a)
- FanInAggregator transition and SumStrategy exist as standalone components (Session C.2b)
- This session wires them into the network and stops launching the P_H_HiddenPlace actor
- After this session, **a fresh 5-run baseline is captured** because the aggregation order has changed and floating-point non-associativity will produce small but real drift
- The new baseline becomes the regression contract for Session C.3 and beyond

---

## Hard Rules

- **Do not touch** `P_H_HiddenPlace.go`, `P_H_VaultPlace.go`, `core_structures.go`, `core_structures_test.go`, `P_Grad_GradientPlace.go`, `P_Loss_LossPlace.go`
- **Do not delete** `TokenRequest` or any legacy types
- **Do not migrate** P_Grad or P_Loss "while in there"
- **Do not strip** educational comments from files you are not actively editing
- **Do not re-baseline before Step 11** — the re-baseline procedure is part of the brief, not a free-form action
- If you find the new aggregator wiring conflicts with something not covered in the brief, **stop and report** before improvising

---

## Step 1 — Pre-Flight Read

Confirm the C.2a/b state of the codebase is consistent with this brief's assumptions:

```powershell
# Confirm new files exist
Get-ChildItem aggregation_strategy.go, sum_strategy.go, fan_in_aggregator.go | Select-Object Name, Length
Write-Output "---"
# Confirm p_h_vault wiring landed in C.2a
Select-String -Path main.go -Pattern "p_h_vault" -Context 0,2 | Select-Object -First 8 LineNumber, Line
Write-Output "---"
# Confirm P_H_VaultPlace launch is commented out
Select-String -Path main.go -Pattern "P_H_VaultPlace" -Context 1,1 | Select-Object LineNumber, Line
Write-Output "---"
# Confirm P_H_HiddenPlace is still being launched (we change that in this session)
Select-String -Path main.go -Pattern "go P_H_HiddenPlace" -Context 1,1 | Select-Object LineNumber, Line
Write-Output "---"
# Confirm forward edges accept vaultBroadcast (added in C.2a)
Select-String -Path ForwardEdgeTransition.go -Pattern "vaultBroadcast" | Select-Object LineNumber, Line
Write-Output "---"
Select-String -Path LutForwardEdgeTransition.go -Pattern "vaultBroadcast" | Select-Object LineNumber, Line
Write-Output "---"
# Confirm regression currently passes
python ./baseline/check_regression.py ./results/f1_additive_2_1_train_predictions.csv ./results/f1_additive_2_1_test_predictions.csv ./results/f1_additive_2_1_mse_history.csv
Write-Output "REGRESSION_EXIT=$LASTEXITCODE"
```

Expected:
- All three new files present
- `p_h_vault` references in main.go
- `P_H_VaultPlace` line commented out
- `P_H_HiddenPlace` line **still active** (this is what we're changing)
- `vaultBroadcast` parameter present in both forward edge files
- Regression passes (`EXIT_CODE=0`)

If any of these are wrong, **stop and report** — the C.2a/b state diverges from what this brief assumes.

Wait for confirmation before Step 2.

---

## Step 2 — Add p_h_in and p_h BroadcastPlace Allocations in main.go

**Goal:** Allocate the new intermediate `*Place[ForwardPayload]` (input to aggregator) and the new `*BroadcastPlace[ForwardPayload]` (output to layer-l forward edges).

Find the construction block in `main.go` around lines 870–905. Locate the `pHIngress` / `pHRequests` declarations:

```go
pHIngress := make([][]chan Envelope, len(layers)-2)
pHRequests := make([][]chan TokenRequest, len(layers)-2)
```

**Changes:**

1. Immediately after these two lines, add:
   ```go
   // PHASE C.3: DELETE — pHIngress and pHRequests are no longer used
   // (replaced by p_h_in places and p_h BroadcastPlaces below).
   // Slices retained until Session C.3 cleanup.
   p_h_in := make([][]*Place[ForwardPayload], len(layers)-2)
   p_h := make([][]*BroadcastPlace[ForwardPayload], len(layers)-2)
   ```

2. Inside the outer `for l := 1; l < len(layers)-1; l++` loop, immediately after the `pHRequests[l-1] = make(...)` line, add:
   ```go
   p_h_in[l-1] = make([]*Place[ForwardPayload], dim)
   p_h[l-1] = make([]*BroadcastPlace[ForwardPayload], dim)
   ```

3. Inside the inner `for node := 0; node < dim; node++` loop, immediately after the `pHRequests[l-1][node] = make(...)` line, add:
   ```go
   // SESSION C.2c: new place pipeline for P_H migration.
   // Forward edges write per-feature contributions into p_h_in,
   // FanInAggregator sums them, output flows into p_h BroadcastPlace.
   p_h_in[l-1][node] = NewPlace[ForwardPayload](
       fmt.Sprintf("p_h_in[%d][%d]", l-1, node),
       20,
   )
   numPHConsumers := layers[l+1]
   p_h[l-1][node] = NewBroadcastPlace[ForwardPayload](
       fmt.Sprintf("p_h[%d][%d]", l-1, node),
       20,
       numPHConsumers,
   )
   go p_h[l-1][node].Run(ctx)
   ```

4. Inside the same inner loop, immediately after the new `go p_h[l-1][node].Run(ctx)` line, add the aggregator launch:
   ```go
   wg.Add(1)
   go RunFanInAggregator(
       ctx,
       p_h_in[l-1][node],
       p_h[l-1][node],
       layers[l-1],          // numInputs == size of previous layer
       node,                 // hiddenIndex
       SumStrategy[float64]{},
       &wg,
   )
   ```

5. **Comment out** the existing `go P_H_HiddenPlace(...)` line. Replace it with:
   ```go
   // SESSION C.2c: P_H_HiddenPlace actor is no longer launched.
   // Forward edges now write into p_h_in[l-1][node]; FanInAggregator
   // sums contributions and emits into p_h[l-1][node] BroadcastPlace.
   // go P_H_HiddenPlace(node, pHIngress[l-1][node], pHRequests[l-1][node], layers[l-1], layers[l+1])
   ```

Verify:

```powershell
go build ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
```

Expected: `EXIT_CODE=0`. Nothing reads from `p_h_in` yet — the aggregator runs but waits for input. Nothing reads from `p_h` yet either — the BroadcastPlace runs but has no subscribers attached. The build should pass.

Wait for confirmation before Step 3.

---

## Step 3 — Augment Forward Edge Signatures to Accept p_h_in Place

**Goal:** Allow forward edges to write per-feature contributions into the new `*Place[ForwardPayload]` (which feeds the aggregator).

Open `ForwardEdgeTransition.go`. Find the `Run` method signature (which already includes `vaultBroadcast` from C.2a):

```go
func (t *ForwardEdgeTransition) Run(
    srcStream <-chan Token[ForwardPayload],
    srcRequests chan<- TokenRequest,
    pwReads chan<- WeightReadRequest,
    dstIngress chan<- Envelope,
    vaultIngress chan<- Envelope,
    vaultBroadcast *BroadcastPlace[ForwardPayload],
    totalExpected int,
    wg *sync.WaitGroup,
)
```

**Changes:**

1. Add a new parameter `dstPlace *Place[ForwardPayload]` immediately after `dstIngress`. The new signature:
   ```go
   func (t *ForwardEdgeTransition) Run(
       srcStream <-chan Token[ForwardPayload],
       srcRequests chan<- TokenRequest,
       pwReads chan<- WeightReadRequest,
       dstIngress chan<- Envelope,
       dstPlace *Place[ForwardPayload],
       vaultIngress chan<- Envelope,
       vaultBroadcast *BroadcastPlace[ForwardPayload],
       totalExpected int,
       wg *sync.WaitGroup,
   )
   ```

2. Inside the loop body, find the existing `dstIngress <- Envelope{...}` write. Add **alongside it** (not replacing it yet):
   ```go
   if dstPlace != nil {
       // SESSION C.2c: write per-feature contribution into the new
       // p_h_in Place. The Envelope path above is retained until
       // Session C.3 cleanup.
       _ = dstPlace.Put(context.Background(), Token[ForwardPayload]{
           BatchID:  token.TraceID,
           TraceIDs: []uint64{token.TraceID},
           Payload: ForwardPayload{
               X:              [][]float64{{phiVal}},
               Y:              token.Y,
               FeatureIndices: []int{t.fromIndex},
           },
       })
   }
   ```

3. **Do not remove** the existing `dstIngress <- Envelope{...}` write. Both paths run concurrently during the transition. Phase C.3 deletes the old path.

Repeat the exact same changes for `LutForwardEdgeTransition.go`.

Verify:

```powershell
go build ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
```

Expected: build **fails** because call sites in `main.go` don't pass the new parameter yet. Paste the error for Step 4 context.

Wait for confirmation before Step 4.

---

## Step 4 — Update Forward Edge Call Sites to Pass p_h_in

**Goal:** Pass `p_h_in[l-1][j]` to forward edges that write into a hidden layer.

Find every call to `(&ForwardEdgeTransition{...}).Run(...)` and `(&LutForwardEdgeTransition{...}).Run(...)` in `main.go`.

**Changes per call site:**

For each call where `dstIngress` currently points at `pHIngress[l-1][j]` (a forward edge writing into a hidden node), introduce a corresponding `dstPlace := p_h_in[l-1][j]` argument.

For each call where `dstIngress` is `p4Ingress` or any non-hidden destination (output layer), the new `dstPlace` is `nil`.

Example transformation:

```go
// BEFORE (assuming dstIng = pHIngress[l][j] for l > 0, or p4Ingress for output):
go (&ForwardEdgeTransition{fromIndex: i, ...}).Run(
    srcStream, srcReq, pwReads,
    dstIng,
    vaultIng, vaultBcast,
    totalExpected, &wg,
)

// AFTER:
var dstPlc *Place[ForwardPayload]
if l < len(layers)-2 {
    // Forward edge writes into a hidden layer's P_H.
    dstPlc = p_h_in[l][j]
}
// else: forward edge writes into output layer, dstPlc stays nil.

go (&ForwardEdgeTransition{fromIndex: i, ...}).Run(
    srcStream, srcReq, pwReads,
    dstIng,
    dstPlc,
    vaultIng, vaultBcast,
    totalExpected, &wg,
)
```

**Critical:** the indexing of `dstPlc` must match the layer being written into. If the edge writes into layer `l+1`'s hidden nodes, the destination index is `l` (because `p_h_in` is indexed by `hiddenLayerSlot = l-1` where `l` is the destination layer, so when the destination is layer `l+1`, the slot is `l`).

If the indexing logic is unclear, **stop and ask** rather than guessing.

Apply the same change to both BSpline and LUT forward call sites.

Verify:

```powershell
go build ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
go vet ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
```

Both should exit 0.

Wait for confirmation before Step 5.

---

## Step 5 — Switch Layer-1+ Forward Edge Source Wiring to Use p_h Subscriber

**Goal:** Deeper-layer forward edges (the ones currently reading from P_H via `pHRequests`) now read from `p_h[l-1][i].Subscriber(...)` via `srcStream`.

Find the forward edge wiring block in `main.go` where the source is selected per layer. It should look something like (based on Session C.0 Step 7 evidence):

```go
var srcStream <-chan Token[ForwardPayload]
var srcReq chan<- TokenRequest
if l == 0 {
    srcStream = s3Fanouts[i].Subscriber(j)
} else {
    srcReq = pHRequests[l-1][i]
}
```

**Changes:**

1. Before the forward-edge wiring loop, declare per-P_H subscriber counters:
   ```go
   // Track subscriber index per p_h — each forward edge for layer l > 0
   // gets a distinct subscriber slot on p_h at layer l-1.
   phSubCounters := make([][]int, len(layers)-2)
   for ll := range phSubCounters {
       phSubCounters[ll] = make([]int, layers[ll+1])
   }
   ```

2. Inside the wiring loop, replace the `else` branch:

   **BEFORE:**
   ```go
   } else {
       srcReq = pHRequests[l-1][i]
   }
   ```

   **AFTER:**
   ```go
   } else {
       // SESSION C.2c: read source from p_h BroadcastPlace subscriber.
       // PHASE C.3: DELETE the pHRequests fallback branch.
       srcStream = p_h[l-1][i].Subscriber(phSubCounters[l-1][i])
       phSubCounters[l-1][i]++
   }
   ```

3. **Do not change** the `if l == 0` branch — it's already using `s3Fanouts` subscribers from Phase 5+6.

4. **Do not delete** the `pHIngress` or `pHRequests` allocations. They stay allocated but unused, awaiting Session C.3 cleanup.

Verify:

```powershell
go build ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
go vet ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
```

Both should exit 0.

Wait for confirmation before Step 6.

---

## Step 6 — First Build-and-Run Smoke Test

**Goal:** Confirm the new pipeline actually runs end-to-end before checking regression.

```powershell
go build ./...
Write-Output "BUILD_EXIT=$LASTEXITCODE"

go run . --config f1_additive_2_1.yaml --seed 42 --batch-size 1
Write-Output "RUN_EXIT=$LASTEXITCODE"
```

**Expected:**
- `BUILD_EXIT=0`
- `RUN_EXIT=0`
- Files produced in `./results/`: `f1_additive_2_1_train_predictions.csv`, `f1_additive_2_1_test_predictions.csv`, `f1_additive_2_1_mse_history.csv`

If the binary hangs (no output for 60+ seconds), kill it with Ctrl+C and **stop and report**. A hang likely means a place is full and not being drained, or a subscriber counter is mis-indexed.

Wait for confirmation before Step 7.

---

## Step 7 — Add Migration Smoke Test

Create a new file `p_h_migration_smoke_test.go` with the following contents:

```go
package main

import (
	"os/exec"
	"strings"
	"testing"
)

// TestPHMigration_TwoLayerNetworkProducesIdenticalShape verifies that
// after the P_H migration, a small network still produces output files
// with the expected structure. Does NOT check numerical values — that's
// the regression's job. This test guards against shape/wiring breakage.
func TestPHMigration_TwoLayerNetworkProducesIdenticalShape(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping integration test in -short mode")
	}

	cmd := exec.Command("go", "run", ".",
		"--config", "f1_additive_2_1.yaml",
		"--seed", "42",
		"--batch-size", "1",
	)
	output, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("binary failed: %v\n%s", err, string(output))
	}

	out := string(output)
	if !strings.Contains(out, "FanInAggregator started") {
		t.Errorf("expected FanInAggregator startup log, not found in output")
	}
	// Negative assertion: confirm P_H_HiddenPlace is NOT being launched
	if strings.Contains(out, "[P_H0: Hidden Place] Booted") {
		t.Errorf("P_H_HiddenPlace appears to still be launching; migration incomplete")
	}
}
```

Verify:

```powershell
$out = go test -run "TestPHMigration" ./... 2>&1
$exit = $LASTEXITCODE
$out | Select-Object -Last 15
Write-Output "EXIT_CODE=$exit"
```

Expected: test passes, `EXIT_CODE=0`.

If the test fails because `FanInAggregator started` isn't logged, the aggregator goroutine isn't being launched — check Step 2 wiring.

If the test fails because `[P_H0: Hidden Place] Booted` appears, you missed commenting out the actor launch — check Step 2 step 5.

Wait for confirmation before Step 8.

---

## Step 8 — Run Regression Check (Pre-Re-Baseline)

**Goal:** See the drift introduced by the migration, but do NOT yet re-baseline. We want to record the drift number for the commit message.

```powershell
python ./baseline/check_regression.py ./results/f1_additive_2_1_train_predictions.csv ./results/f1_additive_2_1_test_predictions.csv ./results/f1_additive_2_1_mse_history.csv
Write-Output "REGRESSION_EXIT=$LASTEXITCODE"
```

**Expected outcomes:**

- **Drift within tolerance (PASS):** This is fine. The migration changed aggregation order, but the drift stayed inside the tolerance budget. Note the drift numbers — we still re-baseline after, because cumulative drift across future sessions could exceed tolerance otherwise.

- **Drift slightly above tolerance (FAIL, but <10× tol):** Also fine. The aggregation order has genuinely changed; re-baselining is the right response.

- **Drift far above tolerance (>100× tol):** Something is wrong. Stop and report. This is not a normal floating-point drift — something is mathematically different.

Paste the full output. Note both the drift numbers and the exit code.

Wait for confirmation before Step 9.

---

## Step 9 — Full Verification

```powershell
go build ./...
Write-Output "BUILD_EXIT=$LASTEXITCODE"

go vet ./...
Write-Output "VET_EXIT=$LASTEXITCODE"

$testOut = go test ./... 2>&1
$testExit = $LASTEXITCODE
$testOut | Select-Object -Last 20
Write-Output "TEST_EXIT=$testExit"

golangci-lint run
Write-Output "LINT_EXIT=$LASTEXITCODE"
```

Expected: all exits 0 (the regression check from Step 8 is separate — we already ran it).

Paste output.

Wait for confirmation before Step 10.

---

## Step 10 — Initial Migration Commit (Before Re-Baseline)

Commit the migration first, then re-baseline as a separate commit. This separates the **functional change** from the **regression budget change**:

```powershell
git status
Write-Output "---"
git diff --stat
Write-Output "---"
git add main.go ForwardEdgeTransition.go LutForwardEdgeTransition.go p_h_migration_smoke_test.go
git commit -m "Phase C.2c: migrate P_H to FanInAggregator + BroadcastPlace"
git rev-parse HEAD
```

Expected:
- `git status` shows the four files modified/added
- `git diff --stat` shows the line counts
- Commit succeeds

If `git status` shows additional dirty files, **stop and report**.

Paste output.

Wait for confirmation before Step 11.

---

## Step 11 — Re-Baseline

Per `CPN_KAN_REGRESSION_PROTOCOL_REVISED.md` Section 5 and `SESSION_C_1_DESIGN.md` Section 5.3.

```powershell
# Preserve the old baseline as historical evidence
Move-Item baseline/runs baseline/runs_pre_phaseC

# Create fresh directory and capture 5 runs
New-Item -ItemType Directory -Path baseline/runs

for ($i = 1; $i -le 5; $i++) {
    Write-Output "Capturing baseline run $i..."
    go run . --config f1_additive_2_1.yaml --seed 42 --batch-size 1
    Copy-Item ./results/f1_additive_2_1_train_predictions.csv ./baseline/runs/predictions_$i.csv
    Copy-Item ./results/f1_additive_2_1_mse_history.csv ./baseline/runs/loss_$i.csv
}

# Recompute tolerance
python ./baseline/compute_tolerance.py

# Confirm the new tolerance contract
Get-Content baseline/TOLERANCE.txt
```

Expected:
- Five runs complete successfully
- New `predictions_1.csv` ... `predictions_5.csv` and `loss_1.csv` ... `loss_5.csv` in `baseline/runs/`
- `TOLERANCE.txt` regenerated with new pred_tol and loss_tol values

Paste:
- The final lines of each of the 5 run logs (just the "training complete" or equivalent message)
- The full content of `baseline/TOLERANCE.txt`

If any of the 5 runs fail, **stop and report**.

Wait for confirmation before Step 12.

---

## Step 12 — Verify New Baseline Passes Its Own Regression

Critical sanity check from the regression protocol (Section 3, Step 8 of the original Phase 0): the new baseline must pass `check_regression.py` against itself.

```powershell
# Run the binary one more time to produce a fresh "current" set
go run . --config f1_additive_2_1.yaml --seed 42 --batch-size 1

# Run regression — should PASS because the baseline mean was just computed
# from runs of this same binary.
python ./baseline/check_regression.py ./results/f1_additive_2_1_train_predictions.csv ./results/f1_additive_2_1_test_predictions.csv ./results/f1_additive_2_1_mse_history.csv
Write-Output "REGRESSION_EXIT=$LASTEXITCODE"
```

Expected: `REGRESSION_EXIT=0`. If this fails, the new baseline is mis-calibrated — `compute_tolerance.py` set tolerances too tight. **Stop and report**.

Paste full regression output.

Wait for confirmation before Step 13.

---

## Step 13 — Re-Baseline Commit

```powershell
git status
Write-Output "---"
git add baseline/
git commit -m "Phase C.2c: re-baseline after P_H migration"
git rev-parse HEAD
```

Expected:
- `git status` shows changes in `baseline/runs/`, `baseline/runs_pre_phaseC/` (renamed), and `baseline/TOLERANCE.txt`
- Commit succeeds

Paste output.

---

## Definition of Done — Session C.2c

- [ ] `p_h_in[l-1][node]` Places allocated in main.go
- [ ] `p_h[l-1][node]` BroadcastPlaces allocated and running
- [ ] `FanInAggregator` goroutines launched (one per hidden node)
- [ ] `P_H_HiddenPlace` actor launch commented out (not deleted)
- [ ] Forward edges accept `dstPlace` parameter and write to it
- [ ] Layer-1+ forward edges read source from `p_h[l-1][i].Subscriber(...)` via `srcStream`
- [ ] `pHIngress` and `pHRequests` allocations remain (marked PHASE C.3: DELETE)
- [ ] `P_H_HiddenPlace.go` file untouched
- [ ] `P_H_VaultPlace.go` file untouched
- [ ] `core_structures.go` untouched
- [ ] `p_h_migration_smoke_test.go` added and passing
- [ ] All five verification commands pass (build, vet, test, lint, regression — the regression now passes against the new baseline)
- [ ] Two commits landed: the migration commit and the re-baseline commit
- [ ] Old baseline preserved at `baseline/runs_pre_phaseC/`

---

## What Comes Next

**Session C.3 — Cleanup.** Deletes:
- `pHIngress`, `pHRequests`, `pHVaultIngress`, `pHVaultRequests` slice allocations from `main.go`
- The commented-out `go P_H_HiddenPlace(...)` and `go P_H_VaultPlace(...)` lines
- The `TokenRequest` fallback branches in the four edge transitions (the `if srcStream != nil { ... } else { ... }` collapses to the stream branch only)
- The `srcRequests` / `basisRequests` parameters from the edge transition signatures
- The legacy `dstIngress` / `vaultIngress` channel paths in forward edges (now replaced by `dstPlace` / `vaultBroadcast`)
- `P_H_HiddenPlace.go` and `P_H_VaultPlace.go` reduced to deletion-marker stubs per AGENTS.md Section 12

After C.3, the deeper-layer path is fully on the new model. `TokenRequest` remains in the codebase, used only by P_Grad / P_Loss until those are migrated in later sessions.

Stop here and wait for review.
