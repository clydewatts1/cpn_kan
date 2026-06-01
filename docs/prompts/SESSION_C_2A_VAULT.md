# Session C.2a — Migrate P_H_Vault to BroadcastPlace

**Files touched:** `main.go`, `ForwardEdgeTransition.go`, `LutForwardEdgeTransition.go`, `BackpropEdgeTransition.go`, `LutBackpropEdgeTransition.go`
**Files explicitly NOT touched:** `P_H_HiddenPlace.go`, `P_H_VaultPlace.go`, `core_structures.go`, `core_structures_test.go`, `P_Grad_GradientPlace.go`, `P_Loss_LossPlace.go`
**Estimated effort:** 3–4 hours
**Risk:** Medium. Behaviour change in the backprop basis path.

---

## Context

Read `SESSION_C_1_DESIGN.md` Sections 1, 2, 3.2, and 5.1 before starting. The summary:

- P_H_Vault is being replaced by `*BroadcastPlace[ForwardPayload]` (1:1 swap, no aggregator needed)
- Backprop edges currently use `TokenRequest` with `PeekOnly: true` to read basis vectors
- After this session, backprop edges read basis vectors via `BroadcastPlace.Subscriber(j)` instead
- The old `P_H_VaultPlace` actor is no longer launched but the file remains untouched
- The `pHVaultIngress` and `pHVaultRequests` slices in `main.go` remain allocated but unused (marked `// PHASE C.3: DELETE`)

This is the simpler of the two migrations. P_H comes next in Session C.2c.

---

## Hard Rules

Per `AGENTS.md` Section 4.1 and `SESSION_C_1_DESIGN.md` Section 2:

- **Do not touch** `P_H_HiddenPlace.go`, `P_H_VaultPlace.go`, `core_structures.go`, `core_structures_test.go`, `P_Grad_GradientPlace.go`, `P_Loss_LossPlace.go`
- **Do not delete** `TokenRequest` or any legacy types
- **Do not migrate** P_Grad or P_Loss "while in there"
- **Do not strip** educational comments from files you are not actively editing for the migration
- If the brief seems to contradict the codebase, **stop and surface the conflict** before changing code

---

## Step 1 — Pre-Flight Read

Before any changes, paste the current contents of these regions verbatim:

```powershell
# Forward edge: vaultIngress parameter and write site
Get-Content ForwardEdgeTransition.go | Select-Object -First 80
Write-Output "---"
Get-Content LutForwardEdgeTransition.go | Select-Object -First 80
Write-Output "---"
# Backprop edge: basis request path
Get-Content BackpropEdgeTransition.go | Select-Object -First 100
Write-Output "---"
Get-Content LutBackpropEdgeTransition.go | Select-Object -First 100
Write-Output "---"
# main.go: pHVaultIngress / pHVaultRequests construction loop
Get-Content main.go | Select-Object -Skip 869 -First 40
Write-Output "---"
# main.go: backprop edge wiring (basisReq selection)
Select-String -Path main.go -Pattern "basisReq = pHVaultRequests" -Context 5,5
```

Paste all output. Wait for confirmation before Step 2.

---

## Step 2 — Add the New BroadcastPlace Slice in main.go

**Goal:** Allocate `p_h_vault` `*BroadcastPlace[ForwardPayload]` instances alongside the existing (now-unused-but-not-deleted) `pHVaultIngress` and `pHVaultRequests` slices.

Find the construction block in `main.go` around lines 870–905. The current shape is:

```go
pHVaultIngress := make([][]chan Envelope, len(layers)-2)
pHVaultRequests := make([][]chan TokenRequest, len(layers)-2)
// ...
for l := 1; l < len(layers)-1; l++ {
    dim := layers[l]
    pHVaultIngress[l-1] = make([]chan Envelope, dim)
    pHVaultRequests[l-1] = make([]chan TokenRequest, dim)
    // ...
    for node := 0; node < dim; node++ {
        pHVaultIngress[l-1][node] = make(chan Envelope, 20)
        pHVaultRequests[l-1][node] = make(chan TokenRequest, 20)
        // ...
        go P_H_VaultPlace(node, pHVaultIngress[l-1][node], pHVaultRequests[l-1][node], layers[l+1])
    }
}
```

**Changes:**

1. Immediately after the `pHVaultRequests` declaration line, add:
   ```go
   // PHASE C.3: DELETE — pHVaultIngress and pHVaultRequests are no longer
   // used (replaced by p_h_vault BroadcastPlace below). Slices retained
   // until P_H is also migrated and TokenRequest cleanup happens.
   p_h_vault := make([][]*BroadcastPlace[ForwardPayload], len(layers)-2)
   ```

2. Inside the outer `for l := 1; ...` loop, immediately after the `pHVaultRequests[l-1] = make(...)` line, add:
   ```go
   p_h_vault[l-1] = make([]*BroadcastPlace[ForwardPayload], dim)
   ```

3. Inside the inner `for node := 0; ...` loop, immediately after the `pHVaultRequests[l-1][node] = make(...)` line, add:
   ```go
   // numConsumers for the vault equals the fan-out to the next layer.
   numVaultConsumers := layers[l+1]
   p_h_vault[l-1][node] = NewBroadcastPlace[ForwardPayload](
       fmt.Sprintf("p_h_vault[%d][%d]", l-1, node),
       20,
       numVaultConsumers,
   )
   go p_h_vault[l-1][node].Run(ctx)
   ```

4. **Comment out** the `go P_H_VaultPlace(...)` line. Replace it with:
   ```go
   // SESSION C.2a: P_H_VaultPlace actor is no longer launched.
   // Backprop edges now read basis vectors from p_h_vault[l-1][node]
   // via BroadcastPlace subscribers.
   // go P_H_VaultPlace(node, pHVaultIngress[l-1][node], pHVaultRequests[l-1][node], layers[l+1])
   ```

   (Yes, commented out, not deleted. Phase C.3 deletes it. Keeping it visible during C.2a/b/c makes the migration self-documenting in `git blame`.)

Verify:

```powershell
go build ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
```

Expected: `EXIT_CODE=0`. The build should pass because nothing reads from `p_h_vault` yet.

Wait for confirmation before Step 3.

---

## Step 3 — Augment Forward Edge Signatures to Accept BroadcastPlace Vault Output

**Goal:** Allow forward edges to write basis vectors into the new `p_h_vault` BroadcastPlace in addition to the existing `vaultIngress chan` they already write to.

Open `ForwardEdgeTransition.go`. Find the `Run` method signature:

```go
func (t *ForwardEdgeTransition) Run(
    srcStream <-chan Token[ForwardPayload],
    srcRequests chan<- TokenRequest,
    pwReads chan<- WeightReadRequest,
    dstIngress chan<- Envelope,
    vaultIngress chan<- Envelope,
    totalExpected int,
    wg *sync.WaitGroup,
)
```

**Changes:**

1. Add a new parameter `vaultBroadcast *BroadcastPlace[ForwardPayload]` immediately after `vaultIngress`. The new signature:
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

2. Inside the loop body, find the existing `if vaultIngress != nil { vaultIngress <- Envelope{...} }` block. Add **alongside it** (not replacing it yet):
   ```go
   if vaultBroadcast != nil {
       // SESSION C.2a: write basis vector into the new BroadcastPlace.
       // The Envelope path above is retained until Phase C.3 cleanup.
       // We synthesise a Token[ForwardPayload] carrying one sample.
       _ = vaultBroadcast.Put(context.Background(), Token[ForwardPayload]{
           BatchID:  token.TraceID, // single-sample BatchID == TraceID for now
           TraceIDs: []uint64{token.TraceID},
           Payload: ForwardPayload{
               X:              [][]float64{{x}},
               Y:              token.Y,
               FeatureIndices: []int{t.fromIndex},
           },
       })
   }
   ```

   The `_ =` discards the error. Acceptable for this migration step — error paths get cleaned up in Phase C.3. The `context.Background()` is a placeholder; the proper context-threading also happens in Phase C.3.

3. **Do not remove** the existing `if vaultIngress != nil { ... }` block. Both paths run concurrently during the transition.

Repeat the exact same changes for `LutForwardEdgeTransition.go`.

Verify:

```powershell
go build ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
```

Expected: build fails because call sites in `main.go` don't pass the new parameter yet. **This is expected.** Paste the error output for Step 4 context.

Wait for confirmation before Step 4.

---

## Step 4 — Update Forward Edge Call Sites in main.go

**Goal:** Pass `p_h_vault[l-1][node]` to forward edges that write into a hidden layer's vault.

Find every call to `go (&ForwardEdgeTransition{...}).Run(...)` and `go (&LutForwardEdgeTransition{...}).Run(...)` in `main.go`. Each call passes a `vaultIngress` argument that is either `pHVaultIngress[l][j]` (for forward edges writing into layer-l's vault) or `nil`.

**Changes per call site:**

For each call where `vaultIngress` is `pHVaultIngress[l][j]`, add a corresponding `vaultBroadcast := p_h_vault[l][j]` argument immediately after `vaultIngress`.

For each call where `vaultIngress` is `nil`, the new `vaultBroadcast` argument is also `nil`.

Example transformation:

```go
// BEFORE:
go (&ForwardEdgeTransition{fromIndex: i, ...}).Run(
    srcStream, srcReq, pwReads,
    dstIng,
    vaultIng,           // e.g. pHVaultIngress[l][j] or nil
    totalExpected, &wg,
)

// AFTER:
var vaultBcast *BroadcastPlace[ForwardPayload]
if vaultIng != nil {
    vaultBcast = p_h_vault[l][j]  // matches whichever index vaultIng used
}
go (&ForwardEdgeTransition{fromIndex: i, ...}).Run(
    srcStream, srcReq, pwReads,
    dstIng,
    vaultIng,
    vaultBcast,
    totalExpected, &wg,
)
```

**Critical:** the indexing of `vaultIng` and `vaultBcast` must match. If `vaultIng` is `pHVaultIngress[X][Y]`, then `vaultBcast` is `p_h_vault[X][Y]`. Same indices.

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

## Step 5 — Augment Backprop Edge Signatures to Accept BroadcastPlace Subscribers

**Goal:** Allow backprop edges to read basis vectors from a BroadcastPlace subscriber instead of via `TokenRequest`.

Open `BackpropEdgeTransition.go`. Find the `Run` method signature:

```go
func (b *BackpropEdgeTransition) Run(
    pLossRequests chan<- ErrorRequest,
    pGradRequests chan<- GradientRequest,
    basisStream <-chan Token[ForwardPayload],
    basisRequests chan<- TokenRequest,
    pwReads chan<- WeightReadRequest,
    pwUpdates chan<- WeightUpdateRequest,
    gradIngress chan<- GradientToken,
    totalExpected int,
    wg *sync.WaitGroup,
)
```

Note that `basisStream` already exists — it's currently fed by `s10Fanout` for layer-0 backprop. We're going to reuse this parameter for the new deeper-layer wiring.

**Changes:**

No signature change needed. The `basisStream` parameter is already there. Currently `main.go` sets `basisStream = s10Fanout.Subscriber(...)` only when `l == 0` and uses `basisRequests` otherwise. We will change the wiring (in Step 6) so `basisStream` is also set for `l > 0`.

The internal logic in `BackpropEdgeTransition.Run` already handles `basisStream != nil` (Step 1 evidence showed this). No code change needed inside `BackpropEdgeTransition.go`.

Same for `LutBackpropEdgeTransition.go` — no change.

This step is a **no-op for the transition files**. Confirm by running:

```powershell
go build ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
```

Expected: `EXIT_CODE=0`.

Wait for confirmation before Step 6.

---

## Step 6 — Switch Backprop Wiring to Use BroadcastPlace Subscribers

**Goal:** Replace the `else` branch in the backprop edge wiring so deeper layers read basis from `p_h_vault[l-1][i].Subscriber(...)` instead of `pHVaultRequests[l-1][i]`.

Find the wiring block in `main.go` (Step 1 evidence Step 7 showed it):

```go
var basisReq chan<- TokenRequest
var basisStream <-chan Token[ForwardPayload]
var inputIndex int
if l == 0 {
    basisStream = s10Fanout.Subscriber(layer1BasisSub)
    layer1BasisSub++
    inputIndex = i
} else {
    basisReq = pHVaultRequests[l-1][i]
    inputIndex = 0
}
```

**Changes:**

1. Before the loop that wires backprop edges, declare per-vault subscriber counters:
   ```go
   // Track subscriber index per p_h_vault — each backprop edge for layer l
   // gets a distinct subscriber slot on the vault at layer l-1.
   phVaultSubCounters := make([][]int, len(layers)-2)
   for ll := range phVaultSubCounters {
       phVaultSubCounters[ll] = make([]int, layers[ll+1])
   }
   ```

   Place this declaration just before the backprop wiring loop (find the loop that builds backprop transitions and insert above it).

2. Inside the loop, replace the `else` branch:

   **BEFORE:**
   ```go
   } else {
       basisReq = pHVaultRequests[l-1][i]
       inputIndex = 0
   }
   ```

   **AFTER:**
   ```go
   } else {
       // SESSION C.2a: read basis from p_h_vault BroadcastPlace subscriber.
       // PHASE C.3: DELETE the pHVaultRequests fallback branch.
       basisStream = p_h_vault[l-1][i].Subscriber(phVaultSubCounters[l-1][i])
       phVaultSubCounters[l-1][i]++
       inputIndex = 0
   }
   ```

3. **Do not change** the `if l == 0` branch — that path is already using `s10Fanout` and remains untouched.

4. **Do not delete** the `pHVaultRequests` allocation in Step 2. The slice stays allocated but is now unused, awaiting Phase C.3 cleanup.

Verify:

```powershell
go build ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
go vet ./...
Write-Output "EXIT_CODE=$LASTEXITCODE"
```

Both should exit 0.

Wait for confirmation before Step 7.

---

## Step 7 — Full Verification

Run the full verification suite per `AGENTS.md` Section 10:

```powershell
go build ./...
Write-Output "BUILD_EXIT=$LASTEXITCODE"

go vet ./...
Write-Output "VET_EXIT=$LASTEXITCODE"

$testOut = go test ./... 2>&1
$testExit = $LASTEXITCODE
$testOut | Select-Object -Last 10
Write-Output "TEST_EXIT=$testExit"

golangci-lint run
Write-Output "LINT_EXIT=$LASTEXITCODE"

python ./baseline/check_regression.py ./results/f1_additive_2_1_train_predictions.csv ./results/f1_additive_2_1_test_predictions.csv ./results/f1_additive_2_1_mse_history.csv
Write-Output "REGRESSION_EXIT=$LASTEXITCODE"
```

**Expected:**
- `BUILD_EXIT=0`
- `VET_EXIT=0`
- `TEST_EXIT=0`
- `LINT_EXIT` — golangci-lint may have pre-existing warnings (per AGENTS.md Section 10). Confirm no new warnings appeared on the lines you edited. Paste the full lint output for review.
- `REGRESSION_EXIT=0` — passing within tolerance. Note that prediction drift may shift slightly because the order in which backprop reads basis vectors has changed; this is expected. Drift > 100× tolerance triggers a stop per `AGENTS.md` Section 10.

Paste all output verbatim.

Wait for confirmation before Step 8.

---

## Step 8 — Commit

```powershell
git status
Write-Output "---"
git diff --stat
Write-Output "---"
git add main.go ForwardEdgeTransition.go LutForwardEdgeTransition.go BackpropEdgeTransition.go LutBackpropEdgeTransition.go
git commit -m "Phase C.2a: migrate P_H_Vault to BroadcastPlace"
git rev-parse HEAD
```

Expected:
- `git status` shows the five files modified
- `git diff --stat` shows the line-count delta
- `git commit` succeeds, summary line shows 5 files changed
- `git rev-parse HEAD` returns the new commit hash

If `git status` shows more than the five expected files, **stop**. Report what else is dirty. Do not commit until reconciled.

Paste all output.

---

## Definition of Done — Session C.2a

- [ ] `p_h_vault[l-1][node]` BroadcastPlaces allocated and running in `main.go`
- [ ] `P_H_VaultPlace` actor launch commented out (not deleted)
- [ ] Forward edges accept and use `vaultBroadcast` parameter alongside existing `vaultIngress`
- [ ] Backprop edges' `else` branch uses `basisStream = p_h_vault[...].Subscriber(...)` instead of `basisReq = pHVaultRequests[...]`
- [ ] `pHVaultIngress` and `pHVaultRequests` allocations remain (marked PHASE C.3: DELETE)
- [ ] `P_H_VaultPlace.go` file untouched
- [ ] `P_H_HiddenPlace.go` file untouched
- [ ] `core_structures.go` untouched
- [ ] No tests deleted
- [ ] No `TokenRequest` references removed
- [ ] All five verification commands pass
- [ ] Commit landed cleanly with correct files

---

## What Comes Next

After Session C.2a is reviewed and approved:
- **Session C.2b** — Add the `AggregationStrategy` interface, `SumStrategy`, and `FanInAggregator` transition (with tests). No wiring change.
- **Session C.2c** — Migrate P_H to use the new aggregator and a BroadcastPlace. Re-baseline.
- **Session C.3** — Cleanup: delete the now-unused slices, fallback branches, and reduce P_H/P_H_Vault to stubs.

Stop here and wait for review.
