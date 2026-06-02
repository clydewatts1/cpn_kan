# Session E — Migrate P_Loss and Delete TokenRequest

**Status:** Self-contained. Work through this document alone using GitHub Copilot.
**Prerequisite commits:** Session D complete (P_Grad migrated, re-baselined, stubbed).
**Estimated effort:** 3–4 hours
**Interaction with Claude:** Minimal. Only return to Claude if a step produces an unexpected result not covered by this document.

---

## 0. How To Use This Document

Read Section 1 (context) and Section 2 (DO NOT TOUCH) before starting. Then work through Sections 3–13 one step at a time. Each step has exact edit instructions, exact PowerShell verify commands, expected output, and failure guidance.

**Session E is the most satisfying session in the refactor** — it deletes more than it adds. By the end, `TokenRequest`, `ErrorRequest`, `GradientRequest`, `GradientToken`, `ErrorToken` are all gone from the codebase and the concurrency model is uniform throughout.

---

## 1. Context — What P_Loss Does and Why It Is The Last Actor

`P_Loss_LossPlace` is the bridge between the forward pass (T5 pushes error tokens in) and the backward pass (layer-2 backprop edges peek them out).

It does two things:

1. **Stores** one `ErrorToken` per TraceID in a `map[uint64]ErrorToken` vault
2. **Serves** it to multiple layer-2 backprop workers via `ErrorRequest` peek/consume

**Why P_Loss is different from P_H and P_Grad:**

- P_Loss has **no fan-in accumulation** — T5 pushes exactly one error token per TraceID, directly
- P_Loss has **pure fan-out** — multiple layer-2 backprop workers each need the same error value
- This makes P_Loss a straight 1:1 swap with `BroadcastPlace[ErrorPayload]` — simpler than P_H or P_Grad

**Migration shape:**

```
BEFORE:
  T5 pushes ErrorToken → pLossIngress (chan ErrorToken)
                             │
                         P_Loss actor (vault + peek/consume)
                             │ ErrorRequest
                         Layer-2 backprop edges

AFTER:
  T5 pushes Token[ErrorPayload] → p_loss (*BroadcastPlace[ErrorPayload])
                                       │ stream per subscriber
                                   Layer-2 backprop edges
```

No fan-in aggregator needed. No new file needed beyond the wiring changes.

**After P_Loss is migrated, TokenRequest deletion becomes possible:**

`TokenRequest` is only used by the old peek/consume protocol. After this session, all three actors that used it (P_H → C.2c, P_Grad → D, P_Loss → E) will have been replaced. `TokenRequest`, `ErrorRequest`, `GradientRequest`, `GradientToken`, and `ErrorToken` can all be deleted from `core_structures.go`. The test file that tests them (`core_structures_test.go`) can also be deleted.

---

## 2. DO NOT TOUCH List

| Item | Reason |
|---|---|
| `WeightReadRequest` and `WeightUpdateRequest` in `core_structures.go` | P_W still uses these — they are NOT deleted in this session |
| `AggregatedToken`, `AggregatedTokenRequest` | P4 still uses these — not deleted in this session |
| `P4_AggregationPlace.go` | Out of scope |
| `P_W_SplineWeightPlace.go` | Out of scope |
| Any forward edge files | Not in scope |
| `engine_types.go` | Read only |
| `FanInAggregator.go`, `GradFanInAggregator.go` | Reference only |

---

## 3. Step 0 — Pre-Flight Checks

**Verify:**

```powershell
git log -3 --oneline
```

```powershell
git status --short
```

```powershell
Select-String -Path main.go -Pattern "P_Loss_LossPlace" | Select-Object LineNumber, Line
```

```powershell
Select-String -Path main.go -Pattern "pLossIngress|pLossRequests" | Select-Object -First 6 LineNumber, Line
```

**Expected:**

- HEAD is the Phase D re-baseline commit or stub commit
- Working tree is clean
- `P_Loss_LossPlace` appears as an active `go P_Loss_LossPlace(...)` launch line
- `pLossIngress` and `pLossRequests` are allocated as channels

---

## 4. Step 1 — Verify ErrorPayload Exists

`ErrorPayload` was defined in `payloads.go` during Phase 2 of the original refactor.

**Verify:**

```powershell
Select-String -Path payloads.go -Pattern "ErrorPayload" | Select-Object LineNumber, Line
```

**Expected:** `ErrorPayload` exists with a `Errors []float64` field.

If it does not exist, add it to `payloads.go`:

```go
// ErrorPayload flows from the loss place to the backprop edges.
// One scalar error per sample in the batch.
type ErrorPayload struct {
    Errors []float64 // [batchSize] — len==1 in current scalar mode
}
```

Then:

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

Expected: `BUILD=0`.

---

## 5. Step 2 — Allocate p_loss BroadcastPlace in main.go

**Context:** P_Loss currently has `pLossIngress chan<- ErrorToken` (T5 writes here) and `pLossRequests chan<- ErrorRequest` (backprop edges read here). We replace both with one `*BroadcastPlace[ErrorPayload]`.

**Pre-flight read — find the P_Loss construction in main.go:**

```powershell
Select-String -Path main.go -Pattern "pLossIngress|pLossRequests|P_Loss_LossPlace|p_loss" | Select-Object LineNumber, Line
```

**What to do:**

Find the P_Loss construction block. It will look something like:

```go
pLossIngress := make(chan ErrorToken, 20)
pLossRequests := make(chan ErrorRequest, 20)
go P_Loss_LossPlace(pLossIngress, pLossRequests)
```

**Changes:**

1. After these lines, add:

```go
// SESSION E: Replace P_Loss actor with BroadcastPlace[ErrorPayload].
// numLossConsumers = number of layer-2 backprop edges (one per output node × hidden nodes).
// For [2,N,1] topology this equals len(layer-2 edges) = layers[len(layers)-2].
numLossConsumers := layers[len(layers)-2]
pLoss := NewBroadcastPlace[ErrorPayload](
    "p_loss",
    20,
    numLossConsumers,
)
go pLoss.Run(context.Background())
```

2. Comment out the `go P_Loss_LossPlace(...)` launch line:

```go
// SESSION E: P_Loss_LossPlace actor is no longer launched.
// T5 now writes directly into pLoss BroadcastPlace.
// go P_Loss_LossPlace(pLossIngress, pLossRequests)
```

3. Mark existing channels for later deletion:

```go
// PHASE F: DELETE — pLossIngress and pLossRequests replaced by pLoss BroadcastPlace.
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

**Expected:** `BUILD=0` — `pLoss` is allocated and running but nothing writes to it yet.

---

## 6. Step 3 — Update T5 to Write Into p_loss

**Context:** T5 currently writes `ErrorToken` into `pLossIngress chan<- ErrorToken`. It needs to write `Token[ErrorPayload]` into `pLoss` instead.

**Pre-flight read:**

```powershell
Get-Content T5_SumTransition.go | Select-Object -First 80
```

**What to do:**

In `T5_SumTransition.go`, change the function signature from:

```go
func T5_SumTransition(
    p4Requests  chan<- AggregatedTokenRequest,
    pLossIngress chan<- ErrorToken,
    totalExpected int,
    wg *sync.WaitGroup,
)
```

To:

```go
func T5_SumTransition(
    p4Requests    chan<- AggregatedTokenRequest,
    pLossIngress  chan<- ErrorToken,               // PHASE F: DELETE
    pLoss         *BroadcastPlace[ErrorPayload],   // SESSION E: new path
    totalExpected int,
    wg            *sync.WaitGroup,
)
```

Inside the loop body, find the `pLossIngress <-` write:

```go
pLossIngress <- ErrorToken{
    TraceID:    token.TraceID,
    Error:      errorVal,
    Prediction: prediction,
    TrueY:      trueY,
}
```

Apply Option A exclusive routing — use new path when available:

```go
// SESSION E: Route error token to BroadcastPlace when available;
// fall through to legacy channel only when no new path exists.
// PHASE F: DELETE the else branch when legacy channels are removed.
if pLoss != nil {
    _ = pLoss.Put(context.Background(), Token[ErrorPayload]{
        BatchID:  token.TraceID,
        TraceIDs: []uint64{token.TraceID},
        Payload: ErrorPayload{
            Errors: []float64{errorVal},
        },
    })
} else if pLossIngress != nil {
    pLossIngress <- ErrorToken{
        TraceID:    token.TraceID,
        Error:      errorVal,
        Prediction: prediction,
        TrueY:      trueY,
    }
}
```

Also add `context` to the imports if not already present:

```go
import (
    "context"
    "sync"
)
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

**Expected:** Build **fails** — the call site in `main.go` doesn't yet pass `pLoss`. That is correct.

---

## 7. Step 4 — Update T5 Call Site in main.go

**Pre-flight read — find the T5 call:**

```powershell
Select-String -Path main.go -Pattern "T5_SumTransition" -Context 2,2 | Select-Object LineNumber, Line
```

**What to do:**

Find the `go T5_SumTransition(...)` call in `main.go`. Add `pLoss` as the second argument (immediately after `p4Requests` and before `pLossIngress`... wait — actually after `pLossIngress` per the new signature order). Match the exact signature order from Step 3:

```go
wg.Add(1)
go T5_SumTransition(
    p4Requests,
    pLossIngress,  // legacy — PHASE F: DELETE
    pLoss,         // SESSION E: new BroadcastPlace path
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

## 8. Step 5 — Augment Backprop Edge Signatures for pLossStream

**Context:** Layer-2 backprop edges currently read error signals from P_Loss via `pLossRequests chan<- ErrorRequest`. After migration they read from `pLoss.Subscriber(j)` via a stream channel.

The backprop edge already has `pLossRequests` in its signature (from the original code). We add `pLossStream <-chan Token[ErrorPayload]` alongside it.

**Pre-flight read:**

```powershell
Get-Content BackpropEdgeTransition.go | Select-Object -Skip 72 -First 15
```

**What to do — `BackpropEdgeTransition.go`:**

Find the `Run` method signature. Add `pLossStream <-chan Token[ErrorPayload]` immediately before `pLossRequests`:

```go
func (b *BackpropEdgeTransition) Run(
    pLossStream   <-chan Token[ErrorPayload],   // SESSION E: new path
    pLossRequests chan<- ErrorRequest,
    pGradStream   <-chan Token[GradientPayload],
    pGradRequests chan<- GradientRequest,
    basisStream   <-chan Token[ForwardPayload],
    basisRequests chan<- TokenRequest,
    pwReads       chan<- WeightReadRequest,
    pwUpdates     chan<- WeightUpdateRequest,
    gradPlace     *Place[GradientPayload],
    gradIngress   chan<- GradientToken,
    totalExpected int,
    wg            *sync.WaitGroup,
)
```

Inside the loop body, find the `pLossRequests` send block:

```go
if pLossRequests != nil {
    pLossRequests <- ErrorRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: errorInbox}
    errToken := <-errorInbox
    if errToken == nil {
        return
    }
    errVal = errToken.Error
}
```

Apply Option A:

```go
if pLossStream != nil {
    // SESSION E: read error from BroadcastPlace subscriber stream.
    // PHASE F: DELETE the pLossRequests else-branch.
    tok, ok := <-pLossStream
    if !ok {
        return
    }
    if len(tok.TraceIDs) == 0 || len(tok.Payload.Errors) == 0 {
        continue
    }
    errVal = tok.Payload.Errors[0]
} else if pLossRequests != nil {
    pLossRequests <- ErrorRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: errorInbox}
    errToken := <-errorInbox
    if errToken == nil {
        return
    }
    errVal = errToken.Error
}
```

Apply the **identical changes** to `LutBackpropEdgeTransition.go`.

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

**Expected:** Build **fails** — `main.go` call sites need updating. That is correct.

---

## 9. Step 6 — Update Backprop Call Sites in main.go

**Pre-flight read:**

```powershell
Select-String -Path main.go -Pattern "tBack\.Run\|tBackLut\.Run" | Select-Object LineNumber, Line
```

**What to do:**

Before the backprop wiring loop, add a loss subscriber counter:

```go
lossSubCounter := 0
```

For each layer-2 backprop edge call site (edges where `pLossReq` is non-nil), declare and pass `pLossStream`:

```go
var pLossStream <-chan Token[ErrorPayload]
if pLossReq != nil {
    // SESSION E: route error read to BroadcastPlace subscriber.
    // PHASE F: DELETE pLossRequests wiring.
    pLossStream = pLoss.Subscriber(lossSubCounter)
    lossSubCounter++
}

go tBack.Run(
    pLossStream,    // NEW — first argument
    pLossReq,
    pGradStream,
    pGradReq,
    basisStream,
    basisReq,
    pwReads[edgeID],
    pwUpdates[edgeID],
    gradPlc,
    gradIng,
    totalRows,
    &wg,
)
```

Apply the same to `tBackLut.Run(...)`.

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go vet ./...
Write-Output "VET=$LASTEXITCODE"
```

**Expected:** Both `0`.

---

## 10. Step 7 — Smoke Test

```powershell
go run . --config f1_additive_2_1.yaml 2>&1 | Select-String -Pattern "P_Loss|deadlock|fatal|Loss Place" -CaseSensitive:$false | Select-Object -First 10
Write-Output "RUN=$LASTEXITCODE"
```

**Expected:**
- `[P_Loss: Loss Place] Booted` does **not** appear
- `deadlock` and `fatal` do **not** appear
- `RUN=0`

**If it deadlocks:** Run the last-60-lines command:

```powershell
go run . --config f1_additive_2_1.yaml 2>&1 | Select-Object -Last 60
```

The most likely cause: `pLossIngress` channel filling because T5 is still writing to it AND to `pLoss`. Verify Option A is correct — T5 should write to `pLoss` exclusively when `pLoss != nil`. If both paths fire the legacy channel fills and deadlocks.

---

## 11. Step 8 — Delete TokenRequest and Legacy Types

**This is the cleanup step. Read it fully before starting.**

After P_Loss is migrated and the smoke test passes, the following types are no longer used anywhere in live code:

- `TokenRequest` — used only by old P_H, P_Grad, P_Loss protocols (all replaced)
- `ErrorRequest` — used only by old P_Loss protocol (replaced)
- `ErrorToken` — used only by old P_Loss protocol (replaced)
- `GradientRequest` — used only by old P_Grad protocol (replaced in Session D)
- `GradientToken` — used only by old P_Grad protocol (replaced in Session D)

**Pre-flight scan — confirm nothing live uses these:**

```powershell
Select-String -Path *.go -Pattern "TokenRequest|ErrorRequest|ErrorToken|GradientRequest|GradientToken" | Where-Object { $_.Filename -notmatch "_test" } | Select-Object Filename, LineNumber, Line
```

**Expected:** Only matches in:
- `core_structures.go` — the definitions themselves
- `P_Loss_LossPlace.go` — the stub (deletion marker, no active code)
- `P_Grad_GradientPlace.go` — the stub (deletion marker, no active code)
- `T5_SumTransition.go` — the legacy `else if pLossIngress != nil` branch (dead but not yet deleted)
- `BackpropEdgeTransition.go` — the legacy `else if pLossRequests != nil` branch (dead but not yet deleted)
- `LutBackpropEdgeTransition.go` — same

**If any match appears in `main.go` or a non-stub active file:** Stop. That usage must be removed before deleting the type. Do not delete types with live consumers.

**What to do — `core_structures.go`:**

Delete the following struct definitions entirely:

- `TokenRequest` and its comment block
- `ErrorToken` and its comment block
- `ErrorRequest` and its comment block
- `GradientToken` and its comment block
- `GradientRequest` and its comment block

**Do NOT delete:**
- `RawTokenRequest` — check if still used
- `WeightReadRequest` and `WeightUpdateRequest` — P_W still uses these
- `AggregatedToken` and `AggregatedTokenRequest` — P4 still uses these

**Verify after deletions:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

**Expected:** `BUILD=0`. If it fails, a type was deleted that still has a consumer. Read the error, identify the file, and restore that type. Do not try to fix callers at this stage — fix the deletion.

---

## 12. Step 9 — Delete core_structures_test.go

**Context:** `core_structures_test.go` contains tests for `TokenRequest` peek/consume semantics using `mockSmartPlace`. After Session E, the types being tested no longer exist.

**Pre-flight scan — confirm all tests reference deleted types:**

```powershell
Select-String -Path core_structures_test.go -Pattern "TokenRequest|ErrorRequest|GradientRequest|mockSmartPlace" | Select-Object -First 5 LineNumber, Line
```

**Expected:** Multiple matches — the file is entirely about the deleted protocol.

**What to do:**

```powershell
Remove-Item core_structures_test.go
```

**Verify:**

```powershell
go test ./...
Write-Output "TEST=$LASTEXITCODE"
```

**Expected:** `TEST=0`. If tests fail after deleting this file, the failures are in a different test file and are pre-existing — confirm with `go test ./... 2>&1` to see which tests failed.

---

## 13. Step 10 — Remove Legacy Code Paths From Active Files

**Context:** The `else if pLossIngress` and `else if pLossRequests` branches in `T5_SumTransition.go` and the backprop edge files are now dead code. They reference `ErrorToken`, `ErrorRequest`, and the legacy channels that no longer have consumers.

**What to do:**

**In `T5_SumTransition.go`:** Simplify the dual-mode write block. Remove the `else if pLossIngress` branch entirely. The function becomes:

```go
// Write the error token to the loss BroadcastPlace.
if pLoss != nil {
    _ = pLoss.Put(context.Background(), Token[ErrorPayload]{
        BatchID:  token.TraceID,
        TraceIDs: []uint64{token.TraceID},
        Payload: ErrorPayload{
            Errors: []float64{errorVal},
        },
    })
}
```

Also remove the `pLossIngress chan<- ErrorToken` parameter from the signature entirely.

Update the call site in `main.go`:

```go
wg.Add(1)
go T5_SumTransition(
    p4Requests,
    pLoss,      // no more pLossIngress
    totalRows,
    &wg,
)
```

**In `BackpropEdgeTransition.go`:** Remove the `else if pLossRequests != nil` branch. Remove `pLossRequests chan<- ErrorRequest` from the signature. Remove `errorInbox := make(chan *ErrorToken)` from the function body. The error-signal reading block becomes simply:

```go
var errVal float64
if pLossStream != nil {
    tok, ok := <-pLossStream
    if !ok {
        return
    }
    if len(tok.TraceIDs) == 0 || len(tok.Payload.Errors) == 0 {
        continue
    }
    errVal = tok.Payload.Errors[0]
} else {
    // pGradStream path for layer-1 edges
    tok, ok := <-pGradStream
    if !ok {
        return
    }
    if len(tok.TraceIDs) == 0 || len(tok.Payload.Grads) == 0 {
        continue
    }
    errVal = tok.Payload.Grads[0]
}
```

Apply the same to `LutBackpropEdgeTransition.go`.

Update the backprop call sites in `main.go` — remove `pLossReq` from each call.

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go vet ./...
Write-Output "VET=$LASTEXITCODE"
```

**Expected:** Both `0`.

---

## 14. Step 11 — Stub P_Loss_LossPlace.go

```powershell
Set-Content -Path P_Loss_LossPlace.go -Value @'
package main

// P_Loss_LossPlace — REMOVED in Phase E of the batch push-through refactor.
//
// This file previously contained an actor goroutine implementing a vault
// indexed by TraceID for error tokens, serving multiple layer-2 backprop
// workers via ErrorRequest peek/consume protocol.
//
// The actor has been replaced by BroadcastPlace[ErrorPayload] wired in
// main.go. T5 now writes Token[ErrorPayload] directly into the BroadcastPlace,
// and layer-2 backprop edges each read from their own subscriber channel.
//
// SCHEDULED FOR DELETION: Phase 15 (final cleanup phase).
'@
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

Expected: `BUILD=0`.

---

## 15. Step 12 — Full Verification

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
go run . --config f1_additive_2_1.yaml
python ./baseline/check_regression.py ./results/f1_additive_2_1_train_predictions.csv ./results/f1_additive_2_1_test_predictions.csv ./results/f1_additive_2_1_mse_history.csv
Write-Output "REGRESSION=$LASTEXITCODE"
```

**Expected:**
- BUILD=0, VET=0, TEST=0
- LINT=1 acceptable — pre-existing debt only. Zero new warnings on touched files
- REGRESSION=0 or REGRESSION=1 with drift under 100× tolerance

**Check lint specifically for the deleted-type names — they should be completely absent:**

```powershell
Select-String -Path *.go -Pattern "TokenRequest|ErrorRequest|ErrorToken|GradientRequest|GradientToken" | Where-Object { $_.Filename -notmatch "P_Loss|P_Grad" } | Select-Object Filename, LineNumber, Line
```

**Expected:** Zero matches outside the two stub files.

---

## 16. Step 13 — Commit, Re-Baseline, Stub

**Commit the migration:**

```powershell
git status --short
```

Confirm the modified/new/deleted files make sense — should include `T5_SumTransition.go`, `BackpropEdgeTransition.go`, `LutBackpropEdgeTransition.go`, `main.go`, `core_structures.go`, `payloads.go` (if modified), `P_Loss_LossPlace.go`, and `core_structures_test.go` (deleted).

```powershell
git add -A
git commit -m "Phase E: migrate P_Loss to BroadcastPlace, delete TokenRequest family"
git log -1 --oneline
```

**Re-baseline:**

```powershell
Move-Item baseline/runs baseline/runs_pre_phaseE -Force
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

**Re-baseline commit:**

```powershell
git add baseline/
git commit -m "Phase E: re-baseline after P_Loss migration"
git log -1 --oneline
git status --short
```

Expected: clean working tree.

---

## 17. Session E Definition of Done

- [ ] `ErrorPayload` exists in `payloads.go`
- [ ] `p_loss *BroadcastPlace[ErrorPayload]` allocated and running in `main.go`
- [ ] `go P_Loss_LossPlace(...)` commented out in `main.go`
- [ ] `T5_SumTransition` writes to `pLoss` exclusively (no dual-write, `pLossIngress` param removed)
- [ ] `BackpropEdgeTransition.Run` and `LutBackpropEdgeTransition.Run` accept `pLossStream` and use it exclusively
- [ ] `pLossRequests` param removed from both backprop edge signatures
- [ ] `TokenRequest`, `ErrorRequest`, `ErrorToken`, `GradientRequest`, `GradientToken` deleted from `core_structures.go`
- [ ] `core_structures_test.go` deleted
- [ ] `P_Loss_LossPlace.go` is a deletion-marker stub
- [ ] `Select-String -Path *.go -Pattern "TokenRequest"` returns zero matches outside stub files
- [ ] `go build`, `go vet`, `go test` all pass
- [ ] Re-baseline committed and calibration check passes
- [ ] Working tree clean

---

## 18. What Comes Next — Sessions F and Beyond

After Session E the codebase has a **uniform concurrency model** throughout. Every place is either a `Place[T]` or `BroadcastPlace[T]`. Every transition is a stateless goroutine. No more actors with private maps. No more peek/consume protocols. No more legacy channel families.

**Remaining sessions:**

| Session | What it does | When to do it |
|---|---|---|
| **C.3** | Cleanup — delete all `// PHASE C.3: DELETE` marked channels and fallback branches | Any time after C.2c |
| **F** | Batch edge math — forward and backprop edges process B>1 samples per token | After paper experiments are done |
| **G** | EdgeBehaviour interface — foundation for CrystalKAN linear/sinusoidal/passthrough edges | After F |
| **15** | Final cleanup — delete all stub files, remove remaining legacy comments | After G |

**C.3 is the cheapest next step** — it's mechanical deletion of everything marked `// PHASE C.3: DELETE` and `// PHASE E: DELETE` in `main.go` and the edge transition files. No new code, no regression risk, takes about 1 hour.

When you're ready, ask Claude to generate `SESSION_C3.md` or `SESSION_F.md`.

---

*End of Session E brief. All steps are self-contained. Return to Claude only if a step produces an error not addressed by the failure guidance above.*
