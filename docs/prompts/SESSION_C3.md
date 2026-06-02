# Session C.3 — Legacy Cleanup

**Status:** Self-contained. Work through this document alone using GitHub Copilot.
**Prerequisite commits:** Sessions C.2a, C.2b, C.2c, D, and E all complete.
**Estimated effort:** 1.5–2 hours
**Risk:** Low — mechanical deletion only, no new code, no behaviour change.
**Interaction with Claude:** Minimal. Only return to Claude if a step produces an unexpected result.

---

## 0. How To Use This Document

C.3 is a pure deletion session. Every change in this session removes code that was marked `// PHASE C.3: DELETE`, `// PHASE E: DELETE`, or `// PHASE F: DELETE` during earlier sessions. No new code is written. No behaviour changes.

Work through Sections 1–10 in order. Each section has a scan command to confirm the target exists, a deletion instruction, and a build verification. The session ends with a single commit.

---

## 1. Pre-Flight Checks

**Verify starting state:**

```powershell
git log -3 --oneline
git status --short
```

Expected: HEAD is Phase E re-baseline or stub commit. Working tree is clean.

**Inventory everything scheduled for deletion:**

```powershell
Select-String -Path *.go -Pattern "PHASE C\.3: DELETE|PHASE E: DELETE|PHASE F: DELETE" | Select-Object Filename, LineNumber, Line
```

Paste the output. This is your deletion checklist. Every item found here must be addressed before this session is complete. Keep the list visible as you work through the steps.

---

## 2. Step 1 — Delete Legacy Channel Slices From main.go

**Context:** The following channel slices were allocated during the original architecture and kept alive through Sessions C.2a–E as unused-but-not-deleted. They now have no consumers or producers.

Target slices marked `// PHASE C.3: DELETE`:
- `pHIngress [][]chan Envelope`
- `pHRequests [][]chan TokenRequest`
- `pHVaultIngress [][]chan Envelope`
- `pHVaultRequests [][]chan TokenRequest`
- `pGradIngress []chan GradientToken`
- `pGradRequests []chan GradientRequest`
- `pLossIngress chan ErrorToken`
- `pLossRequests chan ErrorRequest`

**Pre-flight scan:**

```powershell
Select-String -Path main.go -Pattern "pHIngress|pHRequests|pHVaultIngress|pHVaultRequests|pGradIngress|pGradRequests|pLossIngress|pLossRequests" | Select-Object LineNumber, Line
```

**What to do:**

For each allocation and loop-body initialisation of these slices, delete the lines. This includes:

1. The top-level `make(...)` declarations
2. The per-layer `make([]chan ...)` inside the `for l := 1; ...` loop
3. The per-node `make(chan ..., 20)` inside the inner `for node := 0; ...` loop
4. The now-commented-out `go P_H_HiddenPlace(...)`, `go P_H_VaultPlace(...)`, `go P_Grad_GradientPlace(...)`, `go P_Loss_LossPlace(...)` lines (delete the comment blocks entirely)
5. The shutdown-drain loops at the bottom of `runTrainingCycle` that close these channels (find `for _, ch := range pHIngress[l]` etc. and delete those loops)

**Also delete** the `// PHASE C.3: DELETE` comment markers themselves — they exist only to mark what to remove.

**Verify after each major deletion block:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

Keep verifying as you go. If the build breaks on a deletion, the deleted line was still referenced somewhere — restore it and find the remaining consumer before re-deleting.

---

## 3. Step 2 — Remove Legacy Fallback Branches From ForwardEdgeTransition.go

**Context:** `ForwardEdgeTransition.Run` has two legacy fallback branches left from the dual-write strategy:
- The `else { dstIngress <- Envelope{...} }` branch
- The `else if vaultIngress != nil { vaultIngress <- ... }` branch

These branches were kept alive through Sessions C.2c and D as safety nets. After Sessions D and E, neither `pHIngress` nor `pHVaultIngress` channels exist to receive these writes — the channels were deleted in Step 1.

**Pre-flight scan:**

```powershell
Select-String -Path ForwardEdgeTransition.go -Pattern "dstIngress <-|vaultIngress <-|PHASE C\.3|PHASE F" | Select-Object LineNumber, Line
```

**What to do:**

1. Remove the `dstIngress chan<- Envelope` parameter from the `Run` signature
2. Remove the `vaultIngress chan<- Envelope` parameter from the `Run` signature
3. Remove the `else { dstIngress <- Envelope{...} }` block
4. Remove the `else if vaultIngress != nil { vaultIngress <- ... }` block
5. Remove `srcRequests chan<- TokenRequest` and `srcInbox` if they are only used in the legacy `else` branch (check carefully — they may still be needed for a code path)
6. Remove `totalExpected int` parameter and the `expectedID` counter loop if the edge now terminates via channel close only

After removal, the `Run` method's input-source block should look like:

```go
streamTok, ok := <-srcStream
if !ok {
    return
}
if len(streamTok.TraceIDs) == 0 || len(streamTok.Payload.X) == 0 || len(streamTok.Payload.Y) == 0 {
    continue
}
token = &Envelope{
    TraceID:        streamTok.TraceIDs[0],
    FeatureIndices: []int{t.fromIndex},
    X:              streamTok.Payload.X[0],
    Y:              []float64{streamTok.Payload.Y[0]},
}
```

And the output block:

```go
if dstPlace != nil {
    _ = dstPlace.Put(context.Background(), Token[ForwardPayload]{...})
}
if vaultBroadcast != nil {
    _ = vaultBroadcast.Put(context.Background(), Token[ForwardPayload]{...})
}
```

Apply identical changes to `LutForwardEdgeTransition.go`.

Update call sites in `main.go` to remove the deleted parameters.

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go vet ./...
Write-Output "VET=$LASTEXITCODE"
```

---

## 4. Step 3 — Remove Legacy Fallback Branches From Backprop Edge Files

**Context:** `BackpropEdgeTransition.Run` and `LutBackpropEdgeTransition.Run` have legacy fallback branches for `basisRequests`, `pGradRequests`, and `gradIngress`. These are all now dead.

**Pre-flight scan:**

```powershell
Select-String -Path BackpropEdgeTransition.go, LutBackpropEdgeTransition.go -Pattern "basisRequests|pGradRequests|gradIngress <-|PHASE" | Select-Object Filename, LineNumber, Line
```

**What to do:**

For each backprop edge file:

1. Remove `basisRequests chan<- TokenRequest` parameter — replaced by `basisStream`
2. Remove `pGradRequests chan<- GradientRequest` parameter — replaced by `pGradStream`
3. Remove `gradIngress chan<- GradientToken` parameter — replaced by `gradPlace`
4. Remove `basisInbox`, `gradInbox`, `errorInbox` inbox channel declarations that were used only by the deleted request paths
5. Remove the `else { basisRequests <- TokenRequest{...} }` block
6. Remove the `else { pGradRequests <- GradientRequest{...} }` block
7. Remove the `else if gradIngress != nil { gradIngress <- GradientToken{...} }` block
8. Remove `totalExpected int` and `expectedID` counter if the edge terminates via channel close

Update call sites in `main.go` accordingly.

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go vet ./...
Write-Output "VET=$LASTEXITCODE"
```

---

## 5. Step 4 — Clean Up engine_types.go

**Context:** `engine_types.go` still contains the old `DataEnvelope[T]` and `DataPlace[T]` types from the original Phase 1 additions, plus the `// BEGINNER GO NOTE` educational comments throughout.

**Pre-flight scan:**

```powershell
Select-String -Path engine_types.go -Pattern "DataEnvelope|DataPlace|BEGINNER GO NOTE|EdgeTransition\[" | Select-Object LineNumber, Line
```

**What to do:**

1. Check if `DataEnvelope[T]` and `DataPlace[T]` are still referenced anywhere:

```powershell
Select-String -Path *.go -Pattern "DataEnvelope|DataPlace" | Where-Object { $_.Filename -ne "engine_types.go" } | Select-Object Filename, LineNumber, Line
```

If no references outside `engine_types.go` — delete both type definitions.

2. Check if the old `EdgeTransition[T]` (non-generic version) is still used anywhere. The new one is `EdgeTransition[T]` in the refactored code. Confirm which version is live and delete the obsolete one.

3. Strip all `// BEGINNER GO NOTE`, `// BEGINNER GO NOTE:`, and educational comment blocks per AGENTS.md Section 8. These are marked for removal whenever a file is edited.

4. Update the file header comment — it currently says these types are "ADDITIVE" alongside the old concrete types. That framing is no longer accurate. Replace with a clean description of what the file actually contains.

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

---

## 6. Step 5 — Delete payloads_legacy.go

**Context:** `payloads_legacy.go` was created to preserve `KanBatch` during the early refactor phases when T1 still used it as an output type. T1 now emits `Token[ForwardPayload]` directly. `KanBatch` is no longer a token type.

**Pre-flight scan:**

```powershell
Select-String -Path *.go -Pattern "KanBatch" | Where-Object { $_.Filename -ne "payloads_legacy.go" } | Select-Object Filename, LineNumber, Line
```

**Expected:** Zero matches outside `payloads_legacy.go`.

If any matches exist — `KanBatch` is still used somewhere. Do not delete the file. Find and resolve the remaining usage first.

If no matches:

```powershell
Remove-Item payloads_legacy.go
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

---

## 7. Step 6 — Clean up core_structures.go

**Context:** After Sessions D and E deleted `TokenRequest`, `ErrorRequest`, `ErrorToken`, `GradientRequest`, `GradientToken`, the remaining contents of `core_structures.go` are:

- `Envelope` and its comment (still used by forward edges in scalar mode)
- `RawTokenRequest` (check if still used)
- `WeightReadRequest` and `WeightUpdateRequest` (used by P_W — keep)
- `AggregatedToken` and `AggregatedTokenRequest` (used by P4 — keep)
- Educational comments throughout

**Pre-flight scan:**

```powershell
Select-String -Path *.go -Pattern "RawTokenRequest" | Where-Object { $_.Filename -ne "core_structures.go" } | Select-Object Filename, LineNumber, Line
```

If `RawTokenRequest` has no live consumers — delete it from `core_structures.go`.

Strip all educational comments from the file per AGENTS.md Section 8.

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

---

## 8. Step 7 — Strip Educational Comments From All Touched Files

**Context:** AGENTS.md Section 8, item 1 states: "When you edit a region of an existing file, remove any educational comments inside that region." This session has now touched most major files. Do a sweep.

**Scan for remaining educational comments:**

```powershell
Select-String -Path *.go -Pattern "Educational Comment|BEGINNER GO NOTE" | Select-Object Filename, LineNumber, Line
```

For each match — delete the comment block. These are blocks that look like:

```go
// Educational Comment for Beginner Go Programmers:
// [explanation text]
```

Or:

```go
// BEGINNER GO NOTE: [explanation text]
```

Delete the full comment block, not just the header line.

**Verify after sweeping each file:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

---

## 9. Step 8 — Delete Stub Files

**Context:** The following files were reduced to deletion-marker stubs in earlier sessions. They contain no executable code. Delete them now.

Files to delete:
- `P2_SmartPlace.go`
- `S3_SmartPlace.go`
- `S3_SharedFeaturePlace.go`
- `S10_SmartPlace.go`
- `P_H_HiddenPlace.go`
- `P_H_VaultPlace.go`
- `P_Grad_GradientPlace.go`
- `P_Loss_LossPlace.go`

**Pre-flight scan — confirm all are stubs:**

```powershell
foreach ($f in @("P2_SmartPlace.go","S3_SmartPlace.go","S3_SharedFeaturePlace.go","S10_SmartPlace.go","P_H_HiddenPlace.go","P_H_VaultPlace.go","P_Grad_GradientPlace.go","P_Loss_LossPlace.go")) {
    $lines = (Get-Content $f | Where-Object { $_ -notmatch "^\s*$" -and $_ -notmatch "^package" -and $_ -notmatch "^//" }).Count
    Write-Output "$f — non-comment non-blank lines: $lines"
}
```

**Expected:** Every file reports `0` non-comment non-blank lines.

If any file reports `> 0` — it still has live code. Do not delete it. Investigate what code remains.

**Delete all confirmed stubs:**

```powershell
Remove-Item P2_SmartPlace.go, S3_SmartPlace.go, S3_SharedFeaturePlace.go, S10_SmartPlace.go, P_H_HiddenPlace.go, P_H_VaultPlace.go, P_Grad_GradientPlace.go, P_Loss_LossPlace.go
```

**Verify:**

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go test ./...
Write-Output "TEST=$LASTEXITCODE"
```

---

## 10. Step 9 — Full Verification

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

**Expected:** BUILD=0, VET=0, TEST=0, REGRESSION=0.

**Lint:** C.3 should substantially reduce the lint warning count because the educational comments, underscore-named functions, and pre-existing `ineffassign` warnings in the deleted actor files are all gone. If lint exits 1, confirm the remaining warnings are on files you did not touch in this session.

**Final scan — confirm no scheduled-deletion markers remain:**

```powershell
Select-String -Path *.go -Pattern "PHASE C\.3: DELETE|PHASE E: DELETE|PHASE F: DELETE|SCHEDULED FOR DELETION" | Select-Object Filename, LineNumber, Line
```

**Expected:** Zero matches.

---

## 11. Step 10 — Commit

```powershell
git add -A
git commit -m "Phase C.3: delete legacy channels, fallback branches, stub files, educational comments"
git log -1 --oneline
git status --short
```

Expected: clean working tree.

**No re-baseline needed.** C.3 makes no behaviour changes. The existing baseline from Phase E remains valid.

---

## 12. Session C.3 Definition of Done

- [ ] All `// PHASE C.3: DELETE` markers removed along with their targets
- [ ] All `// PHASE E: DELETE` markers removed along with their targets
- [ ] All `// PHASE F: DELETE` markers removed along with their targets
- [ ] Eight stub files deleted
- [ ] `payloads_legacy.go` deleted
- [ ] All educational comments removed from touched files
- [ ] `DataEnvelope[T]` and `DataPlace[T]` deleted if unreferenced
- [ ] `RawTokenRequest` deleted if unreferenced
- [ ] `go build`, `go vet`, `go test` all pass
- [ ] Regression passes against existing baseline (no re-baseline needed)
- [ ] Zero `SCHEDULED FOR DELETION` markers remaining
- [ ] Single clean commit

---

*End of Session C.3 brief.*
