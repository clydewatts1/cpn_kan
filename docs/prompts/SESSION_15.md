# Session 15 — Final Cleanup

**Status:** Self-contained. Work through this document alone using GitHub Copilot.
**Prerequisite commits:** All sessions complete — C.2a, C.2b, C.2c, C.3, D, E, F, G.
**Estimated effort:** 1–2 hours
**Risk:** Very low — pure deletion and formatting. No new code, no behaviour change.
**Interaction with Claude:** Minimal. Only return if a deletion breaks the build unexpectedly.

---

## 0. What This Session Does

Session 15 is the final pass over the codebase. After all previous sessions, the architecture is correct and the concurrency model is uniform. This session makes the codebase presentable for publication, archiving, and handoff.

Four categories of work:

1. **Delete all remaining stub files** — files reduced to deletion-marker comments in earlier sessions
2. **Delete all remaining legacy parameters and dead branches** — anything still marked `// PHASE F: DELETE` or later that wasn't caught in C.3
3. **Final lint pass** — address all remaining `golangci-lint` warnings that are now fixable without risk
4. **Final documentation pass** — update file headers, remove outdated comments, verify RESEARCH_LOG and AGENTS.md are accurate

The session ends with a single commit and a clean `golangci-lint run` with zero warnings.

---

## 1. Pre-Flight Checks

```powershell
git log -5 --oneline
git status --short
```

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go test ./...
Write-Output "TEST=$LASTEXITCODE"
```

Expected: All sessions committed. Clean working tree. Build and tests pass.

**Inventory all remaining scheduled deletions:**

```powershell
Select-String -Path *.go -Pattern "SCHEDULED FOR DELETION|PHASE C\.3: DELETE|PHASE E: DELETE|PHASE F: DELETE|PHASE 15|SESSION.*DELETE" | Select-Object Filename, LineNumber, Line
```

Keep this list visible throughout the session. Every item must be resolved.

**Inventory all stub files:**

```powershell
Get-ChildItem *.go | ForEach-Object {
    $live = (Get-Content $_.Name | Where-Object {
        $_ -notmatch "^\s*$" -and
        $_ -notmatch "^package" -and
        $_ -notmatch "^//"
    }).Count
    if ($live -eq 0) {
        Write-Output "STUB: $($_.Name)"
    }
}
```

Every file listed as STUB is a candidate for deletion.

---

## 2. Step 1 — Delete All Remaining Stub Files

**What to do:**

For each stub file identified above, confirm it has zero live code, then delete it.

```powershell
# Confirm zero live code in each stub before deleting
foreach ($f in @("P1_RawDataPlace.go", "P2_SmartPlace.go", "S3_SmartPlace.go",
                 "S3_SharedFeaturePlace.go", "S10_SmartPlace.go",
                 "P_H_HiddenPlace.go", "P_H_VaultPlace.go",
                 "P_Grad_GradientPlace.go", "P_Loss_LossPlace.go",
                 "T2_StamperTransition.go")) {
    if (Test-Path $f) {
        $live = (Get-Content $f | Where-Object {
            $_ -notmatch "^\s*$" -and $_ -notmatch "^package" -and $_ -notmatch "^//"
        }).Count
        Write-Output "$f — live lines: $live"
    }
}
```

Delete any with `live lines: 0`. Do not delete files with live code — they need investigation.

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

Expected: `BUILD=0` after each deletion.

---

## 3. Step 2 — Remove All Remaining Legacy Parameters

**Context:** Some backprop edge parameters may still carry legacy `chan<- TokenRequest` parameters from the original peek/consume protocol that were not fully cleaned up in Sessions D and E. Scan for them.

```powershell
Select-String -Path BackpropEdgeTransition.go, LutBackpropEdgeTransition.go -Pattern "TokenRequest|ErrorRequest|GradientRequest|chan \*ErrorToken|chan \*GradientToken" | Select-Object Filename, LineNumber, Line
```

For every match found — remove the parameter from the signature and the corresponding `make(chan ...)` from the function body. Update call sites in `main.go`.

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
go vet ./...
Write-Output "VET=$LASTEXITCODE"
```

---

## 4. Step 3 — Remove Remaining Legacy Channel Allocations From main.go

**Scan for any channels still allocated but unused:**

```powershell
Select-String -Path main.go -Pattern "pHIngress|pHRequests|pHVaultIngress|pHVaultRequests|pGradIngress|pGradRequests|pLossIngress|pLossRequests" | Select-Object LineNumber, Line
```

Expected: Zero matches. If any appear — they were missed in Session C.3. Delete the allocations and any associated loop-body initialisations.

Also scan for the old T2 and S2 plumbing if those stages were not removed:

```powershell
Select-String -Path main.go -Pattern "T2_Stamper|s2Place|S2_" | Select-Object LineNumber, Line
```

If T2 and S2 are still present and no longer in the forward path — remove their allocation, goroutine launch, and any channels feeding them.

```powershell
go build ./...
Write-Output "BUILD=$LASTEXITCODE"
```

---

## 5. Step 4 — Final Lint Pass

**Run full lint and capture output:**

```powershell
golangci-lint run 2>&1 | Tee-Object -FilePath lint_session15.txt
Write-Output "LINT=$LASTEXITCODE"
```

**Work through each category of warning:**

### errcheck — unchecked return values

```powershell
Select-String -Path lint_session15.txt -Pattern "errcheck"
```

For each `defer file.Close()` warning in `cmd/gen_single/main.go` and `cmd/gen_two/main.go`:

```go
// Change:
defer file.Close()

// To:
defer func() { _ = file.Close() }()
```

For each `in.Put(...)` unchecked return in test files — add `_ =` prefix.

### revive — missing package comments

```powershell
Select-String -Path lint_session15.txt -Pattern "package-comments"
```

For each file missing a package comment, add one line above `package main`:

```go
// Package main implements the CPN-KAN neural network execution engine.
package main
```

For sub-packages (`cmd/gen_single`, `cmd/gen_two`, `cosaint`), use a descriptive comment matching what the package does.

### revive — exported symbol missing comment

```powershell
Select-String -Path lint_session15.txt -Pattern "exported.*comment"
```

For each exported type or function missing a doc comment — add a one-line comment in the standard Go form:

```go
// TypeName does X.
type TypeName struct { ... }
```

### revive — underscore naming

```powershell
Select-String -Path lint_session15.txt -Pattern "var-naming.*underscore"
```

These are the `tau_i`, `x_i`, `swId` warnings in `spline_math.go`, `lut_math.go`, and `spline_math_test.go`. Rename:

- `tau_i` → `tauI`
- `x_i` → `xI`
- `swId` → `swID`

Run `go test ./...` after renaming to confirm the math tests still pass.

### staticcheck — possible nil pointer dereference

```powershell
Select-String -Path lint_session15.txt -Pattern "SA5011"
```

In `core_structures_test.go` (if it still exists after Session E) — add a nil check:

```go
if snapshot == nil {
    t.Fatal("snapshot was nil")
}
if len(snapshot.Weights) != len(initialSW.Weights) { ... }
```

### ineffassign — ineffectual assignments

```powershell
Select-String -Path lint_session15.txt -Pattern "ineffassign"
```

For each warning:
- `pendingRequests = make(...)` inside an actor loop — remove the reassignment if the actor was deleted; if the actor still exists, verify whether the pattern is intentional (often it is — it's a reset pattern that the linter misreads)
- `prevMSE = trainMSE` in `main.go` — check whether `prevMSE` is still used. If the convergence detection logic still uses it, add `_ = prevMSE` to suppress (or restructure the logic)

### gofmt — not properly formatted

```powershell
golangci-lint run --enable gofmt 2>&1 | Select-String "gofmt"
```

Run gofmt on every flagged file:

```powershell
gofmt -w ForwardEdgeTransition.go BackpropEdgeTransition.go LutBackpropEdgeTransition.go main.go
```

Then confirm:

```powershell
gofmt -l .
```

Expected: empty output (all files formatted).

**After addressing all lint categories:**

```powershell
golangci-lint run
Write-Output "LINT=$LASTEXITCODE"
```

**Target: `LINT=0`.** If warnings remain that cannot be addressed without risk (e.g., deep structural changes), document them explicitly in a comment in the file and note them in the RESEARCH_LOG.

---

## 6. Step 5 — Update File Headers

**Context:** Several file headers still contain references to the old architecture or the refactor phases. Update them to describe the current state of each file.

**Files to update:**

**`engine_types.go`** — Header currently says types are "ADDITIVE alongside concrete types." After Session C.3, there are no legacy concrete types. Update header to:

```go
// Package main — engine_types.go
//
// Generic CPN primitives: Token[T], Place[T], BroadcastPlace[T].
// These form the universal concurrency substrate for the CPN-KAN engine.
// All data flow through the network uses these types; domain-specific
// payload types are defined in payloads.go.
```

**`payloads.go`** — Update header to reflect that `KanBatch` was removed and this file now contains only typed payload structs for the token protocol.

**`core_structures.go`** — Update header to reflect that the file now contains only `Envelope`, `WeightReadRequest`, `WeightUpdateRequest`, `AggregatedToken`, and `AggregatedTokenRequest`. The peek/consume protocol types are gone.

**`main.go`** — Update any stale comments in `runTrainingCycle` that reference phases or sessions that are now complete.

**`AGENTS.md`** — Update Section 3 (DO NOT TOUCH list) to remove references to files that have been deleted. Update Section 10 (lint baseline) to reflect the new lint state. Add a note that Session 15 is the final cleanup and no further phases are planned.

**`RESEARCH_LOG.md`** — Add a final entry:

```
## 2026-[DATE] — Refactor Complete: Full Batch Push-Through Architecture

All planned refactor sessions (C.2a through Session 15) are complete.
The codebase now uses a uniform concurrency model throughout:
- All places are Place[T] or BroadcastPlace[T]
- All transitions are stateless goroutines
- No peek/consume protocol, no shared mutable state
- Bit-reproducible training (loss_std = 0.000 across repeated runs)
- EdgeBehaviour interface in place for CrystalKAN extensions

Final baseline: pred_tol=[value], loss_tol=[value] (see baseline/TOLERANCE.txt)
```

---

## 7. Step 6 — Final Full Verification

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

**Target:** BUILD=0, VET=0, TEST=0, LINT=0, REGRESSION=0.

LINT=0 is the goal for this session specifically. If `LINT=1` remains after the lint pass, list the remaining warnings explicitly and confirm they are pre-existing and acceptable.

---

## 8. Step 7 — Final Commit

```powershell
git add -A
git commit -m "Session 15: final cleanup — delete stubs, fix lint, update headers"
git log -5 --oneline
git status --short
```

Expected: clean working tree.

**Tag this commit as the stable refactor baseline:**

```powershell
git tag -a v1.0-batch-refactor -m "Batch push-through refactor complete. All phases C.2a–15 landed."
git log -1 --oneline --decorate
```

---

## 9. Session 15 Definition of Done

- [x] All stub files deleted
- [x] Zero `SCHEDULED FOR DELETION` markers remaining in any file
- [x] Zero legacy channel allocations in `main.go`
- [x] All `errcheck` warnings resolved
- [x] All `revive` package-comment warnings resolved
- [x] All `revive` exported-symbol-comment warnings resolved
- [x] All underscore naming warnings resolved (`tau_i` → `tauI` etc.)
- [x] All `gofmt` warnings resolved
- [x] `golangci-lint run` exits 0 (or all remaining warnings documented)
- [x] `engine_types.go`, `payloads.go`, `core_structures.go` headers updated
- [x] `AGENTS.md` updated — stale references removed
- [x] `RESEARCH_LOG.md` — final entry added
- [x] `go build`, `go vet`, `go test` all pass
- [x] Regression passes against current baseline
- [x] Repository tagged `v1.0-batch-refactor`
- [x] Single clean commit

---

## 10. What Comes After Session 15

The batch push-through refactor is complete. The codebase is in its intended final state for the research paper experiments.

**Ongoing work (separate from the refactor):**

| Track | What it is | When |
|---|---|---|
| **Paper experiments** | Run the 315-config experiment matrix, fill in Section 7 results | Now |
| **CrystalKAN** | Implement `StabilityMeter`, progressive symbolic crystallisation, horizontal pruning | After paper submission |
| **HierKAN** | Replace fixed summation with learned MiniNet aggregation | After CrystalKAN |
| **Session F** | Batch edge math — B>1 performance | When performance becomes the bottleneck |

The `EdgeBehaviour` interface from Session G is the entry point for CrystalKAN work. The `FanInAggregator` `AggregationStrategy` interface is the entry point for HierKAN. Both foundations are in place.

---

*End of Session 15 brief. The refactor is complete.*
