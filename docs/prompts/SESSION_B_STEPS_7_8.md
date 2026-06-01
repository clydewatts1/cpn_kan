# Session B — Steps 7 and 8 (Completion)

**Context:** Steps 1–6 are complete and verified. The four smart-place files have been stubbed and all build/test/regression gates passed. Step 7 (Unix `grep`) failed because the shell is PowerShell on Windows. This brief completes Session B using PowerShell-native equivalents.

**Process:** Execute the two steps in order. Paste output after each. Do not chain — stop and report after Step 7 before proceeding to Step 8 if anything is unexpected.

---

## Step 7 — Reference Scan (PowerShell-Native)

Run this command exactly and paste the full output:

```powershell
Select-String -Path *.go -Pattern "P2_SmartPlace|S3_SmartPlace|S3_SharedFeaturePlace|S10_SmartPlace"
```

### Expected Result

Matches should appear **only inside the four stubbed files themselves** — specifically the stub comment text in:

- `P2_SmartPlace.go`
- `S3_SmartPlace.go`
- `S3_SharedFeaturePlace.go`
- `S10_SmartPlace.go`

There should be **no matches** in:

- `main.go`
- `core_structures.go`
- Any transition file (`*Transition.go`)
- Any other `.go` file at the root

Paste the full `Select-String` output regardless of result.

### If Unexpected Matches Appear

If `Select-String` returns matches in files other than the four stubbed files, **stop**. Do not proceed to Step 8. Report:

1. The unexpected file and line
2. What the reference appears to be (call site, type usage, import, comment, etc.)
3. A 10-line excerpt around the match

This indicates the files were not as dead as the audit found, and we need to reconcile before continuing.

### If Output Is Clean

Proceed to Step 8.

---

## Step 8 — Commit

Run both commands in sequence and paste both outputs:

```powershell
git add P2_SmartPlace.go S3_SmartPlace.go S3_SharedFeaturePlace.go S10_SmartPlace.go
git commit -m "Phase 7: stub four dead smart-place files; full deletion in Phase 15"
```

Then capture the commit hash:

```powershell
git rev-parse HEAD
```

Paste:

1. Output of `git add` (likely empty on success)
2. Output of `git commit` (commit summary line)
3. Output of `git rev-parse HEAD` (full 40-character SHA)

### Expected Result

- `git add` succeeds with no output
- `git commit` reports something like `[branch-name abcd123] Phase 7: stub four dead smart-place files; full deletion in Phase 15`, with `4 files changed` and a small net deletion in line counts
- `git rev-parse HEAD` returns a 40-character commit hash

### If Commit Has More Than Four Files

If the commit summary indicates more than four files were committed, **stop**. Do not push. Report:

1. The full `git commit` output
2. The output of `git diff HEAD~1 --stat`

This indicates uncommitted changes elsewhere were swept in — likely a sign earlier work was not cleanly committed. We need to reconcile before this commit becomes the new baseline.

---

## Out of Scope for This Session

Do not perform any of the following in this session, even if they appear obvious or beneficial:

- Editing `main.go`, `core_structures.go`, or any transition file
- Deleting `TokenRequest` or any legacy types
- Touching `P_H_HiddenPlace.go` or `P_H_VaultPlace.go`
- Editing `AGENT.md`
- Pushing the commit to a remote branch
- Running `golangci-lint run` or addressing existing lint warnings

These belong to subsequent sessions.

---

## Reporting Format

When both steps are complete, report as:

```
Step 7 output:
<full Select-String output>

Step 7 verdict: [CLEAN | UNEXPECTED MATCHES — see below]

Step 8 outputs:
git add:          <output or empty>
git commit:       <full commit summary>
git rev-parse:    <40-character hash>

Session B status: [COMPLETE | PAUSED — reason]
```

Stop and wait for human review after the report.
