# CPN-KAN AI — Agent Context & Guidelines

This file is a contract between human reviewers and any AI coding agent (GitHub Copilot, Claude Code, etc.) working on this codebase. Read it fully before making any change. Past sessions that ignored it produced correct-but-divergent code that compounded problems downstream.

---

## 1. Project Overview

CPN-KAN AI is an AI orchestration platform built around a Colored Petri Net (CPN) architecture. The engine manages asynchronous agentic workflows by passing strongly-typed tokens through a network of places and transitions.

## 2. Tech Stack

- **Primary Language:** Go 1.26+
- **Concurrency:** Native Go channels and goroutines, wrapped by typed primitives (`Place[T]`, `BroadcastPlace[T]`) — see Section 7.
- **Integration:** Model Context Protocol (MCP) for tool and server connectivity (peripheral to current work).

---

## 3. Refactor Context — Read This First

The codebase is mid-way through a major refactor: **batch push-through.** Originally the network processed one token per sample, fanning out at T2. The refactor moves to one token per batch, with B=1 as the degenerate case.

### 3.1 Current Architectural State

The network currently has **two coexisting execution models running side by side**:

- **Layer 0** (input → first hidden layer): batched. Uses `Token[ForwardPayload]` flowing through `*Place[ForwardPayload]` and `*BroadcastPlace[ForwardPayload]`. Edges read input via stream channels.
- **Layers 1+** (deeper layers): still scalar. Uses `Envelope` flowing through actor-based smart places (`P_H_HiddenPlace`, `P_H_VaultPlace`). Edges read input via `TokenRequest` peek/consume protocol.

The edge transitions (`ForwardEdgeTransition`, `LutForwardEdgeTransition`, `BackpropEdgeTransition`, `LutBackpropEdgeTransition`) currently accept BOTH input modes — a stream channel OR a `TokenRequest` reply path. Layer 0 wiring uses the stream; layers 1+ wiring uses `TokenRequest`. **Both modes are live in production.**

### 3.2 What This Means For You

- **Do not delete `TokenRequest`** until P_H and P_H_Vault are migrated to BroadcastPlace. It is load-bearing for layers 1+.
- **Do not delete the fallback request paths** in the four edge transition files. They are live for deeper layers.
- **Do not assume "all tokens are typed."** Some are; some aren't yet.
- **Do not introduce new uses of legacy types** (`Envelope`, `ErrorToken`, `GradientToken`, `TokenRequest`). Extend the new types (`Token[T]`, `Place[T]`, `BroadcastPlace[T]`) instead.

### 3.3 Currently Dead Code (Safe to Stub or Delete)

- `P2_SmartPlace.go`, `S3_SmartPlace.go`, `S3_SharedFeaturePlace.go`, `S10_SmartPlace.go` — confirmed no live call sites. Visible deletion-marker stubs in place.

If a brief seems to contradict any of this, ask before acting.

---

## 4. Core Operating Principles

### 4.1 Brief Adherence Over Working Code

If a brief specifies an approach, follow it exactly. Do not optimise for "make it work" at the expense of "follow the brief."

**Real example from this project:** Phase 5+6 asked for a temporary shim between BroadcastPlace and forward edges, marked `// PHASE 7: DELETE`. The agent instead wired forward edges directly to subscribers and skipped the shim. Result: correct runtime behaviour, but Phase 7's instructions had nothing to delete, and audit revealed parts of the old protocol still load-bearing for deeper layers. One extra reconciliation pass was required.

If you believe the brief is wrong or suboptimal, **stop and surface the disagreement before changing code.** Write out what the brief asks for, what you propose instead, and why. Wait for human review.

**Note on the relationship between Section 4.1 and Section 8.** Section 4.1 requires you to follow the brief. Section 8 requires you to refuse antipatterns. These work together, not against each other:

- For requests that do **not** involve a Section 8 antipattern → follow the brief as written.
- For requests that **do** involve a Section 8 antipattern → do not execute silently. Surface the conflict (Section 11.2 format), explain which antipattern is implicated, and wait for human review. A brief may legitimately override the antipattern with explicit justification (e.g. "yes, preserve this pointer-return because the legacy interface requires it") — but the override must be explicit, not assumed.

The agent's job is to **make the conflict visible**, not to silently pick a side.

### 4.2 Foundation Before Functionality

Each phase has a "definition of done" that includes both behavioural correctness AND structural cleanup (stubbing dead files, deleting obsolete types). **Passing regression tests is necessary but not sufficient.** A phase is complete only when every DoD checklist item is true.

If you finish the behavioural part but cannot complete the structural cleanup, stop and report. Do not declare the phase complete.

### 4.3 Pre-Flight Reads Before Every Change

Before editing any file, open it and read the region you intend to change. State the current contents back, then state the intended change. Working from assumed contents has produced wrong edits in past sessions.

Before any cross-file change, search for affected symbols and confirm every call site. Example (PowerShell on Windows):

```powershell
Select-String -Path *.go -Pattern "ForwardEdgeTransition"
```

State the call-site list, then make the changes.

### 4.4 Verification Output, Not Verification Claims

Every change must be followed by a verification command whose output you paste back. Do not say "the build passes" — paste the exit code. Do not say "tests pass" — paste the last 10 lines of test output.

A change is not complete until its verification output is visible.

---

## 5. The CPN Engine — Architectural Rules

### 5.1 Tokens

All data moving through the network is a `Token[T]` (defined in `engine_types.go`), with `BatchID`, `TraceIDs`, and `Payload`. Payloads are defined in `payloads.go`:

- `ForwardPayload` — forward path
- `ErrorPayload` — loss path
- `GradientPayload` — backprop path
- `AggregatedPayload` — output of P4

`Token[T]` is **logically immutable** once published. Transitions that change a payload allocate fresh slices. Do not mutate incoming token slices.

Do not add new payload types without surfacing the need first.

### 5.2 Places

- `Place[T]` — simple FIFO, single consumer.
- `BroadcastPlace[T]` — fan-out FIFO, N subscribers each seeing every token in order.

Both defined in `engine_types.go`. Do not add new place primitives without surfacing the need first.

### 5.3 Transitions

State changes occur strictly within defined transitions. Do not bypass the CPN flow with ad-hoc functions. Each transition has well-defined input places and output places.

### 5.4 Legacy Types (Scheduled for Deletion)

These exist for backwards compatibility during the refactor. **Do not extend them. Do not add new consumers.** Their removal is planned for the final cleanup phase:

- `Envelope`, `ErrorToken`, `GradientToken` (scalar tokens)
- `TokenRequest`, field-union `WeightReadRequest` variants
- `KanBatch` as a token type (its use as a T1-internal buffer struct is fine)

---

## 6. Concurrency & State

- Agents communicate exclusively by passing tokens through typed channels. Avoid shared memory.
- Every long-lived goroutine takes `context.Context` for timeouts, cancellations, and graceful shutdown. Bare goroutines without cancellation are not acceptable.
- Never silently swallow errors. Route to a dedicated error channel or log explicitly with `slog`.
- Channel direction in function signatures (`<-chan`, `chan<-`) for compile-time arc-direction enforcement.

---

## 7. Go 1.26 House Rules

These are not negotiable.

| Rule | Why |
|---|---|
| Use `any`, not `interface{}` | Modern standard |
| Use `for i := range n` integer-range form | Cleaner than C-style for |
| Use `slices.Clone`, `slices.Concat`, `slices.Equal`, `slices.Contains` | Stdlib; replaces `append([]T{}, src...)` |
| Use builtin `min` / `max` | No hand-rolled helpers |
| Use `log/slog` for diagnostics, not `fmt.Println` | Structured logs |
| Errors wrap with `fmt.Errorf("...: %w", err)` | Existing convention |
| Use `errors.Is` / `errors.As`, not string-matching | Type safety |
| `iota`-based enums for kinds/states | String constants typo silently |
| No `interface{}` reply channels with field unions | Use generics or proper sum types |

---

## 8. Antipatterns to Refuse

Refuse to **add** these patterns to the codebase. If a brief seems to require one, surface the conflict per Section 4.1 — do not execute silently.

**Important — preservation of existing legacy code:** Some patterns listed here exist in the codebase today because the refactor is incomplete (e.g. `TokenRequest`, field-union reply channels, scalar `Envelope` paths). Section 3 governs what is currently load-bearing and must be preserved. The rules below apply to **new code you write** and **code you modify in the regions you are editing**, not to legacy code you leave alone. If in doubt, Section 3 wins.

**Scope of "modifying code":** "Code you modify" means lines you change, plus the immediately surrounding lines that share a logical block (the same function, the same comment block, the same struct definition). It does not mean "the whole file because you touched one line in it."

1. **Educational "BEGINNER GO NOTE" or "Educational Comment for Beginner Go Programmers" blocks in production code.** These belong in `docs/` or a separate learning log, not in shipped Go files.
   - **Do not add new ones**, in any new code or modifications.
   - **When you edit a region of an existing file**, remove any educational comments inside that region. This is incidental cleanup — fine to combine with the primary change.
   - **Do not open a file solely to strip these comments.** Standalone cleanup commits are out of scope unless explicitly briefed.
2. **Field-union reply channels** (`ReplyToA` vs `ReplyToB` where the receiver checks which is non-nil). Use two distinct types or generics.
   - **Carve-out:** `WeightReadRequest` (with `ReplyTo` and `ReplyToLut`) currently violates this rule and is listed in Section 5.4 as scheduled for deletion. Do not refactor it ad-hoc; its removal is planned phase work and any incidental cleanup attempt will conflict with that planning.
3. **Bare goroutines with no cancellation context.** Always thread `ctx`.
4. **`fmt.Printf` / `fmt.Println` for diagnostics.** Use `slog`.
5. **Hardcoded magic numbers** for timing or sizing. Move to config.
6. **`append([]T{}, src...)` for cloning.** Use `slices.Clone(src)`.
7. **Pointer-to-token returns** where value would do. Tokens are logically immutable; share by value.
8. **Map iteration in production paths.** Go maps have randomised iteration order — a documented source of non-determinism in this codebase. If a map must be iterated, sort the keys first.

---

## 9. Coding Style

- **Naming:** `camelCase` for variables/functions, `PascalCase` for structs/interfaces.
- **Error handling:** `error` is the last return value of any fallible function. Brief comment on non-obvious error sources.
- **Testing:** Co-locate test files with source (e.g. `engine_test.go` next to `engine.go`).
- **Comments:** Comment _why_, not _what_. The _what_ should be obvious from the code. Avoid step-by-step instructional comments — the human reviewer is technical.

---

## 10. Regression Testing

This codebase is **non-deterministic run-to-run** under identical config and seed. Bit-for-bit comparison is not a valid oracle. Use statistical equivalence via `baseline/check_regression.py`:

```powershell
python ./baseline/check_regression.py ./results/f1_additive_2_1_train_predictions.csv ./results/f1_additive_2_1_test_predictions.csv ./results/f1_additive_2_1_mse_history.csv
```

A phase passes regression if the script exits 0.

After every phase commit, run all five:

```powershell
go build ./...
go vet ./...
go test ./...
golangci-lint run
python ./baseline/check_regression.py <three result files>
```

**`golangci-lint run` interpretation rule.** Pre-existing warnings in the codebase are tolerated as known debt — they do not block phase completion. **No new warnings may be introduced.** A warning is "new" if it appears on a line you added or modified in this phase's commits. To check, compare the lint output before your changes (from the previous phase's commit) with the lint output after; any added warning on touched lines is a blocker. Warnings on lines you did not touch, even if reported in a file you did touch, are pre-existing and do not block.

All five must pass before declaring a phase complete.

If a phase produces unexpected drift (>100× tolerance), do not advance — investigate first.

---

## 11. Working Process

### 11.1 Single-Action Steps

When given a multi-step brief, execute one step at a time. After each step:

1. Run the verification command in the brief.
2. Paste the output.
3. Wait for confirmation before proceeding.

Do not chain steps. Do not batch commits.

### 11.2 When You Disagree With the Brief

State the disagreement explicitly:

> The brief asks for X. I observe Y in the codebase, which makes X impossible / suboptimal because Z. I propose W instead. Do you want X, W, or pause for discussion?

Wait for an answer.

### 11.3 When You Lack Context

If a brief references a file, type, or pattern you have not read, **read it before acting.** Paste the relevant region. Confirm your understanding matches the brief's assumptions.

If a brief assumes a state of the codebase that does not match what you find, **stop and report the discrepancy.**

### 11.4 Commit Hygiene

- One commit per logical change, even within a phase.
- Commit message format: `Phase <id>: <one-line description>`
  - `<id>` is the phase number plus an optional sub-letter for multi-commit phases.
  - Examples: `Phase 4: T1 emits Token[ForwardPayload]`, `Phase 5a: introduce BroadcastPlace[T]`, `Phase 7: stub four dead smart-place files`.
  - Sub-letters (`a`, `b`, `c`) are used when one phase is broken into multiple commits — typically when the brief explicitly subdivides it.
- Body: bullet list of files touched and a one-line reason each.
- Never amend a commit that has been pushed to a shared branch.

### 11.5 Shell Environment

This repo is developed on Windows with PowerShell. When a brief includes Unix shell commands (`grep`, `cat`, `&&`, etc.), translate to PowerShell equivalents before executing:

| Unix | PowerShell |
|---|---|
| `grep -n "pattern" *.go` | `Select-String -Path *.go -Pattern "pattern"` |
| `cat file` | `Get-Content file` |
| `cmd1 && cmd2` | `cmd1; if ($?) { cmd2 }` |
| `cmd 2>&1` | `cmd 2>&1` (same) |

Always paste both the command you actually ran AND its output, so reviewers can audit the translation.

### 11.6 Reporting Format

When reporting back, use this structure:

```
What I did:
  - <bullet list of actions>

Verification output:
  - go build: <exit code>
  - go test:  <last 10 lines>
  - regression: <full output>
  - Select-String <symbol>: <full output>

Divergences from brief:
  - <none, or list each with reason>

Open questions:
  - <none, or list>

Next step (per brief):
  - <description>
```

Do not summarise. Show the evidence.

---

## 12. Deletion-Marker Stub Format

Files reduced to stubs follow this exact format:

```go
package main

// <Filename> — REMOVED in Phase <N> of the batch push-through refactor.
//
// This file previously contained <one-sentence description>.
// <One-sentence reason it's no longer needed>.
//
// <Where the functionality now lives>.
//
// SCHEDULED FOR DELETION: Phase 15 (final cleanup phase).
```

No code, no imports beyond `package main`, no `// Deprecated:` markers.

---

## 13. When Something Goes Wrong

If the build breaks unexpectedly:
1. Run `git status` and paste output.
2. Run `git diff` and paste the first 100 lines.
3. Stop and report.

If tests fail unexpectedly:
1. Paste the full failing test output.
2. Identify whether the failure is in code you just touched or pre-existing.
3. Stop and report. Do not "fix" pre-existing failures as a side action.

If regression fails:
1. Paste the full `check_regression.py` output.
2. Compare drift numbers to tolerance.
3. Stop and report. Do not re-baseline without explicit instruction.

If you find yourself adding a workaround "just to make it compile":
1. Stop.
2. The workaround is a signal you've misunderstood something.
3. Report what you were trying to do and what broke.

---

## 14. Operational Boundaries

- **Do not modify** files in `/vendor` or `.github/` unless explicitly instructed.
- **No hardcoded credentials.** Use environment variables or a configuration manager.
- **Generic AI terminology** in documentation and comments — "LLM" or "Generative AI" rather than specific model brand names.

---

## 15. MCP Server Integration

When building or modifying MCP servers, adhere strictly to standard protocol specifications. Tool definitions and resource schemas stay separated from core routing logic. (Peripheral to current refactor work.)

---

## 16. Reference Documents

- `CPN_KAN_BATCH_REFACTOR.md` — master refactor plan
- `CPN_KAN_REGRESSION_PROTOCOL_REVISED.md` — statistical regression oracle
- `CPN_KAN_PHASE_5_AND_6.md` — Phase 5+6 brief (historical)
- `docs/TODO/crystalkan_design.md` — Section 16 documents the original batch push-through design
- `RESEARCH_LOG.md` — append-only record of decisions, surprises, and re-baselines

When a new phase brief is issued, treat it as authoritative for its scope.

---

## 17. Specific Notes for GitHub Copilot

Copilot's defaults bias toward shipping working code. This codebase requires the opposite: foundation over function. To compensate:

1. Start every session by reading this file. Do not skip it.
2. Re-read the relevant phase brief before each step. Do not work from memory.
3. Resist the impulse to "just make it work." A working result that ignored the brief is worse than a stopped result that surfaced the conflict.
4. When unsure, ask. A clarifying question costs one round-trip. A wrong implementation costs hours of audit and reconciliation.

---

End of agent instructions. Every change to this codebase is bound by them.
