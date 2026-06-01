# Session C.0 — P_H and P_H_Vault Protocol Audit

**Files touched:** None — this is an audit-only session.
**Estimated effort:** 30–45 minutes of evidence gathering.
**Outcome:** A precise map of how P_H and P_H_Vault interact with their producers and consumers today, so the Session C.1 migration brief can be written against verified code rather than assumed structure.

---

## Why an Audit First

Session A (before Phase 7) discovered that the codebase had drifted from the brief's assumed state — parts of Phase 7 had been done early, parts of Phase 5+6 had been skipped. We caught it only because we ran an audit before writing more code.

P_H and P_H_Vault are the next big migration. They are still actor-based with `TokenRequest` peek/consume — i.e. they live in the "old world" half of the codebase. The migration must:

- Preserve correctness for every config (single-layer, multi-layer, BSpline, LUT)
- Not break the layer-0 stream path that's already working
- Provide a clean place for layer-1 forward and backprop edges to consume from

To do this safely we need to know exactly:

1. Who currently produces tokens into P_H and P_H_Vault
2. Who currently consumes from P_H and P_H_Vault
3. What protocol is used at each boundary
4. Whether the protocol is identical across all four edge transition types
5. Whether the test suite tests this in isolation or end-to-end

Once we have that map, we can design the BroadcastPlace migration with confidence.

---

## Session C.0 Process

Execute the steps below in order. Do not skip steps. Do not make any code changes. After each step, paste the requested output and wait for confirmation before proceeding to the next.

If at any point you find evidence that contradicts assumptions in `AGENTS.md` Section 3, **stop and surface the discrepancy** before continuing.

---

## Step 1 — Inventory the Producers Writing Into P_H

**Goal:** Identify every code location that sends an `Envelope` into P_H's ingress channel.

Run:

```powershell
Select-String -Path *.go -Pattern "pHIngress|pHIngresses" | Select-Object Filename, LineNumber, Line
```

Then run:

```powershell
Select-String -Path *.go -Pattern "P_H_HiddenPlace" | Select-Object Filename, LineNumber, Line
```

Paste both outputs verbatim.

For each match, classify it as one of:

- **Producer-side use** — code that sends a token to P_H
- **Consumer-side use** — code that requests a token from P_H
- **Wiring** — code in `main.go` that creates or connects the place
- **Definition** — the place's own implementation file
- **Other** — explain

Format the classification as:

```
<file>:<line>  [Producer | Consumer | Wiring | Definition | Other]  <one-line description>
```

Wait for confirmation before Step 2.

---

## Step 2 — Inventory the Consumers Reading From P_H

**Goal:** Identify every code location that requests tokens from P_H via `TokenRequest`.

Run:

```powershell
Select-String -Path *.go -Pattern "pHRequests" | Select-Object Filename, LineNumber, Line
```

Paste output verbatim.

Then for each match, classify the same way as Step 1: Producer / Consumer / Wiring / Definition / Other.

Then answer: **which layer index does each consumer correspond to?** Specifically, in `main.go`, the consumers of `pHRequests[l-1][i]` are the forward edge workers for layer `l`. For your largest config (likely `f2_multiply_lut_2_1.yaml` with layers `[2,3,1]`):

- How many layer-1 forward edges read from P_H?
- How many P_H places exist (one per hidden node)?
- How many request channels per P_H (one per consumer)?

Wait for confirmation before Step 3.

---

## Step 3 — Read the P_H Actor Body

**Goal:** Understand exactly what the P_H actor does — its state, its select statement, its message handling.

Open `P_H_HiddenPlace.go` and paste its entire contents (it should be relatively short — under 150 lines).

After pasting, answer these specific questions:

1. **What state does the actor hold?** (e.g. a map keyed by TraceID, a list of pending requests, a count?)
2. **What does its `select` statement watch?** List every channel it can receive from.
3. **What happens when an `Envelope` arrives via ingress?** (Is it stored immediately? Does it satisfy any pending request?)
4. **What happens when a `TokenRequest` arrives?** (Is it answered immediately if a token is available? Or queued if not?)
5. **What is the read-count behaviour?** (Does the actor track how many consumers have read each token? Does a token leave the vault after N reads?)
6. **How does shutdown work?** (Does it close output channels when ingress closes? Does it have a separate shutdown signal?)

Wait for confirmation before Step 4.

---

## Step 4 — Read the P_H_Vault Actor Body

**Goal:** Same as Step 3 but for P_H_Vault.

Open `P_H_VaultPlace.go` and paste its entire contents.

After pasting, answer the same six questions as Step 3, plus one more:

7. **How does P_H_Vault differ from P_H?** Specifically: P_H carries forward activations to deeper forward edges. P_H_Vault carries the *original input vectors* to backprop edges so they can compute gradients. Document any structural differences in how the actor handles state, requests, or shutdown.

Wait for confirmation before Step 5.

---

## Step 5 — Map the Consumer Side: Forward Edges' TokenRequest Path

**Goal:** Confirm how layer-1+ forward edge workers issue `TokenRequest` against P_H.

Open `ForwardEdgeTransition.go`. Find the code path that handles `TokenRequest`-mode input (not the stream-mode input). Paste the entire block, including:

- The function signature showing which parameters carry the request channel
- The body where `TokenRequest` is constructed
- The body where the reply is received
- Any state that tracks "which TraceID am I requesting?"

Then do the same for `LutForwardEdgeTransition.go`.

Then answer:

1. **Is the TokenRequest protocol identical** between `ForwardEdgeTransition` and `LutForwardEdgeTransition`? If so, paste the diff or confirm "identical." If not, document the differences.
2. **Does the edge worker need to know which TraceID it's requesting?** Or does P_H deliver tokens in some other order (FIFO, round-robin)?
3. **Does the edge worker block waiting for a reply, or does it have other channels it can simultaneously listen on?**

Wait for confirmation before Step 6.

---

## Step 6 — Map the Consumer Side: Backprop Edges' TokenRequest Path

**Goal:** Same as Step 5 but for backprop edges and P_H_Vault.

Open `BackpropEdgeTransition.go`. Find the `TokenRequest`-mode basis input path. Paste that block.

Then do the same for `LutBackpropEdgeTransition.go`.

Then answer:

1. Is the TokenRequest basis-request protocol identical between BSpline and LUT backprop? Confirm or document differences.
2. Does the backprop worker request a *specific* TraceID, or pull whatever's next?
3. How does backprop know which P_H_Vault to ask? (`pHVaultRequests[l-1][i]` — what's the indexing logic?)

Wait for confirmation before Step 7.

---

## Step 7 — Map the Wiring in `main.go`

**Goal:** Document exactly how P_H and P_H_Vault are constructed and connected in `main.go`.

Open `main.go`. Find the section where P_H and P_H_Vault places are created. Paste roughly 30 lines of context around each.

Then for each layer `l > 0` in the network:

1. How many P_H instances are created? (Should be one per hidden node in that layer.)
2. How many P_H_Vault instances are created?
3. How are they registered in the top-level slices (`pHRequests`, `pHIngresses`, `pHVaultRequests`, `pHVaultIngresses`)?
4. What's the indexing convention? (e.g. `pHRequests[layerIndex][nodeIndex]`? Or `[nodeIndex][layerIndex]`?)

Paste the relevant code blocks and your indexing-convention answer.

Wait for confirmation before Step 8.

---

## Step 8 — Test Coverage Audit

**Goal:** Identify what tests exercise P_H / P_H_Vault behaviour, so we know what regression surface exists for the migration.

Run:

```powershell
Select-String -Path *_test.go -Pattern "P_H_HiddenPlace|P_H_VaultPlace|pHRequests|pHVaultRequests" | Select-Object Filename, LineNumber, Line
```

Paste output.

For each match:

- Identify the test function name (search up from the match for `func Test...`)
- Classify as: **Live integration** (exercises the real production wiring), **Unit-isolation** (exercises a mock or the actor in isolation), or **Other**.

The Session A finding suggested `core_structures_test.go` tests are isolation-only. Confirm whether that holds for P_H / P_H_Vault specifically.

Wait for confirmation before Step 9.

---

## Step 9 — Summary Report

**Goal:** Produce a one-page summary that the Session C.1 brief can be written against.

Compose a report in this exact structure:

```
P_H Protocol Summary
====================

Producers (who writes into P_H):
  - <list of producer locations>

Consumers (who reads from P_H):
  - <list of consumer locations>

P_H actor behaviour:
  - State held:        <description>
  - Ingress handling:  <description>
  - Request handling:  <description>
  - Read-count rule:   <description>
  - Shutdown handling: <description>

Per-config instance counts (using f2_multiply_lut_2_1 [2,3,1] as reference):
  - P_H instances:     <number>
  - Indexed by:        <convention>
  - Consumers per P_H: <number>


P_H_Vault Protocol Summary
==========================

[Same structure as above]

Differences from P_H:
  - <list>


Edge transition consumer protocol:
  - ForwardEdgeTransition:    <one-line summary>
  - LutForwardEdgeTransition: <one-line summary>
  - BackpropEdgeTransition:   <one-line summary>
  - LutBackpropEdgeTransition:<one-line summary>
  - All four identical?       [YES / NO — if NO, document differences]


Test coverage:
  - Live integration tests touching P_H:        <count, names>
  - Unit-isolation tests:                       <count, names>


Findings that contradict AGENTS.md Section 3 or earlier audits:
  - <list or "none">


Open questions for Session C.1 design:
  - <anything that surprised you, or where the code is unclear>
```

Paste the report. Wait for human review.

---

## What Comes Next

Once Session C.0's report is complete and reviewed, I will write the Session C.1 design document — a code-change-free design proposal for what the migrated P_H and P_H_Vault should look like, including:

- The `BroadcastPlace[ForwardPayload]` shape for P_H
- The `BroadcastPlace[ForwardPayload]` shape for P_H_Vault
- How edge transitions transition from `TokenRequest` to stream input
- Whether the migration can be done one layer at a time (per-config) or must be done in one big change
- How regression coverage will be expanded if Step 8 shows it's mostly isolation-only

You will review and approve the design before Session C.2 begins implementation.

---

End of Session C.0 brief. Begin with Step 1.
