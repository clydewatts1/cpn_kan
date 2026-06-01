# CPN-KAN Architecture Roadmap
> **Session Type:** Brainstorming — not final design. Items are directional, not commitments.
> **Last Updated:** May 2026

---

## Dependency Order (High Level)

```
1. Batch Refactor  (in progress)
        └── 2. Subnet YAML Boundaries
                    └── 3. Pain/Pleasure Signal (intra-subnet)
                                └── 4. Inter-Subnet Pain Signal
                                            └── 5. Dynamic Topology
```

---

## 1. Batch Refactor ⬅ IN PROGRESS

- [ ] Encode `TraceID` as `batchID << 32 | sampleIndex` to prevent cross-batch token collisions
- [ ] Validate synchronisation places (`P_H`, `P_Grad`) correctly fan-in under batched load
- [ ] Benchmark batched MSE matches single-sample MSE on `f1_additive` (correctness gate)
- [ ] Micro-batching time-trigger tuning for optimal throughput

---

## 2. Subnet YAML Boundaries

- [ ] Extend YAML schema to support named subnet blocks
  ```yaml
  subnets:
    - name: feature_extractor
      places: [P1, S3_0, S3_1]
      transitions: [T1, T2, T3]
      pain_output: classifier
    - name: classifier
      places: [P_H_00, P_H_01, P4]
      transitions: [T4_00, T4_01, T5]
      pain_output: external
  ```
- [ ] Extend Validator to check subnet boundary integrity
  - Inter-subnet connections only via declared pain channels, not raw arcs
- [ ] Subnet boundary does not change existing place/transition actor code
- [ ] Support both modes:
  - **Fixed** — fully declared in YAML (implement first)
  - **Dynamic** — runtime composition (future, see item 5)

---

## 3. Pain/Pleasure Signal (Intra-Subnet)

> Full design: `DESIGN_PainPleasure_CreditAssignment.md`

- [ ] Add `PainPleasureToken` to `core_structures.go`
- [ ] Add config flags: `credit_mode`, `pp_layer_decay`, `pp_relevance`
- [ ] Configurable alternative path — backprop remains intact
- [ ] Feature-scoped credit assignment via `FeatureIndices` lineage on `Envelope`
- [ ] Relevance modes: binary / proportional / exclusive (default: proportional)
- [ ] Layer depth decay: `signal * decay^depth`
- [ ] Update paths:
  - B-Spline: update eligible basis weights only
  - LUT: O(1) active bin update
- [ ] Designed for real-time learning — no known target `Y` required

---

## 4. Inter-Subnet Pain Signal

- [ ] Pain signal from one subnet becomes input to another subnet's `P_Loss`
- [ ] `PainPleasureToken.SourceFeatures` carries lineage across subnet boundary
- [ ] Subnets behave as semi-autonomous agents — own learning signal, own update cycle
- [ ] Enables emergent specialisation — subnets adapt to satisfy each other, not a global loss
- [ ] Signal sources:
  - Another subnet (internal)
  - External sensor / environment (real-time)
  - Human signal
  - Threshold event
- [ ] No global training loop required — each subnet runs continuously
- [ ] Architecturally similar in spirit to Capsule Networks (Hinton 2017) and Mixture of Experts
  but distinct — CPN execution model + inter-module reward signalling is novel

---

## 5. Dynamic Topology (Future / Far Out)

> Park this until items 1-4 are stable.

- [ ] YAML hot-reload as foundation — dynamic topology is essentially config reload
      with careful channel teardown sequencing
- [ ] Key challenges to solve when the time comes:
  - Goroutine lifecycle — spin up/down place & transition actors without deadlocking
    in-flight channels
  - TraceID continuity — tokens in-flight during topology change
  - Schema versioning — snapshot and resume mid-training
- [ ] Nothing built in items 1-4 is throwaway — all foundations carry forward

---

## 6. Crystallisation (B-Spline → Symbolic Function)

> **Idea — feasibility TBD**

- [ ] Once a B-spline's weight deltas stabilise consistently over a rolling window, it triggers
      a one-shot `CrystallisationTransition` (off the hot path)
- [ ] `CrystallisationTransition` receives the stable weights as a token and identifies
      the closest symbolic function (e.g. `x²+x+3`)
- [ ] Result is a `CrystallisedFunction` struct — combines weights + identified function
- [ ] `P_W_SplineWeightPlace` holds either `SplineWeights` OR `CrystallisedFunction`
      behind a common `EdgeFunction` interface — forward pass is completely agnostic
- [ ] Open question: de-crystallisation if accuracy drops back below threshold?
      (biological analogy: synaptic consolidation / long-term memory)
- [ ] Open question: function identification mechanism —
      symbolic regression, polynomial fitting, or catalogue lookup?
- [ ] Feasibility note: catalogue lookup pairs naturally with LUT path —
      function signatures could be stored as LUT entries

---

## 7. Confidence-Gated Weight Sharing (Portal Place)

> **Idea — feasibility TBD**

- [ ] Multiple networks of **identical shape** (same layers, order, grid size) run in parallel
- [ ] A special `PortalPlace` actor sits between networks — a shared boundary
- [ ] When a weight place reaches high confidence (stable low-variance deltas),
      it publishes its weights to the `PortalPlace`
- [ ] Sibling networks can pull those weights as a warm-start or blended update
      for the equivalent edge in their own topology
- [ ] Same shape constraint means weights map directly — no translation layer needed
      (e.g. edge `T4_00` in network A maps exactly to `T4_00` in network B)
- [ ] Confidence metric: weight delta variance over rolling window —
      same monitoring goroutine as crystallisation triggering (natural shared mechanism)
- [ ] Portal only activates on high-confidence weights — prevents noise propagating
      between networks before they've learned anything meaningful
- [ ] Pairs naturally with crystallisation — a weight confident enough to share
      is likely a crystallisation candidate too
- [ ] Similar in spirit to federated learning / ensemble weight averaging
      but distinct — CPN portal actor model + confidence gating is the novel mechanism
- [ ] Feasibility note: defining and tuning the confidence threshold is the main
      practical challenge — likely needs empirical calibration per function class

---

## Strategic Hardware Trajectory

> **The CPU is just the proving ground.**

The architecture naturally traces a path from software prototype to native hardware execution.
Each phase is a working system in its own right — nothing is throwaway.

```
Phase 1 — CPU Prototype (now)
    B-Spline transitions, actor model, Go goroutines
    Proves the CPN-KAN computational model works

Phase 2 — LUT Quantization (done)
    Replaces continuous spline math with O(1) integer array lookups
    First step toward hardware — floating point eliminated per edge

Phase 3 — Crystallisation
    Stable B-splines promoted to fixed symbolic functions
    Network begins to describe itself in terms a compiler can reason about

Phase 4 — FPGA Synthesis
    Crystallised functions + LUT bins compile directly to FPGA fabric
    CPN actors become parallel logic units
    Portal weight sharing maps to shared block RAM between units
    Network executes without a CPU
```

- [ ] Document this trajectory explicitly in patent filing —
      the LUT path was the first step toward hardware synthesis,
      crystallisation closes the loop
- [ ] The portal weight sharing idea maps naturally to FPGA —
      identical-shape networks sharing weights = shared block RAM
      between parallel logic units
- [ ] Each phase is independently patentable and independently useful

---

## Patent / IP Notes (Separate Track)

- [ ] File provisional patent before any public repo push — MIT licence on current
      repo is a risk, clarify status urgently
- [ ] Primary claim focus: heterogeneous asymmetric LUT binning within CPN actor model
- [ ] Secondary claim: inter-subnet pain/pleasure signalling as novel credit assignment mechanism
- [ ] Consider PCT filing for EU/Irish coverage within 12-month provisional window
- [ ] Resolve inventorship / employer assignment question (Primark / Irish employment law)

---

## 8. On-The-Fly CPU → FPGA Migration via Subnet Crystallisation

> **Idea — ambitious but architecturally coherent**

- [ ] Train on CPU, migrate to FPGA incrementally as subnets crystallise —
      no recompilation, no redeployment
- [ ] **Subnet is the natural unit of migration** — too granular at edge level,
      too coarse at whole-network level. A subnet is the right chunk.
- [ ] A fully crystallised subnet — every edge stable, every function identified —
      is a self-contained bitstream ready for FPGA synthesis
- [ ] Partially crystallised subnets keep training on CPU while fully crystallised
      subnets are already running on FPGA fabric simultaneously
- [ ] Inter-subnet pain signal channel becomes the handoff wire between
      CPU and FPGA execution domains — same token protocol, different substrate
- [ ] Because subnets communicate only via typed token channels, the execution
      substrate is invisible to the rest of the network —
      a subnet on FPGA looks identical to one still on CPU from the outside
- [ ] Portal place becomes the boundary point between CPU and FPGA
      for a given subnet — same actor interface, different substrate underneath
- [ ] Multiple subnets make this practical — while one subnet is being
      synthesized and loaded, others continue training uninterrupted
- [ ] FPGA mechanism: Xilinx Dynamic Function eXchange (partial reconfiguration)
      supports incremental region loading — active research area but none with
      CPN-driven subnet migration angle
- [ ] Feasibility note: partial reconfiguration is complex to orchestrate
      but well supported on modern FPGAs. The subnet boundary in YAML
      maps naturally to a reconfigurable region definition
- [ ] Patent note: CPU → FPGA incremental subnet migration driven by
      crystallisation confidence is a strong novel claim —
      no prior art combines CPN subnet boundaries + crystallisation trigger
      + partial FPGA reconfiguration
