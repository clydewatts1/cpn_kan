# KAN-CPN Engine

A **Kolmogorov-Arnold Network (KAN)** implemented as a live **Colored Petri Net (CPN)** using the Actor Model in Go — standard library only, no external dependencies.

> **Status:** v0.4 — single-layer KAN fully working, trains to convergence, validated on 500-sample dataset. Two-layer extension in progress.

---

## What is this?

Most neural network implementations use tensor/matrix operations (PyTorch, JAX etc.). This engine takes a fundamentally different approach: **the network topology is the concurrent execution runtime**.

- **Places** are goroutines that own and guard state (token vaults)
- **Transitions** are goroutines that consume tokens, do math, and produce new tokens
- **Arcs** are typed Go channels
- **Tokens** carry data (including a unique TraceID) through the network

This maps directly to the Colored Petri Net (CPN) formalism and the Actor Model — no shared memory, no global locks, emergent backpressure from channel buffering.

---

## Why KANs?

KANs were introduced by Liu et al. (2024) as an alternative to Multi-Layer Perceptrons. Where an MLP applies fixed activation functions at nodes, a KAN places **learnable B-spline activation functions on edges**. Key properties:

- **Interpretable** — each edge learns a visualisable univariate function
- **Parameter efficient** — fewer parameters needed for smooth functions
- **Extensible** — adding a new input feature requires training new edges only, not full retraining
- **No catastrophic forgetting** — existing edge weights are untouched when the network grows

---

## Results (v0.4)

Training on `f(x₁, x₂) = sin(πx₁) + cos(πx₂)`, 400 training / 100 test samples, normalised to [0,1]:

```
Cycle 0 (initial):   MSE 0.799756
Cycle 1:             MSE 0.502818  (37.13% improvement)
...
Converged at cycle 52
Final train MSE:     0.007462
Final test  MSE:     0.007864
Generalisation gap:  5.39%
Total reduction:     99.47%
```

---

## Quick Start

**Generate datasets:**
```bash
go run ./cmd/gen_single    # data_single.csv  — f(x) = x²,  500 rows
go run ./cmd/gen_two       # data_two_train.csv (400 rows) + data_two_test.csv (100 rows)
                           # f(x₁,x₂) = sin(πx₁) + cos(πx₂)
```

**Train:**
```bash
go run . -d data_two_train.csv                          # train only
go run . -d data_two_train.csv -test data_two_test.csv  # train + test MSE each cycle
```

**Requirements:** Go 1.22+. No other dependencies.

---

## Architecture

### The Two-Stroke Engine

```
Stroke 1 (forward):   T1 → P1 → T2 → P2 → T3 → S3_n → T4_n → P4 → T5 → P_Loss
Stroke 2 (backward):  P_Loss → T6_n → P_W_n  (weights updated in place)
```

Both strokes run **concurrently**. T5 pushes an error token to P_Loss as soon as it computes a prediction. T6 workers immediately begin consuming from P_Loss while T4 workers are still processing later tokens. Multiple tokens are in-flight simultaneously at different stages.

### Component Map

| File | CPN Type | Role |
|------|----------|------|
| `P1_RawDataPlace.go` | Place | Holds raw CSV vectors before stamping |
| `P2_SmartPlace.go` | Place | Holds stamped envelopes awaiting T3 |
| `S3_SmartPlace.go` | Place | Per-feature vault — one goroutine per input feature |
| `S10_SmartPlace.go` | Place | Fat token vault — holds original (X, Y) for backprop |
| `P4_AggregationPlace.go` | Place | Fan-in sync — waits for all features before releasing |
| `P_W_SplineWeightPlace.go` | Place | **Owns learnable weights for one KAN edge** — survives across training cycles |
| `P_Loss_LossPlace.go` | Place | Holds error tokens between forward and backward stroke |
| `T1_LoadCSVTransition.go` | Transition | Reads CSV, pushes RawData tokens |
| `T2_StamperTransition.go` | Transition | Assigns unique monotonic TraceID to each token |
| `T3_SplitterTransition.go` | Transition | Splits envelope into per-feature micro-tokens + fat token |
| `T4_BSplineTransition.go` | Transition | Evaluates B-spline activation — reads weights from P_W, stateless |
| `T5_SumTransition.go` | Transition | Sums phi values → prediction, computes error, pushes to P_Loss |
| `T6_BackpropTransition.go` | Transition | Computes gradient via Cox-de Boor, updates P_W |
| `core_structures.go` | Types | All token types: RawData, Envelope, ErrorToken, SplineWeights etc. |

### Token Flow

```
RawData → [T1] → P1 → [T2] → Envelope(+TraceID) → P2
                                                      ↓
                                      ┌──────── [T3] ────────┐
                                      ↓                      ↓
                               S3_0 (X[0])            S10 (fat token)
                               S3_1 (X[1])
                                      ↓
                         [T4_0] reads P_W0 → phi(X[0])
                         [T4_1] reads P_W1 → phi(X[1])
                                      ↓
                               P4 (fan-in sync)
                                      ↓
                            [T5] → prediction
                                      ↓
                                   P_Loss
                                      ↓
                         [T6_0] reads S10, P_W0 → updates P_W0
                         [T6_1] reads S10, P_W1 → updates P_W1
```

### Key Design Decisions

**Two-phase commit (peek/consume):** Every place uses a peek → consume protocol. A transition confirms a token exists before committing to extract it. This prevents races without any mutex locks.

**Fat token / stateless backprop:** The original `(X, Y)` vector is forwarded to S10 at split time. T6 retrieves the original `x` value by TraceID to re-evaluate basis functions during backprop. No cached intermediate values needed.

**Weight places as actors:** Each KAN edge has its own `P_W` goroutine as the sole owner of that edge's weights. T4 reads (non-destructive), T6 writes. Serialised through a single select loop — no contention possible.

**Recycling loop:** The engine runs N cycles, restarting place goroutines each cycle while P_W goroutines persist. Weights improve each cycle. Convergence is detected automatically when per-cycle improvement drops below 1%.

---

## Spline Mathematics

Each KAN edge computes:

```
phi(x) = Σᵢ wᵢ × Bᵢ,ₖ(x)
```

Where `Bᵢ,ₖ(x)` is evaluated via Cox-de Boor recursion (implemented in `T4_BSplineTransition.go`).

**Initialisation:** Weights are set to Greville abscissae so `phi(x) ≈ x` at training start — the network behaves as a linear model initially.

**Gradient update:** `wᵢ_new = wᵢ + 2 × lr × error × Bᵢ(x)` (online SGD)

---

## Hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `gridSize` | 5 | Spline intervals per edge |
| `order` | 3 | Cubic B-splines |
| `numBasis` | 8 | `gridSize + order` — weights per edge |
| `learningRate` | 0.001 | Scales with `1/n_samples` for stability |
| `convergenceEps` | 0.01 | Stop when improvement < 1% per cycle |
| `minCycles` | 5 | Always run at least this many cycles |
| `maxCycles` | 100 | Hard cap |

---

## Extensibility

One of the core advantages of this architecture: **adding a new input feature does not require full retraining**.

Adding `X[n+1]` means:
1. Spin up a new `S3_n+1` feature vault goroutine
2. Create new `P_W` weight places initialised at identity
3. Connect new `T4` transitions from `S3_n+1` to each hidden node

All existing weights are untouched. This makes the engine structurally immune to catastrophic forgetting — a known failure mode in standard neural network frameworks.

---

## Project Structure

```
.
├── main.go                      # Engine orchestration and training loop
├── core_structures.go           # All token and message types
├── go.mod
│
├── cmd/
│   ├── gen_single/main.go       # Generates data_single.csv
│   └── gen_two/main.go          # Generates data_two_train.csv + data_two_test.csv
│
├── P1_RawDataPlace.go
├── P2_SmartPlace.go
├── P4_AggregationPlace.go
├── P_Loss_LossPlace.go
├── P_W_SplineWeightPlace.go
├── S3_SmartPlace.go
├── S10_SmartPlace.go
├── T1_LoadCSVTransition.go
├── T2_StamperTransition.go
├── T3_SplitterTransition.go
├── T4_BSplineTransition.go
├── T5_SumTransition.go
├── T6_BackpropTransition.go
│
├── docs/
│   ├── KAN-CPN Architecture Document.md
│   ├── CPN Drawing Conventions.md
│   └── diagrams/
│       └── forward_prototype.dot
│
└── data/
    ├── data.csv                 # 3-row smoke test
    ├── data_single.csv          # 500 rows, f(x) = x²
    ├── data_two_train.csv       # 400 rows, f(x₁,x₂) = sin(πx₁) + cos(πx₂)
    └── data_two_test.csv        # 100 rows, same function
```

---

## Methodology

This project follows the **"antigravity" methodology** — build low and slow, prove one pipe works before adding the next joint.

Each phase is independently runnable and verifiable before the next begins:

- **Phase 1** ✅ — Ingestion pipeline (T1 → P1 → T2 → P2 → T3 → S3 → S10)
- **Phase 2** ✅ — Forward pass + backward pass, single layer, convergence detection, train/test split
- **Phase 3** 🔄 — Two-layer KAN (2-2-1 architecture), cross-layer gradient propagation
- **Phase 4** — Grid extension (progressive spline refinement)
- **Phase 5** — Symbolic regression (identify mathematical form of learned functions)

---

## Background Reading

- Liu et al. (2024) — *KAN: Kolmogorov-Arnold Networks* — the original KAN paper
- Jensen & Kristensen (2009) — *Coloured Petri Nets* — CPN formalism reference
- Hewitt (1973) — *A Universal Modular ACTOR Formalism* — Actor Model foundation

---

## Licence

Private repository — Teradata internal. See `LICENSE` for terms.
