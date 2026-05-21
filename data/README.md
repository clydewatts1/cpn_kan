# KAN-CPN Engine

A **Kolmogorov-Arnold Network (KAN)** implemented as a live **Colored Petri Net (CPN)** using the Actor Model in Go.

> **Status:** v0.7 — two-layer KAN (2-2-1) with automatic grid extension and YAML-based runtime configuration.
> Trains on coarse grid, refines to finer grids on convergence, and continues training.
> Exports results with configurable filename prefixes for experiment tracking.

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

## Results

### Single-Layer KAN (v0.4)
Function: f(x₁, x₂) = sin(πx₁) + cos(πx₂)  — additive, suits single layer
Dataset:  400 train / 100 test samples, Y normalised to [0,1]

Cycle 0 (initial):   MSE 0.799756
Converged at cycle:  52
Final train MSE:     0.007462
Final test  MSE:     0.007864
Generalisation gap:  5.39%
Total MSE reduction: 99.47%

### Two-Layer KAN (v0.5)  — 2-2-1 architecture
Function: f(x₁, x₂) = sin(π(x₁ + x₂))  — compositional, requires two layers
Dataset:  400 train / 100 test samples, Y normalised to [0,1]
Hyperparameters: gridSize=5, order=3, learningRate=0.0003

Cycle 0 (initial):   MSE ~0.768
Converged at cycle:  58
Final train MSE:     0.032869
Final test  MSE:     0.032812
Generalisation gap:  -0.17%

The negative generalisation gap means test MSE is marginally lower than train MSE —
the model has learned the underlying function, not the training data.

### Two-Layer KAN + Grid Extension (v0.6)
Function: f(x₁, x₂) = sin(π(x₁ + x₂))
Dataset:  400 train / 100 test samples, Y normalised to [0,1]
Grid schedule: 5 → 10 → 20 (automatic extension on convergence)
Hyperparameters: order=3, learningRate=0.0003, convergenceEps=0.01, maxGridSize=20

Observed run:
- Converged on grid=5 at cycle 58, then auto-extended
- Continued training on finer grids and stopped at cycle 81 on grid=20 (max)
- Final train MSE: 0.053622
- Final test MSE: 0.079286
- Generalisation gap: 47.86%

Note: with the current point-interpolation fitting during extension, training remains stable
and continues after refinement, but final generalisation can degrade versus fixed-grid v0.5.

## Architecture Selection Guide

The correct architecture depends on the structure of the function being learned:

| Function type | Example | Recommended architecture |
|---|---|---|
| Additive | sin(πx₁) + cos(πx₂) | Single layer — decomposes into independent univariate functions |
| Compositional | sin(π(x₁ + x₂)) | Two layers — hidden layer learns the composition first |
| Unknown | Real-world data | Try single layer first; add layers only if generalisation gap stays high |

A key property of this architecture: using a more complex model than the function
requires produces a *worse* result, not just a marginal one. The two-layer network
achieved a 17% generalisation gap on the additive function vs 5.39% for single layer.
This is the architecture correctly signalling that it has more capacity than needed.

---

## Quick Start

**Generate datasets:**
```bash
go run ./cmd/gen_single    # data_single.csv  — f(x) = x²,  500 rows
go run ./cmd/gen_two       # data_two_train.csv (400 rows) + data_two_test.csv (100 rows)
                           # f(x₁,x₂) = sin(π(x₁ + x₂))
```

**Train (config-driven, recommended):**
```bash
go run . --config network_config.yaml
```

**Optional CLI overrides:**
```bash
go run . --config network_config.yaml -d data_two_train.csv
go run . --config network_config.yaml -d data_two_train.csv -test data_two_test.csv
```

**Requirements:**
- Go 1.26.1 (per `go.mod`)
- `gopkg.in/yaml.v3` (resolved through `go mod`)

---

## Architecture

The runtime is now **config-first**: topology, spline/training limits, data paths, and output behavior are read from `network_config.yaml` (or another file passed via `--config`).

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

### Two-Layer Architecture (2-2-1)

Layer 1: 2 inputs → 2 hidden nodes (4 spline edges: X[0]→h0, X[0]→h1, X[1]→h0, X[1]→h1)
Layer 2: 2 hidden nodes → 1 output (2 spline edges: h0→out, h1→out)
Total learnable parameters: 6 edges × 8 weights = 48

New places (Phase 3):
       P_H_HiddenPlace     — fan-in sync for hidden nodes (same pattern as P4)
       P_H_VaultPlace      — stores hidden activations for layer-2 backprop
       P_Grad_GradientPlace — holds upstream gradients ∂L/∂h between layer 2 and layer 1 backprop

New transitions (Phase 3):
       T4_Layer1Transition      — layer-1 spline worker, reads from S3, writes to P_H
       T5_Layer2Transition      — layer-2 spline worker, reads from P_H, writes to P4 and P_H_Vault
       T7_Layer2BackpropTransition — computes gradient, updates layer-2 weights, emits GradientToken
       T7_Layer1BackpropTransition — consumes GradientToken, updates layer-1 weights via chain rule

Key new token type:
       GradientToken{TraceID, HiddenIndex, UpstreamGrad float64}
       — carries ∂L/∂h from layer-2 backprop to layer-1 backprop, implementing the chain rule in the CPN model

Phase 4 request type:
       GridExtendRequest{NewGridSize, ReplyTo}
       — sent by main.go to each P_W place to trigger in-place grid refinement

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

## Configuration

Runtime settings are now loaded from `network_config.yaml` via `--config`.

High-level config blocks:
- `blueprint` — identity metadata (`name`, `description`, `version`)
- `network` — layer layout (default `[2, 2, 1]`)
- `splines` — `grid_size`, `order`, `max_grid_size`
- `training` — `learning_rate`, `max_cycles`, `min_cycles`, `convergence_eps`
- `data` — train/test CSV paths
- `output` — result directory, save toggles, filename prefix strategy
- `supervisor` — reserved for future use (currently `enabled: false`)

If the config file is missing or invalid, the engine exits with a configuration error.

### Output Prefix Modes

`output.prefix` controls result naming:
- `default` or empty: uses `blueprint.name`
- `timestamp`: uses `YYYYMMDD_HHMMSS`
- `none`: writes unprefixed files
- any other value: used literally

Examples (with `blueprint.name: kan_221_compositional`):
- `results/kan_221_compositional_mse_history.csv`
- `results/kan_221_compositional_final_weights.json`
- `results/kan_221_compositional_training_config.json`

With `prefix: none`:
- `results/mse_history.csv`
- `results/final_weights.json`
- `results/training_config.json`

### Notebook Visualisation and Prefixes

`notebooks/kan_results_visualizer.ipynb` reads result files from `results/`.

If your config uses prefixed outputs (for example `prefix: default`), either:
- update the notebook input filenames to match your prefix, or
- run with `output.prefix: none` to generate unprefixed files.

The notebook also writes plot images back into `results/`.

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
| `learningRate` | 0.0003 | Scales with `1/n_samples` for stability |
| `convergenceEps` | 0.01 | Stop when improvement < 1% per cycle |
| `minCycles` | 5 | Always run at least this many cycles |
| `maxCycles` | 100 | Hard cap |
| `maxGridSize` | 20 | Phase 4 cap for automatic refinement (5 → 10 → 20) |

These defaults are now sourced from `network_config.yaml` and exported in `training_config.json`.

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
├── config.go                    # YAML config loader/validator and output-prefix resolver
├── network_config.yaml          # Default runtime config (blueprint + training/output settings)
├── core_structures.go           # All token and message types
├── go.mod
├── go.sum
│
├── cmd/
│   ├── gen_single/main.go       # Generates data_single.csv
│   └── gen_two/main.go          # Generates data_two_train.csv + data_two_test.csv
│
├── P1_RawDataPlace.go
├── P2_SmartPlace.go
├── P4_AggregationPlace.go
├── P_H_HiddenPlace.go
├── P_H_VaultPlace.go
├── P_Grad_GradientPlace.go
├── P_Loss_LossPlace.go
├── P_W_SplineWeightPlace.go
├── S3_SmartPlace.go
├── S10_SmartPlace.go
├── T1_LoadCSVTransition.go
├── T2_StamperTransition.go
├── T3_SplitterTransition.go
├── T4_BSplineTransition.go
├── T4_Layer1Transition.go
├── T5_SumTransition.go
├── T5_Layer2Transition.go
├── T6_BackpropTransition.go
├── T7_Layer2BackpropTransition.go
├── T7_Layer1BackpropTransition.go
│
├── docs/
│   ├── KAN-CPN Architecture Document.md
│   ├── CPN Drawing Conventions.md
│   └── diagrams/
│       └── forward_prototype.dot
│
├── notebooks/
│   └── kan_results_visualizer.ipynb
│
└── data/
    ├── data.csv                 # 3-row smoke test
    ├── data_single.csv          # 500 rows, f(x) = x²
       ├── data_two_train.csv       # 400 rows, f(x₁,x₂) = sin(π(x₁ + x₂))
    └── data_two_test.csv        # 100 rows, same function

Runtime outputs are written to `results/` with names controlled by `output.prefix`.
```

---

## Methodology

This project follows the **"antigravity" methodology** — build low and slow, prove one pipe works before adding the next joint.

Each phase is independently runnable and verifiable before the next begins:

- **Phase 1** ✅ — Ingestion pipeline
- **Phase 2** ✅ — Forward + backward pass, single layer, convergence detection, train/test split
- **Phase 3** ✅ — Two-layer KAN (2-2-1), cross-layer gradient propagation, -0.17% generalisation gap
- **Phase 4** ✅ — Grid extension (progressive spline refinement with automatic 5 → 10 → 20 schedule)
- **Phase 5** — Symbolic regression (identify mathematical form of learned functions)

Current experiment workflow:
1. Edit or copy `network_config.yaml` for a named blueprint/hyperparameter set.
2. Run training with `go run . --config <your_config>.yaml`.
3. Review exported metrics/weights in `results/` (respecting the configured prefix).
4. Visualise with `notebooks/kan_results_visualizer.ipynb`.

---

## Background Reading

- Liu et al. (2024) — *KAN: Kolmogorov-Arnold Networks* — the original KAN paper
- Jensen & Kristensen (2009) — *Coloured Petri Nets* — CPN formalism reference
- Hewitt (1973) — *A Universal Modular ACTOR Formalism* — Actor Model foundation

---

## Licence

Private repository — Teradata internal. See `LICENSE` for terms.
