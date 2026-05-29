# CrystalKAN: Design Notes
### Progressive Symbolic Crystallisation of Kolmogorov-Arnold Networks

**Status:** Concept / Pre-implementation
**Depends on:** CPN-KAN (the existing engine)
**Last updated:** May 2026 (added pruning, node compression via pass-through, batch push-through architecture)

---

## 1. The Core Idea in One Paragraph

CrystalKAN extends CPN-KAN by giving each edge the ability to **change what kind of thing it is** during training. An edge starts as a B-spline and trains normally. The weight place monitors its own update history via a ring buffer and computes a stability score. When the score crosses a threshold — meaning the edge function has stopped meaningfully changing — it fires a token to a new place called P_Crystal. A new transition, T_Crystallise, evaluates whether the stabilised spline can be replaced by a simpler symbolic formula (e.g. a quadratic, a linear function, a sinusoid). If yes, the edge is hot-swapped. The formula parameters can continue to be refined by backpropagation, or the edge can be frozen.

Edges that never stabilise and show persistent randomness are pruned to **pass-through** ($\phi(x) = x$) by a parallel transition T_Prune. When all incoming edges of a hidden node become pass-through, the node is logically transparent — its outgoing edge sees the raw summed inputs directly and can retrain or decrystallise accordingly. This achieves **node compression without any topology rewiring** — purely through the existing substitution token mechanism.

The result is a network that progressively compresses and interprets itself as training proceeds, and can discover a constructive symbolic representation of its own learned function.

---

## 2. Why This Is Architecturally Clean

- **No existing transitions are modified.** The crystallisation pathway is new nodes added to the Petri Net, not modifications to existing ones.
- **The edge transitions do one thing — train.** The decision about *what type* of function to use is delegated to a separate actor (T_Crystallise).
- **The weight place already owns the right information.** It sees every weight update, making it the natural home for the stability tracker.
- **The crystallisation pathway is completely off the hot path.** It fires once per edge, asynchronously, while the sample token stream continues uninterrupted.
- **Batch push-through reduces place complexity, not increases it.** Pushing batches through the whole network simplifies most place actors from map-based vaults to single-slot buffers, because the whole batch moves as one token rather than 256 independent tokens racing through the network.

---

## 3. New Architecture Components

### 3.1 The Polymorphic Edge Interface

All edge types — spline, LUT, quadratic, linear, symbolic — satisfy a single Go interface:

```go
type EdgeBehaviour interface {
    Forward(x float64, weights EdgeWeights) float64
    Backward(x, grad float64, weights EdgeWeights) (EdgeWeights, float64)
    InitWeights(minX, maxX float64) EdgeWeights
}
```

The weight place stores whichever `EdgeWeights` variant the current behaviour requires. The forward and backprop transitions call the interface methods — they never need to know which concrete type is active.

**Concrete implementations:**
| Type | Parameters | Notes |
|---|---|---|
| `SplineEdge` | `[]float64` B-spline weights | Default, existing implementation |
| `LUTEdge` | `[]int32` integer table | Existing implementation |
| `LinearEdge` | `[a, b]` | $\phi(x) = ax + b$ |
| `QuadraticEdge` | `[a, b, c]` | $\phi(x) = ax^2 + bx + c$ |
| `CubicEdge` | `[a, b, c, d]` | $\phi(x) = ax^3 + \ldots$ |
| `SinusoidalEdge` | `[a, b, c]` | $\phi(x) = a\sin(bx + c)$ |
| `ExponentialEdge` | `[a, b]` | $\phi(x) = ae^{bx}$ |
| `PassThroughEdge` | none | $\phi(x) = x$ — pruned, identity function |
| `ZeroEdge` | none | $\phi(x) = 0$ — pruned, contributes nothing |

---

### 3.2 The StabilityMeter (lives inside P_W)

A ring buffer that tracks how much the weight vector is changing per update.

```go
type StabilityMeter struct {
    buffer      []float64  // ring buffer of recent normalised delta norms
    head        int        // current write position
    capacity    int        // ring buffer size N (suggested default: 100)
    filled      bool       // true once buffer has been fully populated once
    stableRuns  int        // consecutive updates below threshold
    fired       bool       // true once crystal token has been sent — fire once only
    updateCount int        // total updates received — used for pruning deadline
}
```

**Randomness score** (computed alongside stability score after buffer is full):

$$R_t = \frac{\text{Var}(S_{t-M:t})}{\text{Mean}(S_{t-M:t}) + \epsilon}$$

High score means high variance relative to mean — the edge is noisy and not converging. Pruning fires when $R_t > \rho$ after `updateCount` exceeds a minimum training budget (e.g. half total expected updates). This prevents premature pruning of edges that are still in early noisy training.

**Mutual exclusion:** An edge cannot fire to both P_Crystal and P_Prune. Once `fired = true` for either pathway, the other is suppressed.

**The stability score** (computed on every weight update):

$$S_t = \frac{\|w_t - w_{t-1}\|_2}{\|w_t\|_2 + \epsilon}$$

Scale-invariant — the same threshold $\theta$ works regardless of weight magnitude.

**Firing condition:** $S_t < \theta$ for $k$ consecutive updates.

**Suggested defaults:**
- Ring buffer size $N = 100$
- Consecutive stable runs $k = 20$
- Threshold $\theta = 0.001$
- All three exposed as YAML hyperparameters, tunable per edge

**Important guard:** Reset `stableRuns` to zero (but do not wipe the buffer) when a `GridExtendRequest` arrives. Grid extension changes the weight dimension, making the delta norm meaningless for one cycle. Failure to do this will cause false crystallisation immediately after a grid extension.

---

### 3.3 New Token Types

```go
// Fired by P_W → P_Crystal when stability threshold is met
type CrystalToken struct {
    EdgeLabel      string
    FeatureID      int
    StabilityScore float64
    SplineSamples  []SamplePoint  // N evenly spaced (x, φ(x)) pairs sampled
                                  // from the converged spline
    FinalWeights   SplineWeights  // snapshot of the converged weight vector
}

// Fired by P_W → P_Prune when randomness threshold is met
type PruneToken struct {
    EdgeLabel       string
    FeatureID       int
    RandomnessScore float64
    UpdateCount     int     // how many updates the edge has seen
}

// Fired by T_Crystallise → P_W if substitution is approved
// Also fired by T_Prune → P_W with FormulaType = "passthrough" or "zero"
type SubstitutionToken struct {
    EdgeLabel   string
    FormulaType string      // "linear", "quadratic", "cubic", "sinusoidal",
                            // "passthrough", "zero"
    Params      []float64   // initial formula parameters from the regression fit
                            // empty for passthrough and zero
    Frozen      bool        // if true, backprop reads gradient but does not
                            // update formula parameters
}

// Fired by T_Crystallise → P_W if substitution is rejected
type StabilityRejectToken struct {
    EdgeLabel  string
    ResetClock bool   // if true, reset the stability meter's consecutive run count
}

// Fired by P_W → downstream P_H when this edge changes type
// P_H forwards to its outgoing P_W actors so they can evaluate decrystallisation
type EdgeStateChangeToken struct {
    EdgeLabel   string
    NewType     string   // what the edge just became
    NodeLabel   string   // which hidden node to notify
}

// Fired by P_H → outgoing P_W actors when all incoming edges are pass-through
// Tells a crystallised outgoing edge to revert to plastic spline for retraining
type DecrystalliseToken struct {
    EdgeLabel  string
    Reason     string  // "inputs_changed", "all_inputs_passthrough"
}

// A single (x, y) sample point for formula fitting
type SamplePoint struct {
    X float64
    Y float64
}
```

---

### 3.4 New Places and Transitions

**P_Crystal** — holds `CrystalToken`s from stabilised weight places, one per edge, queued for evaluation by T_Crystallise. Standard actor pattern with vault indexed by `EdgeLabel`.

**T_Crystallise** — the policy engine. Consumes a `CrystalToken`, attempts formula fitting, sends either a `SubstitutionToken` or a `StabilityRejectToken` back to the relevant P_W.

**P_Prune** — holds `PruneToken`s from random/non-converging weight places, queued for evaluation by T_Prune. Mirror of P_Crystal.

**T_Prune** — the pruning policy engine. Consumes a `PruneToken`, evaluates whether the global loss trend warrants pruning, and sends a `SubstitutionToken` with `FormulaType = "passthrough"` (or `"zero"`) back to the relevant P_W. Also fires an `EdgeStateChangeToken` so downstream nodes are notified.

---

## 4. The Crystallisation Flow Step by Step

```
1. P_W receives WeightUpdateRequest
      → writes new weights
      → computes normalised delta norm S_t
      → pushes S_t into ring buffer (overwrites oldest entry)
      → if buffer full:
            → if S_t < θ: stableRuns++
                  → if stableRuns >= k AND NOT fired:
                        → sample spline at n evenly spaced points
                        → fire CrystalToken → P_Crystal
                        → set fired = true (never fire again for this edge)
            → else: stableRuns = 0

2. P_Crystal holds the CrystalToken

3. T_Crystallise consumes the token
      → attempts polynomial fits: degree 1, 2, 3, 4 in order
      → keeps lowest degree where R² > 0.999 against SplineSamples
      → if fit found:
            → fire SubstitutionToken → P_W (with FormulaType and Params)
      → else:
            → fire StabilityRejectToken → P_W (ResetClock = true)

4. P_W receives SubstitutionToken
      → replaces internal EdgeBehaviour with the new formula type
      → sets initial formula Params from the token
      → sets Frozen flag

   OR

   P_W receives StabilityRejectToken
      → resets stableRuns = 0
      → sets fired = false (allows future re-triggering)
      → spline continues training normally
```

---

## 5. The Pruning Flow Step by Step

```
1. P_W receives WeightUpdateRequest
      → computes randomness score R_t alongside stability score
      → if updateCount > minimumBudget AND R_t > ρ AND NOT fired:
            → fire PruneToken → P_Prune
            → set fired = true

2. P_Prune holds the PruneToken

3. T_Prune consumes the token
      → optionally checks global loss trend as a guard
      → fires SubstitutionToken (FormulaType = "passthrough") → P_W
      → fires EdgeStateChangeToken → downstream P_H

4. P_W receives SubstitutionToken ("passthrough")
      → replaces EdgeBehaviour with PassThroughEdge
      → φ(x) = x from this point forward
      → backprop gradient passes through unchanged (∂φ/∂x = 1)
      → no parameter updates ever again

5. P_H receives EdgeStateChangeToken
      → checks whether ALL incoming edges are now pass-through
      → if yes: fires DecrystalliseToken → each outgoing P_W
      → if no: records state change, waits for remaining edges
```

---

## 6. Node Compression via Pass-Through

### The Key Insight

Node compression requires no topology rewiring. When all incoming edges to a hidden node $h_j$ are set to pass-through, the node becomes logically transparent:

$$h_j = \sum_i \phi_i(x_i) = \sum_i x_i$$

The hidden node is still there topologically — the place, goroutine, and channels all exist — but it is computationally equivalent to a pure summation of raw inputs. The outgoing edge then operates directly on the original feature values.

### Two Compression Paths

**Path A — Compose then compress (structured learning)**
```
1. All incoming edges crystallise to formulas {φ_i}
2. Outgoing edge crystallises to ψ
3. T_Crystallise detects all-incoming-crystallised condition
4. Attempts symbolic composition: ψ(Σᵢ φᵢ(xᵢ))
5. If tractable (outgoing edge is linear, or all inputs univariate):
      → places composed formula on outgoing edge
      → sends SubstitutionToken("passthrough") to all incoming edges
      → hidden node is now transparent
6. If not tractable:
      → logs the full symbolic expression for interpretability
      → leaves topology unchanged
      → marks node as "symbolically characterised"
```

**Path B — Prune then relearn (noisy inputs)**
```
1. All incoming edges are pruned to pass-through (none were learning)
2. P_H detects all-incoming-passthrough condition
3. Fires DecrystalliseToken to outgoing P_W
4. Outgoing edge reverts from crystallised formula to plastic spline
5. Spline retrains on the simpler raw summed inputs
6. May re-crystallise later to a cleaner formula
```

### Symbolic Composition Tractability

| Outgoing edge | Incoming edges | Compressible? | Result |
|---|---|---|---|
| Linear $ah+b$ | Any crystallised | Always | $\sum_i a\phi_i(x_i) + b$ — univariate per input |
| Polynomial degree $n$ | Single active input | Yes | Univariate composition |
| Polynomial | Multiple polynomial | Partial | May produce cross terms — log only |
| Nonlinear | Multiple nonlinear | No | Log symbolic expression, keep topology |

### The DecrystalliseToken Flow

When P_H fires `DecrystalliseToken` to an outgoing edge that has already crystallised:

```
P_W receives DecrystalliseToken
    → if current EdgeBehaviour is a formula:
          → revert to SplineEdge with fresh initialisation
          → reset StabilityMeter (clear buffer, reset counters, fired = false)
          → log: "edge X decrystallised — inputs changed"
    → if current EdgeBehaviour is plastic spline:
          → no action needed, already retraining
```

### Connection to the KAT Theorem

When all edges in a fully tractable network crystallise and compress, the result is an explicit constructive realisation of the Kolmogorov-Arnold representation:

$$f(x_1, \ldots, x_n) = \sum_q \Psi_q\!\left(\sum_i \phi_{q,i}(x_i)\right)$$

where every $\Psi_q$ and $\phi_{q,i}$ is a named symbolic formula. The network has discovered the KAT decomposition of its own learned function from data, without human intervention. This is the headline result of paper 2.

---

## 7. Backpropagating Through Formula Parameters

For any parametric formula the chain rule applies directly. The `Backward()` method returns two things: the gradient with respect to each formula parameter (for the weight update) and the gradient with respect to $x$ (to pass upstream).

**Quadratic** $\phi(x) = ax^2 + bx + c$:

$$\frac{\partial \phi}{\partial a} = x^2, \quad
\frac{\partial \phi}{\partial b} = x, \quad
\frac{\partial \phi}{\partial c} = 1, \quad
\frac{\partial \phi}{\partial x} = 2ax + b$$

**Linear** $\phi(x) = ax + b$:

$$\frac{\partial \phi}{\partial a} = x, \quad
\frac{\partial \phi}{\partial b} = 1, \quad
\frac{\partial \phi}{\partial x} = a$$

**Sinusoidal** $\phi(x) = a\sin(bx + c)$:

$$\frac{\partial \phi}{\partial a} = \sin(bx+c), \quad
\frac{\partial \phi}{\partial b} = ax\cos(bx+c), \quad
\frac{\partial \phi}{\partial c} = a\cos(bx+c), \quad
\frac{\partial \phi}{\partial x} = ab\cos(bx+c)$$

Each formula type registers its `Forward` and `Backward` functions together as a pair at startup. The backprop transition calls `Backward()` and gets both gradients in one call — no changes to the backprop transition logic are needed.

**The `Frozen` flag:** If `Frozen = true`, the backprop transition reads `dX` (to pass upstream) but discards `dParams` (does not update the formula). Useful when you want the formula locked as a human-readable symbolic expression but the upstream gradient chain must continue.

---

## 8. T_Crystallise — Version Roadmap

Start simple. The interface is designed so the policy can be upgraded independently.

| Version | What it does | Complexity |
|---|---|---|
| v1 | Polynomial fit only (degree 1–4), $R^2 > 0.999$ gate | Low — pure Go, no dependencies |
| v2 | Extended formula library: polynomials + sin, exp, log, 1/x | Low-Medium — register candidates, pick simplest fit |
| v3 | Fit quality considers generalisation: hold out 20% of samples | Medium |
| v4 | Learned acceptance policy: T_Crystallise observes which substitutions hold up over subsequent training and adjusts threshold | Hard — paper 3 territory |

**v1 is the right starting point.** Polynomials cover more cases than expected (Taylor expansion argument: any smooth function looks polynomial locally). The interface means v2 is a config change, not an architectural change.

---

## 9. What the Trained Network Looks Like

After training, the network is a Petri Net where each edge transition is labelled with either:

- A **symbolic formula** (e.g. `φ(x) = 0.97x² + 0.02x`) — converged, human-readable, minimal parameters
- A **B-spline** — still plastic, did not meet the crystallisation threshold

The network is partially self-interpreting. Some edges are telling you in plain mathematics what function they have learned. This is directly relevant to:

- **Interpretability requirements** in enterprise analytics (auditable models)
- **Model compression** — a quadratic has 3 parameters vs $G + p$ spline weights
- **Scientific discovery** — if all edges crystallise to known functions, the network has found a symbolic representation of the data-generating process

---

## 10. Open Questions to Resolve Experimentally

1. **Mixed plastic/frozen stability.** When some edges crystallise and others continue training, does the gradient flow to remaining plastic edges destabilise? May require a learning rate schedule that responds to crystallisation events.

2. **Threshold sensitivity.** How sensitive is the system to the choice of $\theta$, $N$, $k$, and $\rho$? Are universal defaults possible or does this need per-dataset tuning?

3. **Premature crystallisation.** Can an edge appear stable locally (in a flat loss region) but crystallise to the wrong formula before the global loss has converged? The $R^2$ gate on T_Crystallise is the first defence, but reversion via `DecrystalliseToken` provides a recovery path.

4. **Order of crystallisation.** Do early-layer edges tend to crystallise before late-layer ones, or vice versa? Does the order matter for final accuracy?

5. **LUT path interaction.** Should the LUT path also feed into the crystallisation mechanism, or does it run as a permanently separate track? The integer domain makes $R^2$ fitting less straightforward.

6. **Relearning after decrystallisation.** When an outgoing edge decrystallises because its inputs changed to pass-through, does retraining on raw summed inputs recover equivalent or better performance than the original crystallised sub-graph?

7. **Fan-in compensation after pruning.** If multiple incoming edges to one hidden node are pruned to pass-through, the effective input character changes. Does the remaining outgoing edge overfit to compensate, and does the decrystallise-and-retrain path resolve this cleanly?

8. **Composition cross terms.** When T_Crystallise detects a non-tractable composition (cross terms appear), is logging the symbolic expression sufficient or does the paper need an alternative compression strategy for this case?

---

## 11. Implementation Difficulty Estimate

| Component | Difficulty | Estimated time (part-time) |
|---|---|---|
| Polymorphic edge interface + SplineEdge refactor | Low | 1–2 weeks |
| PassThroughEdge + ZeroEdge implementations | Low | 2–3 days |
| StabilityMeter ring buffer + randomness score in P_W | Low | 1 week |
| CrystalToken, P_Crystal, channel wiring | Low | 1 week |
| PruneToken, P_Prune, T_Prune, EdgeStateChangeToken | Low-Medium | 1–2 weeks |
| DecrystalliseToken + P_H state tracking | Medium | 1–2 weeks |
| T_Crystallise v1 (polynomial fit) | Medium | 2–3 weeks |
| Formula backprop registry | Medium | 2–3 weeks |
| Symbolic composition in T_Crystallise (Path A) | Medium | 2–3 weeks |
| **Batch push-through — new token types** | Low | 3–5 days |
| **Batch push-through — T2, T3, S3** | Low | 3–5 days |
| **Batch push-through — ForwardEdgeTransition** | Low | 3–5 days |
| **Batch push-through — P_H, P4, P_Loss** | Low-Medium | 1 week |
| **Batch push-through — BackpropEdgeTransition, P_Grad** | Low-Medium | 1 week |
| Mixed plastic/frozen training stability | Hard | 2–4 months |
| **Total to working prototype with batch path** | | **~3–4 months** |

The batch push-through work is low-risk and high-reward — approximately three weeks of focused engineering that closes most of the performance gap with PyTorch. It should be built before the CrystalKAN crystallisation mechanism, not after, because the batch path simplifies the place implementations that CrystalKAN builds on top of.

---

## 12. Naming

| Concept | Name |
|---|---|
| The overall system | **CrystalKAN** |
| The mechanism | **Progressive Symbolic Crystallisation** |
| The ring buffer component | **StabilityMeter** |
| Crystallisation place | **P_Crystal** |
| Crystallisation transition | **T_Crystallise** |
| Pruning place | **P_Prune** |
| Pruning transition | **T_Prune** |
| An edge that has crystallised | **frozen edge** |
| An edge still training | **plastic edge** |
| An edge set to $\phi(x)=x$ | **pass-through edge** |
| An edge set to $\phi(x)=0$ | **zero edge** |
| A node whose inputs are all pass-through | **transparent node** |
| A node whose symbolic expression is known | **characterised node** |

---

## 13. Relationship to CPN-KAN Paper

CPN-KAN (paper 1) establishes the architecture and demonstrates the actor-model execution engine.

CrystalKAN (paper 2) extends it with the polymorphic edge interface, crystallisation, pruning, and node compression. The key novel claims are:

- Runtime symbolic substitution of stabilised spline edges during training
- Pass-through pruning of non-converging edges via the same substitution mechanism
- Node compression without topology rewiring — purely through edge state transitions
- The StabilityMeter as a first-class CPN component with temporal internal state
- Backpropagation through registered symbolic formula types
- Constructive discovery of the KAT decomposition of the learned function
- A network that progressively compresses and interprets itself

**File the patent covering both CPN-KAN and CrystalKAN before submitting either paper.**

---

## 14. Future Direction — Paper 3: CompressKAN

Once T_Crystallise is a trained policy rather than a rule-based system, the network contains a **meta-learning loop**: it learns how to compress itself. The pruning and compression decisions become learnable rather than threshold-based. This raises genuinely open questions about the relationship between network topology, symbolic expressivity, and generalisation.

**Core paper 3 claim:** The crystallisation and pruning thresholds ($\theta$, $\rho$, $k$) are themselves learned parameters, updated based on observed outcomes — whether substituted edges continued to perform well or needed to revert. T_Crystallise transitions from a rule-based policy to a trained classifier.

**Dependency on paper 2:** Requires CrystalKAN's crystallisation and pruning mechanisms to be validated and stable first. Paper 3 cannot be written without paper 2's experimental baseline.

Flag as future work in the CrystalKAN paper. Do not attempt to implement before paper 2 experiments are complete.

---

## 15. Future Direction — Paper 4: HierKAN

**The core idea:** Replace the fixed summation at each hidden node with a small learned aggregation network — a MiniNet — that learns *how* to combine its incoming edge activations rather than simply summing them.

### What changes

Currently P_H computes a hardwired sum:

$$h_j = \sum_i \phi_i(x_i)$$

Under HierKAN, P_H runs a learned aggregation:

$$h_j = \text{MiniNet}_j\!\left(\phi_1(x_1),\ \phi_2(x_2),\ \ldots,\ \phi_n(x_n)\right)$$

The MiniNet can learn weighted sums, multiplicative interactions, gating, attention — any aggregation rule expressible by a small neural network.

### MiniNet variants (in increasing complexity)

| Variant | Form | What it can learn |
|---|---|---|
| Weighted sum | $\sum_i w_i \phi_i$ | Differential feature importance |
| Single hidden layer MLP | $W_2 \cdot \text{ReLU}(W_1 \boldsymbol{\phi} + b_1) + b_2$ | Nonlinear interactions |
| Gating | $\sum_i \sigma(g_i) \cdot \phi_i$ | Input suppression / amplification |
| Attention | $\sum_i \alpha_i(\boldsymbol{\phi}) \cdot \phi_i$ | Dynamic input weighting |
| Recursive KAN | Mini KAN inside each node | Self-similar hierarchical structure |

### CPN implementation

MiniNet weights live in a new place **P_N** (Node Weight Place), mirroring P_W for edge weights. P_H reads a snapshot from P_N for the forward pass. A new **BackpropNodeTransition** updates P_N after each sample — the same actor pattern as BackpropEdgeTransition.

```go
type NodeWeights struct {
    W1     [][]float64   // input → hidden layer weights
    B1     []float64     // hidden layer biases
    W2     []float64     // hidden → output weights
    B2     float64       // output bias
    Kind   string        // "mlp", "gated", "attention", "kan"
}
```

The backward pass computes $\partial h_j / \partial \phi_i$ through the MiniNet and passes it back as the upstream gradient into each incoming edge's backprop transition. The gradient token protocol is unchanged — only the value carried by `UpstreamGrad` changes.

### CrystalKAN interaction

P_N gets its own StabilityMeter. When the MiniNet aggregation function stabilises, it fires a token to a new place **P_NodeCrystal**. A new transition **T_NodeCrystallise** attempts to identify what symbolic aggregation rule the MiniNet has converged to:

- If it recovers $\sum_i \phi_i$ — the node did not need to be a MiniNet. Simplify back to standard P_H summation.
- If it recovers $\sum_i w_i \phi_i$ — the node learned differential feature weighting. Freeze the weights.
- If it recovers a product or other closed form — the node discovered a genuine nonlinear interaction.

This extends the CrystalKAN crystallisation mechanism from edges to nodes, completing the two-level hierarchy.

### Why paper 4 and not earlier

Paper 4 depends on paper 3 for two reasons:

1. **Experimental baseline.** The HierKAN claim — that learned aggregation finds richer structure than fixed summation — requires a comparison where fixed-sum nodes have already been shown to crystallise and compress cleanly. Paper 3 establishes that baseline.

2. **Infrastructure reuse.** P_N is the node-level mirror of P_W. The crystallisation, pruning, and compression mechanisms proven in papers 2 and 3 instantiate directly at the node level. Building P_N before P_W's behaviour is proven and stable adds unnecessary risk.

### Core experiment for paper 4

Ablation study across three node types on datasets with known multiplicative feature interactions:

| Node type | Architecture | Expected result |
|---|---|---|
| Fixed sum (standard KAN) | $h = \sum_i \phi_i$ | Cannot discover multiplicative structure |
| MiniNet MLP | $h = \text{MLP}(\boldsymbol{\phi})$ | Discovers interactions, higher parameter count |
| Recursive KAN node | $h = \text{KAN}(\boldsymbol{\phi})$ | Discovers interactions, crystallises to symbolic form |

The headline result is whether T_NodeCrystallise can identify the interaction term symbolically — and whether the recursive KAN node converges to the same formula as the ground truth data-generating process.

### Naming candidates

| Name | Notes |
|---|---|
| **HierKAN** | Hierarchical KAN — clean, descriptive |
| **NestedKAN** | Emphasises the recursive structure |
| **CrystalHierKAN** | Full system name — unwieldy, avoid |
| **NodeKAN** | Too generic |

**HierKAN** is the recommendation. Short, accurate, no prior use in the literature.

### Open questions specific to paper 4

1. Does a recursive KAN node (KAN inside a KAN) converge faster or slower than an MLP node on the same task?
2. Does T_NodeCrystallise recover the correct aggregation formula reliably, or does the MiniNet find numerically equivalent but symbolically unrecognisable forms?
3. Is there a depth at which the hierarchy stops being useful — diminishing returns on learned aggregation beyond two levels?
4. Can the full two-level system (edge crystallisation + node crystallisation) recover the exact symbolic form of a known multivariate function from data alone?

---

## 16. Batch Push-Through Architecture

### The Problem with the Current Batching Design

T2 currently batches ingestion but fans out individual scalar `Envelope` tokens immediately after stamping. From S2 onwards every place, transition, and actor processes **one sample at a time**. This means:

- P_W is read and written once per sample per edge — 256 round-trips per batch per edge
- Every channel send carries a single scalar value
- Weight snapshots are read, used once, and discarded — no cache reuse
- The actor model overhead (goroutine scheduling, channel buffering) is paid per sample, not per batch

The batching dissolves at the T2 boundary and provides no benefit to the compute-intensive parts of the network.

### The Fix — Push the Batch Through the Whole Network

Batches stay intact from T2 all the way through to the final weight update. Every place, transition, and actor operates on `BatchEnvelope` tokens. The scalar token protocol is retained as a parallel path for debugging and online learning but is not the primary training path.

---

### New Core Token Types

```go
// Replaces Envelope throughout the batch path
type BatchEnvelope struct {
    BatchID  uint64       // uniquely identifies this batch
    TraceIDs []uint64     // individual sample identities preserved for debugging
    X        [][]float64  // [batchSize][featuresOrActivations]
    Y        []float64    // [batchSize] targets
}

// Replaces ErrorToken in the batch path
type BatchErrorToken struct {
    BatchID uint64
    Errors  []float64    // [batchSize] one error per sample
}

// Replaces GradientToken in the batch path
type BatchGradientToken struct {
    BatchID     uint64
    HiddenIndex int
    Grads       []float64  // [batchSize] one gradient per sample
}
```

TraceIDs are preserved inside `BatchEnvelope` so individual sample identity is not lost. This matters for the StabilityMeter, for debugging, and for any future online learning scenario.

---

### What Changes at Each Layer

**T2 — Stamper**
Stamps a range of TraceIDs for the whole batch and emits one `BatchEnvelope` into P2. No fan-out. One channel send per batch instead of batchSize sends.

**P2 — Smart Place**
Becomes a thin pass-through buffer. Per-TraceID vaulting is unnecessary — the whole batch moves as one token. Simplifies to a single-slot buffer indexed by BatchID.

**T3 — Splitter**
Splits one `BatchEnvelope` into per-feature `BatchEnvelope` tokens. One output token per feature carrying all batchSize values for that feature.

```go
for i := range numFeatures {
    s3Ingresses[i] <- BatchEnvelope{
        BatchID:  batch.BatchID,
        TraceIDs: batch.TraceIDs,
        X:        extractFeature(batch.X, i),  // [batchSize] values for feature i
        Y:        batch.Y,
    }
}
// numFeatures sends total, not batchSize × numFeatures
```

**S3 — Feature Vault**
Vaults one `BatchEnvelope` per batch per feature. The numConsumers read-count logic is identical — the batch token is read by however many downstream edge workers need it.

**ForwardEdgeTransition — the critical win**
One P_W read per batch. Spline evaluated across all batchSize samples in a tight loop. One channel send downstream.

```go
// One round-trip to S3
// One round-trip to P_W  ← weight snapshot stays hot for entire loop
batchIn := <-srcInbox
sw := <-pwInbox

phiVals := make([]float64, len(batchIn.TraceIDs))
for i, x := range batchIn.X {
    phiVals[i] = EvaluateSpline(x[0], sw.Weights, sw.Grid, sw.Order)
}

// One send downstream
dstIngress <- BatchEnvelope{
    BatchID:        batchIn.BatchID,
    TraceIDs:       batchIn.TraceIDs,
    FeatureIndices: []int{t.fromIndex},
    X:              phiVals,
    Y:              batchIn.Y,
}
```

**P_H — Hidden Place**
Accumulates per-feature `BatchEnvelope` tokens. When all numInputs batch tokens arrive, sums element-wise across the batch and emits one `BatchEnvelope` of hidden activations.

```go
// When all feature batches arrived:
hBatch := make([]float64, batchSize)
for f := range numInputs {
    for i := range batchSize {
        hBatch[i] += contributions[f][i]
    }
}
```

**P_H_Vault**
Stores one `BatchEnvelope` per batch per hidden node instead of batchSize individual entries. Memory churn drops by factor of batchSize.

**P4 — Aggregation**
Same fan-in logic operating on `BatchEnvelope` tokens. One assembled `BatchAggregatedToken` per batch when all features arrive.

**P_Loss**
Stores one `BatchErrorToken` per batch carrying all batchSize error values. One vault entry instead of batchSize entries.

**BackpropEdgeTransition — second critical win**
One P_W read, gradient accumulated across all batchSize samples, one P_W write.

```go
// One round-trip to P_Loss or P_Grad
// One round-trip to basis source (S10 or P_H_Vault)
// One round-trip to P_W

newWeights := make([]float64, numBasis)
copy(newWeights, sw.Weights)

for s := range batchSize {
    x := basisBatch.X[s][b.inputIndex]
    errVal := errorBatch.Errors[s]
    for i := range numBasis {
        bv := basisFunction(i, b.order, x, sw.Grid)
        newWeights[i] += 2 * b.learningRate * errVal * bv
    }
}

// One write to P_W per batch
pwUpdates <- WeightUpdateRequest{NewWeights: newWeights, ReplyTo: ackInbox}
```

**P_Grad**
Accumulates `BatchGradientToken` contributions. Fan-in logic is identical — wait for numInputs batch contributions, sum element-wise, release.

---

### Performance Impact

| Metric | Scalar path | Batch path (batchSize=256) | Improvement |
|---|---|---|---|
| P_W reads per edge per epoch | numSamples | numBatches | 256× |
| P_W writes per edge per epoch | numSamples | numBatches | 256× |
| Channel sends total | numSamples × numEdges × 2 | numBatches × numEdges × 2 | 256× |
| Weight snapshot cache reuse | None — read once per sample | Full batch — read once per 256 samples | 256× |
| Vault entries in P_H at peak | numSamples in-flight | numBatches in-flight | 256× |
| Spline evaluations | unchanged | unchanged | 1× |

The channel overhead and P_W access pattern are the two dominant costs in the scalar path. Both drop by a factor of batchSize. Spline evaluation cost is unchanged — it is still a scalar loop — but the amortised overhead per evaluation drops dramatically.

---

### Places Protocol Simplification

The per-TraceID vaulting logic in P2, S3, P_H, P_H_Vault, P_Loss, and P_Grad was partly compensating for the complexity of tracking individual samples arriving out of order from concurrent goroutines. With batch push-through, the whole batch moves together through each stage. Most places simplify from a `map[uint64]token` vault to a **single-slot buffer** indexed by BatchID:

```go
// Before — map keyed by TraceID, complex pending request queues
vault := make(map[uint64]Envelope)
pending := make(map[uint64][]TokenRequest)

// After — single active batch slot per place
var currentBatch *BatchEnvelope
var pendingRequest *BatchTokenRequest
```

This is a significant reduction in per-place complexity. Fewer allocations, no map lookups on the hot path, simpler shutdown logic.

---

### Dual-Path Architecture

Do not replace the scalar path — retain it alongside the batch path. They share:
- The `EdgeBehaviour` interface and formula registry (CrystalKAN)
- The `P_W` weight place actor (both paths read and write via the same channel protocol)
- The `StabilityMeter` inside P_W (batch updates count as one tick, not batchSize ticks)

The scalar path remains useful for:
- Debugging individual samples through the network
- Online learning scenarios where samples arrive one at a time
- Validating that the batch path produces identical results to the scalar path

**StabilityMeter adjustment for batch training:** The ring buffer tracks one delta norm per weight update. With batch training, one weight update represents batchSize samples. The ring buffer capacity $N$ should be interpreted in batches. A window of $N=100$ batches at batchSize=256 covers 25,600 samples — a reasonable stability window. No other changes to the CrystalKAN design are needed.

---

### Implementation Order

Build the batch path as a clean parallel implementation:

1. Define `BatchEnvelope`, `BatchErrorToken`, `BatchGradientToken` types
2. Batch-aware T2 (already mostly done — remove the fan-out)
3. Batch-aware T3 (per-feature split only)
4. Batch-aware S3 (single-slot buffer)
5. Batch-aware ForwardEdgeTransition (tight evaluation loop)
6. Batch-aware P_H (element-wise fan-in sum)
7. Batch-aware P4, P_Loss
8. Batch-aware BackpropEdgeTransition (accumulated gradient loop)
9. Batch-aware P_Grad

Each step is independently testable by comparing output against the scalar path on the same data.

---

## 17. Full Research Programme Summary

| Paper | Name | Core claim | Depends on |
|---|---|---|---|
| 1 | **CPN-KAN** | CPN as neural execution substrate | — |
| 2 | **CrystalKAN** | Edges change type at runtime via token protocol | Paper 1 |
| 3 | **CompressKAN** | Crystallisation policy is itself learned | Paper 2 |
| 4 | **HierKAN** | Nodes replaced by learned aggregators, also crystallise | Papers 2 + 3 |

Each paper is self-contained and publishable independently. Each one makes the next one possible. The full programme, if completed, produces a neural architecture that discovers its own symbolic structure at both the edge and node level — a constructive, runtime realisation of the Kolmogorov-Arnold representation theorem.

**File patents covering the full programme before submitting paper 1.**

---

*These are working design notes. The experimental results that validate or falsify the core assumptions do not yet exist. Section 10 (open questions) and Section 11 (difficulty estimate) are the ones to revisit first after the CPN-KAN baseline experiments are complete.*

*Recommended implementation order: (1) batch push-through — closes the performance gap with PyTorch and simplifies all downstream places; (2) PassThroughEdge and the pruning path — validates the polymorphic interface; (3) T_Crystallise v1 — polynomial fit only; (4) formula backprop registry; (5) mixed training stability experiments.*