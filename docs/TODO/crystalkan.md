# CrystalKAN: Design Notes
### Progressive Symbolic Crystallisation of Kolmogorov-Arnold Networks

**Status:** Concept / Pre-implementation
**Depends on:** CPN-KAN (the existing engine)
**Last updated:** May 2026

---

## 1. The Core Idea in One Paragraph

CrystalKAN extends CPN-KAN by giving each edge the ability to **change what kind of thing it is** during training. An edge starts as a B-spline and trains normally. The weight place monitors its own update history via a ring buffer and computes a stability score. When the score crosses a threshold — meaning the edge function has stopped meaningfully changing — it fires a token to a new place called P_Crystal. A new transition, T_Crystallise, evaluates whether the stabilised spline can be replaced by a simpler symbolic formula (e.g. a quadratic, a linear function, a sinusoid). If yes, the edge is hot-swapped. The formula parameters can continue to be refined by backpropagation, or the edge can be frozen. The result is a network that progressively compresses and interprets itself as training proceeds.

---

## 2. Why This Is Architecturally Clean

- **No existing transitions are modified.** The crystallisation pathway is new nodes added to the Petri Net, not modifications to existing ones.
- **The edge transitions do one thing — train.** The decision about *what type* of function to use is delegated to a separate actor (T_Crystallise).
- **The weight place already owns the right information.** It sees every weight update, making it the natural home for the stability tracker.
- **The crystallisation pathway is completely off the hot path.** It fires once per edge, asynchronously, while the sample token stream continues uninterrupted.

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
}
```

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

// Fired by T_Crystallise → P_W if substitution is approved
type SubstitutionToken struct {
    EdgeLabel   string
    FormulaType string      // "linear", "quadratic", "cubic", "sinusoidal" etc
    Params      []float64   // initial formula parameters from the regression fit
    Frozen      bool        // if true, backprop reads gradient but does not
                            // update formula parameters
}

// Fired by T_Crystallise → P_W if substitution is rejected
type StabilityRejectToken struct {
    EdgeLabel  string
    ResetClock bool   // if true, reset the stability meter's consecutive run count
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

## 5. Backpropagating Through Formula Parameters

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

## 6. T_Crystallise — Version Roadmap

Start simple. The interface is designed so the policy can be upgraded independently.

| Version | What it does | Complexity |
|---|---|---|
| v1 | Polynomial fit only (degree 1–4), $R^2 > 0.999$ gate | Low — pure Go, no dependencies |
| v2 | Extended formula library: polynomials + sin, exp, log, 1/x | Low-Medium — register candidates, pick simplest fit |
| v3 | Fit quality considers generalisation: hold out 20% of samples | Medium |
| v4 | Learned acceptance policy: T_Crystallise observes which substitutions hold up over subsequent training and adjusts threshold | Hard — paper 3 territory |

**v1 is the right starting point.** Polynomials cover more cases than expected (Taylor expansion argument: any smooth function looks polynomial locally). The interface means v2 is a config change, not an architectural change.

---

## 7. What the Trained Network Looks Like

After training, the network is a Petri Net where each edge transition is labelled with either:

- A **symbolic formula** (e.g. `φ(x) = 0.97x² + 0.02x`) — converged, human-readable, minimal parameters
- A **B-spline** — still plastic, did not meet the crystallisation threshold

The network is partially self-interpreting. Some edges are telling you in plain mathematics what function they have learned. This is directly relevant to:

- **Interpretability requirements** in enterprise analytics (auditable models)
- **Model compression** — a quadratic has 3 parameters vs $G + p$ spline weights
- **Scientific discovery** — if all edges crystallise to known functions, the network has found a symbolic representation of the data-generating process

---

## 8. Open Questions to Resolve Experimentally

1. **Mixed plastic/frozen stability.** When some edges crystallise and others continue training, does the gradient flow to remaining plastic edges destabilise? May require a learning rate schedule that responds to crystallisation events.

2. **Threshold sensitivity.** How sensitive is the system to the choice of $\theta$, $N$, and $k$? Are universal defaults possible or does this need per-dataset tuning?

3. **Premature crystallisation.** Can an edge appear stable locally (in a flat loss region) but crystallise to the wrong formula before the global loss has converged? The $R^2$ gate on T_Crystallise is the first defence, but reversion capability (spline resumption after a bad substitution) may be needed.

4. **Order of crystallisation.** Do early-layer edges tend to crystallise before late-layer ones, or vice versa? Does the order matter for final accuracy?

5. **LUT path interaction.** Should the LUT path also feed into the crystallisation mechanism, or does it run as a permanently separate track? The integer domain makes $R^2$ fitting less straightforward.

---

## 9. Implementation Difficulty Estimate

| Component | Difficulty | Estimated time (part-time) |
|---|---|---|
| Polymorphic edge interface + SplineEdge refactor | Low | 1–2 weeks |
| StabilityMeter ring buffer in P_W | Low | 1 week |
| CrystalToken, P_Crystal, channel wiring | Low | 1 week |
| T_Crystallise v1 (polynomial fit) | Medium | 2–3 weeks |
| Formula backprop registry | Medium | 2–3 weeks |
| Mixed plastic/frozen training stability | Hard | 2–4 months |
| **Total to working prototype** | | **~3 months** |

The first four weeks are low-risk engineering. The hard problem is the mixed training stability — that is where the experimental work lives.

---

## 10. Naming

| Concept | Name |
|---|---|
| The overall system | **CrystalKAN** |
| The mechanism | **Progressive Symbolic Crystallisation** |
| The ring buffer component | **StabilityMeter** |
| The new place | **P_Crystal** |
| The new transition | **T_Crystallise** |
| An edge that has crystallised | **frozen edge** |
| An edge still training | **plastic edge** |

---

## 11. Relationship to CPN-KAN Paper

CPN-KAN (paper 1) establishes the architecture and demonstrates the actor-model execution engine.

CrystalKAN (paper 2) extends it with the polymorphic edge interface and crystallisation mechanism. The key novel claims are:

- Runtime symbolic substitution of stabilised spline edges during training
- The StabilityMeter as a first-class CPN component (a place with internal temporal state)
- Backpropagation through registered symbolic formula types
- A network that progressively compresses and interprets itself

**File the patent covering both before submitting either paper.**

---

## 12. Possible Future Direction (Paper 3)

Once T_Crystallise is a trained policy rather than a rule-based system, the network contains a **meta-learning loop**: it learns how to compress itself. This raises genuinely hard and open questions about the relationship between network topology, symbolic expressivity, and generalisation. Flag this as future work in the CrystalKAN paper but do not attempt to solve it there.

---

*These are working design notes. The experimental results that validate or falsify the core assumptions do not yet exist. Sections 8 and 9 are the ones to revisit first after the CPN-KAN baseline experiments are complete.*
