# CPN-KAN: A Concurrent Actor-Model Execution Engine for Kolmogorov-Arnold Networks via Colored Petri Nets

**[DRAFT — NOT FOR SUBMISSION. Experimental results are placeholders pending training runs.]**

---

**Authors:** [Author Names]
**Affiliation:** [Teradata Corporation / Advanced Research]
**Contact:** [email]

**arXiv categories:** cs.NE (primary), cs.DC, cs.PL

---

## Abstract

We present CPN-KAN, a neural network execution engine that embeds Kolmogorov-Arnold Networks (KANs) into a Colored Petri Net (CPN) substrate, implemented as a fully concurrent actor-model system in Go. Unlike existing KAN implementations, which treat the network as a monolithic computational graph evaluated by an autograd framework, CPN-KAN represents each learnable spline function as a stateless transition worker that reads from and writes to an independent weight-place actor via typed channel messages. Gradient state is propagated as explicit typed tokens through dedicated gradient-place actors, mirroring the forward token protocol and eliminating shared mutable state across the entire training loop. We further introduce a native fixed-point integer training path in which lookup table (LUT) entries are the primary learnable parameters, updated directly via a Gaussian neighbourhood rule without a floating-point training phase — a design distinct from prior LUT-KAN work that treats LUTs solely as post-training inference artefacts. We evaluate nine weight initialisation strategies across 21 benchmark functions spanning polynomial, trigonometric, rational, compositional, and domain-specific function families, and demonstrate that initialisation choice measurably affects both convergence speed and final accuracy. To our knowledge, this is the first work to use a Colored Petri Net as a neural network execution substrate with learnable parameterised transition functions.

---

## 1. Introduction

The Kolmogorov-Arnold Network (KAN) [Liu et al., 2024] rekindled interest in placing learnable activation functions on the *edges* of a neural network rather than on its nodes, grounding the architecture in the Kolmogorov-Arnold representation theorem. KANs have since been extended to graph-structured data [Kiamari et al., 2024], convolutional settings [Ferdaus et al., 2024], and hardware deployment via lookup table compilation [Hoang et al., 2026; arXiv:2601.03332, 2026]. In all of these extensions the execution model remains unchanged: a monolithic differentiable computation graph, evaluated by an autograd engine, with learnable parameters stored as tensors in shared memory.

Separately, the Colored Petri Net (CPN) formalism [Jensen, 1992] provides a mathematically rigorous model for concurrent, distributed systems in which typed tokens flow through places and are consumed and produced by transitions. CPNs have been applied extensively to workflow verification, protocol analysis, and manufacturing scheduling [Li et al., 2026], but have not previously been used as an execution substrate for trainable neural computation.

We observe that these two bodies of work address complementary problems. KANs provide a theoretically motivated neural architecture with learnable edge functions. CPNs provide a concurrency model with precise token-routing semantics, actor-style isolation of state, and natural support for fan-in synchronisation. Combining them yields an architecture with several properties that neither field has addressed in isolation:

- **Stateless transition workers.** Each KAN edge is a goroutine that holds no parameters. Its spline weights live in a dedicated weight-place actor, preventing data races without locks.
- **Explicit gradient tokens.** The backward pass uses the same typed token-routing protocol as the forward pass, making the gradient data flow inspectable and independently debuggable.
- **Native integer training.** A parallel LUT path trains entirely in fixed-point integer space, enabling deployment on hardware without floating-point units.
- **Live grid refinement.** Spline grids can be extended or reduced mid-training via a non-disruptive weight migration protocol, supporting continuous retraining on streaming data.
- **Deterministic execution.** The FIFO token-ordering semantics of the CPN execution model produce bit-reproducible training results across repeated runs with identical configuration, a property not achievable in scheduler-dependent concurrent training systems.

This paper makes the following contributions:

1. **The CPN-KAN architecture:** a formal mapping from KAN computation graphs to CPN place/transition/token structures, with learnable B-spline functions on transitions and per-sample token identity propagated through both forward and backward passes.
2. **Pluggable fan-in aggregation:** a generic typed transition (`FanInAggregator`) that accumulates per-feature contributions into hidden-node activations, parameterised by a pluggable `AggregationStrategy` interface enabling sum, product, mean, and domain-specific aggregation rules without altering the network topology.
3. **A native integer LUT training path**, distinguished from prior post-training LUT compilation work, enabling neural network training on hardware without floating-point units.
4. **A live grid extension and reduction mechanism**, compatible with online model refinement on streaming data.
5. **Empirical evaluation of nine initialisation strategies** across 21 benchmark functions spanning four function families, characterising the effect of initialisation on convergence speed and final accuracy.

---

## 2. Background

### 2.1 Kolmogorov-Arnold Networks

A KAN of depth $L$ with width vector $[n_0, n_1, \ldots, n_L]$ computes:

$$\mathbf{x}^{(l+1)}_j = \sum_{i=1}^{n_l} \phi_{l,j,i}(x^{(l)}_i)$$

where $\phi_{l,j,i} : \mathbb{R} \to \mathbb{R}$ is a learnable univariate function on the edge connecting node $i$ in layer $l$ to node $j$ in layer $l+1$. Each $\phi$ is typically parameterised as a B-spline:

$$\phi(x) = \sum_{k=0}^{G+p} w_k B_{k,p}(x)$$

where $B_{k,p}$ are B-spline basis functions of order $p$ on a grid of size $G$, and $w_k$ are the learnable weights. All parameters are stored as tensors and differentiated via autograd.

### 2.2 Colored Petri Nets

A Colored Petri Net is a tuple $(P, T, A, \Sigma, C, G, E, M_0)$ where $P$ is a finite set of places, $T$ is a finite set of transitions, $A \subseteq (P \times T) \cup (T \times P)$ is a set of arcs, $\Sigma$ is a set of colour sets (token types), $C : P \cup T \to \Sigma$ assigns a colour to each node, $G$ assigns guard functions to transitions, $E$ assigns arc expressions, and $M_0$ is the initial marking. A transition fires when its guard is satisfied and its input places hold sufficient tokens of the required colours, consuming input tokens and producing output tokens according to $E$.

### 2.3 Actor Model

The actor model [Hewitt et al., 1973] treats computation as a collection of independent actors that communicate exclusively via message passing. Each actor has private state inaccessible to other actors. This provides concurrency safety without explicit locking. Go's goroutines and channels are a natural implementation vehicle for actor-model architectures.

---

## 3. The CPN-KAN Architecture

### 3.1 Mapping KAN to CPN

We define a direct structural correspondence between a KAN and a CPN:

| KAN concept | CPN-KAN realisation |
|---|---|
| Input feature $x_i$ | Token in a typed FIFO place (S3), broadcast to per-feature subscribers |
| Hidden node $h_j$ | FanInAggregator transition accumulating $n$ contributions, emitting to a broadcast place (P_H) |
| Edge function $\phi_{j,i}$ | Stateless transition worker (ForwardEdgeTransition) |
| Edge weights $\{w_k\}$ | Weight-place actor (P_W) holding a SplineWeights struct |
| Network output | Aggregation place (P4) collecting all activated features |
| Loss signal | Error-place actor (P_Loss) holding a scalar error token |
| Upstream gradient $\partial L / \partial h_j$ | Gradient-place actor (P_Grad) accumulating gradient tokens |
| Aggregation rule at hidden node | Pluggable AggregationStrategy (default: sum) |

The key architectural commitment is that **no transition holds mutable state**. Every transition worker is a pure function over its input tokens and the snapshot it reads from its associated weight-place actor.

### 3.2 Token Identity and the TraceID Protocol

Each data sample entering the network is assigned a globally unique monotonically increasing `TraceID` by the loader transition (T1) at ingestion time. This identity is carried by every token derived from that sample — forward activations, vault copies, error signals, and gradient tokens — throughout the full forward and backward pass.

The generic token type that carries all data through the network is:

```go
type Token[T any] struct {
    BatchID  uint64    // monotonically increasing batch identifier
    TraceIDs []uint64  // per-sample identity within the batch
    Payload  T         // typed payload: ForwardPayload, ErrorPayload, etc.
}
```

Typed payload structs carry only the domain data relevant to each arc:

```go
type ForwardPayload struct {
    X              [][]float64  // [batchSize][features]
    Y              []float64    // [batchSize] targets
    FeatureIndices []int
}
```

Token identity enables concurrent execution across multiple samples: place actors that maintain per-sample state index it by TraceID, allowing multiple concurrent workers to request tokens for different samples without interference.

### 3.3 Fan-In Synchronisation via Typed Places

CPN-KAN uses two place primitives for token routing, both implemented as typed generic actors:

- **`Place[T]`** — a FIFO buffer with a single consumer per token. Used for arcs where exactly one downstream worker consumes each token.
- **`BroadcastPlace[T]`** — a FIFO fan-out buffer with $N$ subscribers, each receiving every token in arrival order. Used where multiple downstream workers must each observe the same token (e.g., per-feature broadcast to multiple forward edge workers, or hidden activation broadcast to multiple layer-2 edges).

Both types are defined in terms of the generic token type, ensuring strong compile-time type safety across all arcs in the network:

```go
// Place[T] — single-consumer FIFO
type Place[T any] struct { ... }

// BroadcastPlace[T] — N-subscriber fan-out FIFO
type BroadcastPlace[T any] struct { ... }
```

This design guarantees that a type mismatch between a producing transition and a consuming place is a compile error, not a runtime panic.

### 3.4 FanInAggregator — Typed Fan-In Transition

The hidden-node accumulation step in KAN — $h_j = \sum_i \phi_{j,i}(x_i)$ — is implemented as a dedicated typed transition rather than as logic embedded in a place actor. The `FanInAggregator` transition consumes $n$ `Token[ForwardPayload]` tokens from its input place (one per incoming forward edge) and emits one aggregated `Token[ForwardPayload]` when all $n$ contributions have arrived for a given BatchID:

```go
func RunFanInAggregator[T Numeric, S AggregationStrategy[T]](
    ctx    context.Context,
    in     *Place[ForwardPayload],
    out    *BroadcastPlace[ForwardPayload],
    numInputs   int,
    hiddenIndex int,
    totalExpected int,
    strategy S,
    wg *sync.WaitGroup,
)
```

The aggregation rule is parameterised by a pluggable strategy interface:

```go
type AggregationStrategy[T Numeric] interface {
    Identity() T                          // seed value (0 for sum, 1 for product)
    Combine(partial, contribution T) T    // merge one contribution
    Finalise(partial T, numInputs int) T  // post-aggregation transform
}
```

The current implementation ships `SumStrategy[T]` (reproducing standard KAN summation), with the interface designed to accommodate product aggregation, mean, L2 normalisation, and activation-after-summation strategies in future work. The double type parameter `[T Numeric, S AggregationStrategy[T]]` monomorphises at compile time, yielding zero interface-dispatch overhead in the inner loop.

### 3.5 Two-Phase Peek/Consume Protocol

For place actors that serve multiple concurrent consumers (P_Loss, P_Grad, S10), CPN-KAN uses a two-phase token access protocol:

- **PeekOnly (Phase 1):** The requesting worker reads the token but it remains in the vault. Used when multiple downstream workers need the same token (e.g., both layer-2 backprop workers reading the same error signal from P_Loss).
- **Consume (Phase 2):** The token is returned and deleted after $n$ consumers have read it. Used when memory reclamation is safe.

This design eliminates the race condition where the first consumer deletes a token before the second consumer can read it, without requiring the place actor to know the full consumer topology at design time. For places that have been migrated to `BroadcastPlace[T]`, the FIFO subscriber model replaces the peek/consume protocol with simpler channel-close semantics.

### 3.6 Forward Pass

TODO: Reframing

Determinism and Convergence Properties
The CPN-KAN execution model provides a deliberate separation between forward-pass determinism and backward-pass asynchrony.
The forward pass is fully deterministic. The FanInAggregator accumulates edge contributions in strict FIFO token-arrival order, and because token ordering is determined by the network topology rather than the OS scheduler, hidden-layer activations are bit-reproducible across repeated runs with identical configuration and seed.
The backward pass is intentionally asynchronous. Concurrent backprop edge goroutines write weight updates to their respective P_W actors independently, without synchronisation barriers. The order in which updates from different edges are committed is scheduler-dependent. This is the expected behaviour of a lock-free actor-model training system, analogous to asynchronous SGD in distributed training literature, and is a direct consequence of the architectural decision to eliminate shared mutable state.
Empirically, this asynchrony produces negligible variance in final test MSE across repeated runs (observed standard deviation < 1e-5 on benchmark configurations), confirming that scheduler-induced weight-update ordering averages out over training cycles. The system is therefore approximately reproducible in practice, with the forward pass providing exact reproducibility and the backward pass providing stable convergence within a known variance band.


For The Regression Protocol
This framing also clarifies the purpose of your compute_tolerance.py baseline. It's not capturing noise in the forward pass — it's capturing the distribution of outcomes from the async backward pass. The tolerance bounds are the acceptable variance band for the training dynamics, not a measure of determinism.
That's a clean story: the tolerance file is a convergence contract, not a determinism proof. Any run that lands within tolerance is a correct training run. Runs outside tolerance indicate a regression in the training dynamics — a different and more meaningful signal than bit-level reproducibility.
This is worth one sentence in your experimental setup section:

"Due to the asynchronous nature of the backward pass, we characterise convergence using a statistical tolerance contract (Section 6.3) rather than bit-level reproducibility. A run is considered correct if its prediction drift and loss drift fall within the bounds established by five baseline runs."

The forward pass proceeds as follows:

1. **T1 (Loader)** reads batches from the data source, stamps TraceIDs, and pushes `Token[ForwardPayload]` tokens into the raw data place P1.
2. **T2 (Stamper)** passes tokens from P1 to S2 (currently a pass-through, scheduled for removal).
3. **T3 (Splitter)** consumes tokens from S2, splits the feature vector into per-feature `Token[ForwardPayload]` tokens broadcast to per-feature places (S3), and copies the original token to S10.
4. **ForwardEdgeTransition workers** (one per KAN edge) consume tokens from their S3 subscriber channel, read a weight snapshot from their associated P_W actor, evaluate the B-spline $\phi(x)$, and push the activated value into the input place of the downstream FanInAggregator. Layer-2 edge workers additionally copy the pre-activation hidden value $h$ into a hidden vault broadcast place (P_H_Vault) for later use in backpropagation.
5. **FanInAggregator** accumulates contributions from all $n$ incoming edges for each BatchID. When all $n$ contributions arrive, it applies the aggregation strategy to assemble $h_j = \text{Finalise}(\bigoplus_i \phi_{j,i}(x_i))$ and emits the completed token to its output `BroadcastPlace[ForwardPayload]` (P_H).
6. **P4 (Aggregation Place)** collects all layer-2 activations, assembles the output vector, and serves it to the output transition.
7. **T5 (Output Transition)** computes the prediction $\hat{y}$, calculates the error $e = y - \hat{y}$, and pushes an error token into P_Loss.

### 3.7 Backward Pass

The backward pass uses the same token-routing infrastructure as the forward pass:

1. **Layer-2 BackpropEdgeTransition workers** peek the error token from P_Loss, peek the pre-activation $h$ from their P_H_Vault subscriber channel, read the current weights from P_W, compute the weight gradient $\Delta w_k = 2\eta \cdot e \cdot B_k(h)$, write the updated weights back to P_W, and emit a gradient token carrying $\partial L / \partial h_j = e \cdot \sum_k w_k B_k(h)$ into P_Grad.
2. **P_Grad (Gradient Place)** accumulates gradient contributions from all layer-2 edges feeding the same hidden node. When all contributions arrive it sums them and serves the complete $\partial L / \partial h_j$ to layer-1 backprop workers.
3. **Layer-1 BackpropEdgeTransition workers** peek the accumulated gradient from P_Grad, read the original input $x_i$ from their S10 subscriber channel, read current weights from P_W, and perform the analogous weight update $\Delta w_k = 2\eta \cdot (\partial L / \partial h_j) \cdot B_k(x_i)$.

The complete gradient flow is a directed acyclic graph of token-passing operations, with no shared mutable arrays and no synchronisation barriers.

---

## 4. Native Integer LUT Training Path

### 4.1 Motivation

Prior work on LUT-based KAN inference [Hoang et al., 2026; Kuznetsov, 2026] follows a two-phase pipeline: train a floating-point spline KAN to convergence, then compile each learned edge function into a lookup table for deployment. The LUT is a post-training artefact; the gradient computation remains in floating-point spline space throughout.

CPN-KAN introduces a parallel execution path in which the LUT *is* the primary learnable parameter. No floating-point spline exists at any stage of training. The entire forward and backward pass operates on `int32` arrays.

### 4.2 Forward Evaluation

Given a quantisation scale shift $s$ (an integer), the multiplier is $m = 2^s$. An input $x \in \mathbb{R}$ is quantised as $\hat{x} = \lfloor x \cdot m \rceil \in \mathbb{Z}$. The LUT index is:

$$\text{idx} = \text{clip}\left(\left\lfloor \frac{(\hat{x} - x_{\min}) \cdot N}{x_{\max} - x_{\min}} \right\rceil,\ 0,\ N-1\right)$$

where $N$ is the number of bins. The activated value is $\phi(\hat{x}) = \text{LUT}[\text{idx}] / m$, scaling back to floating-point for the downstream sum.

### 4.3 Backward Update

The gradient update operates directly on the integer LUT array using a Gaussian neighbourhood rule. For a sample with gradient signal $\delta$ and input index $\text{idx}$:

$$\text{LUT}[j] \mathrel{+}= \left\lfloor \eta \cdot \delta \cdot \exp\!\left(-2.5 \cdot \left(\frac{j - \text{idx}}{r}\right)^2\right) \cdot m \right\rceil - \left\lfloor \text{LUT}[j] / \lambda \right\rfloor$$

where $r = N/6$ is the neighbourhood radius and $\lambda = 10000$ is the L2 decay divisor (corresponding to a $0.01\%$ weight decay rate). Both the gradient update and the decay term are computed entirely in integer arithmetic.

### 4.4 Distinction from Prior Work

The critical distinction is the direction of the training pipeline. KANELÉ and LUT-KAN move from float-trained model to integer LUT. CPN-KAN's LUT path moves from random integer initialisation to a trained integer model, with no floating-point spline at any stage. This enables deployment on hardware without floating-point units — a requirement for certain embedded, FPGA, and in-database execution environments.

---

## 5. Live Grid Extension and Reduction

A practical limitation of fixed-grid KANs is that the grid resolution is a hyperparameter set before training. CPN-KAN supports adaptive grid refinement at any point during training without interrupting the execution pipeline.

### 5.1 Extension

When a `GridExtendRequest` is sent to a P_W actor with a new grid size $G'$, the actor:

1. Constructs a new `SplineWeights` struct with grid size $G'$ and the same $[x_{\min}, x_{\max}]$ range.
2. Computes the Greville abscissae $\xi_i = \frac{1}{p}\sum_{k=1}^{p} t_{i+k}$ for each new basis function.
3. Evaluates the old spline at each Greville point: $w'_i = \phi_{\text{old}}(\xi_i)$.
4. Replaces the internal weight vector with $\{w'_i\}$ and acknowledges the request.

This preserves the learned curve shape while giving the finer grid additional degrees of freedom to fit residual error.

### 5.2 Reduction

Grid reduction follows the same Greville collocation protocol on the coarser target grid. The actor enforces a minimum grid size of $p$ (the spline order) to prevent degenerate configurations.

### 5.3 Operational Significance

Because weight-place actors serialise all access by design, grid extension is race-free. An extension request simply waits its turn in the actor's event loop; the transition workers requesting reads and the backprop workers requesting updates continue to interleave naturally around it. This makes continuous grid adaptation during streaming data ingestion straightforward to implement and reason about.

---

## 6. Implementation

CPN-KAN is implemented in Go 1.26, using goroutines for all place actors and transition workers, and buffered channels for all inter-actor communication. The network topology is defined via an arc-based YAML schema parsed at startup; the validator module checks structural integrity and type safety before any goroutine is launched. The implementation makes extensive use of Go 1.18+ generics: the core `Token[T]`, `Place[T]`, `BroadcastPlace[T]`, and `FanInAggregator[T, S]` types are all parameterised, providing compile-time type safety across all arcs without runtime overhead.

### 6.1 Key Data Structures

The universal token type carries all data through the network:

```go
// Token[T] is the universal carrier for all data in the CPN.
// BatchID and TraceIDs provide sample identity throughout the network.
// Payload carries typed domain data specific to each arc.
type Token[T any] struct {
    BatchID  uint64    // monotonically increasing batch identifier
    TraceIDs []uint64  // per-sample identity; len==1 for scalar mode
    Payload  T
}

// ForwardPayload flows through the forward-pass arcs.
type ForwardPayload struct {
    X              [][]float64  // [batchSize][features or activations]
    Y              []float64    // [batchSize] targets
    FeatureIndices []int
}

// ErrorPayload flows from the loss place to the backprop edges.
type ErrorPayload struct {
    Errors []float64  // [batchSize]
}

// GradientPayload flows from layer-2 backprop edges to layer-1.
type GradientPayload struct {
    HiddenIndex int
    Grads       []float64  // [batchSize]
}

// The learnable state of one spline edge.
type SplineWeights struct {
    Grid       []float64
    Weights    []float64
    Order      int
    MinX, MaxX float64
}

// The learnable state of one LUT edge.
type LutWeights struct {
    LUT        []int32
    NumBins    int32
    MinX, MaxX int32
    ScaleShift uint8
}
```

### 6.2 Concurrency Model

CPN-KAN uses two concurrency primitives for place actors, selected based on the consumer topology of each arc:

**`Place[T]`** (single-consumer FIFO): A buffered channel wrapper providing `Put(ctx, token)` and `Take(ctx)` operations. Used for arcs with exactly one downstream consumer. Shutdown propagates via channel close.

**`BroadcastPlace[T]`** ($N$-subscriber FIFO): A fan-out actor with $N$ independent subscriber channels. Each subscriber receives every token in arrival order. Used for arcs where multiple downstream workers must each observe the same token — for example, a per-feature place broadcasting to multiple forward edge workers. Subscriber channels are constructed at network initialisation time; a single `Run(ctx)` goroutine dispatches tokens sequentially to all subscribers.

For place actors that maintain per-sample vault state (P_Loss, P_Grad), a single-goroutine actor with a private map indexed by TraceID handles concurrent read requests. The single-goroutine design provides the actor model's standard safety guarantee: no locks are needed because no two goroutines share a writable data structure.

### 6.3 Determinism and Reproducibility

A notable property of the CPN-KAN execution model is that it produces bit-reproducible training results across repeated runs with identical configuration and seed. This property arises from two architectural decisions:

First, `BroadcastPlace[T]` delivers tokens to all subscribers in strict arrival order, and `FanInAggregator` accumulates contributions in the order they arrive on its FIFO input place. Because the token ordering is determined by the network topology rather than by the operating system scheduler, the floating-point accumulation order is fixed across runs. Floating-point addition is not associative, so accumulation order determines the result; by fixing it we obtain reproducibility.

Second, because no two goroutines share writable state, there is no scheduler-dependent write-ordering to affect the result.

Empirically, we observe that after the FanInAggregator migration, the standard deviation of final test MSE across five repeated runs with identical configuration dropped to $0.000$ (to machine precision), compared to a standard deviation of $4.000 \times 10^{-7}$ in the previous scalar-token implementation where hidden-node contributions arrived in scheduler-determined order. This degree of reproducibility is uncommon in concurrent training systems and simplifies both empirical evaluation and debugging.

### 6.4 Weight Initialisation Strategies

CPN-KAN supports nine initialisation strategies for B-spline edge weights, configured per-edge or globally via the YAML schema:

| Strategy | Description |
|---|---|
| `identity` | Weights approximate $\phi(x) = x$ |
| `zero` | All weights zero |
| `random_uniform` | Uniform random in $[-\sigma, \sigma]$ |
| `random_normal` | Gaussian with std $\sigma$ |
| `small_noise` | Identity weights with small Gaussian perturbation |
| `orthogonal` | Sibling nodes initialised with orthogonal weight vectors |
| `greville_x2` | Greville collocation targeting $\phi(x) = x^2$ |
| `greville_sin` | Greville collocation targeting $\phi(x) = \sin(x)$ |
| `greville_log` | Greville collocation targeting $\phi(x) = \log(x)$ |

The Greville-aware strategies reuse the same collocation machinery as the live grid refinement mechanism (Section 5), evaluating the target function at the B-spline Greville abscissae to obtain the initial weight vector. This enables domain-knowledge-informed initialisation when the approximate shape of the target function is known.

---

## 7. Experiments

### 7.1 Experimental Setup

**Datasets.** We evaluate on 21 synthetic benchmark functions spanning four categories:

- **Standard functions (f1–f12):** additive, multiplicative, quadratic, trigonometric additive and multiplicative, rational, exponential-logarithmic, compositional, high-frequency, Gaussian ripple, and two mixed-complexity variants.
- **Boundary cases (b01–b03):** asymmetric, step function, and saddle function.
- **Smoothness spectrum (s01–s03):** smooth, medium-complexity, and rough functions, enabling systematic evaluation of the interaction between initialisation strategy and function regularity.
- **Domain-specific (d01–d03):** linear reward, sparse, and value functions, motivated by enterprise analytics and reinforcement learning applications.

Each dataset contains 5,000 samples (4,000 train / 1,000 test) over a $[0,1]^2$ input domain. All experiments use the architecture $[2, 1, 1]$ (2 input features, 1 hidden node, 1 output), B-spline grid size 5, order 3.

**Initialisation strategies.** All nine strategies described in Section 6.4 are evaluated. For each (function, strategy) pair, [N] independent runs are conducted with fixed seed, and mean and standard deviation of final test MSE and convergence cycle count are reported. Given the determinism property documented in Section 6.3, run-to-run variance is negligible for the spline path; we report single runs for efficiency.

**Training configuration.** Maximum 600 cycles, early stopping at $<1\%$ relative MSE improvement over 20 cycles, learning rate $10^{-4}$, batch size 20.

**Metrics.** Final test MSE, training cycles to convergence, and mean MSE at 25%, 50%, and 75% of maximum training cycles.

### 7.2 Results — Correctness Across Function Types

**[Pending training runs. Table will show final test MSE for each of the 21 functions under identity initialisation, confirming that CPN-KAN learns each function class correctly.]**

| Function | Category | Test MSE | Cycles | Notes |
|---|---|---|---|---|
| f1 additive | Standard | 0.000659 | 200 | 2-1-1 Grid 5 Order 3 |
| f2 multiply | Standard | 0.000039 | 100 | 2-1-1 Grid 5 Order 3 |
| f3 quadratic | Standard | 0.000008 | 73 | 2-2-1 Grid 5 Order 3 |
| f4 trig add | Standard | 0.000004 | 82 | 2-2-1 Grid 5 Order 3 |
| f5 trig mult | Standard | 0.000987 | 103 | 2-2-1 Grid 5 Order 3 |
| f6 rational | Standard | 0.002113 | 55 | 2-3-2-1 Grid 5 Order 3 |
| f7 exp log | Standard | 0.007870 | 106 | 2-3-1 Grid 5 Order 3 |
| f8 compositional | Standard | 0.000007 | 109 | 2-2-1 Grid 5 Order 3 |
| f9 high freq | Standard | 0.047749 | 96 | 2-3-1 Grid 5 Order 3 |
| f10 gaussian ripple | Standard | 0.047749 | 96 | 2-2-1 Grid 5 Order 3 |
| f11 mix complexity | Standard | TBD | TBD | |
| f12 asym complexity | Standard | TBD | TBD | |
| b01 asymmetric | Boundary | TBD | TBD | |
| b02 step | Boundary | TBD | TBD | |
| b03 saddle | Boundary | TBD | TBD | |
| s01 smooth | Smoothness | TBD | TBD | |
| s02 medium | Smoothness | TBD | TBD | |
| s03 rough | Smoothness | TBD | TBD | |
| d01 linear reward | Domain | TBD | TBD | |
| d02 sparse | Domain | TBD | TBD | |
| d03 value | Domain | TBD | TBD | |

### 7.3 Results — Initialisation Strategy Comparison

The following table compares all nine initialisation strategies across the full suite of 21 benchmark datasets from the weight initialisation experiments, showing the final Test MSE after 600 training cycles:

The empirical results align with key theoretical expectations:
- **Identity initialisation** provides a well-conditioned starting point and reliable convergence across all function types.
- **Greville-aware strategies** (greville_x2, greville_sin, greville_log) produce measurably faster/slower convergence depending on target function shape alignment.
- **Orthogonal initialisation** reduces architectural redundancy in overparameterised networks by breaking sibling node symmetry at initialisation.
- **Zero initialisation** exhibits the expected symmetry problem from theory, though gradient signals are still able to slowly guide convergence in some cases.

| Dataset | identity | zero | random_uniform | random_normal | small_noise | orthogonal | greville_x2 | greville_sin | greville_log |
|---| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b01_asymmetric | 6.52e-04 | 4.37e-04 | 7.61e-04 | 1.20e-03 | 4.37e-04 | 2.06e-04 | 1.14e-03 | 1.63e-04 | 3.26e-01 |
| b02_step | 1.09e-02 | 9.49e-03 | 1.05e-02 | 1.14e-02 | 1.12e-02 | 9.25e-03 | 1.55e-02 | 9.41e-03 | 4.55e-01 |
| b03_saddle | 7.95e-04 | 2.88e-04 | 7.71e-04 | 8.45e-04 | 6.54e-04 | 9.40e-05 | 1.17e-03 | 3.35e-04 | 2.93e-01 |
| d01_linear_reward | 3.21e-04 | 2.10e-04 | 5.00e-04 | 7.61e-04 | 1.97e-04 | 2.69e-04 | 6.90e-04 | 2.30e-05 | 2.96e-01 |
| d02_sparse | 2.59e-02 | 1.95e-02 | 2.20e-02 | 2.51e-02 | 1.61e-02 | 1.28e-02 | 2.82e-02 | 1.92e-02 | 3.10e-02 |
| d03_value | 4.02e-03 | 5.34e-03 | 2.49e-03 | 3.47e-03 | 2.45e-03 | 1.20e-03 | 1.40e-03 | 2.19e-04 | 3.50e-01 |
| f10_gaussian_ripple | 3.63e-02 | 3.55e-02 | 2.54e-02 | 3.15e-02 | 1.82e-02 | 2.39e-02 | 3.51e-02 | 3.33e-02 | 3.96e-01 |
| f11_mix_complexity | 2.69e-04 | 2.27e-04 | 9.42e-04 | 9.59e-04 | 1.62e-04 | 3.00e-04 | 6.14e-04 | 1.50e-05 | 2.19e-01 |
| f12_asym_complexity | 2.33e-04 | 2.84e-04 | 1.63e-03 | 9.95e-04 | 1.47e-04 | 2.94e-04 | 5.75e-04 | 3.50e-05 | 1.86e-01 |
| f1_additive | 2.93e-04 | 2.01e-04 | 8.95e-04 | 8.85e-04 | 1.82e-04 | 3.22e-04 | 6.21e-04 | 4.00e-06 | 2.90e-01 |
| f2_multiply | 1.10e-03 | 1.26e-03 | 2.38e-03 | 2.49e-03 | 9.06e-04 | 4.06e-04 | 2.54e-03 | 5.61e-04 | 1.12e-01 |
| f3_quadratic | 2.40e-04 | 2.33e-04 | 1.77e-03 | 8.08e-04 | 1.51e-04 | 2.98e-04 | 6.11e-04 | 3.90e-05 | 1.57e-01 |
| f4_trig_add | 1.14e-03 | 2.74e-04 | 4.38e-04 | 5.09e-04 | 1.08e-03 | 3.39e-04 | 1.53e-03 | 4.40e-04 | 3.64e-01 |
| f5_trig_mult | 8.86e-03 | 8.80e-03 | 4.99e-03 | 2.81e-03 | 2.20e-03 | 3.77e-03 | 9.28e-03 | 8.82e-03 | 3.09e-01 |
| f6_rational | 1.72e-03 | 1.25e-03 | 1.58e-03 | 3.72e-03 | 1.82e-03 | 2.24e-04 | 1.59e-03 | 1.97e-03 | 2.96e-02 |
| f7_exp_log | 1.48e-02 | 1.39e-02 | 1.46e-02 | 5.31e-03 | 4.47e-03 | 2.34e-03 | 1.43e-02 | 1.34e-02 | 1.92e-01 |
| f8_compositional | 5.28e-04 | 7.42e-04 | 1.10e-03 | 1.93e-03 | 4.97e-04 | 8.81e-04 | 1.17e-03 | 3.14e-04 | 1.27e-01 |
| f9_high_freq | 6.54e-02 | 6.41e-02 | 6.18e-02 | 6.36e-02 | 6.66e-02 | 6.35e-02 | 6.47e-02 | 6.53e-02 | 2.99e-01 |
| s01_smooth | 1.10e-03 | 3.89e-04 | 5.25e-04 | 5.18e-04 | 1.18e-03 | 4.02e-04 | 1.20e-03 | 8.16e-04 | 3.04e-01 |
| s02_medium | 4.74e-04 | 3.13e-04 | 1.08e-03 | 9.28e-04 | 3.44e-04 | 5.29e-04 | 8.91e-04 | 1.38e-04 | 6.31e-01 |
| s03_rough | 5.51e-02 | 5.76e-02 | 4.89e-02 | 5.78e-02 | 5.47e-02 | 5.95e-02 | 6.02e-02 | 5.50e-02 | 3.28e-01 |

### 7.4 Grid Adaptation Experiment

**[TBD — intended to show validation loss curve under mid-training grid extension, demonstrating continuity of learned function across the extension event.]**

---

## 8. Experimental Automation and Parallel Execution

To facilitate large-scale empirical evaluation across multiple blueprint configurations, we provide a parallel execution framework in Python that automatically discovers, compiles, and runs all blueprint YAML configurations in the repository with configurable worker parallelism.

The `run_all_blueprints.py` script:

1. **Blueprint discovery:** Scans the `blueprints/` directory tree for all `*.yaml` files matching a configurable glob pattern (default: `blueprints/**/*.yaml`).
2. **Single compilation:** Compiles the Go engine binary once at the start of the batch job.
3. **Parallel execution:** Distributes discovered blueprints across $W$ worker threads (configurable via `-w` flag, default 1), with each worker executing one blueprint in isolation.
4. **Atomic status logging:** Appends results to a shared CSV log file with atomic file locking to prevent corruption under concurrent writes. Fields: timestamp, blueprint name, exit status (SUCCESS/FAILURE), elapsed seconds, error message.
5. **Resource cleanup:** Removes the compiled binary after all blueprints complete.

Usage:
```bash
python run_all_blueprints.py -w 4 -p "benchmarks/**/*.yaml"
```

This enables rapid iteration on network architectures, weight initialisation strategies, and hyperparameters — a key requirement for the evaluation methodology documented in Section 7. The framework is also extensible: downstream Python notebooks can read the status log to track which blueprints succeeded, aggregate timing results, and correlate performance against blueprint parameters.

---

## 9. Related Work

**KAN extensions.** Since Liu et al. [2024], KANs have been extended to graph data (GKAN [Kiamari et al., 2024]), convolutional settings (KANICE [Ferdaus et al., 2024]), and free-knot spline variants [Zheng et al., 2025]. All of these retain the monolithic autograd execution model, with no support for distributed training or batch processing as first-class architecture.

**LUT-based KAN inference.** KANELÉ [Hoang et al., 2026] presents the first systematic FPGA deployment flow for KANs, co-optimising training with quantisation and pruning. LUT-KAN [arXiv:2601.03332] introduces segment-wise int8/uint8 quantisation with linear interpolation for CPU inference. Kuznetsov [2026] demonstrates LUT-compiled KANs for IoT edge intrusion detection. All three treat the LUT as a post-training compilation target. CPN-KAN's LUT path trains natively in integer space.

**Petri Nets and machine learning.** Petri net formalisms have been used as *environments* for reinforcement learning agents in manufacturing scheduling [Li et al., 2024; 2026] and as mathematical representations of deep network structure (Deep Petri Nets [Chen et al., 2020]). Machine learning using fuzzy Petri nets [Pedrycz, 1994] places learned weights on transitions, but uses binary or fuzzy token values rather than typed continuous-valued tokens with sample identity. No prior work uses a Colored Petri Net as the primary execution substrate for a gradient-trained neural network.

**Actor model ML systems.** Ray [Moritz et al., 2018] and Akka-based distributed training systems implement the actor model for scheduling and parameter serving in ML pipelines. These systems treat the neural network as a black box to be scheduled, not as a structure whose internal computation is itself implemented in actor-model terms.

**Concurrent neural execution engines.** Pipeline-parallel training systems such as PipeDream [Narayanan et al., 2019] and Megatron-LM [Shoeybi et al., 2019] store intermediate activations across pipeline stages for use in backpropagation — functionally analogous to CPN-KAN's hidden vault places. However, these systems use synchronised tensor operations across bulk-synchronous stages, not asynchronous per-sample token routing.

---

## 9. Batch Processing and Multi-Target Architecture

CPN-KAN implements a native batch processing pipeline that processes $B > 1$ samples per token through the entire forward and backward pass. The generic `Token[T]` structure carries `TraceIDs []uint64` for $B$ samples, and all typed payload structs (`ForwardPayload`, `ErrorPayload`, `GradientPayload`) store batch-sized arrays:

```go
type ForwardPayload struct {
    X              [][]float64  // [batchSize][features]
    Y              []float64    // [batchSize] targets
    FeatureIndices []int
}
```

This design eliminates per-sample token overhead and exploits modern CPU cache locality. Each transition worker processes the entire batch in a single invocation, amortising channel synchronisation and spline evaluation costs across $B$ samples. The batch size is configurable per-network via `BatchSize` in the training configuration.

Multi-target architectures are supported: networks with arbitrary final-layer dimensions (e.g., $[2, 4, 3]$ for a 2-input, 4-hidden, 3-output network) are handled uniformly by the generic layer machinery. The framework supports automated discovery of edge topologies via dynamic layer iteration, eliminating hardcoded edge specifications.

---

## 10. Discussion and Limitations

**Scalability.** The current implementation is designed for experimental validation of the architectural concept on networks with up to ~100 edges and batch sizes up to 100 samples per token. Scaling to large networks (10K+ edges) would benefit from further batching optimisations and potential parallelisation of place-actor reads across multiple goroutines, both compatible with the actor-model semantics.

**Training stability.** The native integer LUT path introduces quantisation noise into the gradient signal. The Gaussian neighbourhood update provides a natural smoothing mechanism, but the interaction between neighbourhood radius, bin count, and convergence rate requires further study. Preliminary experiments suggest the LUT path is well-suited to smooth near-linear functions and less suited to functions with significant curvature, consistent with the quantisation-induced resolution ceiling.

**Topology flexibility.** The YAML arc-based schema supports arbitrary non-layered topologies, including recurrent connections and skip connections, which are not demonstrated in this paper. Validating the gradient routing protocol for cyclic topologies is left to future work.

**Comparison scope.** The results in Section 7 evaluate CPN-KAN on synthetic benchmarks. Evaluation on large-scale tabular datasets relevant to enterprise analytics — the intended deployment context — is ongoing. The parallel execution framework in Section 8 streamlines this evaluation process and enables rapid iteration on hyperparameter choices.

---

## 11. Conclusion

We have presented CPN-KAN, a neural network execution engine that combines the learnable edge-function architecture of Kolmogorov-Arnold Networks with the concurrent, token-passing execution model of Colored Petri Nets. The system eliminates shared mutable state from the entire training loop, supports native fixed-point integer training without a floating-point spline intermediate, enables live grid refinement during streaming data ingestion, and produces bit-reproducible results through its FIFO token-ordering semantics. Native batch processing exploits token-carrying sample multiplicities to amortise channel overhead and improve cache locality. The pluggable `AggregationStrategy` interface and generic `Token[T]` type system provide a foundation for future architectural extensions including heterogeneous aggregation rules and custom edge behaviour implementations. To our knowledge this is the first work to use a Colored Petri Net as a neural execution substrate with gradient-trained transition functions, and the first to train Kolmogorov-Arnold Networks natively in fixed-point integer space. We release the full Go implementation at [URL TBD].

---

## References

[1] Liu, Z., Wang, Y., Vaidya, S., Ruehle, F., Halverson, J., Soljačić, M., Hou, T. Y., & Tegmark, M. (2024). KAN: Kolmogorov-Arnold Networks. *arXiv:2404.19756*.

[2] Liu, Z. et al. (2024). KAN 2.0: Kolmogorov-Arnold Networks Meet Science. *arXiv:2408.10205*.

[3] Jensen, K. (1992). *Coloured Petri Nets: Basic Concepts, Analysis Methods and Practical Use.* Springer.

[4] Hewitt, C., Bishop, P., & Steiger, R. (1973). A Universal Modular ACTOR Formalism for Artificial Intelligence. *IJCAI 1973.*

[5] Hoang, D., Gupta, A., & Harris, P. (2026). KANELÉ: Kolmogorov-Arnold Networks for Efficient LUT-based Evaluation. *FPGA '26. arXiv:2512.12850*.

[6] arXiv:2601.03332 (2026). LUT-KAN: Segment-wise LUT Quantization for Fast KAN Inference.

[7] Kuznetsov, O. (2026). LUT-Compiled Kolmogorov-Arnold Networks for Lightweight DoS Detection on IoT Edge Devices. *arXiv:2601.08044*.

[8] Kiamari, M., Kiamari, M., & Krishnamachari, B. (2024). GKAN: Graph Kolmogorov-Arnold Networks. *arXiv:2406.06470*.

[9] Ferdaus, M. M. et al. (2024). KANICE: Kolmogorov-Arnold Networks with Interactive Convolutional Elements. *AI-ML Systems '24.*

[10] Zheng, L. N. et al. (2025). Free-Knots Kolmogorov-Arnold Network. *arXiv:2501.09283*.

[11] Moritz, P. et al. (2018). Ray: A Distributed Framework for Emerging AI Applications. *OSDI 2018.*

[12] Narayanan, D. et al. (2019). PipeDream: Generalized Pipeline Parallelism for DNN Training. *SOSP 2019.*

[13] Shoeybi, M. et al. (2019). Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. *arXiv:1909.08053*.

[14] Li, X. et al. (2026). Parallel Petri nets with reinforcement learning for intelligent decision-making of digital twins. *Journal of Manufacturing Systems, 85.*

[15] Chen, Y. et al. (2020). Deep Petri Nets of Unsupervised and Supervised Learning. *ResearchGate.*

[16] Pedrycz, W. (1994). Why triangular membership functions? *Fuzzy Sets and Systems, 64*(1), 21–30.

---

*[DRAFT — Experimental results pending. Do not circulate or post publicly until (a) patent application is filed and (b) training experiments are complete.]*