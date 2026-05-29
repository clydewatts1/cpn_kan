# CPN-KAN: A Concurrent Actor-Model Execution Engine for Kolmogorov-Arnold Networks via Colored Petri Nets

**[DRAFT — NOT FOR SUBMISSION. Experimental results are placeholders pending training runs.]**

---

**Authors:** [Author Names]
**Affiliation:** [Teradata Corporation / Advanced Research]
**Contact:** [email]

**arXiv categories:** cs.NE (primary), cs.DC, cs.PL

---

## Abstract

We present CPN-KAN, a neural network execution engine that embeds Kolmogorov-Arnold Networks (KANs) into a Colored Petri Net (CPN) substrate, implemented as a fully concurrent actor-model system in Go. Unlike existing KAN implementations, which treat the network as a monolithic computational graph evaluated by an autograd framework, CPN-KAN represents each learnable spline function as a stateless transition worker that reads from and writes to an independent weight-place actor via typed channel messages. Gradient state is propagated as explicit typed tokens through dedicated gradient-place actors, mirroring the forward token protocol and eliminating shared mutable state across the entire training loop. We further introduce a native fixed-point integer training path in which lookup table (LUT) entries are the primary learnable parameters, updated directly via a Gaussian neighbourhood rule without a floating-point training phase — a design distinct from prior LUT-KAN work that treats LUTs solely as post-training inference artefacts. We demonstrate that CPN-KAN achieves competitive accuracy against standard KAN and MLP baselines on [benchmark tasks — TBD], while exposing an execution model architecturally compatible with massively parallel, near-data processing environments. To our knowledge, this is the first work to use a Colored Petri Net as a neural network execution substrate with learnable parameterised transition functions.

---

## 1. Introduction

The Kolmogorov-Arnold Network (KAN) [Liu et al., 2024] rekindled interest in placing learnable activation functions on the *edges* of a neural network rather than on its nodes, grounding the architecture in the Kolmogorov-Arnold representation theorem. KANs have since been extended to graph-structured data [Kiamari et al., 2024], convolutional settings [Ferdaus et al., 2024], and hardware deployment via lookup table compilation [Hoang et al., 2026; arXiv:2601.03332, 2026]. In all of these extensions the execution model remains unchanged: a monolithic differentiable computation graph, evaluated by an autograd engine, with learnable parameters stored as tensors in shared memory.

Separately, the Colored Petri Net (CPN) formalism [Jensen, 1992] provides a mathematically rigorous model for concurrent, distributed systems in which typed tokens flow through places and are consumed and produced by transitions. CPNs have been applied extensively to workflow verification, protocol analysis, and manufacturing scheduling [Li et al., 2026], but have not previously been used as an execution substrate for trainable neural computation.

We observe that these two bodies of work address complementary problems. KANs provide a theoretically motivated neural architecture with learnable edge functions. CPNs provide a concurrency model with precise token-routing semantics, actor-style isolation of state, and natural support for fan-in synchronisation. Combining them yields an architecture with several properties that neither field has addressed in isolation:

- **Stateless transition workers.** Each KAN edge is a goroutine that holds no parameters. Its spline weights live in a dedicated weight-place actor, preventing data races without locks.
- **Explicit gradient tokens.** The backward pass uses the same typed token-routing protocol as the forward pass, making the gradient data flow inspectable and independently debuggable.
- **Native integer training.** A parallel LUT path trains entirely in fixed-point integer space, enabling deployment on hardware without floating-point units.
- **Live grid refinement.** Spline grids can be extended or reduced mid-training via a non-disruptive weight migration protocol, supporting continuous retraining on streaming data.

This paper makes the following contributions:

1. The CPN-KAN architecture: a formal mapping from KAN computation graphs to CPN place/transition/token structures, with learnable B-spline functions on transitions.
2. A concurrent Go implementation using the actor model, with a two-phase peek/consume token protocol for safe multi-consumer access to shared tokens.
3. A native integer LUT training path, distinguished from prior post-training LUT compilation work.
4. A live grid extension and reduction mechanism, compatible with online model refinement on streaming data.
5. Empirical evaluation on [benchmark datasets — TBD] comparing CPN-KAN against standard KAN [Liu et al., 2024] and MLP baselines.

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
| Input feature $x_i$ | Token in a feature-vault place (S3) |
| Hidden node $h_j$ | Fan-in place (P_H) accumulating contributions |
| Edge function $\phi_{j,i}$ | Stateless transition worker (ForwardEdgeTransition) |
| Edge weights $\{w_k\}$ | Weight-place actor (P_W) holding a SplineWeights struct |
| Network output | Aggregation place (P4) collecting all activated features |
| Loss signal | Error-place actor (P_Loss) holding a scalar ErrorToken |
| Upstream gradient $\partial L / \partial h_j$ | Gradient-place actor (P_Grad) accumulating GradientTokens |

The key architectural commitment is that **no transition holds mutable state**. Every transition worker is a pure function over its input tokens and the snapshot it reads from its associated weight-place actor.

### 3.2 Token Identity and the TraceID Protocol

Each data sample entering the network is assigned a globally unique monotonically increasing `TraceID` by the stamper transition (T2). This identity is carried by every token derived from that sample — forward activations, vault copies, error signals, and gradient tokens — throughout the full forward and backward pass.

Place actors index their internal vaults by TraceID, allowing multiple concurrent workers to request tokens for different samples without interference.

### 3.3 Two-Phase Peek/Consume Protocol

Places support two modes of token access:

- **PeekOnly (Phase 1):** The requesting worker reads the token but it remains in the vault. Used when multiple downstream workers need the same token (e.g., both layer-2 backprop workers reading the same error signal from P_Loss).
- **Consume (Phase 2):** The token is returned and deleted. Used for single-consumer tokens where memory reclamation is safe.

This two-phase design eliminates the race condition where the first consumer deletes a token before the second consumer can read it, without requiring the place actor to know the full consumer topology at design time.

### 3.4 Forward Pass

The forward pass proceeds as follows:

1. **T1 (Loader)** reads batches from the data source and pushes `KanBatch` tokens into the raw data place P1.
2. **T2 (Stamper)** drains P1, assigns TraceIDs, and fans out individual `Envelope` tokens into P2.
3. **T3 (Splitter)** consumes tokens from P2, splits the feature vector into per-feature micro-tokens routed to per-feature vaults (S3), and copies the original token to S10.
4. **ForwardEdgeTransition workers** (one per KAN edge) consume micro-tokens from S3, read a weight snapshot from their associated P_W actor, evaluate the B-spline $\phi(x)$, and push the activated value into the downstream hidden place P_H. Layer-2 edge workers additionally copy the pre-activation hidden value $h$ into a hidden vault (P_H_Vault) for later use in backpropagation.
5. **P_H (Hidden Place)** accumulates contributions from all incoming edges for each TraceID. When all $n$ contributions arrive, it assembles $h_j = \sum_i \phi_{j,i}(x_i)$ and serves the completed token to downstream consumers.
6. **P4 (Aggregation Place)** collects all layer-2 activations, assembles the output vector, and serves it to the output transition.
7. **T5 (Output Transition)** computes the prediction $\hat{y}$, calculates the error $e = y - \hat{y}$, and pushes an `ErrorToken` into P_Loss.

### 3.5 Backward Pass

The backward pass uses the same token-routing infrastructure as the forward pass:

1. **Layer-2 BackpropEdgeTransition workers** peek the error token from P_Loss, peek the pre-activation $h$ from P_H_Vault, read the current weights from P_W, compute the weight gradient $\Delta w_k = 2\eta \cdot e \cdot B_k(h)$, write the updated weights back to P_W, and emit a `GradientToken` carrying $\partial L / \partial h_j = e \cdot \sum_k w_k B_k(h)$ into P_Grad.
2. **P_Grad (Gradient Place)** accumulates gradient contributions from all layer-2 edges feeding the same hidden node. When all contributions arrive it sums them and serves the complete $\partial L / \partial h_j$ to layer-1 backprop workers.
3. **Layer-1 BackpropEdgeTransition workers** peek the accumulated gradient from P_Grad, peek the original input $x_i$ from S10, read current weights from P_W, and perform the analogous weight update $\Delta w_k = 2\eta \cdot (\partial L / \partial h_j) \cdot B_k(x_i)$.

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

### 5.3 Operational significance

Because weight-place actors serialise all access by design, grid extension is race-free. An extension request simply waits its turn in the actor's event loop; the transition workers requesting reads and the backprop workers requesting updates continue to interleave naturally around it. This makes continuous grid adaptation during streaming data ingestion straightforward to implement and reason about.

---

## 6. Implementation

CPN-KAN is implemented in Go 1.22, using goroutines for all place actors and transition workers, and buffered channels for all inter-actor communication. The network topology is defined via an arc-based YAML schema parsed at startup; the validator module checks structural integrity and type safety before any goroutine is launched.

### 6.1 Key data structures

```go
// A token carrying one sample through the network.
type Envelope struct {
    TraceID        uint64
    FeatureIndices []int
    X              []float64  // feature or activation values
    Y              []float64  // target label
}

// A gradient token in the backward pass.
type GradientToken struct {
    TraceID      uint64
    HiddenIndex  int
    UpstreamGrad float64
}

// The learnable state of one spline edge.
type SplineWeights struct {
    Grid    []float64
    Weights []float64
    Order   int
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

### 6.2 Concurrency model

Each place actor is a single goroutine with a private map (indexed by TraceID) and two input channels: an ingress channel receiving new tokens and a requests channel receiving read/consume requests from transition workers. This single-goroutine-per-place design gives the actor model's standard safety guarantee: no locks are needed anywhere in the system because no two goroutines share a writable data structure.

---

## 7. Experiments

**[Note: The following section contains placeholder structure. Experimental results are pending training runs. The benchmarks, baselines, and evaluation protocol described below represent the intended evaluation design.]**

### 7.1 Experimental setup

We evaluate CPN-KAN on the following tasks:

- **[Regression benchmark TBD]** — e.g., a standard UCI regression dataset.
- **[Classification benchmark TBD]** — e.g., a tabular classification task relevant to enterprise analytics.
- **[Streaming/online learning scenario TBD]** — to demonstrate live grid refinement.

**Baselines:**
- Standard KAN [Liu et al., 2024] implemented in PyKAN.
- MLP with ReLU activations, matched parameter count.
- LUT-compiled KAN [arXiv:2601.03332, 2026] for the integer path comparison.

**Metrics:** Mean squared error / accuracy, training wall-clock time, inference latency, memory footprint.

### 7.2 Results

| Model | Task | Accuracy / MSE | Training time | Notes |
|---|---|---|---|---|
| MLP (baseline) | TBD | TBD | TBD | Fixed ReLU activations |
| KAN [Liu et al.] | TBD | TBD | TBD | PyKAN, grid=5, order=3 |
| LUT-KAN [2026] | TBD | TBD | TBD | Post-training compilation |
| CPN-KAN (spline) | TBD | TBD | TBD | Actor-model execution |
| CPN-KAN (LUT) | TBD | TBD | TBD | Native integer training |

### 7.3 Grid adaptation experiment

**[TBD — intended to show validation loss curve under mid-training grid extension, demonstrating continuity of learned function across the extension event.]**

---

## 8. Related Work

**KAN extensions.** Since Liu et al. [2024], KANs have been extended to graph data (GKAN [Kiamari et al., 2024]), convolutional settings (KANICE [Ferdaus et al., 2024]), and free-knot spline variants [Zheng et al., 2025]. All of these retain the monolithic autograd execution model.

**LUT-based KAN inference.** KANELÉ [Hoang et al., 2026] presents the first systematic FPGA deployment flow for KANs, co-optimising training with quantisation and pruning. LUT-KAN [arXiv:2601.03332] introduces segment-wise int8/uint8 quantisation with linear interpolation for CPU inference. Kuznetsov [2026] demonstrates LUT-compiled KANs for IoT edge intrusion detection. All three treat the LUT as a post-training compilation target. CPN-KAN's LUT path trains natively in integer space.

**Petri Nets and machine learning.** Petri net formalisms have been used as *environments* for reinforcement learning agents in manufacturing scheduling [Li et al., 2024; 2026] and as mathematical representations of deep network structure (Deep Petri Nets [Chen et al., 2020]). Machine learning using fuzzy Petri nets [Pedrycz, 1994] places learned weights on transitions, but uses binary or fuzzy token values rather than typed continuous-valued tokens with sample identity. No prior work uses a Colored Petri Net as the primary execution substrate for a gradient-trained neural network.

**Actor model ML systems.** Ray [Moritz et al., 2018] and Akka-based distributed training systems implement the actor model for scheduling and parameter serving in ML pipelines. These systems treat the neural network as a black box to be scheduled, not as a structure whose internal computation is itself implemented in actor-model terms.

**Concurrent neural execution engines.** Pipeline-parallel training systems such as PipeDream [Narayanan et al., 2019] and Megatron-LM [Shoeybi et al., 2019] store intermediate activations across pipeline stages for use in backpropagation — functionally analogous to CPN-KAN's hidden vault places. However, these systems use synchronised tensor operations across bulk-synchronous stages, not asynchronous per-sample token routing.

---

## 9. Discussion and Limitations

**Scalability.** The current implementation is designed for experimental validation of the architectural concept. Each place actor is a single goroutine; scaling to large networks would require batched token processing within actors to amortise channel overhead. This is a straightforward engineering extension that does not alter the architectural invariants.

**Training stability.** The native integer LUT path introduces quantisation noise into the gradient signal. The Gaussian neighbourhood update provides a natural smoothing mechanism, but the interaction between neighbourhood radius, bin count, and convergence rate requires further study. Preliminary experiments suggest [TBD].

**Topology flexibility.** The YAML arc-based schema supports arbitrary non-layered topologies, including recurrent connections and skip connections, which are not demonstrated in this paper. Validating the gradient routing protocol for cyclic topologies is left to future work.

**Comparison scope.** The results in Section 7 compare CPN-KAN against standard KAN and MLP baselines on relatively small benchmarks. Evaluation on large-scale tabular datasets relevant to enterprise analytics — the intended deployment context — is ongoing.

---

## 10. Conclusion

We have presented CPN-KAN, a neural network execution engine that combines the learnable edge-function architecture of Kolmogorov-Arnold Networks with the concurrent, token-passing execution model of Colored Petri Nets. The system eliminates shared mutable state from the entire training loop, supports native fixed-point integer training without a floating-point spline intermediate, and enables live grid refinement during streaming data ingestion. To our knowledge this is the first work to use a Colored Petri Net as a neural execution substrate with gradient-trained transition functions. We release the full Go implementation at [URL TBD].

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

---

*[DRAFT — Experimental results pending. Do not circulate or post publicly until (a) patent application is filed and (b) training experiments are complete.]*
