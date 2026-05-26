# **ForwardEdgeTransition.md**

## **Classification**
* **Type:** Transition (Instantiated as a **Transition Subnet** of parallel edge workers)

---

## **Summary for the Layman**
Think of `ForwardEdgeTransition` as a **mathematical curved filter** on a pipeline. 

During the forward pass (making predictions), it reads an input value from a feature vault. Then, it contacts the weight owner (`P_W_SplineWeightPlace`) to get a snapshot of the latest mathematical curve settings. It passes the input value through this curve (evaluating the spline math) to calculate the transformed output. 

Finally, it pushes the result to the next layer. If it is in the hidden layer, it also drops a copy of the input value into a vault (`P_H_VaultPlace`) so the training workers can use it later.

---

## **CPN/KAN Details**
From the **Colored Petri Net (CPN)** and **Kolmogorov-Arnold Network (KAN)** perspective:
* **Transition Function ($T_4$):** Evaluates the KAN edge function $x \mapsto \phi(x)$ on a specific network connection.
* **Stateless Operation:** The transition itself holds no parameters. It obtains the spline weights and knot grid from its corresponding weight place $S_W$ at run-time, allowing the transition to remain thread-safe and re-entrant.
* **KAN Edge Evaluation:**
  - Evaluates the B-spline function: $\phi(x) = \sum_i w_i B_{i,k}(x)$.
  - Uses the Cox-de Boor recursion algorithm via [EvaluateSpline](file:///c:/KANCPN/cpn_kan/spline_math.go#L36) to compute B-spline basis activations.
* **Subnet Architecture:** When instantiated in parallel for each edge in a layer (e.g. 4 edges for a 2x2 layer), these individual transitions form a **Transition Subnet** that executes KAN evaluations concurrently.

---

## **Explanation of the Go Code**
The file defines the `ForwardEdgeTransition` struct and its `Run` method:

1. **Struct Parameters:**
   - `fromIndex`: The index of the source feature.
   - `toIndex`: The index of the target node in the next layer.
   - `label`: Name of the edge (e.g., "Edge 0-0") used in debug logging.
2. **Actor Lifecycle (`Run`):**
   - Runs an infinite loop querying the source place channel (`srcRequests`).
   - Retrieves the token and requests a snapshot of the weights by writing a `WeightReadRequest` to `pwReads`.
   - Once it receives the weights, it extracts the scalar value $x$ from the token's `X[0]`.
   - Computes `phiVal := EvaluateSpline(x, sw.Weights, sw.Grid, sw.Order)`.
3. **Routing Outputs:**
   - **Vault Copy:** If `vaultIngress` is not nil (Layer 2), it sends a copy of the pre-activation input $x$ to the vault for backprop.
   - **Destination:** Sends the output envelope containing `phiVal` and the source feature index in `FeatureIndices` to `dstIngress`.
