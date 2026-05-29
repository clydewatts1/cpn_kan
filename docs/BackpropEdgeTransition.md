# **BackpropEdgeTransition.md**

## **Classification**
* **Type:** Transition (Instantiated as a **Transition Subnet** of parallel edge updates)

---

## **Summary for the Layman**
Think of `BackpropEdgeTransition` as a **tuner worker** in a factory. During the training pass, its job is to adjust the shape of a connection's mathematical curve so the network makes better predictions next time. 

It does this by:
1. Reading the prediction error (how far off the network was).
2. Fetching the original input value that passed through this connection.
3. Reading the current curve control points (weights) from the owner.
4. Calculating how to shift the control points to reduce the error.
5. Committing the updated weights back to the owner.
6. Passing the adjustment details back up the line so workers in earlier layers can also tune their connections.

---

## **CPN/KAN Details**
From the **Colored Petri Net (CPN)** and **Kolmogorov-Arnold Network (KAN)** perspective:
* **Transition Function ($T_7$):** Performs backpropagation training and updates for KAN edge splines.
* **Dual-Layer Versatility:** A single generic implementation is used for both layers by parameterizing the input/gradient sources:
  - **Layer 2 (Hidden-to-Output):** Reads error directly from $P_{Loss}$, evaluates basis functions using raw activations from $P_{H\_Vault}$, and calculates/emits upstream gradients to $P_{Grad}$.
  - **Layer 1 (Input-to-Hidden):** Reads upstream gradients from $P_{Grad}$, evaluates basis functions using original inputs from $S_{10}$, and terminates the backprop chain (does not write to upstream gradients).
* **Mathematical Weight Update:**
  For each control point $i$, the update rule is:
  $$w_i \leftarrow w_i + 2 \eta e B_{i,k}(x)$$
  where $\eta$ is the learning rate, $e$ is the error, and $B_{i,k}(x)$ is the B-spline basis function evaluation.
* **Upstream Gradient Emission (Chain Rule):**
  $$\frac{\partial L}{\partial h_j} = e \sum_i w_i B_{i,k}(h_j)$$

---

## **Explanation of the Go Code**
The file defines the `BackpropEdgeTransition` struct and its `Run` method:

1. **Struct Parameters:**
   - `inputIndex`: Index of the feature in the input vector.
   - `hiddenIndex`: Index of the hidden node.
   - `label`: Name of the transition for debugging.
   - `learningRate`: Step size for gradient descent.
   - `order` and `gridSize`: Knot parameters for basis calculation.
2. **Actor Update Loop (`Run`):**
   - **Step 1 (Gradient/Error):** Reads the error from `pLossRequests` (Layer 2) or gradient from `pGradRequests` (Layer 1).
   - **Step 2 (Basis Evaluation Input):** Reads the activation/input value from `basisRequests`.
   - **Step 3 (Weights Snapshot):** Reads the current weights from `pwReads`.
   - **Step 4 (Gradient Step):** Computes local basis values $B_i(x)$ for all control points, accumulates the weighted sum for chain-rule backpropagation, and calculates new weights.
   - **Step 5 (Update Commit):** Sends a `WeightUpdateRequest` to the weight place (`pwUpdates`) and waits for acknowledgement.
   - **Step 6 (Upstream Gradient):** If `gradIngress` is non-nil (Layer 2), pushes the calculated gradient upstream.
