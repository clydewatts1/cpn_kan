# **P_W_SplineWeightPlace.md**

## **Classification**
* **Type:** Space (Place / State Manager)

---

## **Summary for the Layman**
Think of `P_W_SplineWeightPlace` as the **owner and curator** of the math parameters (weights) for a single connection in our network. 

In our neural network, each connection is defined by a mathematical curve (a spline) rather than a single number. This curve is defined by a set of control points (weights). 

To prevent confusion and errors, only this one place is allowed to touch or edit these control points. It handles:
- **Reads:** Giving workers a copy of the current weights so they can make predictions.
- **Updates:** Adjusting the weights after learning from a mistake.
- **Grid Changes:** Making the curve finer (extending) or coarser (reducing) while preserving its overall shape, like adding or removing resolution from a digital drawing.

---

## **CPN/KAN Details**
From the **Colored Petri Net (CPN)** and **Kolmogorov-Arnold Network (KAN)** perspective:
* **Place Function ($S_W$):** Encapsulates the complete mutable state of a KAN edge (B-spline weights, knot grid, spline order, domain bounds).
* **Token Color:** Does not pass standard data tokens; instead, it manages its internal `SplineWeights` and `LutWeights` structs. It interacts with transitions via control channels.
* **Stateless Transition Coordination:** By placing all mutable weight state in this place, the forward and backprop transitions remain entirely stateless, making it easy to run them in parallel without locks.
* **Grid Operations:**
  - **Grid Extension:** interpolates the current spline curve at Greville collocation points of a finer grid size, preserving the learned mathematical function while increasing grid resolution.
  - **Grid Reduction:** projects the spline onto a coarser grid of Greville collocation points, reducing resolution when appropriate.

---

## **Explanation of the Go Code**
The file defines the active Goroutine `P_W_SplineWeightPlace` which manages:

1. **State variables:**
   - `current SplineWeights`: Internal spline weights and grid configuration.
   - `currentLut *LutWeights`: Quantized Lookup Table (LUT) weights for the parallel execution path.
2. **Channels (Interfaces):**
   - `reads`: Handles `WeightReadRequest`. Returns a deep copy of either the spline weights or LUT weights snapshot to prevent race conditions.
   - `updates`: Handles `WeightUpdateRequest`. Replaces the internal weights with new ones computed by the backpropagation transitions.
   - `extends`: Handles `GridExtendRequest`. Expands the grid and re-fits weights.
   - `reduces`: Handles `GridReduceRequest`. Compresses the grid and re-fits weights.
3. **Greville Collocation Point Calculation:**
   For a B-spline of order $k$ and grid $t$, the Greville points are computed as the moving average of knot locations:
   $$x_i = \frac{1}{k} \sum_{j=1}^k t_{i+j}$$
   These points represent the locations where the spline basis functions are most active, allowing us to sample the old curve to fit new weights.
