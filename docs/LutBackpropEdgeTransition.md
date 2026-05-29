# **LutBackpropEdgeTransition.md**

## **Classification**
* **Type:** Transition (Instantiated as a **Transition Subnet** of parallel lookup update workers)

---

## **Summary for the Layman**
Think of `LutBackpropEdgeTransition` as a **table adjuster**. 

During training, when we want to adjust the pre-calculated lookup table (LUT) to reduce errors, we can't just change a single box in the table. If we did, the table would become bumpy and jagged, ruining the smooth curve shape we want. 

This worker solves that by using a **bell-curve window** (Gaussian neighborhood). When we make an adjustment to a specific spot in the table, the worker spreads a portion of that adjustment to neighboring boxes in the table, keeping the transitions smooth. It also applies a tiny pull (weight decay) to keep the numbers from growing too large.

---

## **CPN/KAN Details**
From the **Colored Petri Net (CPN)** and **Kolmogorov-Arnold Network (KAN)** perspective:
* **Transition Function ($T_{7\_LUT}$):** Performs backpropagation training directly on quantized lookup tables.
* **Gaussian Neighborhood Smoothing:**
  - Standard gradient updates on discrete bins lead to jagged approximations.
  - To maintain smooth edge properties, updates are diffused over a Gaussian neighborhood centered at the input bin index:
    $$r = \frac{\text{NumBins}}{6}$$
    $$\text{update}(i) = \eta \cdot e \cdot \exp\left(-2.5 \cdot \left(\frac{i - \text{idx}}{r}\right)^2\right)$$
* **L2 Regularization (Weight Decay):**
  Applies weight decay directly in the integer domain to stabilize the weights:
  $$\text{decay} = \frac{\text{LUT}[i]}{10000}$$
  $$\text{LUT}[i] \leftarrow \text{LUT}[i] + (\text{update}_{int}(i) - \text{decay})$$

---

## **Explanation of the Go Code**
The file defines the `LutBackpropEdgeTransition` struct and its `Run` method:

1. **Neighborhood Tuning Loop:**
   - Reads the error/gradient, basis activation, and LUT snapshot.
   - Calculates the target bin `idx` using integer arithmetic.
   - Creates a copy of the table: `newLUT := make([]int32, lw.NumBins)`.
   - Iterates through the window `idx - radius` to `idx + radius` where `radius = lw.NumBins / 6`.
   - Computes the Gaussian weight: `weight := math.Exp(-2.5 * dist * dist)`.
   - Scales the update to fixed-point integer space and applies integer weight decay.
2. **Commit and Propagate:**
   - Updates the weight place with a `WeightUpdateRequest` containing `IsLut: true` and waits for acknowledgement.
   - If `gradIngress` is non-nil, calculates and propagates the upstream gradient using the chain rule.
