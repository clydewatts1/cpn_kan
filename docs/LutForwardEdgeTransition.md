# **LutForwardEdgeTransition.md**

## **Classification**
* **Type:** Transition (Instantiated as a **Transition Subnet** of parallel lookup workers)

---

## **Summary for the Layman**
Think of `LutForwardEdgeTransition` as a **speedy lookup chart**. 

Calculating complex curves (splines) using decimal math takes a lot of time and computing power. To make the network faster, we pre-calculate outputs for thousands of possible input values and store them in a grid table (like a multiplication table). 

When a decimal value arrives, this worker:
1. Multiplies it to convert it into a whole integer index.
2. Directly grabs the pre-calculated output from the table.
3. Converts the result back into a decimal number and sends it forward.

This replaces slow, complex mathematical calculations with incredibly fast array lookups.

---

## **CPN/KAN Details**
From the **Colored Petri Net (CPN)** and **Kolmogorov-Arnold Network (KAN)** perspective:
* **Transition Function ($T_{4\_LUT}$):** Evaluates the forward KAN edge using integer Lookup Tables (LUTs) instead of B-spline math.
* **Quantization & Fixed-Point Arithmetic:**
  - Standard floating-point values are mapped to fixed-point integers to leverage memory-efficient cache-friendly array lookups.
  - The float input $x$ is scaled by a multiplier:
    $$\text{multiplier} = 2^{\text{ScaleShift}}$$
    and converted to a 32-bit integer:
    $$x_{int} = \lfloor x \times \text{multiplier} \rfloor$$
  - The lookup index is computed via `GetLutIndex`, and the stored integer value is scaled back to float64 representation.
* **Subnet Coordination:** Instantiated concurrently for each edge to form a fast inference execution subnet.

---

## **Explanation of the Go Code**
The file defines the `LutForwardEdgeTransition` struct and its `Run` method:

1. **Quantization Lookup Logic:**
   - Retrieves the `LutWeights` snapshot from the weight place via `WeightReadRequest`.
   - Computes the scaling multiplier: `multiplier := float64(int(1 << lw.ScaleShift))`.
   - Converts the float value: `xInt := int32(x * multiplier)`.
   - Obtains the index: `idx := GetLutIndex(xInt, lw.MinX, lw.MaxX, lw.NumBins)`.
   - Retrieves the quantized output and scales it back: `phiVal := float64(lw.LUT[idx]) / multiplier`.
2. **Routing:**
   - Routes the pre-activation value to `vaultIngress` (if Layer 2) and the final scaled activation output `phiVal` to `dstIngress`.
