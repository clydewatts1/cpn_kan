# **T3_SplitterTransition.md**

## **Classification**
* **Type:** Transition

---

## **Summary for the Layman**
Think of `T3_SplitterTransition` as a **mail sorter** or a **package splitter**. 

It receives a complete data package containing multiple input values (like a list of different measurements for a single patient). It opens the package, splits the list of measurements into individual values, and packages each value into its own mini-envelope. It then routes each mini-envelope to its corresponding mailbox (one for feature 1, one for feature 2, etc.) so they can be processed in parallel. 

At the same time, it sends an exact copy of the original, unsplit package to a backup vault (`S10_SmartPlace`) so that the training system can look back at the original data later.

---

## **CPN/KAN Details**
From the **Colored Petri Net (CPN)** and **Kolmogorov-Arnold Network (KAN)** perspective:
* **Transition Function ($T_3$):** Represents the feature splitter transition.
* **Arcs:**
  - Input Arc: Consumes completed envelopes from $S_2$ sequentially by TraceID.
  - Output Arcs: 
    - Writes to multiple parallel feature places $S_3$ (`s3Ingresses []chan<- Envelope`).
    - Writes the unmodified original token to input vault $S_{10}$ (`s10Ingress chan<- Envelope`).
* **Micro-Token Generation:** Converts a multi-dimensional token $X = [x_1, x_2, \dots]$ into individual 1-dimensional micro-tokens $X_{micro} = [x_i]$, setting `FeatureIndices: []int{i}` so downstream nodes know where the value originated.

---

## **Explanation of the Go Code**
The file defines the Goroutine function `T3_SplitterTransition`:

1. **Sequential Pulling:**
   - Instead of reading whatever is available, the splitter requests specific trace IDs in order: `expectedID := uint64(1)`.
   - Sends a `TokenRequest` with `PeekOnly: false` to consume the token from $S_2$.
2. **Splitting Loop:**
   - Iterates through the input features: `for i, xValue := range consumeToken.X`.
   - Creates a new `Envelope` containing a single-element slice `X: []float64{xValue}` and metadata `FeatureIndices: []int{i}`.
   - Routes the micro-token to the channel corresponding to that feature: `s3Ingresses[i] <- microToken`.
3. **Backup Archival:**
   - Pushes a copy of the entire original token onto `s10Ingress <- *consumeToken`.
4. **Shutdown Conditions:**
   - If it receives a `nil` token from $S_2$ (indicating it has shut down), it terminates.
   - If it processes all expected tokens (`expectedID > uint64(totalExpected)`), it terminates.
