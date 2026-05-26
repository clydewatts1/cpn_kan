# **P_Grad_GradientPlace.md**

## **Classification**
* **Type:** Space (Place / State Manager)

---

## **Summary for the Layman**
Think of `P_Grad_GradientPlace` as a **bulletin board** for gradient directions (mathematical corrections) during the learning process. When the network calculates how to fix its predictions, it posts instructions (gradients) for the hidden nodes. 

Since multiple parallel connections (workers) need to read these same instructions to adjust their weights, we cannot delete the instruction as soon as the first worker reads it. Instead, the board keeps track of how many workers have read the instruction. Only after **all** expected workers have received their copy is the instruction erased from the board to save space.

---

## **CPN/KAN Details**
From the **Colored Petri Net (CPN)** and **Kolmogorov-Arnold Network (KAN)** perspective:
* **Place Function ($S_{grad}$):** Holds the backpropagated error gradients for the hidden layer nodes.
* **Token Color:** Stores `GradientToken`s (defined in [core_structures.go](file:///c:/KANCPN/cpn_kan/core_structures.go)), which contain the `TraceID`, the `HiddenIndex`, and the gradient value `UpstreamGrad`.
* **Multi-Consumer Semantics:** 
  - Each hidden node's gradient must be read by all input-to-hidden edge transitions connected to that node.
  - The parameter `numConsumers` specifies how many times a gradient token must be read.
  - The token is deleted from memory only when the `readCount` reaches `numConsumers`.

---

## **Explanation of the Go Code**
The file defines the active Goroutine and helper structs:

1. **Helper Structs:**
   - `gradKey`: Identifies a gradient token uniquely by combining `traceID` and `hiddenIndex`.
   - `gradEntry`: Wraps the `GradientToken` and tracks its `readCount` (how many times it was consumed).
2. **Actor Memory:**
   - `vault := make(map[gradKey]*gradEntry)`: Maps each `gradKey` to its current `gradEntry`.
   - `pending := make(map[gradKey][]GradientRequest)`: Holds incoming requests for gradients that haven't arrived yet.
3. **Multi-Reader Logic:**
   - **Ingress (`case token, ok := <-ingress`):** Stores incoming gradients in the `vault` with `readCount = 0`. Fulfills any waiting requests in `pending`.
   - **Requests (`case req, ok := <-requests`):** Retrieves the entry matching the request's trace ID and hidden index. If found, it replies to the requester's private channel and increments `entry.readCount`. If `readCount >= numConsumers`, it deletes the entry from `vault`. If not found, it appends the request to `pending`.
