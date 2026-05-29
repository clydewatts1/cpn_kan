# **S3_SharedFeaturePlace.md**

## **Classification**
* **Type:** Space (Place / State Manager) or Space Subnet (representing the input feature vaults)

---

## **Summary for the Layman**
Think of `S3_SharedFeaturePlace` as a **shared resource counter**. 

In our neural network, a single input feature (like the first input) is connected to multiple hidden nodes in the next layer. This means multiple workers need to read the exact same feature value. 

If the first worker deleted the feature value after reading it, the other workers wouldn't be able to get it! This place solves the problem by keeping the feature value safe and counting how many workers have read it. Only when **all** expected workers have received their copy is the feature value deleted from the vault to free up memory.

---

## **CPN/KAN Details**
From the **Colored Petri Net (CPN)** and **Kolmogorov-Arnold Network (KAN)** perspective:
* **Place Function ($S_3$):** Represents a shared feature storage vault in Layer A (Feed Forward).
* **Token Color:** Stores `Envelope` tokens containing a single feature value (micro-tokens).
* **Multi-Consumer Synchronization:**
  - Used in fully-connected KAN architectures where each input feature $i$ feeds into multiple hidden nodes $j$ in the next layer.
  - The parameter `numConsumers` defines how many downstream transitions need to consume this feature token.
  - The place maintains a `readCount` for each `TraceID`. It only deletes the token from the map when `readCount` reaches `numConsumers`.

---

## **Explanation of the Go Code**
The file defines the active Goroutine and helper structs:

1. **Helper Struct:**
   - `sharedFeatureEntry`: Wraps the feature `Envelope` and tracks its `readCount`.
2. **Actor Memory:**
   - `vault := make(map[uint64]*sharedFeatureEntry)`: Maps `TraceID` to `sharedFeatureEntry`.
   - `pending := make(map[uint64][]TokenRequest)`: Holds incoming requests for trace IDs that have not arrived yet.
3. **Event Loop (`select`):**
   - **Ingress (`case token, ok := <-ingress`):** 
     Stores the token in the `vault` and fulfills any waiting requests in `pending`, incrementing the `readCount` for each consume request and deleting the token if it reaches `numConsumers`.
   - **Requests (`case req, ok := <-requests`):**
     Retrieves the token for the requested `TraceID`.
     - If found, it sends a copy. If `!req.PeekOnly` (Consume), it increments the `readCount`. If `readCount >= numConsumers`, it deletes the token from the `vault`.
     - If not found, it appends the request to `pending` to wait.
