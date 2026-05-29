# **P_H_HiddenPlace.md**

## **Classification**
* **Type:** Space (Place / State Manager)

---

## **Summary for the Layman**
Think of `P_H_HiddenPlace` as an **aggregation bucket** for a hidden node in our neural network. 

During the forward calculation pass, multiple features send their calculated outputs (contributions) to this hidden node. Because these calculations happen in parallel, they arrive at different times. 

This place acts as a smart bucket: it gathers all the contributions for a specific tracking number (TraceID). Once all expected inputs have arrived, it adds them all together into a single sum. It then packages this sum and makes it available to the workers in the next layer of the network.

---

## **CPN/KAN Details**
From the **Colored Petri Net (CPN)** and **Kolmogorov-Arnold Network (KAN)** perspective:
* **Place Function ($S_H$):** Acts as the fan-in accumulator for a hidden node $j$.
* **Token Color:** 
  - Receives `Envelope` tokens carrying intermediate spline outputs $\phi_{j,i}(x_i)$ from incoming edges.
  - Sums these inputs to compute the hidden activation value: $h_j = \sum_i \phi_{j,i}(x_i)$.
  - Emits a combined `Envelope` token containing this summed value $h_j$ under `X[0]`.
* **Coordination:** Employs the Two-Phase Commit protocol (`PeekOnly` requests) to coordinate with downstream Layer-2 transitions, ensuring that no worker pulls the activation until all components are ready.

---

## **Explanation of the Go Code**
The file defines the active Goroutine and helper structs:

1. **Helper Struct:**
   - `hiddenPair`: Holds the dictionary of arrived feature values (`featureIndex -> value`) and the true output label `Y` for a given `TraceID`.
2. **Actor Memory:**
   - `pending := make(map[uint64]*hiddenPair)`: Tracks partial inputs that are still waiting for other features to arrive.
   - `ready := make(map[uint64]Envelope)`: Holds completed, summed activation envelopes.
   - `pendingRequests := make(map[uint64][]TokenRequest)`: Holds downstream requests waiting for their target TraceID to finish summing.
3. **Summation Routine:**
   - **Ingress (`case token, ok := <-ingress`):** Saves the feature activation in the `hiddenPair`. When `len(pair.values) == numInputs`, it sums the values, creates a new `Envelope` token, puts it in `ready`, deletes the trace ID from `pending`, and fulfills any queued requests in `pendingRequests`.
   - **Requests (`case req, ok := <-requests`):** Checks if the TraceID exists in `ready`. If it does, it sends the token copy. If `!req.PeekOnly`, it deletes it from the `ready` map. If it does not exist, it appends the request to `pendingRequests` to be fulfilled later.
