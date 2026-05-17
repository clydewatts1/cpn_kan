# Project: Concurrent KAN-CPN Prototype
**Environment:** Go (Standard Library Only), Windows.
**Methodology:** "Antigravity" - Build low and slow. Prove the pipe works before adding the next joint.

## 1. Core Philosophy (The Actor Model CPN)
* **Nodes are Goroutines:**
  * **Places (State Managers):** Manage internal memory, synchronize tokens by `TraceID`.
  * **Transitions (Stateless Workers):** Execute raw math and routing.
* **Edges are Channels (Arcs):** Native Go channels providing backpressure and strict typing.
* **No Global Locks:** State is strictly localized.

## 2. Token Architecture (Fat Tokens)
* Data travels in Envelopes containing the mathematical value AND a unique `TraceID`.
* **Stateless Backpropagation:** The original input data is carried all the way to the end of the Feed Forward layer so the Backward Propagation layer does not need to perform complex memory lookups.

## 3. Network Topology (Two-Stroke Engine)
* **Layer A: Feed Forward Layer**
  * *Responsibility:* Ingestion, routing, and B-spline math.
  * *Flow:* Raw Data -> [Forward Transitions & Places] -> Final Prediction + Original Data (Fat Token).
* **Layer B: Backward Propagation Layer**
  * *Responsibility:* Error calculation and Spline updating.
  * *Flow:* Prediction -> [Loss Transition] -> Error Token -> [Reverse Transitions] -> Spline Update.

## 4. Current Build Status
* [ ] **Step 1:** Build the Feed Forward Layer (Raw data to Prediction).
* [ ] **Step 2:** Build the Backward Propagation Layer (Prediction to Spline Update).