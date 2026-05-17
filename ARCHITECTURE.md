# Project: Concurrent KAN-CPN Prototype
**Environment:** Go (Standard Library Only), Windows.
**Methodology:** "Antigravity" - Build low and slow. One Place and Transition at a time. Prove the pipe works before adding the next joint.

## 1. Core Philosophy
* **Strict CPN (Colored Petri Net) Theory:** The network is a bipartite graph. 
  * **Places** (Go Channels) hold state and tokens. They do no work.
  * **Transitions** (Goroutines) do work, calculate math, and route data. They hold no state (unless explicitly required to bypass Go channel FIFO limits).
* **No Enterprise Wrappers:** No external orchestrators, no ledgers, no DQL (yet). Pure async data flow.
* **No Global Locks:** We avoid central stores/maps at all costs to prevent bottlenecking the concurrent Goroutines. 

## 2. Token Architecture
* **The Color Set (Fat Tokens):** We use a `TraceID` attached to all data.
* **The Sidecar Bypass Pattern:** To achieve stateless backpropagation:
  * Original data `E(X,Y)` travels on a "Fast Lane" bypass channel.
  * Math (B-splines) travels on a "Slow Lane".
  * They synchronize at the very end of the network to calculate the gradient, keeping the middle of the network incredibly lightweight.

## 3. Network Topology Layers
* **Layer 0 (Ingress):** Receives raw data, stamps an atomic `TraceID`, and outputs a bound Envelope.
* **Layer 1 (The Splitter & KAN Edges):** Unbinds the Envelope into `X` and `Y`, broadcasts them to parallel paths, and performs B-spline math.
* **Layer 2 (The Summation & Loss):** Synchronizes the parallel paths using the `TraceID`, merges the math with the Bypass Envelope, calculates the error, and fires a Fat Token backwards.

## 4. Current Build Status
* [x] **Step 1:** Ingress Engine (Stamper Transition & Raw/Staging Places) built and tested.
* [ ] **Step 2:** The Splitter Transition (Unpacking and Broadcasting).