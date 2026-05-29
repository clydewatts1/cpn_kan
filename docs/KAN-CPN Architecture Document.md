# **Project: Concurrent KAN-CPN Prototype**

**Environment:** Go (Standard Library Only), Windows.

**Methodology:** "Antigravity" \- Build low and slow. One Place and Transition at a time. Prove the pipe works before adding the next joint.

## **1\. Core Philosophy (The Actor Model CPN)**

* **Everything is a Goroutine (Nodes):**  
  * **⭕ Places (State Managers):** Active Goroutines that manage internal memory, enforce Time-To-Live (TTL), and synchronize tokens by TraceID.  
  * **⬛ Transitions (Stateless Workers):** Active Goroutines that execute raw math, unbinding, and routing. They hold *zero* state or memory.  
* **Edges are Go Channels (Arcs):** Communication between Places and Transitions happens exclusively over strongly-typed channels, providing native backpressure and synchronization.  
* **No Global Locks:** State is strictly localized to individual Place Goroutines.

## **2\. Token Architecture (Fat Tokens)**

* Data travels in strongly-typed structs (Envelopes) containing the mathematical values AND a unique, immutable TraceID.  
* **Stateless Backpropagation:** To prevent complex memory mapping during training, the original input data (X,Y) is carried all the way to the end of the Feed Forward layer inside the token.

## **3\. Design Notation Guide**

When sketching or documenting network flows, use this standard shorthand:

* (PlaceName) \= State-holding Goroutine  
* \[TransitionName\] \= Stateless math/routing Goroutine  
* \-- DataType \--\> \= Go Channel (Arc)

**Example Flow:**

(RawQueue) \-- RawData \--\> \[Stamper\] \-- FatToken \--\> (StagingPlace)

## **4\. Network Topology (Two-Stroke Engine)**

The system is simplified into two main operational layers to decouple inference from learning.

### **Layer A: Feed Forward Layer (The Downstroke)**

**Responsibility:** Ingestion, B-spline math, and generating predictions.

**Shorthand Map:**

(IngressPlace) \-- RawData \--\> \[ForwardPass\] \-- PredictionToken \--\> (EgressPlace)

### **Layer B: Backward Propagation Layer (The Upstroke)**

**Responsibility:** Error calculation, stateless backpropagation, and spline updating.

**Shorthand Map:**

(EgressPlace) \-- PredictionToken \--\> \[LossTransition\] \-- ErrorToken \--\> \[ReversePass\] \--\> (SplineUpdate)

## **5\. Build Tracker**

* \[ \] **Phase 1:** Build Layer A (Feed Forward) \- Prove raw data can enter, get mathematically transformed asynchronously, and exit as a Fat Token.  
* \[ \] **Phase 2:** Build Layer B (Backward Propagation) \- Prove error can be calculated and routed backwards using the TraceID.
