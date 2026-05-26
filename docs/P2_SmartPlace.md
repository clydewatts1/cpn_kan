# **P2_SmartPlace.md**

## **Classification**
* **Type:** Space (Place / State Manager)

---

## **Summary for the Layman**
Think of `P2_SmartPlace` as a **smart mail vault**. Instead of putting letters in a simple pile, it stores them in individual locked boxes indexed by a unique tracking number (TraceID). When workers downstream want to retrieve a letter, they use a **two-phase system**:
1. **Phase 1 (Peek):** They ask, "Do you have letter #42? Let me see a copy of it." The vault shows them a copy, but keeps the original locked away.
2. **Phase 2 (Consume):** Once the workers are ready to process it, they ask to take the original. The vault hands it over and removes it from memory.

If a worker asks for a letter that hasn't arrived yet, the vault doesn't say "no" and force the worker to keep asking (polling). Instead, it writes down the worker's name and delivers the letter directly to them the split second it arrives.

---

## **CPN/KAN Details**
From the **Colored Petri Net (CPN)** and **Kolmogorov-Arnold Network (KAN)** perspective:
* **Place Function ($S_2$):** This is the entry place for the feed-forward processing pipeline after data has been stamped.
* **Token Color:** Stores `Envelope` tokens (defined in [core_structures.go](file:///c:/KANCPN/cpn_kan/core_structures.go)) which contain the raw input vector, target output, and a unique `TraceID`.
* **Two-Phase Commit Pattern:** 
  - Prevents race conditions where concurrent workers steal tokens from each other.
  - Workers "peek" to verify that all inputs needed to fire a transition are available at their respective places.
  - Workers only "consume" (delete) once they are guaranteed to fire.
* **Pending Queue Mechanism:** Automatically solves scheduling hazards. It queues `TokenRequest`s in a `pending` map if the requested `TraceID` has not yet arrived, and pushes them out when the matching token is received.

---

## **Explanation of the Go Code**
The code implements `P2_SmartPlace` as an active Goroutine Actor:

1. **Private Memory maps:**
   - `vault := make(map[uint64]Envelope)`: Stores stamped envelopes by their `TraceID`.
   - `pending := make(map[uint64][]TokenRequest)`: Holds requests for trace IDs that have not arrived yet.
2. **Event Loop (`select`):**
   - **Event A: Ingress (`case newToken, ok := <-ingress`):** 
     If new data arrives, it is saved in the `vault`. The code then checks if there are any waiting requests in the `pending` map for this `TraceID`. If so, it delivers the token to them, respecting their `PeekOnly` settings (deleting the token if it's a consume request).
   - **Event B: Requests (`case req, ok := <-requests`):**
     When a transition sends a `TokenRequest`:
     - If the token does not exist in the `vault`, the request is queued in the `pending` map.
     - If it exists, the place checks `req.PeekOnly`. If true, it sends a copy (`&token`) and retains the original in the vault. If false (Consume), it sends the copy and deletes the entry from `vault`.
