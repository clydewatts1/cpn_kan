# **S3_SmartPlace.md**

## **Classification**
* **Type:** Space (Place / State Manager) or Space Subnet (representing the input feature vaults)

---

## **Summary for the Layman**
Think of `S3_SmartPlace` as a **dedicated mailbox** for a single input feature. 

Unlike the shared feature place, this mailbox is connected to exactly **one** downstream worker. Because there is only one worker interested in this feature, the mailbox doesn't need to count reads. It simply holds the feature value until the worker asks for it, and then deletes it immediately after the worker takes it.

---

## **CPN/KAN Details**
From the **Colored Petri Net (CPN)** and **Kolmogorov-Arnold Network (KAN)** perspective:
* **Place Function ($S_3$):** Represents an input feature vault in Layer A (Feed Forward) for single-consumer configurations.
* **Token Color:** Stores `Envelope` tokens containing a single feature value (micro-envelopes).
* **Single-Consumer Routing:**
  - Used when the network architecture maps each input feature directly to a single downstream transition (e.g. 1-to-1 routing).
  - Since there is exactly one consumer, it implements the standard Two-Phase Commit protocol (Peek vs. Consume) without tracking read counts.

---

## **Explanation of the Go Code**
The file implements `S3_FeaturePlace` as an active Goroutine Actor:

1. **Actor Memory:**
   - `vault := make(map[uint64]Envelope)`: Maps `TraceID` to the stored `Envelope`.
2. **Event Loop (`select`):**
   - **Ingress (`case newToken, ok := <-ingress`):** 
     Saves the incoming envelope in the `vault`.
   - **Requests (`case req := <-requests`):**
     Retrieves the envelope for the requested `TraceID`.
     - If it exists, it sends it back. If `req.PeekOnly` is false (Consume), it deletes the envelope from the `vault` immediately.
     - If it does not exist, it replies with `nil`.
