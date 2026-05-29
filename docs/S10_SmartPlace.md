# **S10_SmartPlace.md**

## **Classification**
* **Type:** Space (Place / State Manager)

---

## **Summary for the Layman**
Think of `S10_SmartPlace` as a **backup library** that saves a perfect, untouched copy of the original input data. 

As the data passes through the network during the forward pass, it gets split, processed, and transformed. However, during training (the backward pass), the training workers need to know what the original input values were to calculate the correct adjustments for the first layer of connections. 

This place holds onto those original input values, indexed by their tracking number (TraceID), and hands them over to the first-layer training workers when requested.

---

## **CPN/KAN Details**
From the **Colored Petri Net (CPN)** and **Kolmogorov-Arnold Network (KAN)** perspective:
* **Place Function ($S_{10}$):** Serves as a state vault for the original, unmodified input feature vectors.
* **Token Color:** Stores `Envelope` tokens containing the original $X$ and $Y$ vectors before they were split or transformed.
* **Support for Layer-1 Backpropagation:** In KAN backpropagation, computing the updates for Layer-1 spline weights requires evaluating the spline basis functions at the original input values $x_i$. `S10_TestDataPlace` holds these values by `TraceID` so that the Layer-1 backpropagation edge transitions can retrieve them during the backward propagation pass.

---

## **Explanation of the Go Code**
The file implements `S10_TestDataPlace` as an active Goroutine Actor:

1. **Actor Memory:**
   - `vault := make(map[uint64]Envelope)`: Stores the original data envelopes indexed by `TraceID`.
   - `pending := make(map[uint64][]TokenRequest)`: Queues incoming requests for trace IDs that have not arrived yet.
2. **Event Loop (`select`):**
   - **Ingress (`case newToken, ok := <-ingress`):** 
     Stores the incoming envelope in the `vault` and satisfies any queued requests in `pending`.
   - **Requests (`case req, ok := <-requests`):**
     Retrieves the envelope for the requested `TraceID`.
     - If the envelope is found, it sends a copy. If `!req.PeekOnly` (Consume), it deletes the envelope from the `vault`.
     - If the envelope is not found, it appends the request to the `pending` queue to wait.
