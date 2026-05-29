# **P_H_VaultPlace.md**

## **Classification**
* **Type:** Space (Place / State Manager)

---

## **Summary for the Layman**
Think of `P_H_VaultPlace` as a **safe deposit box** for the hidden node activations. 

When the network is doing its forward pass calculations (making a prediction), it calculates intermediate values at the hidden nodes. We need these exact same values later during training (the backward pass) to calculate how to adjust the network's weights. 

This place simply saves a copy of those intermediate values, tagged by their tracking number (TraceID). During the training phase, the training workers request these saved values to compute weight updates.

---

## **CPN/KAN Details**
From the **Colored Petri Net (CPN)** and **Kolmogorov-Arnold Network (KAN)** perspective:
* **Place Function ($S_{H\_Vault}$):** Serves as a temporal storage cache to support stateless backpropagation.
* **Token Color:** Stores `Envelope` tokens containing the raw hidden activation $h_j$ before it gets transformed by Layer-2 edge splines.
* **Stateless Backpropagation Support:** By storing the pre-activation value $h_j$ by `TraceID` during the feed-forward pass, we avoid having to map and trace memory paths during training. The backpropagation transitions can query this vault to obtain the exact input value at which the spline basis functions must be evaluated to compute gradients.

---

## **Explanation of the Go Code**
The file defines a simple Actor Goroutine:

1. **Actor Memory:**
   - `vault := make(map[uint64]Envelope)`: Maps `TraceID` to the saved activation `Envelope`.
   - `pending := make(map[uint64][]TokenRequest)`: Queues requests that arrive before the data has been stored.
2. **Event Loop (`select`):**
   - **Ingress (`case token, ok := <-ingress`):** 
     Stores the incoming envelope in the `vault` and fulfills any matching requests queued in `pending`.
   - **Requests (`case req, ok := <-requests`):**
     Retrieves the envelope from the `vault`.
     - If it exists, it sends it back. If `!req.PeekOnly` (Consume), it deletes the envelope from the map.
     - If it does not exist, it registers the request in the `pending` map to wait for the ingress.
