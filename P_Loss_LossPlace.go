package main

import "fmt"

// P_Loss_LossPlace is the bridge between the forward stroke and the backward
// stroke. T5 pushes ErrorTokens in; T6_0 and T6_1 peek them out.
//
// Design note on peek vs consume:
// Both T6_0 and T6_1 need the SAME error value for a given TraceID (they're
// updating different weight vectors but share the same scalar error signal).
// We therefore use PeekOnly: true from T6 — the error token stays in the vault
// until explicitly consumed. This avoids a race where T6_0 consumes the token
// before T6_1 can read it.
func P_Loss_LossPlace(
	ingress  <-chan ErrorToken,
	requests <-chan ErrorRequest,
) {
	vault := make(map[uint64]ErrorToken)

	fmt.Println("[P_Loss: Loss Place] Booted. Ready to hold error tokens.")

	for {
		select {

		// EVENT A: T5 pushes a new error token after computing a prediction.
		case token, ok := <-ingress:
			if !ok {
				ingress = nil
				fmt.Println("[P_Loss: Loss Place] Ingress closed.")
				continue
			}
			vault[token.TraceID] = token
			fmt.Printf("[P_Loss: Loss Place] Locked error for TraceID %d (err=%.6f).\n",
				token.TraceID, token.Error)

		// EVENT B: T6 queries for an error token to use in gradient computation.
		case req := <-requests:
			token, exists := vault[req.TraceID]
			if !exists {
				req.ReplyTo <- nil
				continue
			}
			snapshot := token
			if req.PeekOnly {
				// T6 peeks — keep the token so the other T6 worker can also read it.
				req.ReplyTo <- &snapshot
			} else {
				// Explicit consume (available for future cleanup passes).
				req.ReplyTo <- &snapshot
				delete(vault, req.TraceID)
				fmt.Printf("[P_Loss: Loss Place] Consumed error for TraceID %d.\n", req.TraceID)
			}
		}
	}
}
