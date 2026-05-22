package main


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
	ingress <-chan ErrorToken,
	requests <-chan ErrorRequest,
) {
	vault := make(map[uint64]ErrorToken)
	pending := make(map[uint64][]ErrorRequest)

	// Educational Comment for Beginner Go Programmers:
	// Use logln instead of fmt.Println to gate place boot prints.
	logln("[P_Loss: Loss Place] Booted. Ready to hold error tokens.")


	for {
		if ingress == nil && requests == nil {
			// Educational Comment for Beginner Go Programmers:
			// logln avoids printing this shutdown log in non-verbose modes.
			logln("[P_Loss: Loss Place] Requests and ingress closed. Shutting down.")

			return
		}

		select {

		// EVENT A: T5 pushes a new error token after computing a prediction.
		case token, ok := <-ingress:
			if !ok {
				for _, reqs := range pending {
					for _, req := range reqs {
						req.ReplyTo <- nil
					}
				}
				pending = make(map[uint64][]ErrorRequest)
				ingress = nil
				// Educational Comment for Beginner Go Programmers:
				// Gate ingress status logging under logln.
				logln("[P_Loss: Loss Place] Ingress closed.")

				continue
			}
			vault[token.TraceID] = token
			// Educational Comment for Beginner Go Programmers:
			// logf avoids printing this high-frequency token locking trace.
			logf("[P_Loss: Loss Place] Locked error for TraceID %d (err=%.6f).\n",
				token.TraceID, token.Error)


			if waiting, exists := pending[token.TraceID]; exists {
				for _, req := range waiting {
					tok, tokExists := vault[token.TraceID]
					if !tokExists {
						break
					}
					snapshot := tok
					req.ReplyTo <- &snapshot
					if !req.PeekOnly {
						delete(vault, token.TraceID)
					}
				}
				delete(pending, token.TraceID)
			}

		// EVENT B: T6 queries for an error token to use in gradient computation.
		case req, ok := <-requests:
			if !ok {
				requests = nil
				// Educational Comment for Beginner Go Programmers:
				// Gate requests status logging under logln.
				logln("[P_Loss: Loss Place] Requests closed.")

				continue
			}
			token, exists := vault[req.TraceID]
			if !exists {
				pending[req.TraceID] = append(pending[req.TraceID], req)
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
				// Educational Comment for Beginner Go Programmers:
				// Gate this high-frequency error consumption log.
				logf("[P_Loss: Loss Place] Consumed error for TraceID %d.\n", req.TraceID)

			}
		}
	}
}
