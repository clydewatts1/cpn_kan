package main


// gradKey identifies one upstream gradient token by sample TraceID and hidden node.
type gradKey struct {
	traceID     uint64
	hiddenIndex int
}

// gradEntry tracks how many layer-1 workers have read this gradient.
// We only remove it once all expected consumers have successfully read it.
type gradEntry struct {
	token     GradientToken
	readCount int
}

// P_Grad_GradientPlace stores upstream gradients produced by layer-2 backprop.
// Read-count semantics:
// - each successful read increments readCount
// - delete token when readCount reaches numConsumers
func P_Grad_GradientPlace(ingress <-chan GradientToken, requests <-chan GradientRequest, numConsumers int) {
	vault := make(map[gradKey]*gradEntry)
	pending := make(map[gradKey][]GradientRequest)

	// Educational Comment for Beginner Go Programmers:
	// Use logf instead of fmt.Printf to make booting prints conditional.
	logf("[P_Grad: Gradient Place] Booted. numConsumers=%d\n", numConsumers)


	for {
		if ingress == nil && requests == nil {
			// Educational Comment for Beginner Go Programmers:
			// logln avoids printing this shutdown log in non-verbose modes.
			logln("[P_Grad: Gradient Place] Requests and ingress closed. Shutting down.")

			return
		}

		select {
		case token, ok := <-ingress:
			if !ok {
				for _, reqs := range pending {
					for _, req := range reqs {
						req.ReplyTo <- nil
					}
				}
				pending = make(map[gradKey][]GradientRequest)
				// Educational Comment for Beginner Go Programmers:
				// Gate ingress status logging under logln.
				logln("[P_Grad: Gradient Place] Ingress closed.")

				return
			}

			k := gradKey{traceID: token.TraceID, hiddenIndex: token.HiddenIndex}
			vault[k] = &gradEntry{token: token, readCount: 0}

			if waiting, exists := pending[k]; exists {
				for _, req := range waiting {
					entry, stillExists := vault[k]
					if !stillExists {
						break
					}
					tokenCopy := entry.token
					req.ReplyTo <- &tokenCopy
					entry.readCount++
					if entry.readCount >= numConsumers {
						delete(vault, k)
					}
				}
				delete(pending, k)
			}

		case req, ok := <-requests:
			if !ok {
				requests = nil
				// Educational Comment for Beginner Go Programmers:
				// Gate requests status logging under logln.
				logln("[P_Grad: Gradient Place] Requests closed.")

				continue
			}
			k := gradKey{traceID: req.TraceID, hiddenIndex: req.HiddenIndex}
			entry, exists := vault[k]
			if !exists {
				pending[k] = append(pending[k], req)
				continue
			}

			tokenCopy := entry.token
			req.ReplyTo <- &tokenCopy

			entry.readCount++
			if entry.readCount >= numConsumers {
				delete(vault, k)
			}
		}
	}
}
