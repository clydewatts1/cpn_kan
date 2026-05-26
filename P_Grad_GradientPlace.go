package main


// gradKey identifies one upstream gradient token by sample TraceID and hidden node.
type gradKey struct {
	traceID     uint64
	hiddenIndex int
}

// gradAccumulator aggregates gradient contributions for a given TraceID and hidden node.
type gradAccumulator struct {
	sum   float64
	count int
}

// gradReady tracks how many layer-1 workers have read this gradient.
// We only remove it once all expected consumers have successfully read it.
type gradReady struct {
	token     GradientToken
	readCount int
}

// P_Grad_GradientPlace stores upstream gradients produced by layer-2 backprop.
// It accumulates numInputs contributions before making the gradient ready,
// and deletes the token only after it has been consumed numConsumers times.
func P_Grad_GradientPlace(ingress <-chan GradientToken, requests <-chan GradientRequest, numInputs int, numConsumers int) {
	pendingGrads := make(map[gradKey]*gradAccumulator)
	readyGrads := make(map[gradKey]*gradReady)
	pendingRequests := make(map[gradKey][]GradientRequest)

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
				for _, reqs := range pendingRequests {
					for _, req := range reqs {
						req.ReplyTo <- nil
					}
				}
				pendingRequests = make(map[gradKey][]GradientRequest)
				// Educational Comment for Beginner Go Programmers:
				// Gate ingress status logging under logln.
				logln("[P_Grad: Gradient Place] Ingress closed.")

				return
			}

			k := gradKey{traceID: token.TraceID, hiddenIndex: token.HiddenIndex}
			accum, exists := pendingGrads[k]
			if !exists {
				accum = &gradAccumulator{}
				pendingGrads[k] = accum
			}
			accum.sum += token.UpstreamGrad
			accum.count++

			if accum.count == numInputs {
				readyGrads[k] = &gradReady{
					token: GradientToken{
						TraceID:      token.TraceID,
						HiddenIndex:  token.HiddenIndex,
						UpstreamGrad: accum.sum,
					},
					readCount: 0,
				}
				delete(pendingGrads, k)

				if waiting, exists := pendingRequests[k]; exists {
					for _, req := range waiting {
						entry, stillExists := readyGrads[k]
						if !stillExists {
							break
						}
						tokenCopy := entry.token
						req.ReplyTo <- &tokenCopy
						entry.readCount++
						if entry.readCount >= numConsumers {
							delete(readyGrads, k)
						}
					}
					delete(pendingRequests, k)
				}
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
			entry, exists := readyGrads[k]
			if !exists {
				pendingRequests[k] = append(pendingRequests[k], req)
				continue
			}

			tokenCopy := entry.token
			req.ReplyTo <- &tokenCopy

			entry.readCount++
			if entry.readCount >= numConsumers {
				delete(readyGrads, k)
			}
		}
	}
}
