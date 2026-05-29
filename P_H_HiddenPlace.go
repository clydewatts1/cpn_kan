package main


// hiddenPair stores partial feature contributions for one hidden node and one TraceID.
// We hold contributions until all expected inputs have arrived, then release one hidden token.
type hiddenPair struct {
	values map[int]float64
	y      []float64
}

// hiddenReady wraps the assembled hidden token with a read count, allowing it
// to be safely consumed by multiple downstream edge transition workers before deletion.
type hiddenReady struct {
	token     Envelope
	readCount int
}

// P_H_HiddenPlace is a fan-in actor for one hidden node.
// It waits for all feature contributions for a TraceID, sums them into h, and serves
// the assembled token to numConsumers downstream workers.
func P_H_HiddenPlace(hiddenIndex int, ingress <-chan Envelope, requests <-chan TokenRequest, numInputs int, numConsumers int) {
	pending := make(map[uint64]*hiddenPair)
	ready := make(map[uint64]*hiddenReady)
	pendingRequests := make(map[uint64][]TokenRequest)

	// Educational Comment for Beginner Go Programmers:
	// Use logf instead of fmt.Printf to make booting prints conditional.
	logf("[P_H%d: Hidden Place] Booted. Waiting for %d inputs per TraceID.\n", hiddenIndex, numInputs)


	for {
		if ingress == nil && requests == nil {
			// Educational Comment for Beginner Go Programmers:
			// logf avoids printing this shutdown log in non-verbose modes.
			logf("[P_H%d: Hidden Place] Requests and ingress closed. Shutting down.\n", hiddenIndex)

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
				pendingRequests = make(map[uint64][]TokenRequest)
				// Educational Comment for Beginner Go Programmers:
				// Gate ingress status logging under logf.
				logf("[P_H%d: Hidden Place] Ingress closed.\n", hiddenIndex)

				return
			}

			traceID := token.TraceID
			featureIndex := token.FeatureIndices[0]
			phiVal := token.X[0]

			pair, exists := pending[traceID]
			if !exists {
				pair = &hiddenPair{
					values: make(map[int]float64),
					y:      token.Y,
				}
				pending[traceID] = pair
			}

			pair.values[featureIndex] = phiVal

			if len(pair.values) == numInputs {
				sum := 0.0
				for i := 0; i < numInputs; i++ {
					sum += pair.values[i]
				}

				ready[traceID] = &hiddenReady{
					token: Envelope{
						TraceID:        traceID,
						FeatureIndices: []int{hiddenIndex},
						X:              []float64{sum},
						Y:              pair.y,
					},
					readCount: 0,
				}
				delete(pending, traceID)
				// Educational Comment for Beginner Go Programmers:
				// Gate high-frequency token assembly logging under logf.
				logf("[P_H%d: Hidden Place] TraceID %d complete. h=%.6f\n", hiddenIndex, traceID, sum)


				if waiting, exists := pendingRequests[traceID]; exists {
					for _, req := range waiting {
						entry, tokExists := ready[traceID]
						if !tokExists {
							break
						}
						tokCopy := entry.token
						req.ReplyTo <- &tokCopy
						if !req.PeekOnly {
							entry.readCount++
							if entry.readCount >= numConsumers {
								delete(ready, traceID)
							}
						}
					}
					delete(pendingRequests, traceID)
				}
			}

		case req, ok := <-requests:
			if !ok {
				requests = nil
				// Educational Comment for Beginner Go Programmers:
				// Gate requests status logging under logf.
				logf("[P_H%d: Hidden Place] Requests closed.\n", hiddenIndex)

				continue
			}
			entry, exists := ready[req.TraceID]
			if !exists {
				pendingRequests[req.TraceID] = append(pendingRequests[req.TraceID], req)
				continue
			}

			tokenCopy := entry.token
			req.ReplyTo <- &tokenCopy
			if !req.PeekOnly {
				entry.readCount++
				if entry.readCount >= numConsumers {
					delete(ready, req.TraceID)
				}
			}
		}
	}
}
