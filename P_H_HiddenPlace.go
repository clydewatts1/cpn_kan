package main

import "fmt"

// hiddenPair stores partial feature contributions for one hidden node and one TraceID.
// We hold contributions until all expected inputs have arrived, then release one hidden token.
type hiddenPair struct {
	values map[int]float64
	y      []float64
}

// P_H_HiddenPlace is a fan-in actor for one hidden node.
// It waits for all feature contributions for a TraceID, sums them into h, and serves
// the assembled token through the same two-phase request protocol used across the net.
func P_H_HiddenPlace(hiddenIndex int, ingress <-chan Envelope, requests <-chan TokenRequest, numInputs int) {
	pending := make(map[uint64]*hiddenPair)
	ready := make(map[uint64]Envelope)

	fmt.Printf("[P_H%d: Hidden Place] Booted. Waiting for %d inputs per TraceID.\n", hiddenIndex, numInputs)

	for {
		select {
		case token, ok := <-ingress:
			if !ok {
				fmt.Printf("[P_H%d: Hidden Place] Ingress closed.\n", hiddenIndex)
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

				ready[traceID] = Envelope{
					TraceID:        traceID,
					FeatureIndices: []int{hiddenIndex},
					X:              []float64{sum},
					Y:              pair.y,
				}
				delete(pending, traceID)
				fmt.Printf("[P_H%d: Hidden Place] TraceID %d complete. h=%.6f\n", hiddenIndex, traceID, sum)
			}

		case req := <-requests:
			token, exists := ready[req.TraceID]
			if !exists {
				req.ReplyTo <- nil
				continue
			}

			tokenCopy := token
			req.ReplyTo <- &tokenCopy
			if !req.PeekOnly {
				delete(ready, req.TraceID)
			}
		}
	}
}
