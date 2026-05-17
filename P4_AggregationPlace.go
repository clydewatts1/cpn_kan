package main

import "fmt"

// activatedPair holds the two B-spline outputs for a single TraceID.
// P4's job is to collect one phi(x1) and one phi(x2) before releasing them.
//
// Why do we need this struct?
// T4_1 and T4_2 run concurrently and will arrive in P4 at slightly different times.
// P4 must hold the first arrival and wait for its partner before the token is "ready".
type activatedPair struct {
	// values maps featureIndex -> activated scalar.
	// e.g. values[0] = phi(x1), values[1] = phi(x2)
	values map[int]float64

	// y is the true target, carried forward for T5 to use in logging.
	// Both T4_1 and T4_2 carry Y, so we just take whichever arrives first.
	y []float64

	// traceID is kept here for convenience when building the output Envelope
	traceID uint64
}

// AggregatedToken is what P4 sends to T5 once BOTH features for a TraceID have arrived.
// It contains the full activated vector [phi(x1), phi(x2)] plus the target Y.
type AggregatedToken struct {
	TraceID uint64
	Phi     []float64 // [phi(x1), phi(x2), ...] — all activated features, in order
	Y       []float64 // True target for this sample
}

// AggregatedTokenRequest is how T5 asks P4 for a complete token.
// Same Peek/Consume two-phase pattern as the other Places.
type AggregatedTokenRequest struct {
	TraceID  uint64
	PeekOnly bool
	ReplyTo  chan *AggregatedToken
}

// P4_AggregationPlace is the fan-in synchronisation Place.
// It collects activated feature tokens from T4_1 and T4_2.
// Only when BOTH features for a given TraceID have arrived does P4 mark
// that token as "ready" and make it available to T5.
//
// ingress         : channel receiving Envelopes from T4_1 and T4_2
// requests        : channel receiving queries from T5
// numFeatures     : how many features to wait for before a token is "ready" (2 in our case)
func P4_AggregationPlace(ingress <-chan Envelope, requests <-chan AggregatedTokenRequest, numFeatures int) {
	// pending holds partial tokens — arrived from one T4 but still waiting for the other.
	// Key = TraceID
	pending := make(map[uint64]*activatedPair)

	// ready holds fully assembled tokens — both features arrived, waiting for T5.
	// Key = TraceID
	ready := make(map[uint64]AggregatedToken)

	fmt.Println("[P4: Aggregation Place] Booted up. Waiting for activated features...")

	for {
		select {

		// EVENT A: A T4 worker pushes an activated feature token in.
		case token, ok := <-ingress:
			if !ok {
				ingress = nil // No more activated features coming in.
				fmt.Println("[P4: Aggregation Place] Ingress closed.")
				continue
			}

			traceID := token.TraceID
			featureIdx := token.FeatureIndices[0] // Which feature is this? (0 or 1)
			activatedVal := token.X[0]            // The phi(x) scalar

			// Look up or create the partial pair for this TraceID
			pair, exists := pending[traceID]
			if !exists {
				// First feature to arrive for this TraceID — create a new slot
				pair = &activatedPair{
					values:  make(map[int]float64),
					y:       token.Y,
					traceID: traceID,
				}
				pending[traceID] = pair
			}

			// Store this feature's activated value
			pair.values[featureIdx] = activatedVal

			fmt.Printf("[P4: Aggregation Place] TraceID %d — received feature [%d] = %.6f. Have %d/%d features.\n",
				traceID, featureIdx, activatedVal, len(pair.values), numFeatures)

			// Check if ALL features for this TraceID have now arrived
			if len(pair.values) == numFeatures {
				// Assemble the full Phi vector in feature-index order
				phi := make([]float64, numFeatures)
				for i := 0; i < numFeatures; i++ {
					phi[i] = pair.values[i]
				}

				// Move from 'pending' to 'ready'
				ready[traceID] = AggregatedToken{
					TraceID: traceID,
					Phi:     phi,
					Y:       pair.y,
				}
				delete(pending, traceID)

				fmt.Printf("[P4: Aggregation Place] TraceID %d is COMPLETE. Phi: %v — ready for T5.\n",
					traceID, phi)
			}

		// EVENT B: T5 asks for a completed token.
		case req := <-requests:
			token, exists := ready[req.TraceID]
			if !exists {
				// Not ready yet — either still waiting for a feature or hasn't started arriving.
				req.ReplyTo <- nil
				continue
			}

			if req.PeekOnly {
				// Phase 1: Just confirm it exists. Send a pointer to a copy.
				tokenCopy := token
				req.ReplyTo <- &tokenCopy
			} else {
				// Phase 2: Hand it over and remove from vault.
				tokenCopy := token
				req.ReplyTo <- &tokenCopy
				delete(ready, req.TraceID)
				fmt.Printf("[P4: Aggregation Place] Extracted and removed TraceID %d.\n", req.TraceID)
			}
		}
	}
}
