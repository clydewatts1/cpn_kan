package main

// activatedPair holds the two B-spline outputs for a single TraceID.
// P4's job is to collect one phi(x1) and one phi(x2) before releasing them.
//
// Why do we need this struct?
// T4_1 and T4_2 run concurrently and will arrive in P4 at slightly different times.
// P4 must hold the first arrival and wait for its partner before the token is "ready".
type activatedPair struct {
	// values maps featureIndex -> activated scalar array.
	// e.g. values[0] = [B] activations for feature 0
	values map[int][]float64

	// y is the true target array [B], carried forward for T5.
	y []float64

	// traceIDs is kept here for convenience when building the output token
	traceIDs []uint64
}

// AggregatedToken is what P4 sends to T5 once BOTH features for a TraceID have arrived.
// It contains the full activated vector [phi(x1), phi(x2)] plus the target Y.
type AggregatedToken struct {
	BatchID  uint64
	TraceIDs []uint64
	Phi      [][]float64 // [phi(x1)[B], phi(x2)[B], ...]
	Y        []float64
}

// AggregatedTokenRequest does X.
type AggregatedTokenRequest struct {
	TraceID  uint64
	PeekOnly bool
	ReplyTo  chan *AggregatedToken
}

// P4AggregationPlace is the fan-in synchronisation Place.
// It collects activated feature tokens from T4_1 and T4_2.
// Only when BOTH features for a given TraceID have arrived does P4 mark
// that token as "ready" and make it available to T5.
//
// ingress         : channel receiving Envelopes from T4_1 and T4_2
// requests        : channel receiving queries from T5
// numFeatures     : how many features to wait for before a token is "ready" (2 in our case)
func P4AggregationPlace(ingressPlace *Place[ForwardPayload], requests <-chan AggregatedTokenRequest, numFeatures int) {
	// pending holds partial tokens — arrived from one T4 but still waiting for the other.
	// Key = TraceID (first TraceID in the batch)
	pending := make(map[uint64]*activatedPair)

	// ready holds fully assembled tokens — both features arrived, waiting for T5.
	// Key = TraceID
	ready := make(map[uint64]AggregatedToken)
	pendingRequests := make(map[uint64][]AggregatedTokenRequest)

	// Educational Comment for Beginner Go Programmers:
	// We use the `logln` helper instead of `fmt.Println` to gate place startup logs.
	logln("[P4: Aggregation Place] Booted up. Waiting for activated features...")

	for {
		if ingressPlace == nil && requests == nil {
			// Educational Comment for Beginner Go Programmers:
			// Replacing `fmt.Println` with `logln` to gate shutdown details.
			logln("[P4: Aggregation Place] Requests and ingress closed. Shutting down.")
			return
		}

		select {

		// EVENT A: A T4 worker pushes an activated feature token in.
		case token, ok := <-ingressPlace.Queue:
			if !ok {
				for _, reqs := range pendingRequests {
					for _, req := range reqs {
						req.ReplyTo <- nil
					}
				}
				pendingRequests = make(map[uint64][]AggregatedTokenRequest)
				ingressPlace = nil // No more activated features coming in.

				// Educational Comment for Beginner Go Programmers:
				// Conditional log helper.
				logln("[P4: Aggregation Place] Ingress closed.")
				continue
			}

			batchID := token.BatchID
			traceID := token.TraceIDs[0]
			featureIdx := token.Payload.FeatureIndices[0] // Which feature is this? (0 or 1)

			// Extract B scalar activations
			B := len(token.Payload.X)
			activatedVals := make([]float64, B)
			for b := 0; b < B; b++ {
				activatedVals[b] = token.Payload.X[b][0]
			}

			// Look up or create the partial pair for this traceID
			pair, exists := pending[traceID]
			if !exists {
				// First feature to arrive for this traceID — create a new slot
				pair = &activatedPair{
					values:   make(map[int][]float64),
					y:        token.Payload.Y,
					traceIDs: token.TraceIDs,
				}
				pending[traceID] = pair
			}

			// Store this feature's activated values
			pair.values[featureIdx] = activatedVals

			// Educational Comment for Beginner Go Programmers:
			// Replacing `fmt.Printf` with `logf` to conditionalize token-level receipt logs.
			logf("[P4: Aggregation Place] TraceID %d — received feature [%d]. Have %d/%d features.\n",
				traceID, featureIdx, len(pair.values), numFeatures)

			// Check if ALL features for this traceID have now arrived
			if len(pair.values) == numFeatures {
				// Assemble the full Phi vector in feature-index order
				phi := make([][]float64, numFeatures)
				for i := 0; i < numFeatures; i++ {
					phi[i] = pair.values[i]
				}

				// Move from 'pending' to 'ready'
				ready[traceID] = AggregatedToken{
					BatchID:  batchID,
					TraceIDs: pair.traceIDs,
					Phi:      phi,
					Y:        pair.y,
				}
				delete(pending, traceID)

				// Educational Comment for Beginner Go Programmers:
				// Replacing token completeness print with conditional `logf`.
				logf("[P4: Aggregation Place] TraceID %d is COMPLETE. ready for T5.\n", traceID)

				if waiting, exists := pendingRequests[traceID]; exists {
					for _, req := range waiting {
						tok, tokExists := ready[traceID]
						if !tokExists {
							break
						}
						tokCopy := tok
						req.ReplyTo <- &tokCopy
						if !req.PeekOnly {
							delete(ready, traceID)
						}
					}
					delete(pendingRequests, traceID)
				}
			}

		// EVENT B: T5 asks for a completed token.
		case req, ok := <-requests:
			if !ok {
				requests = nil

				// Educational Comment for Beginner Go Programmers:
				// Conditional log helper.
				logln("[P4: Aggregation Place] Requests closed.")
				continue
			}
			token, exists := ready[req.TraceID]
			if !exists {
				pendingRequests[req.TraceID] = append(pendingRequests[req.TraceID], req)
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

				// Educational Comment for Beginner Go Programmers:
				// Replacing extraction logs with conditional `logf`.
				logf("[P4: Aggregation Place] Extracted and removed TraceID %d.\n", req.TraceID)
			}
		}
	}
}
