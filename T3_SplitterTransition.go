package main

import (
	"sync"
)

// T3_SplitterTransition pulls fat tokens from S2, splits their X vector into
// individual features, routes micro-tokens to parallel downstream places,
// and also forwards the original unmodified token to the S10 test data vault.
func T3_SplitterTransition(s2Requests chan<- TokenRequest, s3Ingresses []chan<- Envelope, s10Ingress chan<- Envelope, totalExpected int, wg *sync.WaitGroup) {
	defer wg.Done()

	myInbox := make(chan *Envelope)

	// Because our IDs are sequential, T3 knows it needs to start looking for TraceID #1
	expectedID := uint64(1)

	// Educational Comment for Beginner Go Programmers:
	// Use logln instead of fmt.Println to gate worker startup logging.
	logln("[T3: Splitter] Worker started. Waiting for TraceID 1...")


	for {
		// Block until S2 has this TraceID, then consume it in one request.
		s2Requests <- TokenRequest{TraceID: expectedID, PeekOnly: false, ReplyTo: myInbox}
		consumeToken := <-myInbox
		if consumeToken == nil {
			// Educational Comment for Beginner Go Programmers:
			// logln prevents printing this shutdown message in non-verbose modes.
			logln("[T3: Splitter] Received shutdown signal from S2.")

			break
		}

		// Educational Comment for Beginner Go Programmers:
		// logf conditionalizes this verbose splitting message.
		logf("[T3: Splitter] Successfully extracted TraceID %d from S2. Splitting...\n", expectedID)


		// Loop over the vector (e.g., [0.1, 0.1])
		for i, xValue := range consumeToken.X {

			// Create a "Micro-Envelope" for this specific feature
			microToken := Envelope{
				TraceID:        consumeToken.TraceID,
				FeatureIndices: []int{i},          // We record exactly which feature this is!
				X:              []float64{xValue}, // A vector of length 1
				Y:              consumeToken.Y,    // Pass the target along
			}

			// Push this micro-token into the specific pipe for this feature
			s3Ingresses[i] <- microToken
			// Educational Comment for Beginner Go Programmers:
			// Use logf to mute detailed routing traces.
			logf("  -> Routed TraceID %d, Feature [%d] to S3 Vault #%d\n", microToken.TraceID, i, i)

		}

		// Also forward the original, unmodified token to the S10 test data vault.
		// This preserves the full vector for downstream comparison or validation.
		s10Ingress <- *consumeToken
		// Educational Comment for Beginner Go Programmers:
		// Gate high-frequency token forwarding print behind logf.
		logf("  -> Forwarded original TraceID %d to S10 Test Vault\n", consumeToken.TraceID)


		// Move on to the next ID
		expectedID++

		// If we've processed all the tokens we expected, we can shut down this worker.
		if expectedID > uint64(totalExpected) {
			// Educational Comment for Beginner Go Programmers:
			// Mute final completion summary print in quiet mode using logln.
			logln("[T3: Splitter] All expected tokens processed. Shutting down worker.")

			break
		}
	}
}
