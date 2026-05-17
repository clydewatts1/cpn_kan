package main

import (
	"fmt"
	"sync"
	"time"
)

// T3_SplitterTransition pulls fat tokens from S2, splits their X vector into
// individual features, routes micro-tokens to parallel downstream places,
// and also forwards the original unmodified token to the S10 test data vault.
func T3_SplitterTransition(s2Requests chan<- TokenRequest, s3Ingresses []chan<- Envelope, s10Ingress chan<- Envelope, totalExpected int, wg *sync.WaitGroup) {
	defer wg.Done()

	myInbox := make(chan *Envelope)

	// Because our IDs are sequential, T3 knows it needs to start looking for TraceID #1
	expectedID := uint64(1)

	fmt.Println("[T3: Splitter] Worker started. Waiting for TraceID 1...")

	for {
		// --- PHASE 1: PEEK ---
		s2Requests <- TokenRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: myInbox}
		peekToken := <-myInbox

		if peekToken == nil {
			// S2 doesn't have it yet! It might still be processing in T1/T2.
			// We sleep for a tiny fraction of a second so we don't hog the CPU, then loop and ask again.
			time.Sleep(5 * time.Millisecond)
			continue
		}

		// --- PHASE 2: CONSUME ---
		s2Requests <- TokenRequest{TraceID: expectedID, PeekOnly: false, ReplyTo: myInbox}
		consumeToken := <-myInbox

		if consumeToken != nil {
			fmt.Printf("[T3: Splitter] Successfully extracted TraceID %d from S2. Splitting...\n", expectedID)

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
				fmt.Printf("  -> Routed TraceID %d, Feature [%d] to S3 Vault #%d\n", microToken.TraceID, i, i)
			}

			// Also forward the original, unmodified token to the S10 test data vault.
			// This preserves the full vector for downstream comparison or validation.
			s10Ingress <- *consumeToken
			fmt.Printf("  -> Forwarded original TraceID %d to S10 Test Vault\n", consumeToken.TraceID)

			// Move on to the next ID
			expectedID++

			// If we've processed all the tokens we expected, we can shut down this worker.
			if expectedID > uint64(totalExpected) {
				fmt.Println("[T3: Splitter] All expected tokens processed. Shutting down worker.")
				break
			}
		}
	}
}
