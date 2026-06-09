package main

import (
	"context"
	"sync"
)

// T5SumTransition is the final node of the forward pass and the first node
// of the backward pass. It:
//  1. Pulls a completed AggregatedToken from P4 (both phi values present)
//  2. Sums phi(X[0]) + phi(X[1]) to produce the scalar prediction
//  3. Computes the error = TrueY - Prediction
//  4. Pushes an ErrorToken to P_Loss for T6 to consume  ← Phase 2 addition
//  5. Logs the result for inspection
func T5SumTransition(
	p4Requests chan<- AggregatedTokenRequest,
	pLoss *BroadcastPlace[ErrorPayload], // SESSION E: new path
	totalExpected int,
	fwdDone chan<- struct{},
	wg *sync.WaitGroup,
) {
	defer wg.Done()
	if fwdDone != nil {
		defer close(fwdDone)
	}

	myInbox := make(chan *AggregatedToken)
	expectedID := uint64(1)

	// Educational Comment for Beginner Go Programmers:
	// We replace standard console prints with the `logln` function from logging.go
	// to make this logging conditional based on the 'verbose' configuration.
	logln("[T5: Sum] Worker started. Waiting for completed tokens from P4...")
	logln("[T5: Sum] -------------------------------------------------------")

	for {
		// Block until P4 has completed this TraceID, then consume it.
		p4Requests <- AggregatedTokenRequest{TraceID: expectedID, PeekOnly: false, ReplyTo: myInbox}
		token := <-myInbox
		if token == nil {
			// Educational Comment for Beginner Go Programmers:
			// Using `logln` prevents noisy shutdown logs when running in non-verbose mode.
			logln("[T5: Sum] Received shutdown signal from P4.")
			return
		}

		B := len(token.TraceIDs)
		errors := make([][]float64, B)
		for sample := 0; sample < B; sample++ {
			prediction := 0.0
			for _, phiVec := range token.Phi {
				prediction += phiVec[sample] // phiVec is [B] activations for one edge
			}

			yVec := token.Y[sample]
			errVec := make([]float64, len(yVec))
			for outIdx := range yVec {
				errVec[outIdx] = yVec[outIdx] - prediction
			}
			errors[sample] = errVec

			// Educational Comment for Beginner Go Programmers:
			// `logf` formats this output just like `fmt.Printf` but respects the `verbose` flag.
			if len(yVec) > 0 {
				logf("[T5: Sum] TraceID %d | Prediction: %.6f | True Y[0]: %.6f | Error[0]: %.6f\n",
					token.TraceIDs[sample], prediction, yVec[0], errVec[0])
			}
		}

		// Write the error token to the loss BroadcastPlace.
		if pLoss != nil {
			_ = pLoss.Put(context.Background(), Token[ErrorPayload]{
				BatchID:  token.BatchID,
				TraceIDs: token.TraceIDs,
				Payload: ErrorPayload{
					Errors: errors,
				},
			})
		}

		expectedID += uint64(B)
		if expectedID > uint64(totalExpected) {
			// Educational Comment for Beginner Go Programmers:
			// Mutes the final completion logs of T5 if verbose mode is disabled.
			logln("[T5: Sum] -------------------------------------------------------")
			logln("[T5: Sum] All tokens processed. Forward pass complete.")
			return
		}
	}
}
