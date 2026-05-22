package main

import (
	"sync"
)

// T5_SumTransition is the final node of the forward pass and the first node
// of the backward pass. It:
//  1. Pulls a completed AggregatedToken from P4 (both phi values present)
//  2. Sums phi(X[0]) + phi(X[1]) to produce the scalar prediction
//  3. Computes the error = TrueY - Prediction
//  4. Pushes an ErrorToken to P_Loss for T6 to consume  ← Phase 2 addition
//  5. Logs the result for inspection
func T5_SumTransition(
	p4Requests chan<- AggregatedTokenRequest,
	pLossIngress chan<- ErrorToken, // Phase 2: push error downstream
	totalExpected int,
	wg *sync.WaitGroup,
) {
	defer wg.Done()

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

		// Sum all activated features: prediction = phi(X[0]) + phi(X[1]) + ...
		prediction := 0.0
		for _, phi := range token.Phi {
			prediction += phi
		}

		trueY := token.Y[0]
		errorVal := trueY - prediction

		// Push the error token to P_Loss.
		// T6_0 and T6_1 will both read this token (peek only) to compute
		// their respective gradients on the backward pass.
		pLossIngress <- ErrorToken{
			TraceID:    token.TraceID,
			Error:      errorVal,
			Prediction: prediction,
			TrueY:      trueY,
		}

		// Educational Comment for Beginner Go Programmers:
		// `logf` formats this output just like `fmt.Printf` but respects the `verbose` flag.
		logf("[T5: Sum] TraceID %d | Phi: %v | Prediction: %.6f | True Y: %.6f | Error: %.6f\n",
			token.TraceID, token.Phi, prediction, trueY, errorVal)

		expectedID++
		if expectedID > uint64(totalExpected) {
			// Educational Comment for Beginner Go Programmers:
			// Mutes the final completion logs of T5 if verbose mode is disabled.
			logln("[T5: Sum] -------------------------------------------------------")
			logln("[T5: Sum] All tokens processed. Forward pass complete.")
			return
		}
	}
}
