package main

import (
	"fmt"
	"sync"
	"time"
)

// T5_SumTransition is the final node of the forward pass and the first node
// of the backward pass. It:
//   1. Pulls a completed AggregatedToken from P4 (both phi values present)
//   2. Sums phi(X[0]) + phi(X[1]) to produce the scalar prediction
//   3. Computes the error = TrueY - Prediction
//   4. Pushes an ErrorToken to P_Loss for T6 to consume  ← Phase 2 addition
//   5. Logs the result for inspection
func T5_SumTransition(
	p4Requests   chan<- AggregatedTokenRequest,
	pLossIngress chan<- ErrorToken, // Phase 2: push error downstream
	totalExpected int,
	wg           *sync.WaitGroup,
) {
	defer wg.Done()

	myInbox := make(chan *AggregatedToken)
	expectedID := uint64(1)

	fmt.Println("[T5: Sum] Worker started. Waiting for completed tokens from P4...")
	fmt.Println("[T5: Sum] -------------------------------------------------------")

	for {
		// Phase 1: peek P4
		p4Requests <- AggregatedTokenRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: myInbox}
		if peek := <-myInbox; peek == nil {
			time.Sleep(5 * time.Millisecond)
			continue
		}

		// Phase 2: consume P4
		p4Requests <- AggregatedTokenRequest{TraceID: expectedID, PeekOnly: false, ReplyTo: myInbox}
		token := <-myInbox
		if token == nil {
			time.Sleep(5 * time.Millisecond)
			continue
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

		fmt.Printf("[T5: Sum] TraceID %d | Phi: %v | Prediction: %.6f | True Y: %.6f | Error: %.6f\n",
			token.TraceID, token.Phi, prediction, trueY, errorVal)

		expectedID++
		if expectedID > uint64(totalExpected) {
			fmt.Println("[T5: Sum] -------------------------------------------------------")
			fmt.Println("[T5: Sum] All tokens processed. Forward pass complete.")
			return
		}
	}
}
