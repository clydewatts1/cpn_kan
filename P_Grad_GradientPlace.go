package main

import "fmt"

// gradKey identifies one upstream gradient token by sample TraceID and hidden node.
type gradKey struct {
	traceID     uint64
	hiddenIndex int
}

// gradEntry tracks how many layer-1 workers have read this gradient.
// We only remove it once all expected consumers have successfully read it.
type gradEntry struct {
	token     GradientToken
	readCount int
}

// P_Grad_GradientPlace stores upstream gradients produced by layer-2 backprop.
// Read-count semantics:
// - each successful read increments readCount
// - delete token when readCount reaches numConsumers
func P_Grad_GradientPlace(ingress <-chan GradientToken, requests <-chan GradientRequest, numConsumers int) {
	vault := make(map[gradKey]*gradEntry)

	fmt.Printf("[P_Grad: Gradient Place] Booted. numConsumers=%d\n", numConsumers)

	for {
		select {
		case token, ok := <-ingress:
			if !ok {
				fmt.Println("[P_Grad: Gradient Place] Ingress closed.")
				return
			}

			k := gradKey{traceID: token.TraceID, hiddenIndex: token.HiddenIndex}
			vault[k] = &gradEntry{token: token, readCount: 0}

		case req := <-requests:
			k := gradKey{traceID: req.TraceID, hiddenIndex: req.HiddenIndex}
			entry, exists := vault[k]
			if !exists {
				req.ReplyTo <- nil
				continue
			}

			tokenCopy := entry.token
			req.ReplyTo <- &tokenCopy

			entry.readCount++
			if entry.readCount >= numConsumers {
				delete(vault, k)
			}
		}
	}
}
