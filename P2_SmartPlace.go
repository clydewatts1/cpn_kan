package main

import "fmt"

// P2_SmartPlace is our first true "Smart Place" using the Actor Model.
// It securely holds Envelopes (fat tokens with TraceIDs) and answers queries
// from downstream transitions using the Two-Phase Commit pattern.
func P2_SmartPlace(ingress <-chan Envelope, requests <-chan TokenRequest) {
	// Internal Memory: A private map to store tokens by their unique TraceID.
	// Because only this specific Goroutine can access this map, we avoid all
	// shared memory issues and race conditions. This is the Actor Model!
	vault := make(map[uint64]Envelope)

	fmt.Println("[P2: Smart Place] Booted up and ready to secure Envelopes.")

	// Infinite loop: The Actor sits and waits for incoming events.
	for {
		// 'select' lets this goroutine listen to multiple channels simultaneously.
		select {

		// EVENT A: An upstream Transition (like T2) pushes a new Envelope in.
		case newToken, ok := <-ingress:
			if !ok {
				// The ingress channel was closed, meaning no new tokens will ever arrive.
				ingress = nil // Setting to nil stops this case from firing again.
				fmt.Println("[P2: Smart Place] Ingress closed. No new tokens coming.")
				continue
			}

			// Store the token in our vault using its TraceID as the key.
			vault[newToken.TraceID] = newToken
			fmt.Printf("[P2: Smart Place] Vault locked TraceID: %d. Total stored: %d\n", newToken.TraceID, len(vault))

		// EVENT B: A downstream Transition (like T3) asks for a specific token.
		case req := <-requests:
			// Look up the requested TraceID in our map.
			token, exists := vault[req.TraceID]

			if !exists {
				// We don't have it! We must send a 'nil' response so the Transition
				// knows it has to wait or look elsewhere.
				req.ReplyTo <- nil
				continue
			}

			// We found the token! Now we evaluate what the Transition wants to do.
			if req.PeekOnly {
				// PHASE 1: Peek
				// The Transition just wants to check if we have it, but isn't ready to pull it.
				// We send a pointer to a COPY so they can look, but the original stays locked in the vault.
				req.ReplyTo <- &token
			} else {
				// PHASE 2: Consume
				// The Transition has all its preconditions met and is firing!
				// We send the token and permanently DELETE it from our map to free up memory.
				req.ReplyTo <- &token
				delete(vault, req.TraceID)
				fmt.Printf("[P2: Smart Place] Extracted and removed TraceID: %d\n", req.TraceID)
			}
		}
	}
}
