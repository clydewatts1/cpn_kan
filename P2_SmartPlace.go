package main

// P2_SmartPlace is our first true "Smart Place" using the Actor Model.
// It securely holds Envelopes (fat tokens with TraceIDs) and answers queries
// from downstream transitions using the Two-Phase Commit pattern.
func P2_SmartPlace(ingress <-chan Envelope, requests <-chan TokenRequest) {
	// Internal Memory: A private map to store tokens by their unique TraceID.
	// Because only this specific Goroutine can access this map, we avoid all
	// shared memory issues and race conditions. This is the Actor Model!
	vault := make(map[uint64]Envelope)
	pending := make(map[uint64][]TokenRequest)

	// Educational Comment for Beginner Go Programmers:
	// We use `logln` (defined in logging.go) to gate place initialization logging.
	logln("[P2: Smart Place] Booted up and ready to secure Envelopes.")

	// Infinite loop: The Actor sits and waits for incoming events.
	for {
		if ingress == nil && requests == nil {
			// Educational Comment for Beginner Go Programmers:
			// `logln` is used here instead of `fmt.Println` to only log component shutdowns when verbose is enabled.
			logln("[P2: Smart Place] Requests and ingress closed. Shutting down.")
			return
		}

		// 'select' lets this goroutine listen to multiple channels simultaneously.
		select {

		// EVENT A: An upstream Transition (like T2) pushes a new Envelope in.
		case newToken, ok := <-ingress:
			if !ok {
				for _, reqs := range pending {
					for _, req := range reqs {
						req.ReplyTo <- nil
					}
				}
				pending = make(map[uint64][]TokenRequest)
				// The ingress channel was closed, meaning no new tokens will ever arrive.
				ingress = nil // Setting to nil stops this case from firing again.
				
				// Educational Comment for Beginner Go Programmers:
				// Replacing `fmt.Println` with conditional `logln` to gate the closed ingress notification.
				logln("[P2: Smart Place] Ingress closed. No new tokens coming.")
				continue
			}

			// Store the token in our vault using its TraceID as the key.
			vault[newToken.TraceID] = newToken
			
			// Educational Comment for Beginner Go Programmers:
			// Replacing `fmt.Printf` with `logf` for token storage reports.
			logf("[P2: Smart Place] Vault locked TraceID: %d. Total stored: %d\n", newToken.TraceID, len(vault))

			if waiting, exists := pending[newToken.TraceID]; exists {
				for _, req := range waiting {
					token, tokenExists := vault[newToken.TraceID]
					if !tokenExists {
						break
					}
					tokenCopy := token
					req.ReplyTo <- &tokenCopy
					if !req.PeekOnly {
						delete(vault, newToken.TraceID)
					}
				}
				delete(pending, newToken.TraceID)
			}

		// EVENT B: A downstream Transition (like T3) asks for a specific token.
		case req, ok := <-requests:
			if !ok {
				requests = nil
				
				// Educational Comment for Beginner Go Programmers:
				// Conditional log helper replaces standard fmt.
				logln("[P2: Smart Place] Requests closed.")
				continue
			}
			// Look up the requested TraceID in our map.
			token, exists := vault[req.TraceID]

			if !exists {
				// Queue request and fulfill when ingress receives this TraceID.
				pending[req.TraceID] = append(pending[req.TraceID], req)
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
				
				// Educational Comment for Beginner Go Programmers:
				// Replacing token-level extraction log with conditional `logf` to reduce cycle output.
				logf("[P2: Smart Place] Extracted and removed TraceID: %d\n", req.TraceID)
			}
		}
	}
}
