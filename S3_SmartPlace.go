package main


// S3_FeaturePlace is a Smart Place that holds individual, split features (X1, X2, etc.)
// We pass 'featureID' so the logs clearly show whether this is the vault for X1 or X2.
func S3_FeaturePlace(featureID int, ingress <-chan Envelope, requests <-chan TokenRequest) {
	// Internal Memory: The vault storing our feature Micro-Envelopes by TraceID.
	vault := make(map[uint64]Envelope)

	// Educational Comment for Beginner Go Programmers:
	// We use the logf helper here to avoid verbose booting logs.
	logf("[S3: Feature Vault %d] Booted up and ready.\n", featureID)


	// Infinite Actor loop
	for {
		select {
		// EVENT A: The Splitter (T3) pushes a new Micro-Envelope in.
		case newToken, ok := <-ingress:
			if !ok {
				ingress = nil // The Splitter is done sending data.
				// Educational Comment for Beginner Go Programmers:
				// Gate ingress status logging under logf.
				logf("[S3: Feature Vault %d] Ingress closed.\n", featureID)

				continue
			}

			// Lock it in the vault
			vault[newToken.TraceID] = newToken
			// Educational Comment for Beginner Go Programmers:
			// logf avoids printing this high-frequency vault locking trace.
			logf("[S3: Feature Vault %d] Locked TraceID %d. Total: %d\n", featureID, newToken.TraceID, len(vault))


		// EVENT B: Downstream Spline Transitions ask for data.
		case req := <-requests:
			token, exists := vault[req.TraceID]

			if !exists {
				req.ReplyTo <- nil // We don't have it, tell them to wait.
				continue
			}

			// We have it! Phase 1 (Peek) vs Phase 2 (Consume)
			if req.PeekOnly {
				req.ReplyTo <- &token // Send a copy
			} else {
				req.ReplyTo <- &token      // Send the token
				delete(vault, req.TraceID) // Permanently delete from our vault
			}
		}
	}
}
