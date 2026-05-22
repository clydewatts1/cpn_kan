package main


// S10_TestDataPlace securely holds the unmodified tokens directly from the Splitter.
// It uses the exact same Actor pattern, ensuring it can safely serve downstream loss functions.
func S10_TestDataPlace(ingress <-chan Envelope, requests <-chan TokenRequest) {
	vault := make(map[uint64]Envelope)
	pending := make(map[uint64][]TokenRequest)

	// Educational Comment for Beginner Go Programmers:
	// We use the logln helper here to avoid verbose booting logs.
	logln("[S10: Test Data Vault] Booted up. Securing original vectors.")


	for {
		if ingress == nil && requests == nil {
			// Educational Comment for Beginner Go Programmers:
			// logln avoids printing this shutdown message unless verbose is enabled.
			logln("[S10: Test Data Vault] Requests and ingress closed. Shutting down.")

			return
		}

		select {
		case newToken, ok := <-ingress:
			if !ok {
				for _, reqs := range pending {
					for _, req := range reqs {
						req.ReplyTo <- nil
					}
				}
				pending = make(map[uint64][]TokenRequest)
				ingress = nil
				// Educational Comment for Beginner Go Programmers:
				// Gate ingress status logging under logln.
				logln("[S10: Test Data Vault] Ingress closed.")

				continue
			}
			vault[newToken.TraceID] = newToken
			// Educational Comment for Beginner Go Programmers:
			// logf avoids printing this high-frequency vault locking trace.
			logf("[S10: Test Data Vault] Locked Original TraceID %d\n", newToken.TraceID)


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

		case req, ok := <-requests:
			if !ok {
				requests = nil
				// Educational Comment for Beginner Go Programmers:
				// Gate requests status logging under logln.
				logln("[S10: Test Data Vault] Requests closed.")

				continue
			}
			token, exists := vault[req.TraceID]
			if !exists {
				pending[req.TraceID] = append(pending[req.TraceID], req)
				continue
			}

			if req.PeekOnly {
				req.ReplyTo <- &token
			} else {
				req.ReplyTo <- &token
				delete(vault, req.TraceID)
			}
		}
	}
}
