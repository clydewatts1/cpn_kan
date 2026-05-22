package main


// sharedFeatureEntry stores one feature token and how many downstream workers consumed it.
type sharedFeatureEntry struct {
	token     Envelope
	readCount int
}

// S3_SharedFeaturePlace is a feature vault that allows the same TraceID token to be
// consumed by multiple downstream workers before deletion.
//
// This is required for layer-1 fully-connected wiring, where each input feature feeds
// two hidden nodes, so two T4 workers need the same micro-token.
func S3_SharedFeaturePlace(featureID int, ingress <-chan Envelope, requests <-chan TokenRequest, numConsumers int) {
	vault := make(map[uint64]*sharedFeatureEntry)
	pending := make(map[uint64][]TokenRequest)

	// Educational Comment for Beginner Go Programmers:
	// We use the logf helper here to avoid verbose booting logs.
	logf("[S3: Shared Feature Vault %d] Booted. numConsumers=%d\n", featureID, numConsumers)


	for {
		if ingress == nil && requests == nil {
			// Educational Comment for Beginner Go Programmers:
			// logf avoids printing this shutdown line unless verbose mode is enabled.
			logf("[S3: Shared Feature Vault %d] Requests and ingress closed. Shutting down.\n", featureID)

			return
		}

		select {
		case token, ok := <-ingress:
			if !ok {
				for _, reqs := range pending {
					for _, req := range reqs {
						req.ReplyTo <- nil
					}
				}
				pending = make(map[uint64][]TokenRequest)
				// Educational Comment for Beginner Go Programmers:
				// Gate ingress status logging under logf.
				logf("[S3: Shared Feature Vault %d] Ingress closed.\n", featureID)

				return
			}
			vault[token.TraceID] = &sharedFeatureEntry{token: token, readCount: 0}

			if waiting, exists := pending[token.TraceID]; exists {
				for _, req := range waiting {
					entry, stillExists := vault[token.TraceID]
					if !stillExists {
						break
					}
					tokenCopy := entry.token
					req.ReplyTo <- &tokenCopy
					if !req.PeekOnly {
						entry.readCount++
						if entry.readCount >= numConsumers {
							delete(vault, token.TraceID)
						}
					}
				}
				delete(pending, token.TraceID)
			}

		case req, ok := <-requests:
			if !ok {
				requests = nil
				// Educational Comment for Beginner Go Programmers:
				// Gate requests status logging under logf.
				logf("[S3: Shared Feature Vault %d] Requests closed.\n", featureID)

				continue
			}
			entry, exists := vault[req.TraceID]
			if !exists {
				pending[req.TraceID] = append(pending[req.TraceID], req)
				continue
			}

			tokenCopy := entry.token
			req.ReplyTo <- &tokenCopy

			if !req.PeekOnly {
				entry.readCount++
				if entry.readCount >= numConsumers {
					delete(vault, req.TraceID)
				}
			}
		}
	}
}
