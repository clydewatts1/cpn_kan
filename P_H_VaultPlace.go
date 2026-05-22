package main


// P_H_VaultPlace stores hidden-node activations so layer-2 backprop can recompute B_i(h).
// We keep one vault per hidden node to preserve simple routing and clear debug logs.
func P_H_VaultPlace(hiddenIndex int, ingress <-chan Envelope, requests <-chan TokenRequest) {
	vault := make(map[uint64]Envelope)
	pending := make(map[uint64][]TokenRequest)

	// Educational Comment for Beginner Go Programmers:
	// Use logf instead of fmt.Printf to make booting prints conditional.
	logf("[P_H%d_Vault: Hidden Vault] Booted.\n", hiddenIndex)


	for {
		if ingress == nil && requests == nil {
			// Educational Comment for Beginner Go Programmers:
			// logf avoids printing this shutdown log in non-verbose modes.
			logf("[P_H%d_Vault: Hidden Vault] Requests and ingress closed. Shutting down.\n", hiddenIndex)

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
				logf("[P_H%d_Vault: Hidden Vault] Ingress closed.\n", hiddenIndex)

				return
			}
			vault[token.TraceID] = token

			if waiting, exists := pending[token.TraceID]; exists {
				for _, req := range waiting {
					tok, tokExists := vault[token.TraceID]
					if !tokExists {
						break
					}
					tokCopy := tok
					req.ReplyTo <- &tokCopy
					if !req.PeekOnly {
						delete(vault, token.TraceID)
					}
				}
				delete(pending, token.TraceID)
			}

		case req, ok := <-requests:
			if !ok {
				requests = nil
				// Educational Comment for Beginner Go Programmers:
				// Gate requests status logging under logf.
				logf("[P_H%d_Vault: Hidden Vault] Requests closed.\n", hiddenIndex)

				continue
			}
			token, exists := vault[req.TraceID]
			if !exists {
				pending[req.TraceID] = append(pending[req.TraceID], req)
				continue
			}

			tokenCopy := token
			req.ReplyTo <- &tokenCopy
			if !req.PeekOnly {
				delete(vault, req.TraceID)
			}
		}
	}
}
