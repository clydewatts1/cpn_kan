package main

import "fmt"

// P_H_VaultPlace stores hidden-node activations so layer-2 backprop can recompute B_i(h).
// We keep one vault per hidden node to preserve simple routing and clear debug logs.
func P_H_VaultPlace(hiddenIndex int, ingress <-chan Envelope, requests <-chan TokenRequest) {
	vault := make(map[uint64]Envelope)

	fmt.Printf("[P_H%d_Vault: Hidden Vault] Booted.\n", hiddenIndex)

	for {
		select {
		case token, ok := <-ingress:
			if !ok {
				fmt.Printf("[P_H%d_Vault: Hidden Vault] Ingress closed.\n", hiddenIndex)
				return
			}
			vault[token.TraceID] = token

		case req := <-requests:
			token, exists := vault[req.TraceID]
			if !exists {
				req.ReplyTo <- nil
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
