package main

import "fmt"

// S10_TestDataPlace securely holds the unmodified tokens directly from the Splitter.
// It uses the exact same Actor pattern, ensuring it can safely serve downstream loss functions.
func S10_TestDataPlace(ingress <-chan Envelope, requests <-chan TokenRequest) {
	vault := make(map[uint64]Envelope)

	fmt.Println("[S10: Test Data Vault] Booted up. Securing original vectors.")

	for {
		select {
		case newToken, ok := <-ingress:
			if !ok {
				ingress = nil
				fmt.Println("[S10: Test Data Vault] Ingress closed.")
				continue
			}
			vault[newToken.TraceID] = newToken
			fmt.Printf("[S10: Test Data Vault] Locked Original TraceID %d\n", newToken.TraceID)

		case req := <-requests:
			token, exists := vault[req.TraceID]
			if !exists {
				req.ReplyTo <- nil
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
