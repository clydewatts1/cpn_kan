package main

import "fmt"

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

	fmt.Printf("[S3: Shared Feature Vault %d] Booted. numConsumers=%d\n", featureID, numConsumers)

	for {
		select {
		case token, ok := <-ingress:
			if !ok {
				fmt.Printf("[S3: Shared Feature Vault %d] Ingress closed.\n", featureID)
				return
			}
			vault[token.TraceID] = &sharedFeatureEntry{token: token, readCount: 0}

		case req := <-requests:
			entry, exists := vault[req.TraceID]
			if !exists {
				req.ReplyTo <- nil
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
