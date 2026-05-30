package main

import (
	"sync"
)

// T2_StamperTransition is a temporary no-op pass-through kept for topology
// continuity. It forwards tokens unchanged and is scheduled for deletion in
// Phase 13.
func T2_StamperTransition(
	p1Place *Place[ForwardPayload],
	out chan<- Token[ForwardPayload],
	wg *sync.WaitGroup,
) {
	defer wg.Done()
	defer close(out)

	logln("[T2: PassThrough] Worker started. Forwarding tokens from P1.")
	for tok := range p1Place.Queue {
		out <- tok
	}
	logln("[T2: PassThrough] P1 channel closed and drained. Shutting down.")
}
