package main

import (
	"sync"
	"sync/atomic"
)

// T2_StamperTransition pulls raw data from S1, stamps it with an ID, and pushes it to S2.
func T2_StamperTransition(s1Requests chan<- RawTokenRequest, s2Ingress chan<- Envelope, wg *sync.WaitGroup) {
	// Let the main engine know when this worker is completely finished
	defer wg.Done()

	var globalTraceID uint64 = 0

	// Create a private inbox for S1 to send us the raw data
	myInbox := make(chan *RawData)

	// Educational Comment for Beginner Go Programmers:
	// Use logln instead of fmt.Println to gate worker startup logging.
	logln("[T2: Stamper] Worker started. Asking S1 for data...")


	// Infinite loop: Keep asking for data until S1 is completely empty
	for {
		// 1. Send a request to S1
		s1Requests <- RawTokenRequest{ReplyTo: myInbox}

		// 2. Wait for S1 to hand us the token (or nil if it's empty)
		token := <-myInbox

		// 3. Evaluate what S1 gave us
		if token == nil {
			// S1 told us it has no more data and is shutting down.
			// We break the loop and finish our work.
			// Educational Comment for Beginner Go Programmers:
			// logln avoids printing this shutdown message in non-verbose modes.
			logln("[T2: Stamper] S1 is empty. Shutting down worker.")

			break
		}

		// 4. We got data! Generate a thread-safe ID.
		newID := atomic.AddUint64(&globalTraceID, 1)

		// 5. Package it into our Envelope
		fatToken := Envelope{
			TraceID:        newID,
			FeatureIndices: nil, // We haven't split it yet, so it contains the whole vector
			X:              token.X,
			Y:              token.Y,
		}

		// Educational Comment for Beginner Go Programmers:
		// Gate high-frequency token stamping print behind logf.
		logf("[T2: Stamper] Stamped TraceID: %d on vector %v\n", fatToken.TraceID, fatToken.X)


		// 6. Push the new Envelope into the next Place (S2)
		s2Ingress <- fatToken
	}
}