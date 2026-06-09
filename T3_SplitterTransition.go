package main

import (
	"context"
	"sync"
)

// T3SplitterTransition pulls typed tokens from S2, splits each sample vector
// into feature-specific tokens, fans them out through S3 broadcast places,
// and also forwards the original sample to the S10 broadcast place.
func T3SplitterTransition(s2Place *Place[ForwardPayload], s3Fanouts []*BroadcastPlace[ForwardPayload], s10Fanout *BroadcastPlace[ForwardPayload], totalExpected int, wg *sync.WaitGroup) {
	defer wg.Done()
	ctx := context.Background()

	// Because our IDs are sequential, T3 knows it needs to start looking for TraceID #1
	expectedID := uint64(1)

	// Educational Comment for Beginner Go Programmers:
	// Use logln instead of fmt.Println to gate worker startup logging.
	logln("[T3: Splitter] Worker started. Waiting for TraceID 1...")

	for {
		tok, ok, err := s2Place.Take(ctx)
		if err != nil || !ok {
			logln("[T3: Splitter] Received shutdown signal from S2.")
			break
		}
		if len(tok.TraceIDs) == 0 || len(tok.Payload.X) == 0 || len(tok.Payload.Y) == 0 {
			continue
		}

		n := len(tok.TraceIDs)
		if len(tok.Payload.X) < n {
			n = len(tok.Payload.X)
		}
		if len(tok.Payload.Y) < n {
			n = len(tok.Payload.Y)
		}

		for s := 0; s < n; s++ {
			traceID := tok.TraceIDs[s]
			xVec := tok.Payload.X[s]
			yVal := tok.Payload.Y[s]
			yCopy := make([]float64, len(yVal))
			copy(yCopy, yVal)

			// Educational Comment for Beginner Go Programmers:
			// logf conditionalizes this verbose splitting message.
			logf("[T3: Splitter] Successfully extracted TraceID %d from S2. Splitting...\n", traceID)

			for i, xValue := range xVec {
				featureTok := Token[ForwardPayload]{
					BatchID:  tok.BatchID,
					TraceIDs: []uint64{traceID},
					Payload: ForwardPayload{
						X: [][]float64{{xValue}},
						Y: [][]float64{yCopy},
					},
				}
				_ = s3Fanouts[i].Put(ctx, featureTok)
				logf("  -> Routed TraceID %d, Feature [%d] to S3 fan-out #%d\n", traceID, i, i)
			}

			origVec := make([]float64, len(xVec))
			copy(origVec, xVec)
			origTok := Token[ForwardPayload]{
				BatchID:  tok.BatchID,
				TraceIDs: []uint64{traceID},
				Payload: ForwardPayload{
					X: [][]float64{origVec},
					Y: [][]float64{yCopy},
				},
			}
			_ = s10Fanout.Put(ctx, origTok)
			// Educational Comment for Beginner Go Programmers:
			// Gate high-frequency token forwarding print behind logf.
			logf("  -> Forwarded original TraceID %d to S10 Test fan-out\n", traceID)

			// Move on to the next ID
			expectedID++

			// If we've processed all the tokens we expected, we can shut down this worker.
			if expectedID > uint64(totalExpected) {
				// Educational Comment for Beginner Go Programmers:
				// Mute final completion summary print in quiet mode using logln.
				logln("[T3: Splitter] All expected tokens processed. Shutting down worker.")
				return
			}
		}
	}
}
