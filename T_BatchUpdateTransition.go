package main

import "context"

// TBatchUpdateTransition is a CPN transition with an input arc weight of
// batchSize. It collects IO-chunk gradient tokens from the P_GradDelta place,
// computes the true mathematical average across all individual samples, and
// emits one AveragedGradRequest to P_W_SplineWeightPlace.
//
// Shutdown: the transition terminates when the input channel closes (signalled
// by BackpropEdgeTransition via defer close) or when ctx is cancelled.
// A final partial batch is flushed on channel close.
func TBatchUpdateTransition(
	ctx context.Context,
	featureID int,
	batchSize int,
	pGradDelta <-chan GradientDeltaRequest,
	pwUpdates chan<- AveragedGradRequest,
) {
	batch := make([]GradientDeltaRequest, 0, batchSize)

	logf("[T_BatchUpdate%d] Booted. Required arc weight (batch size): %d\n", featureID, batchSize)

	flushBatch := func() {
		if len(batch) == 0 {
			return
		}
		numBasis := len(batch[0].RawGrads)
		avgGrads := make([]float64, numBasis)
		totalLoss := 0.0
		totalSamples := 0

		for _, bReq := range batch {
			totalSamples += bReq.SampleSize
			totalLoss += bReq.SampleLoss
			for i, val := range bReq.RawGrads {
				avgGrads[i] += val
			}
		}

		// Divide by the true total number of individual samples across all IO chunks.
		for i := range avgGrads {
			avgGrads[i] /= float64(totalSamples)
		}

		avgBatchLoss := totalLoss / float64(totalSamples)

		ack := make(chan bool)
		select {
		case <-ctx.Done():
			return
		case pwUpdates <- AveragedGradRequest{
			Payload: GradPayload{
				AvgGrads:  avgGrads,
				BatchLoss: avgBatchLoss,
				IsLut:     batch[0].IsLut,
			},
			ReplyTo: ack,
		}:
		}

		select {
		case <-ctx.Done():
			return
		case <-ack:
		}

		batch = batch[:0]
	}

	for {
		select {
		case <-ctx.Done():
			logf("[T_BatchUpdate%d] Shutting down due to context cancellation.\n", featureID)
			return
		case req, ok := <-pGradDelta:
			if !ok {
				flushBatch()
				logf("[T_BatchUpdate%d] Input channel closed. Shutting down.\n", featureID)
				return
			}

			batch = append(batch, req)

			if len(batch) == batchSize {
				flushBatch()
			}
		}
	}
}
