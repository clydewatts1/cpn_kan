package main

import (
	"context"
	"sync"
)

// ForwardEdgeTransition is a stateless spline worker for any KAN edge
// in the forward pass. One instance handles exactly one edge and reads
// live weights from exactly one P_W place.
//
// Layer-1 usage:
// - srcRequests reads a shared feature token from S3.
// - dstIngress writes the activated value into one hidden-node fan-in place.
// - vaultIngress is nil because layer 1 does not need a hidden-value vault copy.
//
// Layer-2 usage:
//   - srcRequests reads a completed hidden activation token from P_H.
//   - dstIngress writes the activated value into P4 for the output sum.
//   - vaultIngress is non-nil so the raw hidden activation h is copied into
//     P_H_VaultPlace for the backward pass.
type ForwardEdgeTransition struct {
	fromIndex int
	toIndex   int
	label     string
}

// NewForwardEdgeTransition records which source index and destination index
// this edge connects. The struct is intentionally small because the mutable
// spline state stays in the P_W place instead of living inside the worker.
func NewForwardEdgeTransition(fromIndex, toIndex int, label string) *ForwardEdgeTransition {
	logf("[%s: Forward Edge] Initialised. from=%d to=%d\n", label, fromIndex, toIndex)

	return &ForwardEdgeTransition{fromIndex: fromIndex, toIndex: toIndex, label: label}
}

// Run processes one trace ID at a time.
//
// The controlling design choice in this refactor is that the source place,
// not the worker, handles waiting. S3 and P_H both queue requests when the
// requested token is not ready yet, so this worker can send one blocking
// consume request and wait for the reply without any polling loop.
func (t *ForwardEdgeTransition) Run(
	srcStream <-chan Token[ForwardPayload],
	srcRequests chan<- TokenRequest,
	pwReads chan<- WeightReadRequest,
	dstIngress chan<- Envelope,
	dstPlace *Place[ForwardPayload],
	vaultIngress chan<- Envelope,
	vaultBroadcast *BroadcastPlace[ForwardPayload],
	totalExpected int,
	wg *sync.WaitGroup,
) {
	defer wg.Done()

	pwInbox := make(chan *SplineWeights)

	expectedID := uint64(1)
	for {
		streamTok, ok := <-srcStream
		if !ok {
			return
		}

		B := len(streamTok.TraceIDs)
		if B == 0 {
			continue
		}

		// One weight read serves the entire batch.
		pwReads <- WeightReadRequest{ReplyTo: pwInbox}
		sw := <-pwInbox

		// Evaluate B samples with the same weight snapshot.
		phiVals := make([]float64, B)
		xVals := make([]float64, B)
		for b := 0; b < B; b++ {
			xVals[b] = streamTok.Payload.X[b][0]
			phiVals[b] = EvaluateSpline(xVals[b], sw.Weights, sw.Grid, sw.Order)
		}

		// Write vault copy (B pre-activation values) for backprop.
		if vaultBroadcast != nil {
			vaultX := make([][]float64, B)
			for b := 0; b < B; b++ {
				vaultX[b] = []float64{xVals[b]}
			}
			_ = vaultBroadcast.Put(context.Background(), Token[ForwardPayload]{
				BatchID:  streamTok.BatchID,
				TraceIDs: streamTok.TraceIDs,
				Payload: ForwardPayload{
					X:              vaultX,
					Y:              streamTok.Payload.Y,
					FeatureIndices: []int{t.fromIndex},
				},
			})
		}

		// Write B activated outputs as one token.
		if dstPlace != nil {
			dstX := make([][]float64, B)
			for b := 0; b < B; b++ {
				dstX[b] = []float64{phiVals[b]}
			}
			_ = dstPlace.Put(context.Background(), Token[ForwardPayload]{
				BatchID:  streamTok.BatchID,
				TraceIDs: streamTok.TraceIDs,
				Payload: ForwardPayload{
					X:              dstX,
					Y:              streamTok.Payload.Y,
					FeatureIndices: []int{t.fromIndex},
				},
			})
		}

		expectedID += uint64(B)
		if expectedID > uint64(totalExpected) {
			return
		}
	}
}
