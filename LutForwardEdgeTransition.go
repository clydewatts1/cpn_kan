package main

import (
	"context"
	"sync"
)

type LutForwardEdgeTransition struct {
	fromIndex int
	toIndex   int
	label     string
}

func NewLutForwardEdgeTransition(fromIndex, toIndex int, label string) *LutForwardEdgeTransition {
	logf("[%s: LUT Forward Edge] Initialised. from=%d to=%d\n", label, fromIndex, toIndex)
	return &LutForwardEdgeTransition{fromIndex: fromIndex, toIndex: toIndex, label: label}
}

func (t *LutForwardEdgeTransition) Run(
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

	pwInbox := make(chan *LutWeights) // Expects LUTs instead of Splines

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
		pwReads <- WeightReadRequest{ReplyToLut: pwInbox}
		lw := <-pwInbox
		multiplier := float64(int(1 << lw.ScaleShift))

		// Evaluate B samples with the same weight snapshot.
		phiVals := make([]float64, B)
		xVals := make([]float64, B)
		for b := 0; b < B; b++ {
			xVals[b] = streamTok.Payload.X[b][0]
			xInt := int32(xVals[b] * multiplier)
			idx := GetLutIndex(xInt, lw.MinX, lw.MaxX, lw.NumBins)
			phiVals[b] = float64(lw.LUT[idx]) / multiplier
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
