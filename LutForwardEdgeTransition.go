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

	srcInbox := make(chan *Envelope)
	pwInbox := make(chan *LutWeights) // Expects LUTs instead of Splines

	expectedID := uint64(1)
	for {
		var token *Envelope
		if srcStream != nil {
			streamTok, ok := <-srcStream
			if !ok {
				return
			}
			if len(streamTok.TraceIDs) == 0 || len(streamTok.Payload.X) == 0 || len(streamTok.Payload.Y) == 0 {
				continue
			}
			token = &Envelope{
				TraceID:        streamTok.TraceIDs[0],
				FeatureIndices: []int{t.fromIndex},
				X:              streamTok.Payload.X[0],
				Y:              []float64{streamTok.Payload.Y[0]},
			}
		} else {
			srcRequests <- TokenRequest{TraceID: expectedID, PeekOnly: false, ReplyTo: srcInbox}
			token = <-srcInbox
			if token == nil {
				return
			}
		}

		// Request the LUT snapshot
		pwReads <- WeightReadRequest{ReplyToLut: pwInbox}
		lw := <-pwInbox

		x := token.X[0]

		// Educational Comment for Beginner Go Programmers:
		// We calculate the multiplier using a bitwise shift (1 << lw.ScaleShift).
		// Since lw.ScaleShift is a uint8 and we cannot shift float64 directly, we first
		// convert it to int, compute the shift, and then convert to float64.
		multiplier := float64(int(1 << lw.ScaleShift))

		// Convert continuous input x to quantized fixed-point integer
		xInt := int32(x * multiplier)

		// Get index using pure integer lookup arithmetic
		idx := GetLutIndex(xInt, lw.MinX, lw.MaxX, lw.NumBins)
		phiValInt := lw.LUT[idx]

		// Scale the quantized integer activation back to continuous float64 representation
		phiVal := float64(phiValInt) / multiplier

		// SESSION C.2a/C.2c: route vault write to BroadcastPlace when available;
		// fall through to legacy vaultIngress only when no broadcast path exists.
		// PHASE C.3: DELETE the else branch when legacy channels are removed.
		if vaultBroadcast != nil {
			_ = vaultBroadcast.Put(context.Background(), Token[ForwardPayload]{
				BatchID:  token.TraceID,
				TraceIDs: []uint64{token.TraceID},
				Payload: ForwardPayload{
					X:              [][]float64{{x}},
					Y:              token.Y,
					FeatureIndices: []int{t.fromIndex},
				},
			})
		} else if vaultIngress != nil {
			vaultIngress <- Envelope{
				TraceID:        token.TraceID,
				FeatureIndices: []int{t.fromIndex},
				X:              []float64{x},
				Y:              token.Y,
			}
		}

		// SESSION C.2c: route to new p_h_in Place when available; fall through
		// to legacy dstIngress only when no new path exists (output-layer edges).
		// PHASE C.3: DELETE the else branch when legacy channels are removed.
		if dstPlace != nil {
			_ = dstPlace.Put(context.Background(), Token[ForwardPayload]{
				BatchID:  token.TraceID,
				TraceIDs: []uint64{token.TraceID},
				Payload: ForwardPayload{
					X:              [][]float64{{phiVal}},
					Y:              token.Y,
					FeatureIndices: []int{t.fromIndex},
				},
			})
		} else {
			dstIngress <- Envelope{
				TraceID:        token.TraceID,
				FeatureIndices: []int{t.fromIndex},
				X:              []float64{phiVal},
				Y:              token.Y,
			}
		}

		expectedID++
		if expectedID > uint64(totalExpected) {
			return
		}
	}
}
