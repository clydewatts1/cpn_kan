package main

import (
	"context"
	"math"
	"sync"
)

type LutBackpropEdgeTransition struct {
	inputIndex   int
	srcNodeIndex int
	dstNodeIndex int
	label        string
	learningRate float64
}

func NewLutBackpropEdgeTransition(inputIndex, srcNodeIndex, dstNodeIndex int, label string, learningRate float64) *LutBackpropEdgeTransition {
	logf("[%s: LUT Backprop Edge] Initialised. inputIndex=%d srcNodeIndex=%d dstNodeIndex=%d lr=%.6f\n",
		label, inputIndex, srcNodeIndex, dstNodeIndex, learningRate)

	return &LutBackpropEdgeTransition{
		inputIndex:   inputIndex,
		srcNodeIndex: srcNodeIndex,
		dstNodeIndex: dstNodeIndex,
		label:        label,
		learningRate: learningRate,
	}
}

func (b *LutBackpropEdgeTransition) Run(
	pLossRequests chan<- ErrorRequest,
	pGradStream <-chan Token[GradientPayload],
	pGradRequests chan<- GradientRequest,
	basisStream <-chan Token[ForwardPayload],
	basisRequests chan<- TokenRequest,
	pwReads chan<- WeightReadRequest,
	pwUpdates chan<- WeightUpdateRequest,
	gradPlace *Place[GradientPayload],
	gradIngress chan<- GradientToken,
	totalExpected int,
	wg *sync.WaitGroup,
) {
	defer wg.Done()

	errorInbox := make(chan *ErrorToken)
	gradInbox := make(chan *GradientToken)
	basisInbox := make(chan *Envelope)
	pwInbox := make(chan *LutWeights)
	ackInbox := make(chan bool)

	expectedID := uint64(1)
	for {
		var errVal float64
		if pLossRequests != nil {
			pLossRequests <- ErrorRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: errorInbox}
			errToken := <-errorInbox
			if errToken == nil {
				return
			}
			errVal = errToken.Error
		} else if pGradStream != nil {
			// SESSION D: read gradient from new BroadcastPlace subscriber stream.
			// PHASE E: DELETE the pGradRequests else-branch when P_Loss is also migrated.
			tok, ok := <-pGradStream
			if !ok {
				return
			}
			if len(tok.TraceIDs) == 0 || len(tok.Payload.Grads) == 0 {
				continue
			}
			errVal = tok.Payload.Grads[0]
		} else {
			pGradRequests <- GradientRequest{
				TraceID:     expectedID,
				HiddenIndex: b.dstNodeIndex,
				PeekOnly:    true,
				ReplyTo:     gradInbox,
			}
			gradToken := <-gradInbox
			if gradToken == nil {
				return
			}
			errVal = gradToken.UpstreamGrad
		}

		var basisToken *Envelope
		if basisStream != nil {
			tok, ok := <-basisStream
			if !ok {
				return
			}
			if len(tok.TraceIDs) == 0 || len(tok.Payload.X) == 0 || len(tok.Payload.Y) == 0 {
				continue
			}
			basisToken = &Envelope{
				TraceID: tok.TraceIDs[0],
				X:       tok.Payload.X[0],
				Y:       []float64{tok.Payload.Y[0]},
			}
		} else {
			basisRequests <- TokenRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: basisInbox}
			basisToken = <-basisInbox
			if basisToken == nil {
				return
			}
		}

		pwReads <- WeightReadRequest{ReplyToLut: pwInbox}
		lw := <-pwInbox

		x := basisToken.X[b.inputIndex]

		// Educational Comment for Beginner Go Programmers:
		// We compute the floating-point multiplier from the bit shift.
		multiplier := float64(int(1 << lw.ScaleShift))

		// Convert the float64 basis feature x to its quantized integer representation
		xInt := int32(x * multiplier)

		// Lookup index using quantized integer variables
		idx := GetLutIndex(xInt, lw.MinX, lw.MaxX, lw.NumBins)

		newLUT := make([]int32, lw.NumBins)
		copy(newLUT, lw.LUT)

		// 1. THE WIDE GAUSSIAN NEIGHBORHOOD + L2 REGULARIZATION (The "Trust" Mechanism)
		// We cast lw.NumBins to int so we can perform index addition and subtraction safely.
		radius := int(lw.NumBins) / 6

		for offset := -radius; offset <= radius; offset++ {
			targetIdx := int(idx) + offset

			// Ensure we do not trigger out-of-bounds slice accesses
			if targetIdx >= 0 && targetIdx < int(lw.NumBins) {
				dist := float64(offset) / float64(radius)

				// Standard Gaussian neighborhood bell curve
				weight := math.Exp(-2.5 * dist * dist)

				// Calculate gradient update in floating point, then scale it up to fixed-point integer space
				update := b.learningRate * errVal * weight
				updateInt := int32(math.Round(update * multiplier))

				// L2 Weight Decay (Gravity) in integer domain.
				// Since decayRate is 0.0001 (0.01% or 1/10000), we can write this using integer division.
				decayInt := newLUT[targetIdx] / 10000

				// Accumulate the quantized update and apply weight decay to the integer slice element
				newLUT[targetIdx] += (updateInt - decayInt)
			}
		}

		// Push the quantized integer slice to the Place for storage
		pwUpdates <- WeightUpdateRequest{NewLutWeights: newLUT, IsLut: true, ReplyTo: ackInbox}
		<-ackInbox

		// 2. CHAIN RULE (Reverted to Match Original Engine)
		// SESSION D: Route gradient write to new p_grad_in Place when available;
		// fall through to legacy gradIngress only when no new path exists.
		// PHASE E: DELETE the else branch when legacy channels are removed.
		if gradPlace != nil {
			phiVal := float64(lw.LUT[idx]) / multiplier
			_ = gradPlace.Put(context.Background(), Token[GradientPayload]{
				BatchID:  1, // tok is not in scope, hardcoding B=1 BatchID
				TraceIDs: []uint64{expectedID},
				Payload: GradientPayload{
					HiddenIndex: b.srcNodeIndex,
					Grads:       []float64{errVal * phiVal},
				},
			})
		} else if gradIngress != nil {
			// Convert the quantized activation back to float64 to compute the gradient
			phiVal := float64(lw.LUT[idx]) / multiplier
			gradIngress <- GradientToken{
				TraceID:     expectedID,
				HiddenIndex: b.srcNodeIndex,
				// Scale back output activation to match float64 chain rule expectations
				UpstreamGrad: errVal * phiVal,
			}
		}

		expectedID++
		if expectedID > uint64(totalExpected) {
			return
		}
	}
}
