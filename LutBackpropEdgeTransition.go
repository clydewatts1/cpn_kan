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
	pLossStream <-chan Token[ErrorPayload], // SESSION E: new path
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

	pwInbox := make(chan *LutWeights)
	ackInbox := make(chan bool)

	expectedID := uint64(1)
	for {
		// Read B error values from the loss/grad stream.
		var errVals []float64
		if pLossStream != nil {
			tok, ok := <-pLossStream
			if !ok {
				return
			}
			if len(tok.TraceIDs) == 0 || len(tok.Payload.Errors) == 0 {
				continue
			}
			errVals = tok.Payload.Errors // [B]
		} else {
			tok, ok := <-pGradStream
			if !ok {
				return
			}
			if len(tok.TraceIDs) == 0 || len(tok.Payload.Grads) == 0 {
				continue
			}
			errVals = tok.Payload.Grads // [B]
		}

		B := len(errVals)

		// Read B basis values.
		basisTok, ok := <-basisStream
		if !ok {
			return
		}

		pwReads <- WeightReadRequest{ReplyToLut: pwInbox}
		lw := <-pwInbox

		multiplier := float64(int(1 << lw.ScaleShift))
		radius := int(lw.NumBins) / 6

		weightedBasisSums := make([]float64, B)

		for sample := 0; sample < B; sample++ {
			x := basisTok.Payload.X[sample][b.inputIndex]
			err := errVals[sample]

			xInt := int32(x * multiplier)
			idx := GetLutIndex(xInt, lw.MinX, lw.MaxX, lw.NumBins)

			for offset := -radius; offset <= radius; offset++ {
				targetIdx := int(idx) + offset
				if targetIdx >= 0 && targetIdx < int(lw.NumBins) {
					dist := float64(offset) / float64(radius)
					weight := math.Exp(-2.5 * dist * dist)

					update := b.learningRate * err * weight
					updateInt := int32(math.Round(update * multiplier))
					decayInt := lw.LUT[targetIdx] / 10000

					lw.LUT[targetIdx] += (updateInt - decayInt)
				}
			}

			// Chain rule upstream gradient for this sample
			phiVal := float64(lw.LUT[idx]) / multiplier
			weightedBasisSums[sample] = err * phiVal
		}

		pwUpdates <- WeightUpdateRequest{NewLutWeights: lw.LUT, IsLut: true, ReplyTo: ackInbox}
		<-ackInbox

		// Emit upstream gradient if this is a layer-2 edge.
		if gradPlace != nil {
			_ = gradPlace.Put(context.Background(), Token[GradientPayload]{
				BatchID:  basisTok.BatchID,
				TraceIDs: basisTok.TraceIDs,
				Payload: GradientPayload{
					HiddenIndex: b.srcNodeIndex,
					Grads:       weightedBasisSums, // [B] upstream gradients
				},
			})
		}

		expectedID++
		if expectedID > uint64(totalExpected) {
			return
		}
	}
}
