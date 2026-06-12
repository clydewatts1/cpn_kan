package main

import (
	"context"
	"math"
	"sync"
)

// LutBackpropEdgeTransition does X.
type LutBackpropEdgeTransition struct {
	inputIndex   int
	srcNodeIndex int
	dstNodeIndex int
	label        string
	learningRate float64
}

// NewLutBackpropEdgeTransition does X.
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

// Run does X.
func (b *LutBackpropEdgeTransition) Run(
	pLossStream <-chan Token[ErrorPayload],
	pGradStream <-chan Token[GradientPayload],
	basisStream <-chan Token[ForwardPayload],
	pwReads chan<- WeightReadRequest,
	pGradDelta chan<- GradientDeltaRequest,
	gradPlace *Place[GradientPayload],
	totalExpected int,
	wg *sync.WaitGroup,
) {
	defer wg.Done()
	defer close(pGradDelta)

	pwInbox := make(chan *LutWeights)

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
			errVals = make([]float64, len(tok.Payload.Errors))
			for sample := range tok.Payload.Errors {
				errVec := tok.Payload.Errors[sample]
				sumErr := 0.0
				for _, e := range errVec {
					sumErr += e
				}
				errVals[sample] = sumErr
			}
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
		numBins := int(lw.NumBins)
		rawGradsAccum := make([]float64, numBins)
		weightedBasisSums := make([]float64, B)
		totalLoss := 0.0

		for sample := 0; sample < B; sample++ {
			x := basisTok.Payload.X[sample][b.inputIndex]
			errVal := errVals[sample]
			totalLoss += errVal * errVal

			xInt := int32(x * multiplier)
			idx := GetLutIndex(xInt, lw.MinX, lw.MaxX, lw.NumBins)
			radius := numBins / 6

			for offset := -radius; offset <= radius; offset++ {
				targetIdx := int(idx) + offset
				if targetIdx >= 0 && targetIdx < numBins {
					dist := float64(offset) / float64(radius)
					weight := math.Exp(-2.5 * dist * dist)
					// Raw gradient. DO NOT multiply by learningRate.
					rawGradsAccum[targetIdx] += errVal * weight * multiplier
				}
			}

			phiVal := float64(lw.LUT[idx]) / multiplier
			weightedBasisSums[sample] = errVal * phiVal
		}

		// Send ONE aggregated raw delta for the entire IO batch.
		pGradDelta <- GradientDeltaRequest{
			TraceID:    expectedID,
			RawGrads:   rawGradsAccum,
			SampleSize: B,
			SampleLoss: totalLoss,
			IsLut:      true,
		}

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
