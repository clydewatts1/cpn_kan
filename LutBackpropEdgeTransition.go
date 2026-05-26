package main

import (
	"math"
	"sync"
)

type LutBackpropEdgeTransition struct {
	inputIndex   int
	hiddenIndex  int
	label        string
	learningRate float64
}

func NewLutBackpropEdgeTransition(inputIndex, hiddenIndex int, label string, learningRate float64) *LutBackpropEdgeTransition {
	logf("[%s: LUT Backprop Edge] Initialised. inputIndex=%d hiddenIndex=%d lr=%.6f\n",
		label, inputIndex, hiddenIndex, learningRate)

	return &LutBackpropEdgeTransition{
		inputIndex:   inputIndex,
		hiddenIndex:  hiddenIndex,
		label:        label,
		learningRate: learningRate,
	}
}

func (b *LutBackpropEdgeTransition) Run(
	pLossRequests chan<- ErrorRequest,
	pGradRequests chan<- GradientRequest,
	basisRequests chan<- TokenRequest,
	pwReads chan<- WeightReadRequest,
	pwUpdates chan<- WeightUpdateRequest,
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
		} else {
			pGradRequests <- GradientRequest{TraceID: expectedID, HiddenIndex: b.hiddenIndex, PeekOnly: true, ReplyTo: gradInbox}
			gradToken := <-gradInbox
			if gradToken == nil {
				return
			}
			errVal = gradToken.UpstreamGrad
		}

		basisRequests <- TokenRequest{TraceID: expectedID, PeekOnly: true, ReplyTo: basisInbox}
		basisToken := <-basisInbox
		if basisToken == nil {
			return
		}

		pwReads <- WeightReadRequest{ReplyToLut: pwInbox}
		lw := <-pwInbox

		x := basisToken.X[b.inputIndex]
		idx := GetLutIndex(x, lw.MinX, lw.MaxX, lw.NumBins)

		newLUT := make([]float64, lw.NumBins)
		copy(newLUT, lw.LUT)

		// 1. THE WIDE GAUSSIAN NEIGHBORHOOD (The true B-Spline Emulator)
		// A B-spline stretches the curve globally. We mimic this by applying
		// a Gaussian bell curve to a large radius of bins.
		radius := lw.NumBins / 6 // ~42 bins in either direction for a 256-bin LUT

		for offset := -radius; offset <= radius; offset++ {
			targetIdx := idx + offset
			if targetIdx >= 0 && targetIdx < lw.NumBins {
				// Calculate distance from 0 to 1
				dist := float64(offset) / float64(radius)

				// math.Exp(-2.5 * x^2) creates a nice bell curve
				// (1.0 at center, fading to ~0.08 at the edges)
				weight := math.Exp(-2.5 * dist * dist)

				newLUT[targetIdx] += (b.learningRate * errVal * weight)
			}
		}

		pwUpdates <- WeightUpdateRequest{NewWeights: newLUT, IsLut: true, ReplyTo: ackInbox}
		<-ackInbox

		// 2. CHAIN RULE (Reverted to Match Original Engine)
		if gradIngress != nil {
			gradIngress <- GradientToken{
				TraceID:     expectedID,
				HiddenIndex: b.hiddenIndex,
				// The B-spline passed `weightedBasisSum`, which evaluates exactly
				// to the forward pass activation value. We must match this math.
				UpstreamGrad: errVal * lw.LUT[idx],
			}
		}

		expectedID++
		if expectedID > uint64(totalExpected) {
			return
		}
	}
}
